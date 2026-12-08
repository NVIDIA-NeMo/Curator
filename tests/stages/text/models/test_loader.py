# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import gc
import pickle
from collections.abc import Generator

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import torch
from torch import nn

from nemo_curator.backends.base import WorkerMetadata
from nemo_curator.stages.text.classifiers import (
    AegisClassifier,
    ContentTypeClassifier,
    DomainClassifier,
    FineWebEduClassifier,
    FineWebMixtralEduClassifier,
    FineWebNemotronEduClassifier,
    InstructionDataGuardClassifier,
    MultilingualDomainClassifier,
    PromptTaskComplexityClassifier,
    QualityClassifier,
)
from nemo_curator.stages.text.classifiers.aegis import AegisModelStage
from nemo_curator.stages.text.classifiers.base import ClassifierModelStage
from nemo_curator.stages.text.classifiers.fineweb_edu import FineWebModelStage
from nemo_curator.stages.text.classifiers.prompt_task_complexity import PromptTaskComplexityModelStage
from nemo_curator.stages.text.embedders.base import (
    EmbeddingCreatorStage,
    EmbeddingModelStage,
    SentenceTransformerEmbeddingModelStage,
)
from nemo_curator.stages.text.models.loader import (
    TokenBatchPrefetcher,
    extract_clipped_token_arrays,
    is_cuda_oom_error,
    iter_sync_batches,
)
from nemo_curator.stages.text.models.model import ModelStage
from nemo_curator.stages.text.models.utils import (
    ATTENTION_MASK_FIELD,
    INPUT_ID_FIELD,
    SEQ_ORDER_FIELD,
    clip_tokens,
)
from nemo_curator.tasks import DocumentBatch


class _SyntheticEmbedNet(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(256, hidden_dim)
        self.proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        x = self.proj(self.emb(batch[INPUT_ID_FIELD]))
        mask = batch[ATTENTION_MASK_FIELD].unsqueeze(-1).to(x.dtype)
        return (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)


class _SyntheticEmbeddingStage(ModelStage):
    """Deterministic test ModelStage supporting CPU and CUDA execution."""

    def __init__(
        self,
        device_str: str = "cpu",
        hidden_dim: int = 8,
        mutate_batch_dict: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(model_identifier="synthetic/embed", **kwargs)
        self.device_str = device_str
        self.hidden_dim = hidden_dim
        self.mutate_batch_dict = mutate_batch_dict
        self.seen_batch_shapes: list[tuple[int, int]] = []

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], ["emb"]

    def setup(self, _: WorkerMetadata | None = None) -> None:
        torch.manual_seed(1234)
        dev = torch.device(self.device_str)
        self.model = _SyntheticEmbedNet(self.hidden_dim).to(dev).eval()

    def _model_forward(self, model_input_batch: dict[str, torch.Tensor]) -> torch.Tensor:
        rows, cols = model_input_batch[INPUT_ID_FIELD].shape
        self.seen_batch_shapes.append((int(rows), int(cols)))
        if self.mutate_batch_dict:
            model_input_batch["token_embeddings"] = torch.zeros(
                (rows, cols, self.hidden_dim),
                device=model_input_batch[INPUT_ID_FIELD].device,
            )
        return super()._model_forward(model_input_batch)

    def process_model_output(
        self,
        outputs: torch.Tensor,
        _: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, np.ndarray]:
        # Perform an in-place operation to guard torch.no_grad() compatibility
        outputs.clamp_(min=-1e6, max=1e6)
        return {"emb": outputs.float().cpu().numpy()}

    def create_output_dataframe(self, df_cpu: pd.DataFrame, collected_output: dict[str, np.ndarray]) -> pd.DataFrame:
        out = df_cpu.drop(columns=[INPUT_ID_FIELD, ATTENTION_MASK_FIELD])
        if not collected_output:
            out["emb"] = pd.Series([], dtype=object, index=out.index)
            return out
        out["emb"] = collected_output["emb"].tolist()
        return out


class TestLoaderCPU:
    def test_is_cuda_oom_error(self) -> None:
        assert is_cuda_oom_error(torch.cuda.OutOfMemoryError("CUDA out of memory"))
        assert is_cuda_oom_error(RuntimeError("CUDA error: out of memory"))
        assert is_cuda_oom_error(RuntimeError("HIP out_of_memory"))
        assert is_cuda_oom_error(RuntimeError("cuBLAS error: CUBLAS_STATUS_ALLOC_FAILED"))
        assert not is_cuda_oom_error(RuntimeError("mat1 and mat2 shapes cannot be multiplied"))
        assert not is_cuda_oom_error(ValueError("out of memory"))

    @pytest.mark.parametrize("padding_side", ["right", "left"])
    @pytest.mark.parametrize("mode", ["list", "numpy", "mixed"])
    def test_extract_clipped_token_arrays_matches_clip_tokens(self, padding_side: str, mode: str) -> None:
        if padding_side == "right":
            raw_ids = [[1, 2, 3, 0, 0], [4, 5, 0, 0, 0], [6, 0, 0, 0, 0]]
            raw_masks = [[1, 1, 1, 0, 0], [1, 1, 0, 0, 0], [1, 0, 0, 0, 0]]
        else:
            raw_ids = [[0, 0, 1, 2, 3], [0, 0, 0, 4, 5], [0, 0, 0, 0, 6]]
            raw_masks = [[0, 0, 1, 1, 1], [0, 0, 0, 1, 1], [0, 0, 0, 0, 1]]

        if mode == "numpy":
            ids_col_data = [np.array(r, dtype=np.int64) for r in raw_ids]
            mask_col_data = [np.array(r, dtype=np.int64) for r in raw_masks]
        elif mode == "mixed":
            ids_col_data = [raw_ids[0], np.array(raw_ids[1], dtype=np.int64), raw_ids[2]]
            mask_col_data = [np.array(raw_masks[0], dtype=np.int64), raw_masks[1], raw_masks[2]]
        else:
            ids_col_data = raw_ids
            mask_col_data = raw_masks

        df = pd.DataFrame({INPUT_ID_FIELD: ids_col_data, ATTENTION_MASK_FIELD: mask_col_data})
        ids_2d, mask_2d = extract_clipped_token_arrays(
            df[INPUT_ID_FIELD],
            df[ATTENTION_MASK_FIELD],
            span=(0, 3),
            padding_side=padding_side,
        )
        ref = clip_tokens(
            {
                INPUT_ID_FIELD: torch.tensor(raw_ids, dtype=torch.int64),
                ATTENTION_MASK_FIELD: torch.tensor(raw_masks, dtype=torch.int64),
            },
            padding_side=padding_side,
        )
        assert ids_2d.flags.c_contiguous
        assert mask_2d.flags.c_contiguous
        np.testing.assert_array_equal(ids_2d, ref[INPUT_ID_FIELD].numpy())
        np.testing.assert_array_equal(mask_2d, ref[ATTENTION_MASK_FIELD].numpy())

        # Full-width (no clipping needed) and all-zero mask cases
        full_ids = [[1, 2, 3], [4, 5, 6]]
        full_masks = [[1, 1, 1], [1, 1, 1]]
        df_full = pd.DataFrame({INPUT_ID_FIELD: full_ids, ATTENTION_MASK_FIELD: full_masks})
        ids_full, mask_full = extract_clipped_token_arrays(
            df_full[INPUT_ID_FIELD], df_full[ATTENTION_MASK_FIELD], (0, 2), padding_side
        )
        assert ids_full.shape == (2, 3)
        assert mask_full.shape == (2, 3)

        zero_masks = [[0, 0, 0], [0, 0, 0]]
        df_zero = pd.DataFrame({INPUT_ID_FIELD: full_ids, ATTENTION_MASK_FIELD: zero_masks})
        ids_z, mask_z = extract_clipped_token_arrays(
            df_zero[INPUT_ID_FIELD], df_zero[ATTENTION_MASK_FIELD], (0, 2), padding_side
        )
        ref_z = clip_tokens(
            {
                INPUT_ID_FIELD: torch.tensor(full_ids, dtype=torch.int64),
                ATTENTION_MASK_FIELD: torch.tensor(zero_masks, dtype=torch.int64),
            },
            padding_side=padding_side,
        )
        np.testing.assert_array_equal(ids_z, ref_z[INPUT_ID_FIELD].numpy())
        np.testing.assert_array_equal(mask_z, ref_z[ATTENTION_MASK_FIELD].numpy())

        empty_ids, empty_mask = extract_clipped_token_arrays(
            df_zero[INPUT_ID_FIELD], df_zero[ATTENTION_MASK_FIELD], (1, 1), padding_side
        )
        assert empty_ids.shape == (0, 0)
        assert empty_mask.shape == (0, 0)

    @pytest.mark.parametrize("as_numpy", [False, True])
    def test_extract_clipped_token_arrays_rejects_ragged_inputs(self, as_numpy: bool) -> None:
        ragged_ids = [[1, 2, 3], [4]]
        ragged_masks = [[1, 1, 1], [1]]
        df = pd.DataFrame(
            {
                INPUT_ID_FIELD: [np.array(r) for r in ragged_ids] if as_numpy else ragged_ids,
                ATTENTION_MASK_FIELD: [np.array(r) for r in ragged_masks] if as_numpy else ragged_masks,
            }
        )
        with pytest.raises(ValueError, match="same padded length"):
            extract_clipped_token_arrays(df[INPUT_ID_FIELD], df[ATTENTION_MASK_FIELD], (0, 2), "right")

    def test_iter_sync_batches_cpu(self) -> None:
        df = pd.DataFrame(
            {
                INPUT_ID_FIELD: [[1, 2, 0], [3, 0, 0]],
                ATTENTION_MASK_FIELD: [[1, 1, 0], [1, 0, 0]],
            }
        )
        assert list(iter_sync_batches(df, [], "right", torch.device("cpu"))) == []
        batches = list(iter_sync_batches(df, [(0, 2)], "right", torch.device("cpu")))
        assert len(batches) == 1
        assert batches[0][INPUT_ID_FIELD].shape == (2, 2)

    def test_prefetcher_validation_guards(self) -> None:
        with pytest.raises(ValueError, match="CUDA device"):
            TokenBatchPrefetcher(device=torch.device("cpu"), prefetch_batches=1)
        if torch.cuda.is_available():
            with pytest.raises(ValueError, match="prefetch_batches"):
                TokenBatchPrefetcher(device=torch.device("cuda", 0), prefetch_batches=0)

    def test_model_stage_validation_accepts_numpy_int_and_rejects_invalid(self) -> None:
        stage = _SyntheticEmbeddingStage(
            model_inference_batch_size=np.int64(128),  # type: ignore[arg-type]
            prefetch_batches=np.int32(3),  # type: ignore[arg-type]
        )
        assert stage.model_inference_batch_size == 128
        assert isinstance(stage.model_inference_batch_size, int)
        assert stage.prefetch_batches == 3
        assert isinstance(stage.prefetch_batches, int)

        for bad_bs in [0, -4, True, False, "invalid", 3.5]:
            with pytest.raises(ValueError, match="model_inference_batch_size"):
                _SyntheticEmbeddingStage(model_inference_batch_size=bad_bs)  # type: ignore[arg-type]

        for bad_pf in [-1, True, False, 1.5]:
            with pytest.raises(ValueError, match="prefetch_batches"):
                _SyntheticEmbeddingStage(prefetch_batches=bad_pf)  # type: ignore[arg-type]

    def test_empty_batch_works_across_subclasses(self) -> None:
        empty_df = pd.DataFrame(
            {
                "text": pd.Series([], dtype=object),
                INPUT_ID_FIELD: pd.Series([], dtype=object),
                ATTENTION_MASK_FIELD: pd.Series([], dtype=object),
                SEQ_ORDER_FIELD: pd.Series([], dtype=int),
            }
        )
        empty_batch = DocumentBatch(dataset_name="empty", data=empty_df)

        stage = _SyntheticEmbeddingStage(model_inference_batch_size=16)
        stage.setup()
        out_df = stage.process(empty_batch).to_pandas()
        assert list(out_df.columns) == ["text", "emb"]
        assert len(out_df) == 0

        # Verify empty create_output_dataframe across all concrete ModelStage subclasses
        base_empty = pd.DataFrame(
            {
                "text": pd.Series([], dtype=object),
                INPUT_ID_FIELD: pd.Series([], dtype=object),
                ATTENTION_MASK_FIELD: pd.Series([], dtype=object),
            }
        )
        clf_stage = ClassifierModelStage(model_identifier="m", score_field="scores")
        clf_out = clf_stage.create_output_dataframe(base_empty.copy(), {})
        assert "preds" in clf_out.columns
        assert "scores" in clf_out.columns
        assert len(clf_out) == 0

        emb_stage = EmbeddingModelStage(model_identifier="m")
        assert emb_stage.collect_outputs([]) == []
        emb_out = emb_stage.create_output_dataframe(
            base_empty.copy().drop(columns=[INPUT_ID_FIELD, ATTENTION_MASK_FIELD]), []
        )
        assert "embeddings" in emb_out.columns
        assert len(emb_out) == 0

        fw_stage = FineWebModelStage(model_identifier="m")
        fw_out = fw_stage.create_output_dataframe(base_empty.copy(), {})
        assert set(fw_stage.outputs()[1]).issubset(fw_out.columns)
        assert len(fw_out) == 0

        ptc_stage = PromptTaskComplexityModelStage()
        ptc_out = ptc_stage.create_output_dataframe(base_empty.copy(), {})
        assert len(ptc_out) == 0
        assert len(ptc_out.columns) > 1

        aeg_stage = AegisModelStage(model_identifier="m", add_instruction_data_guard=True)
        aeg_out = aeg_stage.create_output_dataframe(base_empty.copy(), {})
        assert "preds" in aeg_out.columns
        assert "probs" in aeg_out.columns
        assert len(aeg_out) == 0

    def test_no_grad_inplace_mutation_and_generator_cleanup_on_error(self) -> None:
        df = pd.DataFrame(
            {
                "text": ["a", "b"],
                INPUT_ID_FIELD: [[1, 2, 0], [3, 4, 5]],
                ATTENTION_MASK_FIELD: [[1, 1, 0], [1, 1, 1]],
                SEQ_ORDER_FIELD: [1, 0],
            }
        )
        stage = _SyntheticEmbeddingStage(model_inference_batch_size=2, autocast=False)
        stage.setup()
        res_df = stage.process(DocumentBatch(dataset_name="d", data=df)).to_pandas()
        assert res_df["text"].tolist() == ["b", "a"]
        assert isinstance(res_df["emb"].iloc[0], list)
        assert res_df["emb"].dtype == object

        # Verify generator finally block runs immediately when forward raises
        closed_flag = False

        class _FailingStage(_SyntheticEmbeddingStage):
            def yield_next_batch(self, df_in: pd.DataFrame) -> Generator[dict[str, torch.Tensor], None, None]:
                nonlocal closed_flag
                try:
                    yield from super().yield_next_batch(df_in)
                finally:
                    closed_flag = True

            def _model_forward(self, model_input_batch: dict[str, torch.Tensor]) -> torch.Tensor:
                msg = "boom"
                raise ValueError(msg)

        fail_stage = _FailingStage(model_inference_batch_size=1, autocast=False)
        fail_stage.setup()
        with pytest.raises(ValueError, match="boom"):
            fail_stage.process(DocumentBatch(dataset_name="d", data=df))
        assert closed_flag is True

    def test_missing_device_raises_and_getstate_resets_runtime_fields(self) -> None:
        stage = _SyntheticEmbeddingStage(model_inference_batch_size=8)
        stage.model = object()  # No .device attribute
        df = pd.DataFrame({INPUT_ID_FIELD: [[1, 2]], ATTENTION_MASK_FIELD: [[1, 1]], SEQ_ORDER_FIELD: [0]})
        with pytest.raises(AttributeError):
            stage.process(DocumentBatch(dataset_name="d", data=df))

        stage2 = _SyntheticEmbeddingStage(model_inference_batch_size=8)
        stage2._batch_prefetcher = object()  # type: ignore[assignment]
        restored = pickle.loads(pickle.dumps(stage2))  # noqa: S301
        assert restored._batch_prefetcher is None

    def test_output_dataframe_python_list_parquet_and_jsonl_compat(self) -> None:
        base_df = pd.DataFrame(
            {
                "id": ["d0", "d1"],
                INPUT_ID_FIELD: [[1, 2], [3, 4]],
                ATTENTION_MASK_FIELD: [[1, 1], [1, 1]],
            },
            index=pd.Index([10, 20]),
        )
        clf = ClassifierModelStage(model_identifier="m", score_field="probs")
        out_df = clf.create_output_dataframe(
            base_df.copy(),
            {"preds": np.array(["News", "Sports"]), "probs": np.array([[0.8, 0.2], [0.1, 0.9]], dtype=np.float32)},
        )
        assert out_df["probs"].dtype == object
        assert isinstance(out_df["probs"].iloc[0], list)
        table = pa.Table.from_pandas(out_df, preserve_index=False)
        assert pa.types.is_list(table.schema.field("probs").type)
        jsonl = out_df.to_json(orient="records", lines=True)
        assert '"probs":[' in jsonl

    @pytest.mark.parametrize(
        "stage_cls",
        [
            DomainClassifier,
            MultilingualDomainClassifier,
            QualityClassifier,
            ContentTypeClassifier,
            FineWebEduClassifier,
            FineWebMixtralEduClassifier,
            FineWebNemotronEduClassifier,
            PromptTaskComplexityClassifier,
            AegisClassifier,
            InstructionDataGuardClassifier,
        ],
    )
    def test_all_text_classifiers_propagate_batch_and_prefetch_args(self, stage_cls: type) -> None:
        clf = stage_cls(model_inference_batch_size=128, prefetch_batches=4)
        sub_stages = clf.decompose()
        model_sub = next(s for s in sub_stages if isinstance(s, ModelStage))
        assert model_sub.model_inference_batch_size == 128
        assert model_sub.prefetch_batches == 4

    def test_embedding_creator_stage_propagates_batch_and_prefetch_args(self) -> None:
        ec = EmbeddingCreatorStage(
            model_identifier="sentence-transformers/all-MiniLM-L6-v2",
            model_inference_batch_size=512,
            prefetch_batches=5,
        )
        emb_sub = next(s for s in ec.decompose() if isinstance(s, ModelStage))
        assert emb_sub.model_inference_batch_size == 512
        assert emb_sub.prefetch_batches == 5

        # Positional constructor calls passing transformers_init_kwargs remain backwards-compatible
        pos_emb = EmbeddingModelStage(
            "BAAI/bge-large-en-v1.5",
            None,
            "embeddings",
            "mean_pooling",
            None,
            256,
            True,
            "right",
            True,
            {"trust_remote_code": True},
        )
        assert pos_emb.transformers_init_kwargs == {"trust_remote_code": True}
        assert pos_emb.prefetch_batches == 2

        pos_st = SentenceTransformerEmbeddingModelStage(
            "sentence-transformers/all-MiniLM-L6-v2",
            None,
            "embeddings",
            None,
            256,
            True,
            "right",
            True,
            {"trust_remote_code": True},
        )
        assert pos_st.transformers_init_kwargs == {"trust_remote_code": True}
        assert pos_st.prefetch_batches == 2


@pytest.mark.gpu
class TestLoaderGPU:
    def test_pinned_views_are_contiguous_and_pinned_across_shrinking_widths(self) -> None:
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        pf = TokenBatchPrefetcher(device=torch.device("cuda", 0), prefetch_batches=2)
        try:
            ids_wide, mask_wide = pf._acquire_pinned_views(slot=0, rows=32, cols=64)
            assert ids_wide.is_pinned()
            assert ids_wide.is_contiguous()
            assert mask_wide.is_pinned()
            assert mask_wide.is_contiguous()

            # Shrinking cols on the same slot must still produce a 100% contiguous pinned view
            ids_narrow, mask_narrow = pf._acquire_pinned_views(slot=0, rows=16, cols=17)
            assert ids_narrow.shape == (16, 17)
            assert ids_narrow.is_pinned()
            assert ids_narrow.is_contiguous()
            assert mask_narrow.is_pinned()
            assert mask_narrow.is_contiguous()
        finally:
            pf.close()

    @pytest.mark.parametrize("padding_side", ["right", "left"])
    @pytest.mark.parametrize("as_numpy", [False, True])
    def test_prefetcher_gpu_bit_exact_and_non_aliasing(self, padding_side: str, as_numpy: bool) -> None:
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        rng = np.random.default_rng(42)
        num_rows = 45
        max_len = 32
        ids_rows = []
        mask_rows = []
        lengths = sorted(rng.integers(1, max_len + 1, size=num_rows).tolist())
        for length in lengths:
            toks = rng.integers(1, 200, size=length).tolist()
            pads = [0] * (max_len - length)
            m_ones = [1] * length
            m_zeros = [0] * (max_len - length)
            if padding_side == "right":
                row_i, row_m = toks + pads, m_ones + m_zeros
            else:
                row_i, row_m = pads + toks, m_zeros + m_ones
            ids_rows.append(np.array(row_i, dtype=np.int64) if as_numpy else row_i)
            mask_rows.append(np.array(row_m, dtype=np.int64) if as_numpy else row_m)

        seq_order = rng.permutation(num_rows).tolist()
        df = pd.DataFrame(
            {
                "doc_id": [f"doc_{i}" for i in range(num_rows)],
                INPUT_ID_FIELD: ids_rows,
                ATTENTION_MASK_FIELD: mask_rows,
                SEQ_ORDER_FIELD: seq_order,
            }
        )

        sync_stage = _SyntheticEmbeddingStage(
            device_str="cuda:0",
            model_inference_batch_size=7,
            padding_side=padding_side,
            autocast=False,
            prefetch_batches=0,
        )
        async_stage = _SyntheticEmbeddingStage(
            device_str="cuda:0",
            model_inference_batch_size=7,
            padding_side=padding_side,
            autocast=False,
            prefetch_batches=2,
        )
        sync_stage.setup()
        async_stage.setup()

        # Materializing list(yield_next_batch(...)) must not overwrite earlier GPU tensors
        materialized = list(async_stage.yield_next_batch(df))
        ref_materialized = list(sync_stage.yield_next_batch(df))
        assert len(materialized) == len(ref_materialized)
        for b_async, b_sync in zip(materialized, ref_materialized, strict=True):
            torch.testing.assert_close(b_async[INPUT_ID_FIELD], b_sync[INPUT_ID_FIELD], rtol=0, atol=0)
            torch.testing.assert_close(b_async[ATTENTION_MASK_FIELD], b_sync[ATTENTION_MASK_FIELD], rtol=0, atol=0)
        del materialized, ref_materialized

        out_sync = sync_stage.process(DocumentBatch(dataset_name="t", data=df.copy())).to_pandas()
        out_async = async_stage.process(DocumentBatch(dataset_name="t", data=df.copy())).to_pandas()
        assert out_sync["doc_id"].tolist() == out_async["doc_id"].tolist()
        np.testing.assert_allclose(
            np.asarray(out_sync["emb"].tolist()),
            np.asarray(out_async["emb"].tolist()),
            rtol=0,
            atol=0,
        )
        sync_stage.teardown()
        async_stage.teardown()

    def test_prefetcher_gpu_pickle_and_early_break_cleanup(self) -> None:
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        df = pd.DataFrame(
            {
                "doc_id": [f"doc_{i}" for i in range(24)],
                INPUT_ID_FIELD: [[1, 2, 3, 0] for _ in range(24)],
                ATTENTION_MASK_FIELD: [[1, 1, 1, 0] for _ in range(24)],
                SEQ_ORDER_FIELD: list(range(24)),
            }
        )
        async_stage = _SyntheticEmbeddingStage(
            device_str="cuda:0",
            model_inference_batch_size=5,
            autocast=False,
            prefetch_batches=2,
        )
        async_stage.setup()
        _ = async_stage.process(DocumentBatch(dataset_name="t", data=df.copy()))

        unpickled = pickle.loads(pickle.dumps(async_stage))  # noqa: S301
        assert unpickled._batch_prefetcher is None

        # Early generator exit must drain inflight futures cleanly without leaking tensors
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        mem_before = torch.cuda.memory_allocated(0)
        gen = async_stage.yield_next_batch(df)
        first_item = next(gen)
        del first_item
        gen.close()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        mem_after = torch.cuda.memory_allocated(0)
        assert mem_after <= mem_before
        async_stage.teardown()
