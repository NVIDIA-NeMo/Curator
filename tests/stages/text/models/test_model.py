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

from collections.abc import Callable
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from torch import nn

from nemo_curator.backends.base import WorkerMetadata
from nemo_curator.stages.text.classifiers.base import ClassifierModelStage
from nemo_curator.stages.text.models.model import ModelStage
from nemo_curator.stages.text.models.utils import ATTENTION_MASK_FIELD, INPUT_ID_FIELD, SEQ_ORDER_FIELD
from nemo_curator.tasks import DocumentBatch


class MockTorchModel(nn.Module):
    def __init__(self, output_size: int = 2, device: str = "cpu"):
        super().__init__()
        self.linear = nn.Linear(10, output_size)
        self.device_name = device

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        batch_size = inputs[INPUT_ID_FIELD].shape[0]
        seq_len = inputs[INPUT_ID_FIELD].shape[1]
        return torch.randn(batch_size, seq_len, 2, device=self.device_name)

    @property
    def device(self) -> torch.device:
        return torch.device(self.device_name)


class FakeModel:
    """Returns ``make_output(batch_size)`` for any forward call; the model stage tests run it on CPU."""

    def __init__(self, make_output: Callable[[int], object]):
        self.make_output = make_output
        self.device = torch.device("cpu")

    def __call__(self, *args, **kwargs) -> object:
        batch = args[0] if args else kwargs
        return self.make_output(batch[INPUT_ID_FIELD].shape[0])


class MockModelStage(ModelStage):
    def __init__(self, label_field: str = "predictions", **kwargs):
        super().__init__(**kwargs)
        self.label_field = label_field
        self.model = None

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], [self.label_field]

    def setup(self, _worker_metadata: WorkerMetadata | None = None) -> None:
        self.model = MockTorchModel(device="cpu")

    def process_model_output(
        self, outputs: torch.Tensor, _model_input_batch: dict[str, torch.Tensor] | None = None
    ) -> dict[str, np.ndarray]:
        # Simple processing: take mean across sequence dimension
        processed = outputs.mean(dim=1).cpu().numpy()
        return {self.label_field: processed}

    def create_output_dataframe(self, df_cpu: pd.DataFrame, collected_output: dict[str, np.ndarray]) -> pd.DataFrame:
        if self.max_seq_length is None:
            df_cpu = df_cpu.drop(columns=[INPUT_ID_FIELD, ATTENTION_MASK_FIELD])
        result = df_cpu.copy()
        result[self.label_field] = None

        if collected_output:
            result[self.label_field] = collected_output[self.label_field].tolist()

        return result


class TestModelStage:
    @patch("nemo_curator.stages.text.models.model.snapshot_download")
    def test_setup_on_node_success(self, mock_snapshot_download: Mock):
        mock_snapshot_download.return_value = "/path/to/model"
        stage = MockModelStage(
            model_identifier="test/model",
            hf_token="test_token",  # noqa: S106
        )

        stage.setup_on_node()

        mock_snapshot_download.assert_called_once_with(
            repo_id="test/model",
            cache_dir=None,
            token="test_token",  # noqa: S106
            local_files_only=False,
        )

    @patch("nemo_curator.stages.text.models.model.snapshot_download")
    def test_setup_on_node_failure(self, mock_snapshot_download: Mock):
        mock_snapshot_download.side_effect = Exception("Download failed")
        stage = MockModelStage(model_identifier="test/model")

        with pytest.raises(RuntimeError, match="Failed to download test/model"):
            stage.setup_on_node()

    def create_sample_dataframe(self, num_rows: int = 4, include_seq_order: bool = True) -> pd.DataFrame:
        data = {
            INPUT_ID_FIELD: [[1, 2, 3, 0], [4, 5, 0, 0], [6, 7, 8, 9], [10, 11, 0, 0]],
            ATTENTION_MASK_FIELD: [[1, 1, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1], [1, 1, 0, 0]],
            "text": ["sample text 1", "sample text 2", "sample text 3", "sample text 4"],
        }

        if include_seq_order:
            data[SEQ_ORDER_FIELD] = [2, 0, 3, 1]

        df = pd.DataFrame(data)
        return df.iloc[:num_rows]

    def test_yield_next_batch_single_batch(self):
        stage = MockModelStage(model_identifier="test/model", model_inference_batch_size=10)
        stage.setup()

        df = self.create_sample_dataframe(4)
        batches = list(stage.yield_next_batch(df))

        assert len(batches) == 1
        batch = batches[0]

        assert INPUT_ID_FIELD in batch
        assert ATTENTION_MASK_FIELD in batch
        assert isinstance(batch[INPUT_ID_FIELD], torch.Tensor)
        assert isinstance(batch[ATTENTION_MASK_FIELD], torch.Tensor)
        assert batch[INPUT_ID_FIELD].shape[0] == 4

    def test_yield_next_batch_multiple_batches(self):
        stage = MockModelStage(model_identifier="test/model", model_inference_batch_size=2)
        stage.setup()

        df = self.create_sample_dataframe(4)
        batches = list(stage.yield_next_batch(df))

        assert len(batches) == 2

        # Check first batch
        assert batches[0][INPUT_ID_FIELD].shape[0] == 2
        assert batches[0][ATTENTION_MASK_FIELD].shape[0] == 2

        # Check second batch
        assert batches[1][INPUT_ID_FIELD].shape[0] == 2
        assert batches[1][ATTENTION_MASK_FIELD].shape[0] == 2

    def test_collect_outputs(self):
        stage = MockModelStage(model_identifier="test/model")

        processed_outputs = [
            {"predictions": np.array([[0.1, 0.9], [0.8, 0.2]])},
            {"predictions": np.array([[0.3, 0.7], [0.6, 0.4]])},
        ]

        result = stage.collect_outputs(processed_outputs)

        assert "predictions" in result
        assert result["predictions"].shape == (4, 2)
        np.testing.assert_array_equal(
            result["predictions"], np.array([[0.1, 0.9], [0.8, 0.2], [0.3, 0.7], [0.6, 0.4]])
        )

    def test_process_with_seq_order(self):
        stage = MockModelStage(model_identifier="test/model", has_seq_order=True, model_inference_batch_size=10)
        stage.setup()

        df = self.create_sample_dataframe(4, include_seq_order=True)
        batch = DocumentBatch(dataset_name="test_dataset", data=df)

        result = stage.process(batch).to_pandas()

        # Check that seq_order column is removed and data is sorted
        assert SEQ_ORDER_FIELD not in result.columns
        assert "predictions" in result.columns

        # Check that the original order is restored (based on seq_order)
        expected_texts = ["sample text 2", "sample text 4", "sample text 1", "sample text 3"]
        assert result["text"].tolist() == expected_texts

    def test_process_with_max_seq_length_right_padding(self):
        stage = MockModelStage(
            model_identifier="test/model", max_seq_length=2, padding_side="right", has_seq_order=False
        )
        stage.setup()

        df = self.create_sample_dataframe(4, include_seq_order=False)
        batch = DocumentBatch(dataset_name="test_dataset", data=df)

        result = stage.process(batch).to_pandas()

        # Check that the tokenized inputs were truncated on the right side
        assert result[INPUT_ID_FIELD].tolist() == [[1, 2], [4, 5], [6, 7], [10, 11]]
        assert result[ATTENTION_MASK_FIELD].tolist() == [[1, 1], [1, 1], [1, 1], [1, 1]]

    def test_process_with_max_seq_length_left_padding(self):
        stage = MockModelStage(
            model_identifier="test/model", max_seq_length=2, padding_side="left", has_seq_order=False
        )
        stage.setup()

        df = self.create_sample_dataframe(4, include_seq_order=False)
        batch = DocumentBatch(dataset_name="test_dataset", data=df)

        result = stage.process(batch).to_pandas()

        # Check that the tokenized inputs were truncated on the left side
        assert result[INPUT_ID_FIELD].tolist() == [[3, 0], [0, 0], [8, 9], [0, 0]]
        assert result[ATTENTION_MASK_FIELD].tolist() == [[1, 0], [0, 0], [1, 1], [0, 0]]

    def test_process_without_seq_order(self):
        stage = MockModelStage(model_identifier="test/model", has_seq_order=False, model_inference_batch_size=10)
        stage.setup()

        df = self.create_sample_dataframe(4, include_seq_order=False)
        batch = DocumentBatch(dataset_name="test_dataset", data=df)

        result = stage.process(batch).to_pandas()

        # Check that seq_order column is not present and data order is preserved
        assert SEQ_ORDER_FIELD not in result.columns
        assert "predictions" in result.columns

        # Order should be preserved as-is
        expected_texts = ["sample text 1", "sample text 2", "sample text 3", "sample text 4"]
        assert result["text"].tolist() == expected_texts

    def test_process_with_unpack_inference_batch(self):
        class UnpackModelStage(MockModelStage):
            def setup(self, _worker_metadata: WorkerMetadata | None = None) -> None:
                # Create a model that expects unpacked arguments
                self.model = Mock()
                self.model.device = torch.device("cpu")
                self.model.return_value = torch.randn(2, 4, 2)

        stage = UnpackModelStage(
            model_identifier="test/model", unpack_inference_batch=True, model_inference_batch_size=10
        )
        stage.setup()

        df = self.create_sample_dataframe(2)
        batch = DocumentBatch(dataset_name="test_dataset", data=df)

        _ = stage.process(batch)

        # Check that model was called with unpacked arguments
        assert stage.model.call_count == 1
        _args, kwargs = stage.model.call_args
        assert INPUT_ID_FIELD in kwargs
        assert ATTENTION_MASK_FIELD in kwargs

    @pytest.mark.parametrize("has_seq_order", [True, False])
    def test_process_empty_batch(self, has_seq_order: bool):
        stage = MockModelStage(model_identifier="test/model", has_seq_order=has_seq_order)
        stage.setup()

        df = self.create_sample_dataframe(0, include_seq_order=has_seq_order)
        result = stage.process(DocumentBatch(dataset_name="test_dataset", data=df)).to_pandas()

        assert result.empty
        assert result.columns.tolist() == ["text", "predictions"]

    def _run_classifier(self, df: pd.DataFrame, **kwargs) -> pa.Schema:
        stage = ClassifierModelStage(model_identifier="test/model", autocast=False, **kwargs)
        stage.labels = ["negative", "positive"]
        stage.model = FakeModel(lambda n: torch.softmax(torch.randn(n, 2), dim=1))
        return stage.process(DocumentBatch(dataset_name="test_dataset", data=df.copy())).to_pyarrow()

    @pytest.mark.parametrize("keep_tokens", [True, False])
    @pytest.mark.parametrize("max_seq_length", [None, 2])
    @pytest.mark.parametrize("score_field", [None, "probs"])
    @pytest.mark.parametrize("has_seq_order", [True, False])
    def test_classifier_process_empty_batch(
        self, has_seq_order: bool, score_field: str | None, max_seq_length: int | None, keep_tokens: bool
    ):
        # An empty batch must produce the same columns and Arrow types as a non-empty one,
        # otherwise multi-shard Parquet/Lance outputs disagree on the schema.
        kwargs = {
            "label_field": "preds",
            "score_field": score_field,
            "has_seq_order": has_seq_order,
            "max_seq_length": max_seq_length,
            "keep_tokens": keep_tokens,
        }
        # Explicit string dtype: on pandas 2 an empty object column becomes Arrow null
        df = self.create_sample_dataframe(4, include_seq_order=has_seq_order).astype({"text": "string"})

        expected = self._run_classifier(df, **kwargs)
        result = self._run_classifier(df.iloc[:0], **kwargs)

        assert result.num_rows == 0
        assert result.schema.remove_metadata() == expected.schema.remove_metadata()
        assert result.schema.field("preds").type in (pa.string(), pa.large_string())
        if score_field is not None:
            assert result.schema.field(score_field).type == pa.list_(pa.float64())
        if keep_tokens:
            assert result.schema.field(INPUT_ID_FIELD).type == pa.list_(pa.int64())

    def test_classifier_parquet_shards_with_empty_batch(self, tmp_path: Path):
        # The empty shard sorts first, so the dataset schema is inferred from it.
        df = self.create_sample_dataframe(4).astype({"text": "string"})
        pq.write_table(self._run_classifier(df.iloc[:0], score_field="probs"), tmp_path / "part-0.parquet")
        pq.write_table(self._run_classifier(df, score_field="probs"), tmp_path / "part-1.parquet")

        table = pq.read_table(tmp_path)

        assert table.num_rows == 4
        assert table.column_names == ["text", "preds", "probs"]

    @pytest.mark.parametrize("has_seq_order", [True, False])
    def test_classifier_empty_batch_keeps_unwritten_score_column(self, has_seq_order: bool):
        # Without score_field the classifier does not write "probs", so an input column with
        # that name must keep its own type in empty batches too.
        df = self.create_sample_dataframe(4, include_seq_order=has_seq_order).astype({"text": "string"})
        df["probs"] = [0.1, 0.2, 0.3, 0.4]

        expected = self._run_classifier(df, label_field="preds", has_seq_order=has_seq_order)
        result = self._run_classifier(df.iloc[:0], label_field="preds", has_seq_order=has_seq_order)

        assert result.num_rows == 0
        assert result.schema.remove_metadata() == expected.schema.remove_metadata()
        assert result.schema.field("probs").type == pa.float64()

    @patch("nemo_curator.stages.text.models.model.torch.cuda.empty_cache")
    @patch("nemo_curator.stages.text.models.model.gc.collect")
    def test_teardown(self, mock_gc_collect: Mock, mock_cuda_empty_cache: Mock):
        stage = MockModelStage(model_identifier="test/model")

        stage.teardown()

        mock_gc_collect.assert_called_once()
        mock_cuda_empty_cache.assert_called_once()
