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

import contextlib
import gc
import os
from collections.abc import Generator
from typing import Any, Literal

os.environ["RAPIDS_NO_INITIALIZE"] = "1"

import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from loguru import logger

from nemo_curator.backends.base import NodeInfo, WorkerMetadata
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import DocumentBatch

from .loader import TokenBatchPrefetcher, iter_sync_batches
from .utils import ATTENTION_MASK_FIELD, INPUT_ID_FIELD, SEQ_ORDER_FIELD, format_name_with_suffix


class ModelStage(ProcessingStage[DocumentBatch, DocumentBatch]):
    """
    Base class for Hugging Face model inference.

    Args:
        model_identifier: The identifier of the Hugging Face model.
        cache_dir: The Hugging Face cache directory. Defaults to None.
        hf_token: Hugging Face token for downloading the model, if needed. Defaults to None.
        model_inference_batch_size: The size of the batch for model inference. Defaults to 256.
        has_seq_order: Whether to sort the input data by the length of the input tokens.
            Sorting is encouraged to improve the performance of the inference model. Defaults to True.
        padding_side: The side to pad the input tokens. Defaults to "right".
        max_seq_length: If provided, clips the input tokens before the forward pass. Defaults to None.
        unpack_inference_batch: Whether to unpack the inference batch with **kwargs. Defaults to False.
        autocast: Whether to use autocast. When True, we trade off minor accuracy for faster inference.
            Defaults to True.
        prefetch_batches: Number of token batches to asynchronously clip on CPU and prefetch to GPU
            using pinned host memory and a side CUDA stream. Set to 0 for synchronous loading.
            Defaults to 2.

    """

    def __init__(  # noqa: PLR0913
        self,
        model_identifier: str,
        cache_dir: str | None = None,
        hf_token: str | None = None,
        model_inference_batch_size: int = 256,
        has_seq_order: bool = True,
        padding_side: Literal["left", "right"] = "right",
        max_seq_length: int | None = None,
        unpack_inference_batch: bool = False,
        autocast: bool = True,
        prefetch_batches: int = 2,
    ):
        if (
            isinstance(model_inference_batch_size, bool)
            or not isinstance(model_inference_batch_size, (int, np.integer))
            or int(model_inference_batch_size) <= 0
        ):
            msg = f"model_inference_batch_size must be a positive integer, got {model_inference_batch_size!r}"
            raise ValueError(msg)
        if (
            isinstance(prefetch_batches, bool)
            or not isinstance(prefetch_batches, (int, np.integer))
            or int(prefetch_batches) < 0
        ):
            msg = f"prefetch_batches must be a non-negative integer, got {prefetch_batches!r}"
            raise ValueError(msg)

        self.name = format_name_with_suffix(model_identifier, suffix="_model")
        # Assume that the model can fit on a single GPU
        self.resources = Resources(cpus=1, gpus=1)

        self.model_identifier = model_identifier
        self.cache_dir = cache_dir
        self.hf_token = hf_token
        self.model_inference_batch_size = int(model_inference_batch_size)
        self.has_seq_order = has_seq_order
        self.padding_side = padding_side
        self.max_seq_length = max_seq_length
        self.unpack_inference_batch = unpack_inference_batch
        self.autocast = autocast
        self.prefetch_batches = int(prefetch_batches)
        self._batch_prefetcher: TokenBatchPrefetcher | None = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_batch_prefetcher"] = None
        return state

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], [INPUT_ID_FIELD, ATTENTION_MASK_FIELD] + ([SEQ_ORDER_FIELD] if self.has_seq_order else [])

    def outputs(self) -> tuple[list[str], list[str]]:
        msg = "Subclasses must implement this method"
        raise NotImplementedError(msg)

    def setup_on_node(self, _node_info: NodeInfo | None = None, _worker_metadata: WorkerMetadata = None) -> None:
        try:
            snapshot_download(
                repo_id=self.model_identifier,
                cache_dir=self.cache_dir,
                token=self.hf_token,
                local_files_only=False,
            )

            _setup_function = getattr(self, "_setup", None)
            if callable(_setup_function):
                _setup_function(local_files_only=False)
            else:
                logger.warning(f"Subclass {self.__class__.__name__} does not implement _setup method")

        except Exception as e:
            msg = f"Failed to download {self.model_identifier}"
            raise RuntimeError(msg) from e

    def setup(self, _: WorkerMetadata | None = None) -> None:
        _setup_function = getattr(self, "_setup", None)
        if callable(_setup_function):
            # We use the _setup function to ensure that everything needed for the model is downloaded and loaded properly
            _setup_function(local_files_only=True)
        else:
            msg = "Subclasses must implement this method"
            raise NotImplementedError(msg)

    def _resolve_device(self) -> torch.device:
        dev = torch.device(self.model.device)
        if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return dev

    def yield_next_batch(self, df: pd.DataFrame) -> Generator[dict[str, torch.Tensor]]:
        """
        Creates a generator that yields model inputs for each batch. We only move the batch to the GPU
        during inference (or bounded asynchronous prefetching) to conserve GPU memory.

        Args:
            df: The DataFrame containing the input data.

        Yields:
            dict[str, torch.Tensor]: A dictionary of model inputs for the next batch.

        """
        if df.empty:
            return

        device = self._resolve_device()
        num_rows = len(df)
        batch_size = self.model_inference_batch_size
        spans = [(offset, min(offset + batch_size, num_rows)) for offset in range(0, num_rows, batch_size)]
        if device.type == "cuda" and self.prefetch_batches > 0:
            if (
                self._batch_prefetcher is None
                or self._batch_prefetcher.prefetch_batches != self.prefetch_batches
                or self._batch_prefetcher.device != device
            ):
                if self._batch_prefetcher is not None:
                    self._batch_prefetcher.close()
                self._batch_prefetcher = TokenBatchPrefetcher(
                    device=device,
                    prefetch_batches=self.prefetch_batches,
                )
            yield from self._batch_prefetcher.iter_batches(
                df=df,
                spans=spans,
                padding_side=self.padding_side,
            )
        else:
            yield from iter_sync_batches(
                df=df,
                spans=spans,
                padding_side=self.padding_side,
                device=device,
            )

    def process_model_output(
        self, outputs: torch.Tensor, model_input_batch: dict[str, torch.Tensor] | None = None
    ) -> dict[str, np.ndarray] | torch.Tensor:
        msg = "Subclasses must implement this method"
        raise NotImplementedError(msg)

    def collect_outputs(self, processed_outputs: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
        if not processed_outputs:
            return {}
        result = {}
        for key in processed_outputs[0]:
            result[key] = np.concatenate([out[key] for out in processed_outputs], axis=0)
        return result

    def create_output_dataframe(self, df_cpu: pd.DataFrame, collected_output: dict[str, np.ndarray]) -> pd.DataFrame:
        msg = "Subclasses must implement this method"
        raise NotImplementedError(msg)

    def _model_forward(self, model_input_batch: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.unpack_inference_batch:
            return self.model(**model_input_batch)
        else:
            return self.model(model_input_batch)

    def process(self, batch: DocumentBatch) -> DocumentBatch:
        df_cpu = batch.to_pandas()

        if self.max_seq_length is not None and not df_cpu.empty:
            df_cpu = df_cpu.copy(deep=False)
            if self.padding_side == "right":
                df_cpu[INPUT_ID_FIELD] = df_cpu[INPUT_ID_FIELD].apply(lambda x: x[: self.max_seq_length])
                df_cpu[ATTENTION_MASK_FIELD] = df_cpu[ATTENTION_MASK_FIELD].apply(lambda x: x[: self.max_seq_length])
            else:
                df_cpu[INPUT_ID_FIELD] = df_cpu[INPUT_ID_FIELD].apply(lambda x: x[-self.max_seq_length :])
                df_cpu[ATTENTION_MASK_FIELD] = df_cpu[ATTENTION_MASK_FIELD].apply(lambda x: x[-self.max_seq_length :])

        processed_outputs = []
        if not df_cpu.empty:
            device = self._resolve_device()
            with contextlib.closing(self.yield_next_batch(df_cpu)) as batch_iter:
                for model_input_batch in batch_iter:
                    gpu_batch = {k: (v if v.device == device else v.to(device)) for k, v in model_input_batch.items()}
                    with torch.no_grad():
                        if self.autocast:
                            with torch.autocast(device_type="cuda"):
                                outputs = self._model_forward(gpu_batch)
                        else:
                            outputs = self._model_forward(gpu_batch)
                    processed_output = self.process_model_output(outputs, gpu_batch)
                    del outputs, gpu_batch, model_input_batch
                    processed_outputs.append(processed_output)

        # Collect all outputs
        collected_output = self.collect_outputs(processed_outputs)

        # Create output Pandas DataFrame
        df_cpu = self.create_output_dataframe(df_cpu, collected_output)

        # Sort by seq_order to preserve original order from tokenizer
        if self.has_seq_order:
            df_cpu = df_cpu.sort_values(by=SEQ_ORDER_FIELD, ignore_index=True).drop(columns=[SEQ_ORDER_FIELD])

        return DocumentBatch(
            dataset_name=batch.dataset_name,
            data=df_cpu,
            _metadata=batch._metadata,
            _stage_perf=batch._stage_perf,
        )

    def teardown(self) -> None:
        if self._batch_prefetcher is not None:
            self._batch_prefetcher.close()
            self._batch_prefetcher = None
        gc.collect()
        torch.cuda.empty_cache()
