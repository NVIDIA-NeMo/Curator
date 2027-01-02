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

import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import chain
from typing import Any, BinaryIO

import numpy as np
from loguru import logger
from transformers import AutoTokenizer

from nemo_curator.backends.base import NodeInfo, WorkerMetadata
from nemo_curator.tasks import DocumentBatch, FileGroupTask
from nemo_curator.utils.file_utils import FILETYPE_TO_DEFAULT_EXTENSIONS
from nemo_curator.utils.hash_utils import get_deterministic_hash
from nemo_curator.utils.merge_file_prefixes import INDEX_HEADER, code_to_dtype, staged_pair, write_index_chunks

from .base import BaseWriter
from .utils import batched

_INDEX_HEADER = INDEX_HEADER


@dataclass
class MegatronTokenizerWriter(BaseWriter):
    """Writer that writes a DocumentBatch to Megatron ready tokenized files."""

    model_identifier: str | None = None
    cache_dir: str | None = None
    hf_token: str | None = None
    text_field: str = "text"
    tokenization_batch_size: int = 1000  # Renamed from batch_size to avoid shadowing ProcessingStage.batch_size
    append_eod: bool = False
    transformers_init_kwargs: dict[str, Any] = field(default_factory=dict)

    # Disable the inherited fields attribute
    fields: list[str] | None = field(default=None, init=False, repr=False)

    name: str = "megatron_tokenizer_writer"
    file_extension: list[str] = field(default_factory=lambda: FILETYPE_TO_DEFAULT_EXTENSIONS["megatron"])

    def __post_init__(self):
        if self.model_identifier is None:
            msg = "model_identifier is required and must be provided"
            raise ValueError(msg)

        if "cache_dir" in self.transformers_init_kwargs:
            msg = "Pass the cache_dir parameter directly to the stage instead of using the transformers_init_kwargs dictionary"
            raise ValueError(msg)
        if "token" in self.transformers_init_kwargs:
            msg = "Pass the hf_token parameter to the stage instead of using token in the transformers_init_kwargs dictionary"
            raise ValueError(msg)
        if "local_files_only" in self.transformers_init_kwargs:
            msg = "Passing the local_files_only parameter is not allowed"
            raise ValueError(msg)

        super().__post_init__()

    def setup_on_node(self, _node_info: NodeInfo | None = None, _worker_metadata: WorkerMetadata = None) -> None:
        try:
            # download the relevant tokenizer files once
            _ = AutoTokenizer.from_pretrained(
                self.model_identifier, cache_dir=self.cache_dir, token=self.hf_token, **self.transformers_init_kwargs
            )
        except Exception as e:
            msg = f"Failed to download {self.model_identifier}"
            raise RuntimeError(msg) from e

    def setup(self, _worker_metadata: WorkerMetadata | None = None) -> None:
        # Load the tokenizer
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_identifier, cache_dir=self.cache_dir, local_files_only=True, **self.transformers_init_kwargs
            )
        except Exception as e:  # noqa: BLE001
            # Allow this fallback since loading a tokenizer is lightweight
            msg = f"Failed to load {self.model_identifier} from local files, loading from Hugging Face: {e}"
            logger.warning(msg)

            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_identifier, cache_dir=self.cache_dir, token=self.hf_token, **self.transformers_init_kwargs
            )

    def process(self, task: DocumentBatch) -> FileGroupTask:
        sequence_lengths: list[int] = []
        # Get source files from metadata for deterministic naming
        if source_files := task._metadata.get("source_files"):
            filename = get_deterministic_hash(source_files, task.task_id)
        else:
            logger.warning("The task does not have source_files in metadata, using UUID for base filename")
            filename = uuid.uuid4().hex

        file_prefix = self.fs.sep.join([self._fs_path, filename])

        eod_token_id = self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else -1
        if eod_token_id == -1 and self.append_eod:
            logger.warning("tokenizer.eos_token_id is not set, disabling append_eod")

        if self.tokenizer.vocab_size is None:
            logger.warning("tokenizer.vocab_size is not set, assuming 4 bytes per token (vocab_size > 65536)")
            token_dtype: type[np.number] = np.int32
        else:
            effective_vocab = max(self.tokenizer.vocab_size, eod_token_id + 1)
            token_dtype = np.int32 if effective_vocab > np.iinfo(np.uint16).max + 1 else np.uint16
        token_dtype_le = np.dtype(token_dtype).newbyteorder("<")
        token_size = token_dtype_le.itemsize

        num_docs = task.num_items
        df = task.to_pandas()

        with staged_pair(self.fs, file_prefix) as (tmp_bin, tmp_idx):
            with self.fs.open(tmp_bin, "wb") as bin_file:
                for batch in batched(df[self.text_field], self.tokenization_batch_size):
                    # Pass list(batch): HF tokenizers treat a 2-tuple as a single (text, text_pair).
                    tokens_batch = self.tokenizer(
                        list(batch),
                        padding=False,
                        truncation=False,
                        add_special_tokens=False,
                        return_token_type_ids=False,
                        return_attention_mask=False,
                    ).input_ids
                    self.write_data(bin_file, token_dtype_le, eod_token_id, tokens_batch, sequence_lengths)
            write_index_chunks(tmp_idx, token_dtype, [sequence_lengths], fs=self.fs)

        num_tokens = sum(sequence_lengths)
        logger.debug(f"Written batch to {file_prefix} with {num_docs} documents ({num_tokens} tokens)")

        return FileGroupTask(
            dataset_name=task.dataset_name,
            data=[file_prefix + file_extension for file_extension in self.file_extension],
            _metadata={
                **task._metadata,
                "format": "megatron",
                "file_prefix": file_prefix,
                "num_tokens": num_tokens,
                "token_size": token_size,
                "eod_token_id": eod_token_id,
            },
            _stage_perf=task._stage_perf,
        )

    def write_data(
        self,
        bin_file: BinaryIO,
        token_dtype: np.dtype | type[np.number],
        eod_token_id: int,
        tokens_batch: list[list[int]],
        sequence_lengths: list[int],
    ) -> None:
        """Write a batch of token sequences to ``bin_file`` and append per-sequence lengths.

        Appends ``eod_token_id`` to each sequence when ``self.append_eod`` is enabled and
        ``eod_token_id != -1``.
        """
        if self.append_eod and eod_token_id != -1:
            batch_lengths = [len(tokens) + 1 for tokens in tokens_batch]
            token_iter = chain.from_iterable(chain(tokens, (eod_token_id,)) for tokens in tokens_batch)
        else:
            batch_lengths = [len(tokens) for tokens in tokens_batch]
            token_iter = chain.from_iterable(tokens_batch)
        sequence_lengths.extend(batch_lengths)
        tokens_array = np.fromiter(
            token_iter,
            dtype=np.dtype(token_dtype).newbyteorder("<"),
            count=sum(batch_lengths),
        )
        bin_file.write(memoryview(tokens_array).cast("B"))

    def write_idx_data(
        self,
        file_prefix: str,
        token_size: int,
        token_dtype_code: int,
        sequence_lengths: Sequence[int] | np.ndarray,
    ) -> None:
        """Write the Megatron ``.idx`` file for ``file_prefix`` (non-atomic direct write)."""
        dtype = code_to_dtype(token_dtype_code)
        if np.dtype(dtype).itemsize != token_size:
            msg = f"token_size ({token_size}) does not match dtype code {token_dtype_code} ({dtype.__name__})"
            raise ValueError(msg)
        write_index_chunks(file_prefix + ".idx", dtype, [sequence_lengths], fs=self.fs)
