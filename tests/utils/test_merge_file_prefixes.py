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

from __future__ import annotations

import os
import struct
from typing import Any
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest

from nemo_curator.stages.text.io.writer.megatron_tokenizer import _INDEX_HEADER, MegatronTokenizerWriter
from nemo_curator.tasks import DocumentBatch
from nemo_curator.utils.merge_file_prefixes import merge_file_prefixes

# Fixed-size regions of the .idx file, see MegatronTokenizerWriter.write_idx_data
_IDX_FIXED_HEADER_BYTES = 9 + 8 + 1 + 8 + 8  # header + version + dtype code + seq count + doc count
_IDX_PER_SEQUENCE_BYTES = 4 + 8  # int32 length + int64 pointer
_IDX_PER_DOCUMENT_BYTES = 8  # int64 document index


class MockTokenizerOutput:
    def __init__(self, input_ids: list[list[int]], attention_mask: list[list[int]]) -> None:
        self.input_ids = input_ids
        self.attention_mask = attention_mask


@pytest.fixture
def mock_tokenizer() -> Mock:
    tokenizer = Mock()
    tokenizer.vocab_size = 2**12
    tokenizer.eos_token_id = 1

    def mock_batch_encode_plus(texts: list[str], **kwargs: Any) -> MockTokenizerOutput:  # noqa: ANN401 ARG001
        input_ids: list[list[int]] = []
        attention_masks: list[list[int]] = []
        for text in texts:
            token_count = len(text.split())
            input_ids.append([*range(1000, 1000 + token_count)])
            attention_masks.append([1] * token_count)
        return MockTokenizerOutput(input_ids, attention_masks)

    tokenizer.batch_encode_plus = mock_batch_encode_plus
    return tokenizer


@pytest.fixture(autouse=True)
def setup_mocks(mock_tokenizer: Mock):
    with patch("nemo_curator.stages.text.io.writer.megatron_tokenizer.AutoTokenizer") as mock_auto_tokenizer:
        mock_auto_tokenizer.from_pretrained.return_value = mock_tokenizer
        yield {"auto_tokenizer": mock_auto_tokenizer}


def _make_batch(prefix: str, texts: list[str]) -> DocumentBatch:
    df = pd.DataFrame({"text": texts, "id": [f"{prefix}_{i}" for i in range(len(texts))]})
    return DocumentBatch(
        dataset_name="test_dataset",
        data=df,
        _metadata={"source_files": [f"{prefix}.jsonl"]},
    )


def _expected_idx_size(total_sequences: int) -> int:
    """Bytes a merged .idx should occupy given the total number of sequences.

    The merged file has sequence_count = total_sequences and document_count = total_sequences + 1,
    because the writer emits arange(N+1) per prefix and IndexedDatasetBuilder seeds document_indices
    with a single 0 and appends (offset + doc_indices)[1:] for each subsequent prefix.
    """
    return (
        _IDX_FIXED_HEADER_BYTES
        + total_sequences * _IDX_PER_SEQUENCE_BYTES
        + (total_sequences + 1) * _IDX_PER_DOCUMENT_BYTES
    )


def _write_index_pair(
    prefix: str, lengths: np.ndarray, documents: np.ndarray, dtype_code: int, token_size: int
) -> None:
    """Write a synthetic .idx/.bin pair for merge tests.

    Args:
        prefix: Path prefix of the pair to write.
        lengths: int32 sequence lengths.
        documents: int64 document indices, starting at 0.
        dtype_code: dtype code for the .idx header, 4 for int32 and 8 for uint16.
        token_size: Bytes per token, 4 for int32 and 2 for uint16.
    """
    pointers = (np.cumsum(lengths, dtype=np.int64) - lengths) * token_size
    with open(prefix + ".idx", "wb") as stream:
        stream.write(_INDEX_HEADER)
        stream.write(struct.pack("<QBQQ", 1, dtype_code, len(lengths), len(documents)))
        stream.write(lengths.tobytes())
        stream.write(pointers.tobytes())
        stream.write(documents.tobytes())
    with open(prefix + ".bin", "wb") as stream:
        stream.write(b"\0" * (int(lengths.sum()) * token_size))


class TestMergeFilePrefixes:
    """End-to-end tests covering merge_file_prefixes against MegatronTokenizerWriter output."""

    @pytest.mark.parametrize("num_batches", [2, 3, 5])
    @pytest.mark.parametrize("large_vocab_size", [True, False])
    @pytest.mark.parametrize("append_eod", [True, False])
    def test_merge_file_prefixes_produces_expected_sizes(
        self,
        num_batches: int,
        large_vocab_size: bool,
        append_eod: bool,
        tmpdir: str,
        setup_mocks: dict[str, Mock],
    ):
        """Writer output merged by merge_file_prefixes should satisfy the Megatron .bin/.idx size contract."""
        if large_vocab_size:
            setup_mocks["auto_tokenizer"].from_pretrained.return_value.vocab_size = 2**17

        input_dir = os.path.join(tmpdir, "input")
        os.makedirs(input_dir, exist_ok=True)

        # Build batches with varying per-document token counts so sequence_lengths differ.
        batches = [
            _make_batch(
                prefix=f"batch_{i}",
                texts=[f"batch {i} doc {j} " + ("word " * (j + i + 1)) for j in range(3)],
            )
            for i in range(num_batches)
        ]

        writer = MegatronTokenizerWriter(
            path=input_dir,
            model_identifier="test/model",
            append_eod=append_eod,
        )
        writer.setup()
        results = [writer.process(b) for b in batches]

        bin_paths = [r.data[0] for r in results]
        idx_paths = [r.data[1] for r in results]
        assert len(set(bin_paths)) == num_batches, "Each batch should produce a distinct .bin path"
        assert len(set(idx_paths)) == num_batches, "Each batch should produce a distinct .idx path"
        for path in bin_paths + idx_paths:
            assert os.path.exists(path), f"Writer output missing: {path}"

        total_sequences = sum(b.num_items for b in batches)
        total_num_tokens = sum(r._metadata["num_tokens"] for r in results)
        token_size = 4 if large_vocab_size else 2
        expected_bin_size = sum(os.path.getsize(p) for p in bin_paths)

        output_prefix = os.path.join(tmpdir, "merged")
        merge_file_prefixes(input_dir, output_prefix)

        merged_bin = output_prefix + ".bin"
        merged_idx = output_prefix + ".idx"
        assert os.path.exists(merged_bin)
        assert os.path.exists(merged_idx)

        # .bin is a verbatim concatenation of the individual .bin files.
        assert os.path.getsize(merged_bin) == expected_bin_size, (
            f"Merged .bin size mismatch: expected {expected_bin_size}, got {os.path.getsize(merged_bin)}"
        )
        assert os.path.getsize(merged_bin) == total_num_tokens * token_size, (
            f"Merged .bin byte count should equal total_tokens * token_size "
            f"({total_num_tokens} * {token_size} = {total_num_tokens * token_size}), "
            f"got {os.path.getsize(merged_bin)}"
        )

        # .idx layout is fixed by MegatronTokenizerWriter.write_idx_data — 42 + 20 * N_total.
        expected_idx_size = _expected_idx_size(total_sequences)
        assert os.path.getsize(merged_idx) == expected_idx_size, (
            f"Merged .idx size mismatch: expected {expected_idx_size}, got {os.path.getsize(merged_idx)}"
        )

        # And the header/counters inside the merged .idx must line up.
        with open(merged_idx, "rb") as f:
            header = f.read(9)
            assert header == _INDEX_HEADER, f"bad header: expected {_INDEX_HEADER!r}, got {header!r}"
            version = struct.unpack("<Q", f.read(8))[0]
            assert version == 1, f"bad version: expected 1, got {version}"
            dtype_code = struct.unpack("<B", f.read(1))[0]
            expected_dtype_code = 4 if large_vocab_size else 8
            assert dtype_code == expected_dtype_code, (
                f"bad dtype code: expected {expected_dtype_code}, got {dtype_code}"
            )
            sequence_count = struct.unpack("<Q", f.read(8))[0]
            assert sequence_count == total_sequences, (
                f"bad sequence count: expected {total_sequences}, got {sequence_count}"
            )
            document_count = struct.unpack("<Q", f.read(8))[0]
            assert document_count == total_sequences + 1, (
                f"bad document count: expected {total_sequences + 1}, got {document_count}"
            )

    def test_merge_file_prefixes_single_prefix(self, tmpdir: str):
        """Merging a single prefix should reproduce the input sizes byte-for-byte."""
        input_dir = os.path.join(tmpdir, "input")
        os.makedirs(input_dir, exist_ok=True)

        batch = _make_batch(
            prefix="single",
            texts=["hello world", "this is a longer test document", "tiny"],
        )

        writer = MegatronTokenizerWriter(path=input_dir, model_identifier="test/model")
        writer.setup()
        result = writer.process(batch)

        original_bin_size = os.path.getsize(result.data[0])
        original_idx_size = os.path.getsize(result.data[1])

        output_prefix = os.path.join(tmpdir, "merged")
        merge_file_prefixes(input_dir, output_prefix)

        merged_bin = output_prefix + ".bin"
        merged_idx = output_prefix + ".idx"
        assert os.path.getsize(merged_bin) == original_bin_size
        assert os.path.getsize(merged_idx) == original_idx_size
        assert os.path.getsize(merged_idx) == _expected_idx_size(batch.num_items)

    def test_merge_file_prefixes_empty_dir_raises(self, tmpdir: str):
        """An input directory without any .bin/.idx pairs should raise ValueError."""
        input_dir = os.path.join(tmpdir, "empty")
        os.makedirs(input_dir, exist_ok=True)

        output_prefix = os.path.join(tmpdir, "merged")
        with pytest.raises(ValueError, match="No valid file prefix pairs found"):
            merge_file_prefixes(input_dir, output_prefix)

    def test_merge_file_prefixes_missing_pair_raises(self, tmpdir: str):
        """A stray .bin without a matching .idx should trigger the pair-check assertion."""
        input_dir = os.path.join(tmpdir, "input")
        os.makedirs(input_dir, exist_ok=True)

        # A valid pair to prove the guard is checking each prefix, not just the directory as a whole.
        batch = _make_batch(prefix="pair", texts=["some text here", "another doc"])
        writer = MegatronTokenizerWriter(path=input_dir, model_identifier="test/model")
        writer.setup()
        writer.process(batch)

        # Orphan .bin with no corresponding .idx.
        orphan_path = os.path.join(input_dir, "orphan.bin")
        with open(orphan_path, "wb") as f:
            f.write(b"\x00" * 8)

        output_prefix = os.path.join(tmpdir, "merged")
        with pytest.raises(AssertionError, match=r"\.idx"):
            merge_file_prefixes(input_dir, output_prefix)

    def test_merged_idx_matches_reference_bytes(self, tmpdir: str):
        input_dir = os.path.join(tmpdir, "input")
        os.makedirs(input_dir)
        writer = MegatronTokenizerWriter(path=input_dir, model_identifier="test/model")
        writer.setup()
        batches = [("a", ["one two", "three"]), ("b", ["four five six", "seven eight"]), ("c", ["nine"])]
        for name, texts in batches:
            writer.process(_make_batch(name, texts))

        prefixes = sorted({os.path.splitext(name)[0] for name in os.listdir(input_dir) if name.endswith(".idx")})
        all_lengths = []
        all_documents = [0]
        sequence_offset = 0
        for prefix in prefixes:
            with open(os.path.join(input_dir, prefix + ".idx"), "rb") as stream:
                content = stream.read()
            seq_count = struct.unpack_from("<Q", content, 18)[0]
            doc_count = struct.unpack_from("<Q", content, 26)[0]
            lengths_offset = 34
            lengths = np.frombuffer(content, dtype=np.int32, count=seq_count, offset=lengths_offset).copy()
            docs_offset = lengths_offset + seq_count * 12
            documents = np.frombuffer(content, dtype=np.int64, count=doc_count, offset=docs_offset).copy()
            all_lengths.extend(lengths)
            all_documents.extend((documents[1:] + sequence_offset).tolist())
            sequence_offset += seq_count

        expected = bytearray(_INDEX_HEADER)
        expected.extend(struct.pack("<Q", 1))
        expected.extend(struct.pack("<B", 8))
        expected.extend(struct.pack("<Q", len(all_lengths)))
        expected.extend(struct.pack("<Q", len(all_documents)))
        lengths_array = np.asarray(all_lengths, dtype=np.int32)
        expected.extend(lengths_array.tobytes())
        expected.extend(((np.cumsum(lengths_array, dtype=np.int64) - lengths_array) * 2).tobytes())
        expected.extend(np.asarray(all_documents, dtype=np.int64).tobytes())

        output_prefix = os.path.join(tmpdir, "merged")
        merge_file_prefixes(input_dir, output_prefix)
        with open(output_prefix + ".idx", "rb") as stream:
            assert stream.read() == bytes(expected)
        expected_bin = bytearray()
        for prefix in prefixes:
            with open(os.path.join(input_dir, prefix + ".bin"), "rb") as stream:
                expected_bin.extend(stream.read())
        with open(output_prefix + ".bin", "rb") as stream:
            assert stream.read() == bytes(expected_bin)

    def test_many_prefixes_offsets_are_contiguous(self, tmpdir: str):
        input_dir = os.path.join(tmpdir, "input")
        os.makedirs(input_dir)
        writer = MegatronTokenizerWriter(path=input_dir, model_identifier="test/model")
        writer.setup()
        total_sequences = 0
        for index in range(50):
            batch = _make_batch(f"batch_{index:02}", ["one two", "three four five"])
            total_sequences += batch.num_items
            writer.process(batch)

        output_prefix = os.path.join(tmpdir, "merged")
        merge_file_prefixes(input_dir, output_prefix)
        with open(output_prefix + ".idx", "rb") as stream:
            content = stream.read()
        doc_count = struct.unpack_from("<Q", content, 26)[0]
        docs_offset = 34 + total_sequences * 12
        documents = np.frombuffer(content, dtype=np.int64, count=doc_count, offset=docs_offset)
        assert np.all(np.diff(documents) > 0)
        assert documents[-1] == total_sequences
        assert len(content) == _expected_idx_size(total_sequences)

    def test_single_prefix_crosses_index_write_chunk(self, tmpdir: str):
        input_dir = os.path.join(tmpdir, "input")
        os.makedirs(input_dir)
        prefix = os.path.join(input_dir, "large")
        chunk_size = 1_000_000
        sequence_count = chunk_size + 1
        lengths = np.ones(sequence_count, dtype=np.int32)
        source_pointers = np.arange(sequence_count, dtype=np.int64) * 2
        documents = np.array([0, sequence_count], dtype=np.int64)

        with open(prefix + ".idx", "wb") as stream:
            stream.write(_INDEX_HEADER)
            stream.write(struct.pack("<Q", 1))
            stream.write(struct.pack("<B", 8))
            stream.write(struct.pack("<Q", sequence_count))
            stream.write(struct.pack("<Q", len(documents)))
            stream.write(lengths.tobytes())
            stream.write(source_pointers.tobytes())
            stream.write(documents.tobytes())
        with open(prefix + ".bin", "wb") as stream:
            stream.write(b"\0\0" * sequence_count)

        expected = bytearray(_INDEX_HEADER)
        expected.extend(struct.pack("<Q", 1))
        expected.extend(struct.pack("<B", 8))
        expected.extend(struct.pack("<Q", sequence_count))
        expected.extend(struct.pack("<Q", len(documents)))
        expected.extend(lengths.tobytes())
        expected.extend((np.arange(sequence_count, dtype=np.int64) * 2).tobytes())
        expected.extend(documents.tobytes())

        output_prefix = os.path.join(tmpdir, "merged")
        merge_file_prefixes(input_dir, output_prefix)
        with open(output_prefix + ".idx", "rb") as stream:
            merged_idx = stream.read()
        assert merged_idx == bytes(expected)

        pointers_offset = 34 + sequence_count * np.dtype(np.int32).itemsize
        merged_pointers = np.frombuffer(merged_idx, dtype=np.int64, count=sequence_count, offset=pointers_offset)
        assert merged_pointers[chunk_size - 1] == (chunk_size - 1) * 2
        assert merged_pointers[chunk_size] == chunk_size * 2
        assert np.all(np.diff(merged_pointers) == 2)

    @pytest.mark.parametrize(("dtype_code", "token_size"), [(4, 4), (8, 2)])
    def test_chunk_boundary_with_following_prefix(self, dtype_code: int, token_size: int, tmpdir: str):
        input_dir = os.path.join(tmpdir, "input")
        os.makedirs(input_dir)
        chunk_size = 1_000_000
        first_sequence_count = chunk_size + 1
        prefixes = [os.path.join(input_dir, name) for name in ("a_large", "b_next")]
        lengths_per_prefix = [
            np.resize(np.array([1, 2, 3], dtype=np.int32), first_sequence_count),
            np.array([2, 1, 3], dtype=np.int32),
        ]
        documents_per_prefix = [
            np.array([0, chunk_size - 1, first_sequence_count], dtype=np.int64),
            np.array([0, 1, 3], dtype=np.int64),
        ]

        for prefix, lengths, documents in zip(prefixes, lengths_per_prefix, documents_per_prefix, strict=True):
            with open(prefix + ".idx", "wb") as stream:
                stream.write(_INDEX_HEADER)
                stream.write(struct.pack("<Q", 1))
                stream.write(struct.pack("<B", dtype_code))
                stream.write(struct.pack("<Q", len(lengths)))
                stream.write(struct.pack("<Q", len(documents)))
                stream.write(lengths.tobytes())
                source_pointers = (np.cumsum(lengths, dtype=np.int64) - lengths) * token_size
                stream.write(source_pointers.tobytes())
                stream.write(documents.tobytes())
            with open(prefix + ".bin", "wb") as stream:
                stream.write(b"\0" * (int(lengths.sum()) * token_size))

        sequence_offsets = [0, first_sequence_count]
        merged_lengths = np.concatenate(lengths_per_prefix)
        merged_documents = np.concatenate([documents_per_prefix[0], documents_per_prefix[1][1:] + sequence_offsets[1]])
        merged_pointers = (np.cumsum(merged_lengths, dtype=np.int64) - merged_lengths) * token_size

        expected = bytearray(_INDEX_HEADER)
        expected.extend(struct.pack("<Q", 1))
        expected.extend(struct.pack("<B", dtype_code))
        expected.extend(struct.pack("<Q", len(merged_lengths)))
        expected.extend(struct.pack("<Q", len(merged_documents)))
        expected.extend(merged_lengths.tobytes())
        expected.extend(merged_pointers.tobytes())
        expected.extend(merged_documents.tobytes())

        output_prefix = os.path.join(tmpdir, "merged")
        merge_file_prefixes(input_dir, output_prefix)
        with open(output_prefix + ".idx", "rb") as stream:
            actual = stream.read()
        assert actual == bytes(expected)

        pointers_offset = 34 + len(merged_lengths) * np.dtype(np.int32).itemsize
        actual_pointers = np.frombuffer(actual, dtype=np.int64, count=len(merged_lengths), offset=pointers_offset)
        assert actual_pointers[chunk_size - 1] == merged_pointers[chunk_size - 1]
        assert actual_pointers[chunk_size] == merged_pointers[chunk_size]
        assert actual_pointers[first_sequence_count] == merged_pointers[first_sequence_count]
        assert actual_pointers[first_sequence_count + 1] == merged_pointers[first_sequence_count + 1]

        documents_offset = pointers_offset + len(merged_pointers) * np.dtype(np.int64).itemsize
        actual_documents = np.frombuffer(actual, dtype=np.int64, count=len(merged_documents), offset=documents_offset)
        assert actual_documents[1] == chunk_size - 1
        assert actual_documents[2] == first_sequence_count
        assert actual_documents[3] == first_sequence_count + 1

    def test_document_index_chunk_rollover_after_multi_sequence_document(self, tmpdir: str):
        """Document indices that roll over a write chunk, after a document spanning several sequences.

        The first prefix holds a single document spread over three sequences, so the merged document
        indices have to be shifted by the three earlier sequences, not by the one earlier document.
        The second prefix holds one document per sequence and more than one write chunk of them, so
        its document indices are the first ones written in a second chunk with a non-zero start.
        """
        input_dir = os.path.join(tmpdir, "input")
        os.makedirs(input_dir)
        chunk_size = 1_000_000
        dtype_code = 8
        token_size = 2

        small_lengths = np.array([2, 3, 1], dtype=np.int32)
        small_documents = np.array([0, 3], dtype=np.int64)  # one document, three sequences

        large_sequence_count = chunk_size + 1
        large_lengths = np.ones(large_sequence_count, dtype=np.int32)
        large_documents = np.arange(large_sequence_count + 1, dtype=np.int64)  # one document per sequence

        for name, lengths, documents in (
            ("a_small", small_lengths, small_documents),
            ("b_large", large_lengths, large_documents),
        ):
            _write_index_pair(os.path.join(input_dir, name), lengths, documents, dtype_code, token_size)

        sequence_offset = len(small_lengths)
        assert len(large_documents) - 1 > chunk_size, "the second prefix must roll over a document write chunk"

        merged_lengths = np.concatenate([small_lengths, large_lengths])
        merged_documents = np.concatenate(
            [np.zeros(1, dtype=np.int64), small_documents[1:], large_documents[1:] + sequence_offset]
        )
        merged_pointers = (np.cumsum(merged_lengths, dtype=np.int64) - merged_lengths) * token_size

        expected = (
            _INDEX_HEADER
            + struct.pack("<QBQQ", 1, dtype_code, len(merged_lengths), len(merged_documents))
            + merged_lengths.tobytes()
            + merged_pointers.tobytes()
            + merged_documents.tobytes()
        )

        output_prefix = os.path.join(tmpdir, "merged")
        merge_file_prefixes(input_dir, output_prefix)
        with open(output_prefix + ".idx", "rb") as stream:
            actual = stream.read()
        assert actual == bytes(expected)
        assert os.path.getsize(output_prefix + ".bin") == int(merged_lengths.sum()) * token_size

        pointers_offset = 34 + len(merged_lengths) * np.dtype(np.int32).itemsize
        actual_pointers = np.frombuffer(actual, dtype=np.int64, count=len(merged_lengths), offset=pointers_offset)
        assert np.array_equal(actual_pointers, merged_pointers)
        # The large prefix starts after six tokens (three sequences of two, three and one).
        assert actual_pointers[sequence_offset + chunk_size - 1] == (6 + chunk_size - 1) * token_size
        assert actual_pointers[sequence_offset + chunk_size] == (6 + chunk_size) * token_size

        documents_offset = pointers_offset + len(merged_pointers) * np.dtype(np.int64).itemsize
        actual_documents = np.frombuffer(actual, dtype=np.int64, count=len(merged_documents), offset=documents_offset)
        assert np.array_equal(actual_documents, merged_documents)
        assert actual_documents[0] == 0
        # The small prefix's own document ends at its third sequence.
        assert actual_documents[1] == sequence_offset
        # The large prefix's first document is shifted by three earlier sequences, not by the one earlier document.
        assert actual_documents[2] == sequence_offset + 1
        # Last entry of the first document chunk, then the single entry written by the rollover chunk.
        assert actual_documents[chunk_size + 1] == sequence_offset + chunk_size
        assert actual_documents[chunk_size + 2] == sequence_offset + chunk_size + 1
        assert actual_documents[-1] == len(merged_lengths)

    def test_mixed_dtypes_raise(self, setup_mocks: dict[str, Mock], tmpdir: str):
        input_dir = os.path.join(tmpdir, "input")
        os.makedirs(input_dir)
        tokenizer = setup_mocks["auto_tokenizer"].from_pretrained.return_value
        writer = MegatronTokenizerWriter(path=input_dir, model_identifier="test/model")
        writer.setup()
        writer.process(_make_batch("small", ["one two"]))
        tokenizer.vocab_size = 2**17
        writer.process(_make_batch("large", ["three four"]))

        with pytest.raises(AssertionError):
            merge_file_prefixes(input_dir, os.path.join(tmpdir, "merged"))
