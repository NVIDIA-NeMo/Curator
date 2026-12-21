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

import io
import os
import struct
import sys
import uuid
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import fsspec
import numpy as np
import pandas as pd
import pytest

from nemo_curator.stages.text.io.writer.megatron_tokenizer import _INDEX_HEADER, MegatronTokenizerWriter
from nemo_curator.tasks import DocumentBatch
from nemo_curator.utils import merge_file_prefixes as mfp
from nemo_curator.utils.merge_file_prefixes import (
    get_args,
    merge_file_prefixes,
    read_index,
    staged_pair,
    write_index_chunks,
)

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

    def mock_tokenize(texts: list[str], **kwargs: Any) -> MockTokenizerOutput:  # noqa: ANN401
        assert isinstance(texts, list)
        assert kwargs["add_special_tokens"] is False
        input_ids: list[list[int]] = []
        attention_masks: list[list[int]] = []
        for text in texts:
            token_count = len(text.split())
            input_ids.append([*range(1000, 1000 + token_count)])
            attention_masks.append([1] * token_count)
        return MockTokenizerOutput(input_ids, attention_masks)

    tokenizer.side_effect = mock_tokenize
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

    @pytest.mark.parametrize(("orphan_ext", "missing_ext"), [(".bin", r"\.idx"), (".idx", r"\.bin")])
    def test_merge_file_prefixes_missing_pair_raises(self, tmpdir: str, orphan_ext: str, missing_ext: str):
        """A stray .bin or .idx without its matching pair should raise FileNotFoundError."""
        input_dir = os.path.join(tmpdir, "input")
        os.makedirs(input_dir, exist_ok=True)

        # A valid pair to prove the guard is checking each prefix, not just the directory as a whole.
        batch = _make_batch(prefix="pair", texts=["some text here", "another doc"])
        writer = MegatronTokenizerWriter(path=input_dir, model_identifier="test/model")
        writer.setup()
        writer.process(batch)

        orphan_path = os.path.join(input_dir, "orphan" + orphan_ext)
        with open(orphan_path, "wb") as f:
            f.write(b"\x00" * 8)

        output_prefix = os.path.join(tmpdir, "merged")
        with pytest.raises(FileNotFoundError, match=missing_ext):
            merge_file_prefixes(input_dir, output_prefix)


def _pack_raw_idx(  # noqa: PLR0913
    *,
    header: bytes = _INDEX_HEADER,
    version: int = 1,
    dtype_code: int = 8,
    lengths: tuple[int, ...] = (2, 3),
    pointers: tuple[int, ...] | None = None,
    docs: tuple[int, ...] = (0, 1, 2),
) -> bytes:
    len_arr = np.asarray(lengths, dtype="<i4")
    if pointers is None:
        itemsize = np.dtype(mfp.code_to_dtype(dtype_code)).itemsize
        ptr_arr = mfp._sequence_pointers(len_arr.astype(np.int64), itemsize).astype("<i8")
    else:
        ptr_arr = np.asarray(pointers, dtype="<i8")
    doc_arr = np.asarray(docs, dtype="<i8")
    return (
        struct.pack("<9sQBQQ", header, version, dtype_code, len(len_arr), len(doc_arr))
        + len_arr.tobytes()
        + ptr_arr.tobytes()
        + doc_arr.tobytes()
    )


class TestIndexCodecAndStaging:
    """Unit tests for the shared MMIDIDX codec, validation, and atomic staged_pair committer."""

    @pytest.mark.parametrize(
        ("raw_bytes", "match"),
        [
            (b"short", "Truncated index header"),
            (_pack_raw_idx(header=b"BADMAGIC!"), "Invalid index header"),
            (_pack_raw_idx(version=2), "Unsupported index version"),
            (_pack_raw_idx(dtype_code=99, pointers=(0, 4)), "Unsupported Megatron dtype code"),
            (_pack_raw_idx()[:-1], "Corrupt index"),
            (_pack_raw_idx() + b"\x00", "Corrupt index"),
            (_pack_raw_idx(lengths=(2, -1), pointers=(0, 4)), "Negative sequence length"),
            # Wrapped int32 pointer (reproduces #2587 corruption detection).
            (_pack_raw_idx(dtype_code=4, lengths=(2, 3), pointers=(0, -8)), "Corrupt sequence pointers"),
            (_pack_raw_idx(docs=()), "Invalid document indices"),
            (_pack_raw_idx(docs=(1, 2)), "Invalid document indices"),
            (_pack_raw_idx(docs=(0, 1)), "Invalid document indices"),
            (_pack_raw_idx(docs=(0, 2, 1, 2)), "Invalid document indices"),
        ],
    )
    def test_read_index_rejects_corrupt_files(self, tmp_path: Path, raw_bytes: bytes, match: str):
        fs, _ = fsspec.core.url_to_fs(str(tmp_path))
        idx_path = tmp_path / "corrupt.idx"
        idx_path.write_bytes(raw_bytes)
        with pytest.raises(ValueError, match=match):
            read_index(str(idx_path), fs=fs)

    def test_write_index_chunks_validation_preserves_existing_and_accepts_strided(self, tmp_path: Path):
        fs, _ = fsspec.core.url_to_fs(str(tmp_path))
        idx_file = tmp_path / "existing.idx"
        idx_file.write_bytes(b"keep-me")

        with pytest.raises(ValueError, match="Unsupported Megatron token dtype"):
            write_index_chunks(str(idx_file), np.bool_, [[1]], fs=fs)
        with pytest.raises(ValueError, match="integer dtype"):
            write_index_chunks(str(idx_file), np.int32, [[1.5]], fs=fs)
        with pytest.raises(ValueError, match="1D"):
            write_index_chunks(str(idx_file), np.int32, [np.zeros((2, 2), dtype=np.int32)], fs=fs)
        with pytest.raises(ValueError, match="sequence_lengths values"):
            write_index_chunks(str(idx_file), np.int32, [[-1]], fs=fs)
        with pytest.raises(ValueError, match="sequence_lengths values"):
            write_index_chunks(str(idx_file), np.int32, [[2**31]], fs=fs)
        with pytest.raises(ValueError, match="Invalid document indices"):
            write_index_chunks(str(idx_file), np.int32, [[1, 2]], [(np.array([3], dtype=np.int64), 0)], fs=fs)
        assert idx_file.read_bytes() == b"keep-me"

        # Non-contiguous strided arrays should succeed cleanly.
        strided = np.arange(1, 7, dtype=np.int32)[::2]
        write_index_chunks(str(idx_file), np.int32, [strided], fs=fs)
        lens, docs, dtype = read_index(str(idx_file), fs=fs)
        assert dtype is np.int32
        assert lens.tolist() == [1, 3, 5]
        assert docs.tolist() == [0, 1, 2, 3]

    @pytest.mark.parametrize("fail_stage", ["backup_bin", "publish_bin", "publish_idx", "interrupt", "restore_fail"])
    def test_staged_pair_local_rollback_and_interrupt(self, tmp_path: Path, fail_stage: str):
        fs, _ = fsspec.core.url_to_fs(str(tmp_path))
        prefix = str(tmp_path / "shard")
        (tmp_path / "shard.bin").write_bytes(b"old-bin")
        (tmp_path / "shard.idx").write_bytes(b"old-idx")
        before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}

        error: BaseException = (
            KeyboardInterrupt("ctrl-c") if fail_stage == "interrupt" else OSError("injected failure")
        )
        real_replace = os.replace

        def flaky_replace(src: str, dst: str) -> None:
            if fail_stage == "backup_bin" and src.endswith(".bin") and dst.endswith(".bak"):
                raise error
            if fail_stage == "publish_bin" and src.endswith(".tmp") and dst.endswith(".bin"):
                raise error
            if (
                fail_stage in {"publish_idx", "interrupt", "restore_fail"}
                and src.endswith(".tmp")
                and dst.endswith(".idx")
            ):
                raise error
            if fail_stage == "restore_fail" and src.endswith(".bak") and dst.endswith(".bin"):
                restore_err = OSError("restore failed")
                raise restore_err
            real_replace(src, dst)

        def run_overwrite() -> None:
            with staged_pair(fs, prefix) as (tmp_bin, tmp_idx):
                fs.pipe_file(tmp_bin, b"new-bin")
                fs.pipe_file(tmp_idx, b"new-idx")

        with (
            patch("nemo_curator.utils.merge_file_prefixes.os.replace", side_effect=flaky_replace),
            pytest.raises(type(error)) as exc_info,
        ):
            run_overwrite()

        assert exc_info.value is error
        if fail_stage == "restore_fail":
            # Stop restoring .idx when .bin restore fails so no dangling .idx is published.
            assert not (tmp_path / "shard.idx").exists()
            assert any(p.name.endswith(".bak") for p in tmp_path.iterdir())
        else:
            assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before

    @pytest.mark.parametrize("extension", [".bin", ".idx"])
    @pytest.mark.parametrize("source_removed", [False, True])
    def test_staged_pair_remote_backup_rollback(self, extension: str, source_removed: bool):
        root = f"/{uuid.uuid4().hex}"
        fs, base = fsspec.core.url_to_fs(f"memory://{root}/part[1]")
        prefix = f"{base}/shard"
        try:
            with staged_pair(fs, prefix) as (tmp_bin, tmp_idx):
                fs.pipe_file(tmp_bin, b"old-bin")
                fs.pipe_file(tmp_idx, b"old-idx")
            before = {p: fs.cat_file(p) for p in fs.find(root)}

            real_cp = fs.cp_file
            error = OSError("backup copy failed")

            def flaky_cp(src: str, dst: str, **kwargs: Any) -> None:  # noqa: ANN401
                real_cp(src, dst, **kwargs)
                if src.endswith(extension) and dst.endswith(".bak"):
                    if source_removed:
                        fs.rm_file(src)
                    raise error

            def run_overwrite() -> None:
                with staged_pair(fs, prefix) as (tmp_bin, tmp_idx):
                    fs.pipe_file(tmp_bin, b"new-bin")
                    fs.pipe_file(tmp_idx, b"new-idx")

            with (
                patch.object(fs, "cp_file", side_effect=flaky_cp),
                pytest.raises(OSError, match="backup copy failed") as exc_info,
            ):
                run_overwrite()

            assert exc_info.value is error
            assert {p: fs.cat_file(p) for p in fs.find(root)} == before
        finally:
            fs.rm(root, recursive=True)

    def test_staged_pair_cleanup_failure_preserves_primary_error(self, tmp_path: Path):
        fs, _ = fsspec.core.url_to_fs(str(tmp_path))
        prefix = str(tmp_path / "shard")
        primary = OSError("disk full")

        def run_failing() -> None:
            with staged_pair(fs, prefix) as (tmp_bin, _):
                fs.pipe_file(tmp_bin, b"partial")
                raise primary

        with (
            patch.object(fs, "rm_file", side_effect=OSError("cleanup failed")),
            pytest.raises(OSError, match="disk full") as exc_info,
        ):
            run_failing()
        assert exc_info.value is primary


class _StubS3FS(fsspec.AbstractFileSystem):
    """Minimal non-MemoryFileSystem stub (no .store attr) for endpoint collision tests."""

    protocol = ("s3", "s3a")

    def __init__(self, backing: dict[str, bytes], **storage_options) -> None:
        super().__init__(skip_instance_cache=True)
        self._files = backing
        self.storage_options = storage_options

    def ls(self, path: str, detail: bool = True, **kwargs) -> list[dict[str, Any]]:
        prefix = path.rstrip("/") + "/"
        return [
            {"name": k, "size": len(v), "type": "file"}
            for k, v in self._files.items()
            if k.startswith(prefix) and "/" not in k[len(prefix) :]
        ]

    def cat_file(self, path: str, start: int | None = None, end: int | None = None, **kwargs) -> bytes:
        return self._files[path][start:end]

    def exists(self, path: str, **kwargs) -> bool:
        return path in self._files

    def cp_file(self, path1: str, path2: str, **kwargs) -> None:
        self._files[path2] = self._files[path1]

    def rm_file(self, path: str) -> None:
        if path not in self._files:
            raise FileNotFoundError(path)
        del self._files[path]

    def open(self, path: str, mode: str = "rb", **kwargs) -> io.BytesIO:
        if "r" in mode:
            return io.BytesIO(self._files[path])
        files = self._files

        class _WriteBuf(io.BytesIO):
            def close(self) -> None:
                files[path] = self.getvalue()
                super().close()

        return _WriteBuf()


class TestMergeFilePrefixesExtended:
    """Additional tests for reference byte equality, chunking, fail-fast checks, CLI, and remote fsspec."""

    def test_discovery_ignores_staging_artifacts_and_rejects_non_dir(self, tmp_path: Path):
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        writer = MegatronTokenizerWriter(path=str(input_dir), model_identifier="test/model")
        writer.setup()
        result = writer.process(_make_batch("valid", ["one two"]))
        (input_dir / "abandoned.bin.deadbeef.tmp").write_bytes(b"\x00")
        (input_dir / "abandoned.idx.deadbeef.bak").write_bytes(b"\x00")
        (input_dir / "subdir.bin").mkdir()

        merge_file_prefixes(str(input_dir), str(tmp_path / "merged"))
        assert (tmp_path / "merged.bin").read_bytes() == Path(result.data[0]).read_bytes()
        assert (tmp_path / "merged.idx").read_bytes() == Path(result.data[1]).read_bytes()

        with pytest.raises(NotADirectoryError):
            merge_file_prefixes(str(tmp_path / "merged.bin"), str(tmp_path / "out" / "merged"))
        with pytest.raises(FileNotFoundError):
            merge_file_prefixes(str(tmp_path / "missing_dir"), str(tmp_path / "out" / "merged"))
        assert not (tmp_path / "out").exists()

    def test_merged_idx_and_bin_match_reference_bytes(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(mfp, "_COPY_BUFFER_BYTES", 4)
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        writer = MegatronTokenizerWriter(path=str(input_dir), model_identifier="test/model")
        writer.setup()
        for name, texts in [("a", ["one two", "three"]), ("b", ["four five six", "seven eight"]), ("c", ["nine"])]:
            writer.process(_make_batch(name, texts))

        fs, _ = fsspec.core.url_to_fs(str(input_dir))
        prefixes = sorted({p.stem for p in input_dir.glob("*.idx")})
        all_lengths: list[int] = []
        all_documents = [0]
        seq_offset = 0
        expected_bin = bytearray()
        for prefix in prefixes:
            lens, docs, _ = read_index(
                str(input_dir / f"{prefix}.idx"), fs=fs, bin_size=(input_dir / f"{prefix}.bin").stat().st_size
            )
            all_lengths.extend(lens.tolist())
            all_documents.extend((docs[1:] + seq_offset).tolist())
            seq_offset += len(lens)
            expected_bin.extend((input_dir / f"{prefix}.bin").read_bytes())

        lengths_arr = np.asarray(all_lengths, dtype="<i4")
        pointers_arr = (np.cumsum(lengths_arr, dtype=np.int64) - lengths_arr) * 2
        expected_idx = (
            struct.pack("<9sQBQQ", _INDEX_HEADER, 1, 8, len(lengths_arr), len(all_documents))
            + lengths_arr.tobytes()
            + pointers_arr.astype("<i8").tobytes()
            + np.asarray(all_documents, dtype="<i8").tobytes()
        )

        merge_file_prefixes(str(input_dir), str(tmp_path / "merged"))
        assert (tmp_path / "merged.idx").read_bytes() == expected_idx
        assert (tmp_path / "merged.bin").read_bytes() == bytes(expected_bin)

    @pytest.mark.parametrize(("dtype", "token_size"), [(np.int32, 4), (np.uint16, 2)])
    def test_chunk_boundary_across_lengths_pointers_and_docs(
        self, dtype: type[np.number], token_size: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(mfp, "_INDEX_WRITE_CHUNK", 4)
        fs, _ = fsspec.core.url_to_fs(str(tmp_path))
        input_dir = tmp_path / "input"
        input_dir.mkdir()

        specs = [
            ("a", np.array([1, 2, 3, 2, 1, 3], dtype=np.int32), None),
            ("b", np.array([2, 1, 3, 4, 2], dtype=np.int32), [(np.array([2, 5], dtype=np.int64), 0)]),
        ]
        for name, lengths, doc_chunks in specs:
            write_index_chunks(str(input_dir / f"{name}.idx"), dtype, [lengths], doc_chunks, fs=fs)
            (input_dir / f"{name}.bin").write_bytes(b"\x00" * (int(lengths.sum()) * token_size))

        merge_file_prefixes(str(input_dir), str(tmp_path / "merged"))
        merged_lens, merged_docs, merged_dtype = read_index(
            str(tmp_path / "merged.idx"), fs=fs, bin_size=(tmp_path / "merged.bin").stat().st_size
        )
        assert merged_dtype is dtype
        assert merged_lens.tolist() == [1, 2, 3, 2, 1, 3, 2, 1, 3, 4, 2]
        assert merged_docs.tolist() == [0, 1, 2, 3, 4, 5, 6, 8, 11]

    def test_mixed_dtypes_and_corrupt_bin_fail_before_writing_output(
        self, setup_mocks: dict[str, Mock], tmp_path: Path
    ):
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        tokenizer = setup_mocks["auto_tokenizer"].from_pretrained.return_value
        writer = MegatronTokenizerWriter(path=str(input_dir), model_identifier="test/model")
        writer.setup()
        r1 = writer.process(_make_batch("small", ["one two"]))
        tokenizer.vocab_size = 2**17
        r2 = writer.process(_make_batch("large", ["three four"]))

        out_prefix = tmp_path / "out" / "merged"
        with pytest.raises(ValueError, match="Dtype mismatch"):
            merge_file_prefixes(str(input_dir), str(out_prefix))
        assert not (tmp_path / "out").exists()

        Path(r2.data[0]).unlink()
        Path(r2.data[1]).unlink()
        Path(r1.data[0]).write_bytes(b"\x00\x00")
        with pytest.raises(ValueError, match="byte-size mismatch"):
            merge_file_prefixes(str(input_dir), str(out_prefix))
        assert not (tmp_path / "out").exists()

    def test_short_read_during_streaming_copy_leaves_no_output(self, tmp_path: Path):
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        writer = MegatronTokenizerWriter(path=str(input_dir), model_identifier="test/model")
        writer.setup()
        writer.process(_make_batch("a", ["one two"]))
        writer.process(_make_batch("b", ["three four"]))

        real_url_to_fs = mfp.url_to_fs
        in_fs, _ = real_url_to_fs(str(input_dir))
        real_open = in_fs.open

        def short_read_open(path: str, mode: str = "rb", **kwargs: Any) -> Any:  # noqa: ANN401
            if mode == "rb" and path.endswith(".bin"):
                Path(path).write_bytes(b"\x00")
            return real_open(path, mode, **kwargs)

        with (
            patch.object(in_fs, "open", side_effect=short_read_open),
            pytest.raises(OSError, match="Short/mismatched read"),
        ):
            merge_file_prefixes(str(input_dir), str(tmp_path / "merged"))
        assert not (tmp_path / "merged.bin").exists()
        assert not (tmp_path / "merged.idx").exists()

    def test_output_prefix_colliding_with_input_raises_including_symlink(self, tmp_path: Path):
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        writer = MegatronTokenizerWriter(path=str(input_dir), model_identifier="test/model")
        writer.setup()
        result = writer.process(_make_batch("shard", ["one two"]))
        before_bin = Path(result.data[0]).read_bytes()

        symlink_dir = tmp_path / "link_in"
        symlink_dir.symlink_to(input_dir)
        colliding_prefix = str(symlink_dir / Path(result._metadata["file_prefix"]).name)

        with pytest.raises(ValueError, match="collides"):
            merge_file_prefixes(str(input_dir), colliding_prefix)
        assert Path(result.data[0]).read_bytes() == before_bin

    def test_merge_file_prefixes_over_memory_fsspec_with_glob_chars(self):
        root = f"/{uuid.uuid4().hex}"
        in_url = f"memory://{root}/in/part[1]"
        out_url = f"memory://{root}/out/part[1]/merged"
        fs, _ = fsspec.core.url_to_fs(in_url)
        try:
            writer = MegatronTokenizerWriter(path=in_url, model_identifier="test/model")
            writer.setup()
            r1 = writer.process(_make_batch("a", ["hello world", "foo"]))
            r2 = writer.process(_make_batch("b", ["bar baz qux"]))

            merge_file_prefixes(in_url, out_url)

            _, out_path = fsspec.core.url_to_fs(out_url)
            merged_bin = fs.cat_file(out_path + ".bin")
            assert len(merged_bin) == fs.size(r1.data[0]) + fs.size(r2.data[0])
            lens, docs, _ = read_index(out_path + ".idx", fs=fs, bin_size=len(merged_bin))
            assert lens.sum() * 2 == len(merged_bin)
            assert docs[-1] == 3
        finally:
            fs.rm(root, recursive=True)

    def test_same_protocol_and_path_collision_tracks_storage_target(self):
        # 1. Same MemoryFileSystem reached with different cache options must still reject collisions.
        root = f"/{uuid.uuid4().hex}"
        in_url = f"memory://{root}/data"
        shard_url = f"memory://{root}/data/shard"
        fs_in, in_path = fsspec.core.url_to_fs(in_url, use_listings_cache=False)
        try:
            write_index_chunks(f"{in_path}/shard.idx", np.uint16, [[2, 3]], fs=fs_in)
            fs_in.pipe_file(f"{in_path}/shard.bin", np.arange(5, dtype="<u2").tobytes())
            before_bin = fs_in.cat_file(f"{in_path}/shard.bin")

            with pytest.raises(ValueError, match="collides"):
                merge_file_prefixes(
                    in_url,
                    shard_url,
                    input_storage_options={"use_listings_cache": False},
                    output_storage_options={"use_listings_cache": True},
                )
            assert fs_in.cat_file(f"{in_path}/shard.bin") == before_bin
        finally:
            fs_in.rm(root, recursive=True)

        # 2. Non-MemoryFileSystem (no .store attribute) distinguishes endpoints, not client options.
        endpoint_a_files: dict[str, bytes] = {}
        endpoint_b_files: dict[str, bytes] = {}
        prefix = "bucket/data/shard"
        write_index_chunks(prefix + ".idx", np.uint16, [[2, 3]], fs=_StubS3FS(endpoint_a_files))
        endpoint_a_files[prefix + ".bin"] = np.arange(5, dtype="<u2").tobytes()

        def fake_url_to_fs(url: str, **storage_options) -> tuple[_StubS3FS, str]:
            ep = storage_options.get("endpoint_url") or (storage_options.get("client_kwargs") or {}).get(
                "endpoint_url"
            )
            backing = endpoint_b_files if ep and "b.example" in ep.lower() else endpoint_a_files
            return _StubS3FS(backing, **storage_options), url.removeprefix("s3://")

        with patch("nemo_curator.utils.merge_file_prefixes.url_to_fs", side_effect=fake_url_to_fs):
            # Same endpoint (differing only in cache option, kwarg form, casing, default port) -> collision!
            with pytest.raises(ValueError, match="collides"):
                merge_file_prefixes(
                    "s3://bucket/data",
                    "s3://bucket/data/shard",
                    input_storage_options={"endpoint_url": "https://a.example", "use_listings_cache": False},
                    output_storage_options={
                        "client_kwargs": {"endpoint_url": "https://A.example:443/"},
                        "use_listings_cache": True,
                    },
                )
            # Distinct endpoints with matching bucket/data/shard -> allowed!
            merge_file_prefixes(
                "s3://bucket/data",
                "s3://bucket/data/shard",
                input_storage_options={"client_kwargs": {"endpoint_url": "https://a.example"}},
                output_storage_options={"client_kwargs": {"endpoint_url": "https://b.example"}},
            )

        assert endpoint_b_files[prefix + ".bin"] == endpoint_a_files[prefix + ".bin"]
        assert endpoint_b_files[prefix + ".idx"] == endpoint_a_files[prefix + ".idx"]

    def test_get_args_parses_cli_flags(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(sys, "argv", ["prog", "--input-dir", "s3://b/in", "--output-prefix", "s3://b/out/m"])
        parsed = get_args()
        assert parsed.input_dir == "s3://b/in"
        assert parsed.output_prefix == "s3://b/out/m"
