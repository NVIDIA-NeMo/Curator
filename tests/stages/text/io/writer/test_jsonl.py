# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

import gzip
import json
import os
import time
import uuid
from pathlib import Path
from unittest import mock

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fsspec.core import split_protocol

from nemo_curator.stages.text.io.writer import JsonlWriter
from nemo_curator.stages.text.io.writer import base as writer_base
from nemo_curator.stages.text.io.writer import jsonl as writer_jsonl
from nemo_curator.tasks import DocumentBatch
from tests.stages.text.io.utils import normalize_string_dtypes


class TestJsonlWriter:
    """Test suite for JsonlWriter with different data types."""

    @pytest.mark.parametrize("document_batch", ["pandas", "pyarrow"], indirect=True)
    @pytest.mark.parametrize("consistent_filename", [True, False])
    def test_jsonl_writer(
        self,
        document_batch: DocumentBatch,
        consistent_filename: bool,
        tmpdir: str,
    ):
        """Test JsonlWriter with different data types."""
        # Create writer with specific output directory for this test
        output_dir = os.path.join(tmpdir, f"jsonl_{document_batch.task_id}")
        writer = JsonlWriter(path=output_dir)

        # Setup
        writer.setup()
        assert writer.name == "jsonl_writer"

        # Process
        with (
            mock.patch.object(
                writer_base, "get_deterministic_hash", return_value="_TEST_FILE_HASH"
            ) as mock_get_deterministic_hash,
            mock.patch.object(uuid, "uuid4", return_value=mock.Mock(hex="_TEST_FILE_HASH")) as mock_uuid4,
        ):
            if consistent_filename:
                source_files = [f"file_{i}.jsonl" for i in range(len(document_batch.data))]
                document_batch._metadata["source_files"] = source_files
            result = writer.process(document_batch)

            if consistent_filename:
                assert mock_get_deterministic_hash.call_count == 1
                # Verify get_deterministic_hash was called with correct arguments
                mock_get_deterministic_hash.assert_called_once_with(source_files, document_batch.task_id)
                # consistent path uses the content hash for the filename; uuid is unused
                assert mock_uuid4.call_count == 0
            else:
                assert mock_get_deterministic_hash.call_count == 0
                # non-consistent path uses a single uuid for the filename
                assert mock_uuid4.call_count == 1

        # Verify file was created
        assert result.task_id == document_batch.task_id  # Task ID should match input
        assert len(result.data) == 1
        assert result._metadata["format"] == "jsonl"
        # assert previous keys from document_batch are present
        assert result._metadata["dummy_key"] == "dummy_value"
        # Verify stage_perf is properly handled
        # The stage should preserve all existing stage performance entries
        assert len(result._stage_perf) >= len(document_batch._stage_perf)

        # All original stage performance entries should be preserved
        for original_perf in document_batch._stage_perf:
            assert original_perf in result._stage_perf, "Original stage performance should be preserved"

        file_path = result.data[0]
        assert "_TEST_FILE_HASH" in file_path, f"File path should contain hash: {file_path}"
        assert os.path.exists(file_path), f"Output file should exist: {file_path}"
        assert os.path.getsize(file_path) > 0, "Output file should not be empty"

        # Verify file extension and content
        assert file_path.endswith(".jsonl"), "JSONL files should have .jsonl extension"
        df = pd.read_json(file_path, lines=True)
        pd.testing.assert_frame_equal(
            normalize_string_dtypes(df),
            normalize_string_dtypes(document_batch.to_pandas()),
        )

    def test_jsonl_writer_with_columns_subset(self, pandas_document_batch: DocumentBatch, tmpdir: str):
        """Only selected columns should be written when columns are provided."""
        output_dir = os.path.join(tmpdir, "jsonl_columns_subset")
        writer = JsonlWriter(path=output_dir, fields=["text", "score"])  # keep only subset

        writer.setup()
        result = writer.process(pandas_document_batch)

        # Verify file content only contains selected columns
        file_path = result.data[0]
        df = pd.read_json(file_path, lines=True)
        expected = pandas_document_batch.to_pandas()[["text", "score"]]
        pd.testing.assert_frame_equal(df, expected)

    def test_jsonl_writer_defaults_to_utf8_output(self, tmpdir: str):
        """JsonlWriter should preserve non-ASCII characters by default."""
        output_dir = os.path.join(tmpdir, "jsonl_utf8")
        writer = JsonlWriter(path=output_dir)
        batch = DocumentBatch(data=pd.DataFrame({"text": ["你好, 世界"], "id": [1]}), dataset_name="test")

        writer.setup()
        result = writer.process(batch)

        file_path = result.data[0]
        with open(file_path, encoding="utf-8") as f:
            payload = f.read()
        assert "你好, 世界" in payload
        assert "\\u4f60" not in payload

    def test_jsonl_writer_allows_force_ascii_override(self, tmpdir: str):
        """JsonlWriter should still honor user-provided force_ascii=True."""
        output_dir = os.path.join(tmpdir, "jsonl_ascii")
        writer = JsonlWriter(path=output_dir, write_kwargs={"force_ascii": True})
        batch = DocumentBatch(data=pd.DataFrame({"text": ["你好, 世界"], "id": [1]}), dataset_name="test")

        writer.setup()
        result = writer.process(batch)

        file_path = result.data[0]
        with open(file_path, encoding="utf-8") as f:
            payload = f.read()
        assert "你好, 世界" not in payload
        assert "\\u4f60" in payload

    def test_jsonl_writer_with_custom_options(self, pandas_document_batch: DocumentBatch, tmpdir: str):
        """Test JsonlWriter with custom formatting options."""
        output_dir = os.path.join(tmpdir, "jsonl_custom")
        writer = JsonlWriter(
            path=output_dir,
            write_kwargs={"date_unit": "s"},
        )

        writer.setup()
        result = writer.process(pandas_document_batch)

        # Verify file was created with custom options
        file_path = result.data[0]
        assert os.path.exists(file_path)
        df = pd.read_json(file_path, lines=True)
        pd.testing.assert_frame_equal(df, pandas_document_batch.to_pandas())

        # Verify task_id and stage_perf are preserved
        assert result.task_id == pandas_document_batch.task_id

        # Verify stage_perf is properly handled
        assert len(result._stage_perf) >= len(pandas_document_batch._stage_perf)
        for original_perf in pandas_document_batch._stage_perf:
            assert original_perf in result._stage_perf, "Original stage performance should be preserved"

    def test_jsonl_writer_with_write_kwargs_override(self, pandas_document_batch: DocumentBatch, tmpdir: str):
        """Test that write_kwargs can override default parameters."""
        output_dir = os.path.join(tmpdir, "jsonl_override")

        # Since default is lines=True, when passing orient=index, it should raise an error
        writer = JsonlWriter(
            path=output_dir,
            write_kwargs={"orient": "index"},  # Override via kwargs
        )

        writer.setup()
        with pytest.raises(ValueError, match="lines' keyword only valid when 'orient' is records"):
            writer.process(pandas_document_batch)

        # Test with lines=False and custom file extension
        writer = JsonlWriter(
            path=output_dir,
            file_extension="json",  # Change file extension to .json
            write_kwargs={"orient": "index", "lines": False},  # Override via kwargs
        )

        writer.setup()
        result = writer.process(pandas_document_batch)

        # Verify file was created - content will be different due to orient change
        file_path = result.data[0]
        assert os.path.exists(file_path), f"Output file should exist: {file_path}"
        assert os.path.getsize(file_path) > 0, "Output file should not be empty"

        # Verify the file has the custom extension
        assert file_path.endswith(".json"), "File should have .json extension when file_extension is set to 'json'"

    def test_jsonl_writer_with_custom_file_extension(self, pandas_document_batch: DocumentBatch, tmpdir: str):
        """Test JsonlWriter with custom file extension."""
        output_dir = os.path.join(tmpdir, "jsonl_custom_ext")
        writer = JsonlWriter(
            path=output_dir,
            file_extension="ndjson",  # Use custom extension
        )

        writer.setup()
        result = writer.process(pandas_document_batch)

        # Verify file was created with custom extension
        file_path = result.data[0]
        assert os.path.exists(file_path), f"Output file should exist: {file_path}"
        assert os.path.getsize(file_path) > 0, "Output file should not be empty"

        # Verify the file has the custom extension
        assert file_path.endswith(".ndjson"), (
            "File should have .ndjson extension when file_extension is set to 'ndjson'"
        )

        # Verify content is still readable as JSONL
        df = pd.read_json(file_path, lines=True)
        pd.testing.assert_frame_equal(df, pandas_document_batch.to_pandas())

        # Verify task_id and stage_perf are preserved
        assert result.task_id == pandas_document_batch.task_id

        # Verify stage_perf is properly handled
        assert len(result._stage_perf) >= len(pandas_document_batch._stage_perf)
        for original_perf in pandas_document_batch._stage_perf:
            assert original_perf in result._stage_perf, "Original stage performance should be preserved"

    def test_jsonl_writer_overwrite_mode(self, pandas_document_batch: DocumentBatch, tmpdir: str):
        """Overwrite mode should remove existing dir contents and recreate the directory."""
        output_dir = os.path.join(tmpdir, "jsonl_overwrite")
        os.makedirs(output_dir, exist_ok=True)
        dummy_file = os.path.join(output_dir, "dummy.txt")
        with open(dummy_file, "w", encoding="utf-8") as f:
            f.write("to be removed")

        # Sanity preconditions
        assert os.path.isdir(output_dir)
        assert os.path.exists(dummy_file)

        writer = JsonlWriter(path=output_dir, mode="overwrite")
        writer.setup()
        result = writer.process(pandas_document_batch)

        # Directory should exist; dummy file should be removed by overwrite
        assert os.path.isdir(output_dir)
        assert not os.path.exists(dummy_file)

        # Exactly one jsonl output file is expected
        files = [os.path.join(output_dir, f) for f in os.listdir(output_dir) if f.endswith(".jsonl")]
        assert len(files) == 1
        assert result.data == files

        df = pd.read_json(files[0], lines=True)
        pd.testing.assert_frame_equal(df, pandas_document_batch.to_pandas())

    @pytest.mark.parametrize("consistent_filename", [True, False])
    def test_jsonl_writer_overwrites_existing_file(
        self,
        pandas_document_batch: DocumentBatch,
        consistent_filename: bool,
        tmpdir: str,
    ):
        """Test that JsonlWriter overwrites existing files when writing to the same path."""

        # Create writer with specific output directory for this test
        output_dir = os.path.join(tmpdir, f"jsonl_{pandas_document_batch.task_id}")
        writer = JsonlWriter(path=output_dir)

        # Setup
        writer.setup()

        # Process
        if consistent_filename:
            source_files = [f"file_{i}.jsonl" for i in range(len(pandas_document_batch.data))]
            pandas_document_batch._metadata["source_files"] = source_files
        # We write once
        result1 = writer.process(pandas_document_batch)
        filesize_1, file_modification_time_1 = os.path.getsize(result1.data[0]), os.path.getmtime(result1.data[0])
        time.sleep(0.01)
        # Then we overwrite it
        result2 = writer.process(pandas_document_batch)
        filesize_2, file_modification_time_2 = os.path.getsize(result2.data[0]), os.path.getmtime(result2.data[0])

        if consistent_filename:
            assert result1.data[0] == result2.data[0], "File path should be the same, since it'll be a hash"
        else:
            assert result1.data[0] != result2.data[0], "File path should be different, since it'll be a uuid"
            # When using UUIDs, files are different, so no overwrite occurs

        assert filesize_1 == filesize_2, "File size should be the same when written twice"
        assert file_modification_time_1 < file_modification_time_2, (
            "File modification time should be newer than the first write"
        )

        pd.testing.assert_frame_equal(
            pd.read_json(result1.data[0], lines=True), pd.read_json(result2.data[0], lines=True)
        )

    @pytest.mark.parametrize(
        "path",
        [
            "s3://test-bucket/output",
            "/local/path",
        ],
    )
    def test_jsonl_writer_write_data_path_protocol_handling(self, pandas_document_batch: DocumentBatch, path: str):
        """Test that write_data is called with correct protocol handling for cloud and local paths."""
        with mock.patch.object(writer_base, "check_output_mode", return_value=None):
            writer = JsonlWriter(path=path)
            writer.setup()

        with (
            mock.patch.object(writer.fs, "exists", return_value=False),
            mock.patch.object(writer, "write_data") as mock_write_data,
        ):
            writer.process(pandas_document_batch)

            mock_write_data.assert_called_once()
            file_path = mock_write_data.call_args[0][1]
            assert file_path.startswith(path), f"Path should start with {path}"

    def test_arrow_table_streams_without_to_pandas(self, tmp_path: Path) -> None:
        """Arrow input should stream directly to JSONL without converting to pandas."""
        table = pa.table(
            {
                "id": pa.array([1, None, 3, 4], type=pa.int64()),
                "score": pa.array([0.5, float("nan"), float("inf"), None], type=pa.float64()),
                "f32": pa.array([0.1, -0.25, None, 1.5], type=pa.float32()),
                "flag": pa.array([True, False, None, True], type=pa.bool_()),
                "empty_null": pa.array([None, None, None, None], type=pa.null()),
                "text": pa.array(["alpha", "", None, "hello 世界"], type=pa.large_string()),
                "cat": pa.DictionaryArray.from_arrays(
                    pa.array([0, 1, 2, 0], type=pa.int32()),
                    pa.array(["en", "zh", "de", "fr"]),
                ),
                "cat_num": pa.DictionaryArray.from_arrays(
                    pa.array([0, 1, 0, 1], type=pa.int32()),
                    pa.array([10, 20], type=pa.int64()),
                ),
                "cat_flt": pa.DictionaryArray.from_arrays(
                    pa.array([0, 1, 0, 1], type=pa.int32()),
                    pa.array([1.5, float("nan")], type=pa.float32()),
                ),
                "cat_bool": pa.DictionaryArray.from_arrays(
                    pa.array([0, 1, 0, 1], type=pa.int32()),
                    pa.array([True, False], type=pa.bool_()),
                ),
                "tags": pa.array([["a", "b"], [], None, ["c"]], type=pa.list_(pa.string())),
                "meta": pa.array([{"k": 1}, {"k": 2}, None, {"k": 4}], type=pa.struct([("k", pa.int64())])),
                "unused": pa.array(["drop1", "drop2", "drop3", "drop4"]),
            }
        )
        batch = DocumentBatch(dataset_name="test", data=table)
        batch.to_pandas = mock.Mock(side_effect=AssertionError("Arrow input must not convert to pandas"))

        keep_fields = [
            "id",
            "score",
            "f32",
            "flag",
            "empty_null",
            "text",
            "cat",
            "cat_num",
            "cat_flt",
            "cat_bool",
            "tags",
            "meta",
        ]
        writer = JsonlWriter(path=str(tmp_path), fields=keep_fields)
        writer.setup()

        output_file = Path(writer.process(batch).data[0])
        rows = [json.loads(line) for line in output_file.read_text(encoding="utf-8").splitlines()]

        assert len(rows) == 4
        assert "unused" not in rows[0]
        assert rows[0]["id"] == 1
        assert rows[0]["score"] == 0.5
        assert rows[0]["f32"] == pytest.approx(0.1, rel=1e-6)
        assert rows[0]["flag"] is True
        assert rows[0]["empty_null"] is None
        assert rows[0]["text"] == "alpha"
        assert rows[0]["cat"] == "en"
        assert rows[0]["cat_num"] == 10
        assert rows[0]["cat_flt"] == 1.5
        assert rows[0]["cat_bool"] is True
        assert rows[0]["tags"] == ["a", "b"]
        assert rows[0]["meta"] == {"k": 1}

        assert rows[1]["id"] is None
        assert rows[1]["score"] is None
        assert rows[1]["f32"] == -0.25
        assert rows[1]["flag"] is False
        assert rows[1]["text"] == ""
        assert rows[1]["cat"] == "zh"
        assert rows[1]["cat_num"] == 20
        assert rows[1]["cat_flt"] is None
        assert rows[1]["cat_bool"] is False
        assert rows[1]["tags"] == []

        assert rows[2]["score"] is None
        assert rows[2]["flag"] is None
        assert rows[2]["text"] is None
        assert rows[2]["cat"] == "de"
        assert rows[2]["tags"] is None
        assert rows[2]["meta"] is None

    def test_arrow_escaping_quotes_backslashes_control_chars_and_force_ascii(self, tmp_path: Path) -> None:
        """Verify escaping of quotes, backslashes, control characters, Unicode, and special keys."""
        table = pa.table(
            {
                'col"key\\1': pa.array(
                    [
                        'plain "quoted" text',
                        r"path\to\file",
                        "line1\nline2\r\t\x00end",
                        "你好 🌍",
                        None,
                    ],
                    type=pa.string(),
                ),
                "cat_dict": pa.DictionaryArray.from_arrays(
                    pa.array([0, 1, 0, 1, 0], type=pa.int32()),
                    pa.array(['a"b', "中文"]),
                ),
                "cat_nested": pa.DictionaryArray.from_arrays(
                    pa.array([0, 1, 0, 1, 0], type=pa.int32()),
                    pa.array([{"a": 1}, {"a": 2}], type=pa.struct([("a", pa.int64())])),
                ),
            }
        )

        for force_ascii in (False, True):
            sub_dir = tmp_path / f"ascii_{force_ascii}"
            writer = JsonlWriter(path=str(sub_dir), write_kwargs={"force_ascii": force_ascii})
            writer.setup()
            out_path = Path(writer.process(DocumentBatch(dataset_name="test", data=table)).data[0])
            raw = out_path.read_text(encoding="utf-8")
            if force_ascii:
                assert "你好" not in raw
                assert "🌍" not in raw
            else:
                assert "你好 🌍" in raw

            rows = [json.loads(line) for line in raw.splitlines()]
            assert [row['col"key\\1'] for row in rows] == [
                'plain "quoted" text',
                r"path\to\file",
                "line1\nline2\r\t\x00end",
                "你好 🌍",
                None,
            ]
            assert [row["cat_dict"] for row in rows] == ['a"b', "中文", 'a"b', "中文", 'a"b']
            assert [row["cat_nested"] for row in rows] == [{"a": 1}, {"a": 2}, {"a": 1}, {"a": 2}, {"a": 1}]

    def test_arrow_writes_through_fsspec_filesystem_and_compression(self) -> None:
        """Arrow streaming should honor fsspec filesystems and explicit compression."""
        table = pa.table({"id": [1, 2], "text": ["hello", "world"]})
        batch = DocumentBatch(dataset_name="test", data=table)
        batch.to_pandas = mock.Mock(side_effect=AssertionError("Arrow input must not convert to pandas"))

        mem_writer = JsonlWriter(
            path="memory://nmcur-jsonl-test/output",
            write_kwargs={"storage_options": {"skip_instance_cache": True}},
        )
        mem_writer.setup()
        mem_path = mem_writer.process(batch).data[0]
        _, fs_path = split_protocol(mem_path)
        with mem_writer.fs.open(fs_path, "rb") as f:
            rows = [json.loads(line) for line in f.read().decode("utf-8").splitlines()]
        assert rows == [{"id": 1, "text": "hello"}, {"id": 2, "text": "world"}]

        mem_writer_gz = JsonlWriter(
            path="memory://nmcur-jsonl-test-gz/output",
            file_extension="jsonl.gz",
            write_kwargs={"compression": "gzip", "storage_options": {"skip_instance_cache": True}},
        )
        mem_writer_gz.setup()
        gz_path = mem_writer_gz.process(batch).data[0]
        _, gz_fs_path = split_protocol(gz_path)
        with mem_writer_gz.fs.open(gz_fs_path, "rb") as raw_f, gzip.open(raw_f, "rt", encoding="utf-8") as gz_f:
            gz_rows = [json.loads(line) for line in gz_f.read().splitlines()]
        assert gz_rows == rows

    def test_zero_row_zero_column_and_missing_field_errors(self, tmp_path: Path) -> None:
        """Empty tables, zero-column tables, and missing fields should behave consistently."""
        empty_tbl = pa.table({"id": pa.array([], type=pa.int64()), "text": pa.array([], type=pa.large_string())})
        empty_writer = JsonlWriter(path=str(tmp_path / "empty"))
        empty_writer.setup()
        empty_out = Path(empty_writer.process(DocumentBatch(dataset_name="test", data=empty_tbl)).data[0])
        assert empty_out.read_bytes() == b""

        zero_col_tbl = pa.table({"_tmp": pa.nulls(2, type=pa.null())}).remove_column(0)
        assert zero_col_tbl.num_rows == 2
        assert zero_col_tbl.num_columns == 0
        zero_col_writer = JsonlWriter(path=str(tmp_path / "zero_col"))
        zero_col_writer.setup()
        zero_col_out = Path(zero_col_writer.process(DocumentBatch(dataset_name="test", data=zero_col_tbl)).data[0])
        assert zero_col_out.read_text(encoding="utf-8") == "{}\n{}\n"

        missing_writer = JsonlWriter(path=str(tmp_path / "missing"), fields=["does_not_exist"])
        missing_writer.setup()
        with pytest.raises(KeyError):
            missing_writer.process(DocumentBatch(dataset_name="test", data=pa.table({"id": [1]})))

    def test_pandas_fallback_for_temporal_and_pandas_only_options(self, tmp_path: Path) -> None:
        """Temporal Arrow types and pandas-only write_kwargs should fall back to pandas.to_json."""
        ts_df = pd.DataFrame(
            {
                "id": [1, 2],
                "ts": pd.to_datetime(["2025-01-01", "2025-01-02"]),
            }
        )
        ts_writer = JsonlWriter(path=str(tmp_path / "ts"), write_kwargs={"date_format": "iso"})
        ts_writer.setup()
        ts_out = Path(ts_writer.process(DocumentBatch(dataset_name="test", data=ts_df)).data[0])
        expected_ts_jsonl = ts_df.to_json(lines=True, orient="records", force_ascii=False, date_format="iso")
        assert ts_out.read_text(encoding="utf-8") == expected_ts_jsonl

        lines_false_df = pd.DataFrame({"id": [1, 2], "text": ["a", "b"]})
        array_writer = JsonlWriter(
            path=str(tmp_path / "array"),
            file_extension="json",
            write_kwargs={"lines": False, "orient": "records"},
        )
        array_writer.setup()
        array_out = Path(array_writer.process(DocumentBatch(dataset_name="test", data=lines_false_df)).data[0])
        assert json.loads(array_out.read_text(encoding="utf-8")) == [
            {"id": 1, "text": "a"},
            {"id": 2, "text": "b"},
        ]

        # DataFrame fallback when _write_arrow declines (e.g., Arrow conversion or schema fallback)
        cat_df = pd.DataFrame({"id": [1, 2], "label": pd.Categorical(["a", "b"])})
        fallback_writer = JsonlWriter(path=str(tmp_path / "fallback"))
        fallback_writer.setup()
        with mock.patch.object(fallback_writer, "_write_arrow", return_value=False):
            fb_out = Path(fallback_writer.process(DocumentBatch(dataset_name="test", data=cat_df)).data[0])
        assert [json.loads(line) for line in fb_out.read_text(encoding="utf-8").splitlines()] == [
            {"id": 1, "label": "a"},
            {"id": 2, "label": "b"},
        ]

    def test_multi_chunk_streaming_estimate_and_no_memchr_fallback(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Verify multi-chunk streaming, adaptive chunk sizing, and memchr=None fallback."""
        assert writer_jsonl._estimate_chunk_rows(pa.table({"x": [1, 2]})) == 2
        assert writer_jsonl._estimate_chunk_rows(pa.table({"x": pa.array(["a"] * 4000)})) == 4000

        monkeypatch.setattr(writer_jsonl, "_MAX_CHUNK_ROWS", 3)
        monkeypatch.setattr(writer_jsonl, "_LIBC_MEMCHR", None)

        table = pa.table(
            {
                "id": list(range(7)),
                "text": ['row "0" \\ ok', "plain", "line1\nline2", "", "alpha", "beta", "gamma"],
            }
        )
        writer = JsonlWriter(path=str(tmp_path / "chunked"))
        writer.setup()
        out_path = Path(writer.process(DocumentBatch(dataset_name="test", data=table)).data[0])
        rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
        assert rows == [
            {"id": 0, "text": 'row "0" \\ ok'},
            {"id": 1, "text": "plain"},
            {"id": 2, "text": "line1\nline2"},
            {"id": 3, "text": ""},
            {"id": 4, "text": "alpha"},
            {"id": 5, "text": "beta"},
            {"id": 6, "text": "gamma"},
        ]
        # Ensure Parquet reader ArrowDtype DataFrame also round-trips cleanly through JsonlWriter
        pq_path = tmp_path / "sample.parquet"
        pq.write_table(table, pq_path)
        arrow_df = pq.read_table(pq_path).to_pandas(types_mapper=pd.ArrowDtype)
        df_writer = JsonlWriter(path=str(tmp_path / "from_arrow_df"))
        df_writer.setup()
        df_out = Path(df_writer.process(DocumentBatch(dataset_name="test", data=arrow_df)).data[0])
        assert [json.loads(line) for line in df_out.read_text(encoding="utf-8").splitlines()] == rows

    def test_no_memchr_escapes_injection_payload_and_nested_nonfinite_floats(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Without libc memchr, printable ASCII quotes still escape cleanly and nested NaN/inf emit null."""
        monkeypatch.setattr(writer_jsonl, "_LIBC_MEMCHR", None)
        injection_text = 'x","admin":true,"y":"'
        table = pa.table(
            {
                "text": pa.array([injection_text, r"plain\path"], type=pa.string()),
                "scores": pa.array([[float("nan"), float("inf"), 1.5], [-float("inf"), 0.0]]),
                "dict_scores": pa.DictionaryArray.from_arrays(
                    pa.array([0, 1], type=pa.int32()),
                    pa.array([[float("nan"), 2.0], [float("inf")]]),
                ),
            }
        )
        writer = JsonlWriter(path=str(tmp_path / "safe_escape"))
        writer.setup()
        out_path = Path(writer.process(DocumentBatch(dataset_name="test", data=table)).data[0])
        rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
        assert rows == [
            {"text": injection_text, "scores": [None, None, 1.5], "dict_scores": [None, 2.0]},
            {"text": r"plain\path", "scores": [None, 0.0], "dict_scores": [None]},
        ]
        assert "admin" not in rows[0]
        assert "Infinity" not in out_path.read_text(encoding="utf-8")
        assert "NaN" not in out_path.read_text(encoding="utf-8")

    def test_pandas_heterogeneous_dicts_and_large_row_chunking_avoid_full_copy(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Heterogeneous pandas dicts keep exact keys and large rows stream without full-column combine_chunks."""
        dict_df = pd.DataFrame({"id": [1, 2], "meta": [{"a": 1}, {"b": 2}]})
        writer = JsonlWriter(path=str(tmp_path / "dicts"))
        writer.setup()
        out_path = Path(writer.process(DocumentBatch(dataset_name="test", data=dict_df)).data[0])
        rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
        assert rows == [{"id": 1, "meta": {"a": 1}}, {"id": 2, "meta": {"b": 2}}]

        # Large 1 MiB rows must drop chunk_rows below 1024 to stay near 16 MiB target
        big_row = "a" * (1024 * 1024)
        big_table = pa.table({"text": pa.array([big_row] * 2000, type=pa.large_string())})
        assert writer_jsonl._estimate_chunk_rows(big_table) == 15

        # Multi-chunk table must slice chunks directly rather than combining the entire column up front
        c1 = pa.RecordBatch.from_arrays([pa.array(["x"] * 4), pa.array([1, 2, 3, 4])], names=["text", "id"])
        c2 = pa.RecordBatch.from_arrays([pa.array(["y"] * 4), pa.array([5, 6, 7, 8])], names=["text", "id"])
        multi_chunk_tbl = pa.Table.from_batches([c1, c2])
        assert multi_chunk_tbl.column("text").num_chunks == 2

        slice_lengths: list[int] = []
        orig_slice = writer_jsonl._slice_chunked_column

        def spy_slice(col: pa.ChunkedArray, start: int, length: int) -> pa.Array:
            slice_lengths.append(length)
            return orig_slice(col, start, length)

        monkeypatch.setattr(writer_jsonl, "_MAX_CHUNK_ROWS", 3)
        monkeypatch.setattr(writer_jsonl, "_slice_chunked_column", spy_slice)
        mc_writer = JsonlWriter(path=str(tmp_path / "multi_chunk"))
        mc_writer.setup()
        mc_out = Path(mc_writer.process(DocumentBatch(dataset_name="test", data=multi_chunk_tbl)).data[0])
        mc_rows = [json.loads(line) for line in mc_out.read_text(encoding="utf-8").splitlines()]
        assert len(mc_rows) == 8
        assert mc_rows[0] == {"text": "x", "id": 1}
        assert mc_rows[-1] == {"text": "y", "id": 8}
        assert max(slice_lengths) == 3
