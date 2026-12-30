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

import os
import time
import uuid
from unittest import mock

import pandas as pd
import pytest

from nemo_curator.pipeline import Pipeline
from nemo_curator.stages.text.io.writer import JsonlWriter
from nemo_curator.stages.text.io.writer import base as writer_base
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



class TestJsonlWriterPipelineLifecycle:
    """Regression tests for writer setup when a pipeline uses checkpoints."""

    def test_overwrite_is_deferred_until_pipeline_start(self, tmpdir: str):
        output_path = os.path.join(tmpdir, "output")
        os.makedirs(output_path)
        marker = os.path.join(output_path, "previous.jsonl")
        with open(marker, "w", encoding="utf-8") as output:
            output.write('{"id": "previous"}\n')

        writer = JsonlWriter(path=output_path, mode="overwrite")
        assert os.path.exists(marker), "Constructing a writer must not delete output"

        pipeline = Pipeline(name="writer-overwrite", stages=[writer])
        executor = mock.Mock()
        executor.execute.return_value = []
        pipeline.run(executor=executor)

        assert os.path.isdir(output_path)
        assert not os.path.exists(marker), "overwrite should still apply when the pipeline starts"
        executor.execute.assert_called_once()

    def test_overwrite_refuses_existing_checkpoint_before_deleting_output(self, tmpdir: str):
        output_path = os.path.join(tmpdir, "output")
        checkpoint_path = os.path.join(tmpdir, "checkpoints", "resume")
        metadata_dir = os.path.join(checkpoint_path, ".nemo_curator_metadata")
        os.makedirs(output_path)
        os.makedirs(metadata_dir)
        marker = os.path.join(output_path, "previous.jsonl")
        checkpoint_file = os.path.join(metadata_dir, "worker.mdb")
        with open(marker, "w", encoding="utf-8") as output:
            output.write('{"id": "previous"}\n')
        with open(checkpoint_file, "wb") as checkpoint:
            checkpoint.write(b"checkpoint state")

        pipeline = Pipeline(
            name="checkpoint-overwrite",
            stages=[JsonlWriter(path=output_path, mode="overwrite")],
        )
        executor = mock.Mock()

        with pytest.raises(ValueError, match=r"mode='overwrite'.*checkpoint_path"):
            pipeline.run(executor=executor, checkpoint_path=checkpoint_path)

        with open(marker, encoding="utf-8") as output:
            assert output.read() == '{"id": "previous"}\n'
        executor.execute.assert_not_called()

    def test_overwrite_rejects_checkpoint_nested_in_output(self, tmpdir: str):
        output_path = os.path.join(tmpdir, "output")
        checkpoint_path = os.path.join(output_path, "checkpoints", "fresh")
        os.makedirs(output_path)
        marker = os.path.join(output_path, "previous.jsonl")
        with open(marker, "w", encoding="utf-8") as output:
            output.write('{"id": "previous"}\\n')

        pipeline = Pipeline(
            name="nested-checkpoint-overwrite",
            stages=[JsonlWriter(path=output_path, mode="overwrite")],
        )

        run_config = os.path.join(
            checkpoint_path, ".nemo_curator_metadata", ".slurm_array_completion", "run.json"
        )
        with (
            mock.patch.dict(
                os.environ,
                {"SLURM_ARRAY_TASK_ID": "0", "SLURM_ARRAY_TASK_COUNT": "2"},
                clear=True,
            ),
            pytest.raises(ValueError, match=r"checkpoint_path=.*inside writer output path"),
        ):
            pipeline.run(executor=mock.Mock(), checkpoint_path=checkpoint_path)

        assert os.path.exists(marker), "Overwrite must not delete output containing checkpoint state"
        assert os.path.isdir(checkpoint_path), "Checkpoint directory should remain available"
        assert not os.path.exists(run_config), "Slurm run.json must not be initialized inside an overwrite output"

    def test_overwrite_is_allowed_with_fresh_checkpoint(self, tmpdir: str):
        output_path = os.path.join(tmpdir, "output")
        checkpoint_path = os.path.join(tmpdir, "checkpoints", "fresh")
        os.makedirs(output_path)
        marker = os.path.join(output_path, "previous.jsonl")
        with open(marker, "w", encoding="utf-8") as output:
            output.write('{"id": "previous"}\n')

        pipeline = Pipeline(
            name="fresh-checkpoint-overwrite",
            stages=[JsonlWriter(path=output_path, mode="overwrite")],
        )
        with (
            mock.patch.dict(os.environ, {"RAY_ADDRESS": "127.0.0.1:6379"}),
            mock.patch.object(pipeline, "_run_with_resumability", return_value=[]),
        ):
            pipeline.run(executor=mock.Mock(), checkpoint_path=checkpoint_path)

        assert os.path.isdir(output_path)
        assert not os.path.exists(marker)

    def test_missing_ray_cluster_does_not_overwrite_output(self, tmpdir: str):
        output_path = os.path.join(tmpdir, "output")
        checkpoint_path = os.path.join(tmpdir, "checkpoints", "fresh")
        os.makedirs(output_path)
        marker = os.path.join(output_path, "previous.jsonl")
        with open(marker, "w", encoding="utf-8") as output:
            output.write('{"id": "previous"}\\n')

        pipeline = Pipeline(
            name="missing-ray-overwrite",
            stages=[JsonlWriter(path=output_path, mode="overwrite")],
        )

        with (
            mock.patch.dict(os.environ, {}, clear=True),
            pytest.raises(RuntimeError, match="requires a Ray cluster"),
        ):
            pipeline.run(executor=mock.Mock(), checkpoint_path=checkpoint_path)

        assert os.path.exists(marker)

    def test_error_mode_is_revalidated_before_any_writer_prepares(self, tmpdir: str):
        overwrite_path = os.path.join(tmpdir, "overwrite")
        error_path = os.path.join(tmpdir, "error")
        os.makedirs(overwrite_path)
        marker = os.path.join(overwrite_path, "previous.jsonl")
        with open(marker, "w", encoding="utf-8") as output:
            output.write('{"id": "previous"}\\n')

        writers = [
            JsonlWriter(path=overwrite_path, mode="overwrite"),
            JsonlWriter(path=error_path, mode="error"),
        ]
        os.makedirs(error_path)
        pipeline = Pipeline(name="all-writer-preflight", stages=writers)

        with pytest.raises(FileExistsError, match="already exists"):
            pipeline.run(executor=mock.Mock())

        assert os.path.exists(marker), "No writer may mutate output until every writer passes preflight"

    def test_ignore_preserves_output_when_resuming(self, tmpdir: str):
        output_path = os.path.join(tmpdir, "output")
        checkpoint_path = os.path.join(tmpdir, "checkpoints", "resume")
        metadata_dir = os.path.join(checkpoint_path, ".nemo_curator_metadata")
        os.makedirs(output_path)
        os.makedirs(metadata_dir)
        marker = os.path.join(output_path, "previous.jsonl")
        with open(marker, "w", encoding="utf-8") as output:
            output.write('{"id": "previous"}\n')
        with open(os.path.join(metadata_dir, "worker.mdb"), "wb") as checkpoint:
            checkpoint.write(b"checkpoint state")

        pipeline = Pipeline(
            name="checkpoint-ignore",
            stages=[JsonlWriter(path=output_path, mode="ignore")],
        )
        with mock.patch.object(pipeline, "_run_with_resumability", return_value=[]):
            pipeline.run(executor=mock.Mock(), checkpoint_path=checkpoint_path)

        assert os.path.exists(marker)
