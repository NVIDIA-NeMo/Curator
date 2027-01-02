# modality: text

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
from contextlib import suppress
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nemo_curator.stages.deduplication.id_generator import CURATOR_DEDUP_ID_STR
from nemo_curator.tasks import FileGroupTask

# Suppress GPU-related import errors when running pytest -m "not gpu"
with suppress(ImportError):
    from nemo_curator.stages.deduplication.fuzzy import buckets_to_edges as b2e_module
    from nemo_curator.stages.deduplication.fuzzy.buckets_to_edges import (
        BucketsToEdgesStage,
        _expand_bucket_list_edges,
    )


@pytest.fixture
def sample_bucket_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create sample bucket data that mimics LSH output with overlapping document IDs."""
    data1 = pd.DataFrame(
        {
            "_bucket_id": ["bucket_1", "bucket_2", "bucket_3", "bucket_4"],
            CURATOR_DEDUP_ID_STR: [
                [0, 1, 2],
                [1, 3, 4],
                [5],
                [2, 6, 7, 8],
            ],
        }
    )

    data2 = pd.DataFrame(
        {
            "_bucket_id": ["bucket_5", "bucket_6", "bucket_7"],
            CURATOR_DEDUP_ID_STR: [
                [3, 4, 10, 11],
                [7, 12, 13],
                [11, 15, 16],
            ],
        }
    )

    return data1, data2


@pytest.fixture
def sample_files(tmp_path: Path, sample_bucket_data: tuple[pd.DataFrame, pd.DataFrame]) -> list[str]:
    """Create sample parquet files with bucket data."""
    data1, data2 = sample_bucket_data

    file1 = tmp_path / "buckets1.parquet"
    file2 = tmp_path / "buckets2.parquet"

    table1 = pa.Table.from_pandas(data1)
    table2 = pa.Table.from_pandas(data2)

    pq.write_table(table1, file1)
    pq.write_table(table2, file2)

    return [str(file1), str(file2)]


@pytest.fixture
def input_task(sample_files: list[str]) -> FileGroupTask:
    """Create a FileGroupTask from sample files."""
    return FileGroupTask(
        dataset_name="test_buckets",
        data=sample_files,
        _metadata={"batch_id": 0, "total_batches": 1},
    )


# Marking as GPU so that they don't get skiped on GPU CI runs
@pytest.mark.gpu
class TestBucketsToEdgesStage:
    """Test suite for BucketsToEdgesStage ProcessingStage."""

    def test_basic_edge_creation(self, input_task: FileGroupTask, tmp_path: Path) -> None:
        """Test basic edge creation from bucket data."""
        stage = BucketsToEdgesStage(
            output_path=str(tmp_path / "output"),
            document_id_field=CURATOR_DEDUP_ID_STR,
        )

        # Process the task
        output_task = stage.process(input_task)

        # Verify output task structure
        assert isinstance(output_task, FileGroupTask)
        assert len(output_task.data) == 1
        assert output_task.dataset_name == "test_buckets_edges"
        assert "storage_options" in output_task._metadata
        assert output_task._metadata["task_weight"] > 0

        # Verify output file exists
        output_file = output_task.data[0]
        assert os.path.exists(output_file)

        result_df = pd.read_parquet(output_file)

        assert f"{CURATOR_DEDUP_ID_STR}_x" in result_df.columns
        assert f"{CURATOR_DEDUP_ID_STR}_y" in result_df.columns
        assert len(result_df.columns) == 2

        expected_edges = [
            (0, 1),
            (1, 2),
            (1, 3),
            (3, 4),
            (2, 6),
            (6, 7),
            (7, 8),
            (3, 4),
            (4, 10),
            (10, 11),
            (7, 12),
            (12, 13),
            (11, 15),
            (15, 16),
        ]

        assert len(result_df) == len(expected_edges)

        edges_list = list(
            zip(result_df[f"{CURATOR_DEDUP_ID_STR}_x"], result_df[f"{CURATOR_DEDUP_ID_STR}_y"], strict=False)
        )
        for edge in expected_edges:
            assert edge in edges_list

    def test_custom_column_name(self, tmp_path: Path) -> None:
        """Test edge creation with custom document ID column."""
        # Create sample data with custom column
        custom_data = pd.DataFrame(
            {
                "_bucket_id": ["bucket_a", "bucket_b", "bucket_c"],
                "custom_doc_id": [
                    ["doc_1", "doc_2", "doc_3"],
                    ["doc_4", "doc_5"],
                    ["doc_6"],
                ],
            }
        )

        file = tmp_path / "buckets_custom.parquet"
        table = pa.Table.from_pandas(custom_data)
        pq.write_table(table, file)

        input_task = FileGroupTask(
            dataset_name="test_buckets_custom",
            data=[str(file)],
            _metadata={"batch_id": 0, "total_batches": 1},
        )

        stage = BucketsToEdgesStage(
            output_path=str(tmp_path / "output"),
            document_id_field="custom_doc_id",
        )

        output_task = stage.process(input_task)

        output_file = output_task.data[0]
        assert os.path.exists(output_file)

        result_df = pd.read_parquet(output_file)

        assert "custom_doc_id_x" in result_df.columns
        assert "custom_doc_id_y" in result_df.columns

        expected_edges = [
            ("doc_1", "doc_2"),
            ("doc_2", "doc_3"),
            ("doc_4", "doc_5"),
        ]

        assert len(result_df) == len(expected_edges)

        actual_edges = set(zip(result_df["custom_doc_id_x"], result_df["custom_doc_id_y"], strict=False))
        expected_edges_set = set(expected_edges)

        assert actual_edges == expected_edges_set

    def test_empty_input_handling(self, tmp_path: Path) -> None:
        """Test handling of empty input files."""
        empty_data = pd.DataFrame({"_bucket_id": [], CURATOR_DEDUP_ID_STR: []})

        input_file = tmp_path / "empty_buckets.parquet"
        table = pa.Table.from_pandas(empty_data)
        pq.write_table(table, input_file)

        input_task = FileGroupTask(
            dataset_name="empty_buckets",
            data=[str(input_file)],
            _metadata={},
        )

        stage = BucketsToEdgesStage(
            output_path=str(tmp_path / "output"),
            document_id_field=CURATOR_DEDUP_ID_STR,
        )

        output_task = stage.process(input_task)

        result_df = pd.read_parquet(output_task.data[0])
        assert len(result_df) == 0
        assert f"{CURATOR_DEDUP_ID_STR}_x" in result_df.columns
        assert f"{CURATOR_DEDUP_ID_STR}_y" in result_df.columns

    def test_single_document_buckets(self, tmp_path: Path) -> None:
        """Test handling of buckets with only single documents (no edges)."""
        single_doc_data = pd.DataFrame(
            {
                "_bucket_id": ["bucket_1", "bucket_2", "bucket_3"],
                CURATOR_DEDUP_ID_STR: [
                    [100],
                    [200],
                    [300],
                ],
            }
        )

        input_file = tmp_path / "single_doc_buckets.parquet"
        table = pa.Table.from_pandas(single_doc_data)
        pq.write_table(table, input_file)

        input_task = FileGroupTask(
            dataset_name="single_doc_buckets",
            data=[str(input_file)],
            _metadata={},
        )

        stage = BucketsToEdgesStage(
            output_path=str(tmp_path / "output"),
            document_id_field=CURATOR_DEDUP_ID_STR,
        )

        output_task = stage.process(input_task)

        result_df = pd.read_parquet(output_task.data[0])
        assert len(result_df) == 0

    def test_large_buckets(self, tmp_path: Path) -> None:
        """Test handling of large buckets with many documents."""
        large_bucket_data = pd.DataFrame(
            {
                "_bucket_id": ["large_bucket", "small_bucket"],
                CURATOR_DEDUP_ID_STR: [
                    list(range(100)),
                    [1000, 1001],
                ],
            }
        )

        input_file = tmp_path / "large_buckets.parquet"
        table = pa.Table.from_pandas(large_bucket_data)
        pq.write_table(table, input_file)

        input_task = FileGroupTask(
            dataset_name="large_buckets",
            data=[str(input_file)],
            _metadata={},
        )

        stage = BucketsToEdgesStage(
            output_path=str(tmp_path / "output"),
            document_id_field=CURATOR_DEDUP_ID_STR,
        )

        output_task = stage.process(input_task)

        result_df = pd.read_parquet(output_task.data[0])

        assert len(result_df) == 100

        edges_set = set(
            zip(result_df[f"{CURATOR_DEDUP_ID_STR}_x"], result_df[f"{CURATOR_DEDUP_ID_STR}_y"], strict=False)
        )
        assert (0, 1) in edges_set
        assert (98, 99) in edges_set
        assert (1000, 1001) in edges_set

    def test_output_directory_cleanup(self, input_task: FileGroupTask, tmp_path: Path) -> None:
        """Test that existing output directory is cleaned up."""
        output_dir = tmp_path / "output"

        existing_dir = output_dir / "BucketsToEdgesStage"
        existing_dir.mkdir(parents=True)
        existing_file = existing_dir / "existing.txt"
        existing_file.write_text("This should be deleted")

        assert existing_file.exists()

        stage = BucketsToEdgesStage(
            output_path=str(output_dir),
            document_id_field=CURATOR_DEDUP_ID_STR,
        )

        assert not existing_file.exists()

        output_task = stage.process(input_task)
        assert os.path.exists(output_task.data[0])

    def test_empty_null_singleton_buckets_and_null_elements(self, tmp_path: Path) -> None:
        """Empty/null/singleton buckets (including leading/trailing) and null elements inside buckets."""
        doc_ids = pa.array(
            [[], [10, 20, 30], None, [], [99], [40, None, 50], []],
            type=pa.list_(pa.int64()),
        )
        table = pa.table({"_bucket_id": [f"b{i}" for i in range(len(doc_ids))], CURATOR_DEDUP_ID_STR: doc_ids})
        input_file = tmp_path / "edge_cases.parquet"
        pq.write_table(table, input_file)

        stage = BucketsToEdgesStage(
            output_path=str(tmp_path / "output"),
            document_id_field=CURATOR_DEDUP_ID_STR,
        )
        output_task = stage.process(FileGroupTask(dataset_name="edge", data=[str(input_file)], _metadata={}))

        result_table = pq.read_table(output_task.data[0])
        assert output_task._metadata["task_weight"] == 4
        assert result_table.column(f"{CURATOR_DEDUP_ID_STR}_x").to_pylist() == [10, 20, 40, None]
        assert result_table.column(f"{CURATOR_DEDUP_ID_STR}_y").to_pylist() == [20, 30, None, 50]

    def test_zero_edge_shard_preserves_element_type(self, tmp_path: Path) -> None:
        """Shards with no edges should preserve the list element type instead of writing null columns."""
        single_doc_data = pa.table(
            {
                "_bucket_id": ["b1", "b2", "b3"],
                CURATOR_DEDUP_ID_STR: pa.array([[100], [], [300]], type=pa.list_(pa.int64())),
            }
        )
        input_file = tmp_path / "no_edges.parquet"
        pq.write_table(single_doc_data, input_file)

        stage = BucketsToEdgesStage(
            output_path=str(tmp_path / "output"),
            document_id_field=CURATOR_DEDUP_ID_STR,
        )
        output_task = stage.process(FileGroupTask(dataset_name="no_edges", data=[str(input_file)], _metadata={}))

        result_table = pq.read_table(output_task.data[0])
        assert output_task._metadata["task_weight"] == 0
        assert result_table.num_rows == 0
        assert result_table.schema.field(f"{CURATOR_DEDUP_ID_STR}_x").type == pa.int64()
        assert result_table.schema.field(f"{CURATOR_DEDUP_ID_STR}_y").type == pa.int64()

    def test_mixed_empty_and_typed_input_files(self, tmp_path: Path) -> None:
        """An empty null-typed shard alongside a typed shard should resolve to the typed element schema."""
        empty_file = tmp_path / "empty.parquet"
        typed_file = tmp_path / "typed.parquet"
        pq.write_table(pa.Table.from_pandas(pd.DataFrame({"_bucket_id": [], CURATOR_DEDUP_ID_STR: []})), empty_file)
        pq.write_table(
            pa.table(
                {
                    "_bucket_id": ["b1", "b2"],
                    CURATOR_DEDUP_ID_STR: pa.array([[1, 2, 3], [4, 5]], type=pa.large_list(pa.int64())),
                }
            ),
            typed_file,
        )

        stage = BucketsToEdgesStage(
            output_path=str(tmp_path / "output"),
            document_id_field=CURATOR_DEDUP_ID_STR,
        )
        output_task = stage.process(
            FileGroupTask(dataset_name="mixed", data=[str(empty_file), str(typed_file)], _metadata={})
        )

        result_table = pq.read_table(output_task.data[0])
        assert output_task._metadata["task_weight"] == 3
        assert result_table.column(f"{CURATOR_DEDUP_ID_STR}_x").to_pylist() == [1, 2, 4]
        assert result_table.column(f"{CURATOR_DEDUP_ID_STR}_y").to_pylist() == [2, 3, 5]

    def test_streaming_multi_flush_and_column_pruning(self, tmp_path: Path) -> None:
        """Verify streaming flushes multiple row groups and reads only the document ID column."""
        input_file = tmp_path / "multi_batch.parquet"
        buckets = [list(range(i * 3, i * 3 + 3)) for i in range(10)]
        table = pa.table(
            {
                "_bucket_id": [f"b{i}" for i in range(10)],
                CURATOR_DEDUP_ID_STR: pa.array(buckets, type=pa.list_(pa.int64())),
                "unused_payload": ["ignored"] * 10,
            }
        )
        pq.write_table(table, input_file)

        stage = BucketsToEdgesStage(
            output_path=str(tmp_path / "output"),
            document_id_field=CURATOR_DEDUP_ID_STR,
        )
        task = FileGroupTask(dataset_name="stream", data=[str(input_file)], _metadata={})

        read_columns: list[list[str] | None] = []
        orig_iter_batches = pq.ParquetFile.iter_batches

        def spy_iter_batches(self: pq.ParquetFile, *args: object, **kwargs: object) -> object:
            read_columns.append(kwargs.get("columns"))  # type: ignore[arg-type]
            return orig_iter_batches(self, *args, **kwargs)

        write_batch_sizes: list[int] = []
        orig_write_batch = pq.ParquetWriter.write_batch

        def spy_write_batch(self: pq.ParquetWriter, batch: pa.RecordBatch, *args: object, **kwargs: object) -> None:
            write_batch_sizes.append(batch.num_rows)
            orig_write_batch(self, batch, *args, **kwargs)

        with (
            mock.patch.object(b2e_module, "_STREAM_BATCH_ROWS", 3),
            mock.patch.object(b2e_module, "_FLUSH_EDGE_THRESHOLD", 8),
            mock.patch.object(pq.ParquetFile, "iter_batches", spy_iter_batches),
            mock.patch.object(pq.ParquetWriter, "write_batch", spy_write_batch),
        ):
            output_task = stage.process(task)

        assert read_columns == [[CURATOR_DEDUP_ID_STR]]
        assert write_batch_sizes == [6, 6, 8]
        assert output_task._metadata["task_weight"] == 20
        result_table = pq.read_table(output_task.data[0])
        assert result_table.num_rows == 20
        expected_x = [v for b in buckets for v in b[:-1]]
        expected_y = [v for b in buckets for v in b[1:]]
        assert result_table.column(f"{CURATOR_DEDUP_ID_STR}_x").to_pylist() == expected_x
        assert result_table.column(f"{CURATOR_DEDUP_ID_STR}_y").to_pylist() == expected_y

    def test_fixed_size_list_and_sliced_arrow_arrays(self, tmp_path: Path) -> None:
        """Verify FixedSizeListArray, sliced ListArray/LargeListArray, and non-list fallback."""
        fsl = pa.FixedSizeListArray.from_arrays(pa.array([1, 2, 3, 4, 5, 6], type=pa.int64()), 2)
        pq_file = tmp_path / "fsl.parquet"
        pq.write_table(pa.table({CURATOR_DEDUP_ID_STR: fsl}), pq_file)

        stage = BucketsToEdgesStage(
            output_path=str(tmp_path / "output"),
            document_id_field=CURATOR_DEDUP_ID_STR,
        )
        output_task = stage.process(FileGroupTask(dataset_name="fsl", data=[str(pq_file)], _metadata={}))
        result_table = pq.read_table(output_task.data[0])
        assert result_table.column(f"{CURATOR_DEDUP_ID_STR}_x").to_pylist() == [1, 3, 5]
        assert result_table.column(f"{CURATOR_DEDUP_ID_STR}_y").to_pylist() == [2, 4, 6]

        # Direct tests for sliced Arrow list arrays (non-zero list & values offsets)
        v_buf = pa.array([999, 10, 20, 30, 40, 50, 888], type=pa.int64()).slice(1, 5)
        list_arr = pa.ListArray.from_arrays(pa.array([0, 2, 2, 5], type=pa.int32()), v_buf).slice(1, 2)
        x_arr, y_arr = _expand_bucket_list_edges(list_arr)
        assert x_arr.to_pylist() == [30, 40]
        assert y_arr.to_pylist() == [40, 50]

        large_arr = pa.LargeListArray.from_arrays(
            pa.array([0, 1, 5], type=pa.int64()),
            pa.array([7, 1, 2, 3, 4], type=pa.int64()),
        )
        x_lg, y_lg = _expand_bucket_list_edges(large_arr)
        assert x_lg.to_pylist() == [1, 2, 3]
        assert y_lg.to_pylist() == [2, 3, 4]

        # Non-list fallback (e.g., null array) and FixedSizeList with list_size=1
        x_null, y_null = _expand_bucket_list_edges(pa.array([], type=pa.null()))
        assert len(x_null) == 0
        assert len(y_null) == 0
        x_fsl1, y_fsl1 = _expand_bucket_list_edges(
            pa.FixedSizeListArray.from_arrays(pa.array(np.array([1, 2], dtype=np.int64)), 1)
        )
        assert len(x_fsl1) == 0
        assert len(y_fsl1) == 0

    def test_compatible_numeric_type_promotion_and_bounded_giant_bucket(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Compatible integer types across files promote cleanly and oversized buckets stream in bounded chunks."""
        f_int64 = tmp_path / "part_int64.parquet"
        f_int32 = tmp_path / "part_int32.parquet"
        pq.write_table(
            pa.table({CURATOR_DEDUP_ID_STR: pa.array([[1, 2, 3]], type=pa.list_(pa.int64()))}),
            f_int64,
        )
        pq.write_table(
            pa.table({CURATOR_DEDUP_ID_STR: pa.array([[4, 5, 6, 7, 8, 9, 10]], type=pa.list_(pa.int32()))}),
            f_int32,
        )

        monkeypatch.setattr(b2e_module, "_FLUSH_EDGE_THRESHOLD", 3)

        stage = BucketsToEdgesStage(
            output_path=str(tmp_path / "output"),
            document_id_field=CURATOR_DEDUP_ID_STR,
        )
        output_task = stage.process(
            FileGroupTask(dataset_name="promote", data=[str(f_int64), str(f_int32)], _metadata={})
        )

        result_table = pq.read_table(output_task.data[0])
        assert output_task._metadata["task_weight"] == 8
        assert result_table.schema.field(f"{CURATOR_DEDUP_ID_STR}_x").type == pa.int64()
        assert result_table.schema.field(f"{CURATOR_DEDUP_ID_STR}_y").type == pa.int64()
        assert result_table.column(f"{CURATOR_DEDUP_ID_STR}_x").to_pylist() == [1, 2, 4, 5, 6, 7, 8, 9]
        assert result_table.column(f"{CURATOR_DEDUP_ID_STR}_y").to_pylist() == [2, 3, 5, 6, 7, 8, 9, 10]

        # Verify ParquetFile handles are opened one file at a time and explicitly closed
        closed_count = 0
        orig_close = pq.ParquetFile.close

        def spy_close(self: pq.ParquetFile, *args: object, **kwargs: object) -> None:
            nonlocal closed_count
            closed_count += 1
            orig_close(self, *args, **kwargs)

        monkeypatch.setattr(pq.ParquetFile, "close", spy_close)
        stage.process(FileGroupTask(dataset_name="promote2", data=[str(f_int64), str(f_int32)], _metadata={}))
        assert closed_count == 2

    def test_chunked_packing_with_oversized_and_regular_buckets(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Chunked packing keeps full slice lengths when mixing oversized and regular buckets."""
        # 1) Single giant bucket exceeding default _FLUSH_EDGE_THRESHOLD (1,000,000)
        giant_n = b2e_module._FLUSH_EDGE_THRESHOLD + 1
        giant_bucket = pa.array(np.arange(giant_n, dtype=np.int64))
        giant_list = pa.ListArray.from_arrays(pa.array([0, giant_n], type=pa.int32()), giant_bucket)
        giant_file = tmp_path / "giant.parquet"
        pq.write_table(pa.table({CURATOR_DEDUP_ID_STR: giant_list}), giant_file)

        stage = BucketsToEdgesStage(
            output_path=str(tmp_path / "giant_out"),
            document_id_field=CURATOR_DEDUP_ID_STR,
        )
        giant_task = stage.process(FileGroupTask(dataset_name="giant", data=[str(giant_file)], _metadata={}))
        giant_table = pq.read_table(giant_task.data[0])
        assert giant_task._metadata["task_weight"] == giant_n - 1
        assert giant_table.num_rows == giant_n - 1
        assert giant_table.column(f"{CURATOR_DEDUP_ID_STR}_x")[0].as_py() == 0
        assert giant_table.column(f"{CURATOR_DEDUP_ID_STR}_y")[0].as_py() == 1
        assert giant_table.column(f"{CURATOR_DEDUP_ID_STR}_x")[giant_n - 2].as_py() == giant_n - 2
        assert giant_table.column(f"{CURATOR_DEDUP_ID_STR}_y")[giant_n - 2].as_py() == giant_n - 1

        # 2) Same batch containing oversized and regular buckets exercises _iter_var_list_edges_chunked packing
        mixed_buckets = [[10, 20, 30, 40, 50], [1, 2, 3], [100, 200, 300, 400, 500, 600], [7, 8, 9, 10]]
        mixed_file = tmp_path / "mixed_chunked.parquet"
        pq.write_table(
            pa.table({CURATOR_DEDUP_ID_STR: pa.array(mixed_buckets, type=pa.list_(pa.int64()))}),
            mixed_file,
        )
        monkeypatch.setattr(b2e_module, "_FLUSH_EDGE_THRESHOLD", 4)
        mixed_stage = BucketsToEdgesStage(
            output_path=str(tmp_path / "mixed_out"),
            document_id_field=CURATOR_DEDUP_ID_STR,
        )
        mixed_task = mixed_stage.process(
            FileGroupTask(dataset_name="mixed_chunked", data=[str(mixed_file)], _metadata={})
        )
        mixed_table = pq.read_table(mixed_task.data[0])
        expected_x = [v for b in mixed_buckets for v in b[:-1]]
        expected_y = [v for b in mixed_buckets for v in b[1:]]
        assert mixed_task._metadata["task_weight"] == len(expected_x)
        assert mixed_table.column(f"{CURATOR_DEDUP_ID_STR}_x").to_pylist() == expected_x
        assert mixed_table.column(f"{CURATOR_DEDUP_ID_STR}_y").to_pylist() == expected_y

