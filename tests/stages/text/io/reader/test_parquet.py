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

from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pyarrow as pa
import pytest

from nemo_curator.stages.text.io.reader.parquet import ParquetReader, ParquetReaderStage
from nemo_curator.tasks import EmptyTask, FileGroupTask
from nemo_curator.tasks.document import DocumentBatch


@pytest.fixture
def sample_parquet_files(tmp_path: Path) -> list[str]:
    """Create multiple Parquet files for testing."""
    files = []
    for i in range(3):
        file_path = tmp_path / f"test_{i}.parquet"
        # Create records with different ranges to ensure variety
        records = _sample_records(start=i * 2, n=2)
        _write_parquet_file(file_path, records)
        files.append(str(file_path))
    return files


@pytest.fixture
def parquet_file_group_tasks(sample_parquet_files: list[str]) -> list[FileGroupTask]:
    """Create multiple FileGroupTasks for parquet files."""
    return [
        FileGroupTask(dataset_name="test_dataset", data=[file_path], _metadata={})
        for i, file_path in enumerate(sample_parquet_files)
    ]


def _write_parquet_file(file_path: Path, records: list[dict]) -> None:
    # Use pandas to write a Parquet file
    df = pd.DataFrame(records)
    df.to_parquet(file_path, index=False)


def _sample_records(start: int = 0, n: int = 2) -> list[dict]:
    return [
        {
            "text": f"doc_{start + i}",
            "category": f"cat_{(start + i) % 3}",
            "score": float(start + i),
        }
        for i in range(n)
    ]


def _make_file_group_task(files: list[str]) -> FileGroupTask:
    return FileGroupTask(
        dataset_name="ds",
        data=files,
        reader_config={},
        _metadata={"source_files": files},
    )


def test_compatible_local_files_use_arrow_concat(sample_parquet_files: list[str]):
    expected = pd.concat(
        [pd.read_parquet(path, dtype_backend="pyarrow") for path in sample_parquet_files],
        ignore_index=True,
    )
    with (
        patch.object(pa, "concat_tables", wraps=pa.concat_tables) as concat_tables,
        patch.object(pd, "read_parquet", wraps=pd.read_parquet) as read_parquet,
    ):
        result = ParquetReaderStage().read_data(sample_parquet_files)

    concat_tables.assert_called_once()
    read_parquet.assert_not_called()
    pd.testing.assert_frame_equal(result, expected, check_exact=True)


def test_parquet_reader_stage_pandas_reads_and_concatenates(sample_parquet_files: list[str]):
    task = _make_file_group_task(sample_parquet_files[:2])
    stage = ParquetReaderStage(fields=None)
    out = stage.process(task)
    assert isinstance(out, DocumentBatch)
    assert out._metadata == {"source_files": sample_parquet_files[:2]}
    df = out.to_pandas()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 4
    assert {"text", "category", "score"}.issubset(set(df.columns))


class TestParquetReaderStorageOptionsAndColumns:
    def test_columns_selection(self, tmp_path: Path):
        f = tmp_path / "a.parquet"
        _write_parquet_file(f, _sample_records(0, 3))
        task = _make_file_group_task([str(f)])
        stage = ParquetReaderStage(fields=["text"])  # select one column
        out = stage.process(task)
        df = out.to_pandas()
        assert list(df.columns) == ["text"]
        assert len(df) == 3

    def test_storage_options_via_read_kwargs(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        f = tmp_path / "a.parquet"
        _write_parquet_file(f, _sample_records(0, 1))
        # Reader should use read_kwargs storage options
        task = _make_file_group_task([str(f)])
        stage = ParquetReaderStage(read_kwargs={"storage_options": {"auto_mkdir": True}})

        seen: dict[str, object] = {}

        def fake_read_parquet(_path: object, *_args: object, **kwargs: object) -> pd.DataFrame:
            seen["storage_options"] = kwargs.get("storage_options") if isinstance(kwargs, dict) else None
            return pd.DataFrame(_sample_records(0, 1))

        monkeypatch.setattr(pd, "read_parquet", fake_read_parquet)

        out = stage.process(task)
        assert seen["storage_options"] == {"auto_mkdir": True}
        df = out.to_pandas()
        assert len(df) == 1


def test_parquet_reader_stage_pandas_errors_when_some_columns_missing(tmp_path: Path):
    # Prepare files with known columns
    f = tmp_path / "a.parquet"
    _write_parquet_file(f, _sample_records(0, 3))

    task = _make_file_group_task([str(f)])
    stage = ParquetReaderStage(fields=["text", "does_not_exist"])

    with pytest.raises(pa.lib.ArrowInvalid):
        _ = stage.process(task)


def test_parquet_reader_stage_pandas_raises_when_all_columns_missing(tmp_path: Path):
    f = tmp_path / "a.parquet"
    _write_parquet_file(f, _sample_records(0, 2))

    task = _make_file_group_task([str(f)])
    stage = ParquetReaderStage(fields=["missing_only"])

    with pytest.raises(pa.lib.ArrowInvalid):
        _ = stage.process(task)


def test_parquet_reader_stage_empty_file_uses_base_reader_policy(tmp_path: Path):
    f = tmp_path / "empty.parquet"
    pd.DataFrame({"text": pd.Series(dtype="string"), "score": pd.Series(dtype="float64")}).to_parquet(
        f,
        index=False,
    )
    task = _make_file_group_task([str(f)])

    with pytest.raises(ValueError, match="No data read from files"):
        ParquetReaderStage().process(task)

    out = ParquetReaderStage(allow_empty=True).process(task)
    assert isinstance(out, DocumentBatch)
    assert out.num_items == 0
    assert out.to_pandas().columns.tolist() == ["text", "score"]


def test_parquet_reader_stage_pyarrow_reads_and_concatenates(tmp_path: Path):
    f1 = tmp_path / "a.parquet"
    f2 = tmp_path / "b.parquet"
    _write_parquet_file(f1, _sample_records(0, 1))
    _write_parquet_file(f2, _sample_records(1, 2))
    task = _make_file_group_task([str(f1), str(f2)])
    stage = ParquetReaderStage(read_kwargs={"engine": "pyarrow"}, fields=None)
    out = stage.process(task)
    table = out.to_pyarrow()
    assert isinstance(table, pa.Table)
    assert table.num_rows == 3
    assert {"text", "category", "score"}.issubset(set(table.column_names))


def test_parquet_reader_stage_pyarrow_errors_when_some_columns_missing(tmp_path: Path):
    f = tmp_path / "a.parquet"
    _write_parquet_file(f, _sample_records(0, 4))

    task = _make_file_group_task([str(f)])
    stage = ParquetReaderStage(read_kwargs={"engine": "pyarrow"}, fields=["category", "not_there"])

    with pytest.raises(pa.lib.ArrowInvalid):
        _ = stage.process(task)


def test_base_reader_outputs_reflect_columns():
    stage = ParquetReaderStage(fields=["a", "b"])
    inputs, outputs = stage.inputs(), stage.outputs()
    assert inputs == ([], [])
    assert outputs == (["data"], ["a", "b"])


def test_parquet_reader_decompose_configuration(tmp_path: Path):
    reader = ParquetReader(
        file_paths=str(tmp_path),
        files_per_partition=3,
        fields=["text", "score"],
        read_kwargs={"engine": "pyarrow", "storage_options": {"anon": True}},
    )
    stages = reader.decompose()
    assert len(stages) == 2

    # First stage: FilePartitioningStage with parquet extension filter
    first = stages[0]
    from nemo_curator.stages.file_partitioning import FilePartitioningStage

    assert isinstance(first, FilePartitioningStage)
    assert first.file_extensions == [".parquet"]
    assert first.file_paths == str(tmp_path)
    assert first.files_per_partition == 3
    assert first.storage_options == {"anon": True}

    # Second stage: ParquetReaderStage config propagated (includes storage_options)
    second = stages[1]
    assert isinstance(second, ParquetReaderStage)
    assert second.fields == ["text", "score"]
    assert second.read_kwargs == {"engine": "pyarrow", "storage_options": {"anon": True}}


def test_parquet_reader_get_description():
    reader1 = ParquetReader(file_paths="s3://bucket/path", files_per_partition=5, fields=["text"])
    desc1 = reader1.get_description()
    assert "Read Parquet files from s3://bucket/path" in desc1
    assert "with 5 files per partition" in desc1
    assert "reading columns: ['text']" in desc1

    reader2 = ParquetReader(file_paths="/data", blocksize="128MB")
    desc2 = reader2.get_description()
    assert "Read Parquet files from /data" in desc2
    assert "with target blocksize 128MB" in desc2


def test_parquet_reader_non_document_task_type_not_supported():
    reader = ParquetReader(file_paths="/data", task_type="image")  # type: ignore[arg-type]
    with pytest.raises(NotImplementedError, match="Converting DocumentBatch to image is not supported yet"):
        _ = reader.decompose()


def test_parquet_reader_with_file_group_tasks_fixture(parquet_file_group_tasks: list[FileGroupTask]):
    """Demonstrate usage of parquet_file_group_tasks fixture."""
    stage = ParquetReaderStage(read_kwargs={}, fields=None)

    all_results = []
    for task in parquet_file_group_tasks:
        result = stage.process(task)
        df = result.to_pandas()
        assert len(df) == 2  # Each task has 1 file with 2 records
        assert {"text", "category", "score"}.issubset(set(df.columns))
        all_results.append(df)

    # Verify we processed all 3 tasks (files)
    assert len(all_results) == 3

    # Verify each file has unique records based on the start offset
    for i, df in enumerate(all_results):
        expected_texts = [f"doc_{i * 2}", f"doc_{i * 2 + 1}"]
        actual_texts = df["text"].tolist()
        assert actual_texts == expected_texts


def test_parquet_reader_with_blocksize_limit(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    # Storage size is larger than 10_000 bytes
    # In-memory size is larger than 1 billion bytes
    size = 1000
    df = pd.DataFrame({"id": list(range(size)), "text": ["a" * 4000] * size, "other_field": ["b" * 1_000_000] * size})
    df.to_parquet(tmp_path / "test.parquet")

    stage = ParquetReader(file_paths=str(tmp_path), blocksize=10_000)
    assert len(stage.decompose()) == 2

    # Since the storage size is larger than 10_000 bytes, the FilePartitioningStage should warn
    file_partitioning_stage = stage.decompose()[0]
    with caplog.at_level("WARNING"):
        file_partitioning_stage.process(EmptyTask)
    assert "File group task has exceeded the storage limit per partition" in caplog.text


@pytest.mark.parametrize("case", ["numeric", "string_numeric", "category", "index", "missing"])
def test_multifile_matches_pandas_reference(tmp_path: Path, case: str):
    paths = []
    for i in range(2):
        frame = pd.DataFrame({"text": [f"doc-{i}", None], "score": [i, i + 1]})
        if case == "numeric":
            frame["score"] = frame["score"].astype("int32" if i else "float64")
        if case == "string_numeric" and i:
            frame["score"] = frame["score"].astype(str)
        if case == "category":
            frame["text"] = frame["text"].astype("category")
        if case == "index":
            frame.index = pd.Index([10, 20], name="row_id")
        if case == "missing" and i:
            frame["extra"] = "x"
        path = str(tmp_path / f"{i}.parquet")
        frame.to_parquet(path, index=case == "index")
        paths.append(path)
    expected = pd.concat(
        [pd.read_parquet(path, engine="pyarrow", dtype_backend="pyarrow") for path in paths],
        ignore_index=True,
    )
    pd.testing.assert_frame_equal(ParquetReaderStage().read_data(paths), expected)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("text", b"bytes"),
        ({"a": 1}, {"b": 2}),
    ],
)
def test_arrow_promotion_preserves_pandas_values(tmp_path: Path, left: object, right: object):
    paths = [str(tmp_path / f"{i}.parquet") for i in range(2)]
    for path, value in zip(paths, (left, right), strict=True):
        pd.DataFrame({"value": [value]}).to_parquet(path, index=False)

    expected = pd.concat(
        [pd.read_parquet(path, engine="pyarrow", dtype_backend="pyarrow") for path in paths],
        ignore_index=True,
    )
    pd.testing.assert_frame_equal(ParquetReaderStage().read_data(paths), expected, check_exact=True)


@pytest.mark.parametrize("mixed", [False, True])
def test_empty_projection_preserves_pandas_row_count(tmp_path: Path, mixed: bool):
    paths = [str(tmp_path / f"{i}.parquet") for i in range(2)]
    df = pd.DataFrame({"x": [1, 2, 3]}, index=pd.Index([0, 2, 3], name="id"))
    df.to_parquet(paths[0])
    df.to_parquet(paths[1], index=not mixed)
    expected = pd.concat(
        [pd.read_parquet(path, columns=[], engine="pyarrow", dtype_backend="pyarrow") for path in paths],
        ignore_index=True,
    )
    pd.testing.assert_frame_equal(ParquetReaderStage().read_data(paths, fields=[]), expected)


@pytest.mark.parametrize("reverse", [False, True])
def test_stored_index_is_data_in_another_file(tmp_path: Path, reverse: bool):
    paths = [str(tmp_path / f"{i}.parquet") for i in range(2)]
    pd.DataFrame({"x": [1]}, index=pd.Index([10], name="id")).to_parquet(paths[0])
    pd.DataFrame({"x": [2], "id": [99]}).to_parquet(paths[1])
    if reverse:
        paths.reverse()
    expected = pd.concat(
        [pd.read_parquet(path, engine="pyarrow", dtype_backend="pyarrow") for path in paths],
        ignore_index=True,
    )
    pd.testing.assert_frame_equal(ParquetReaderStage().read_data(paths), expected, check_exact=True)


@pytest.mark.parametrize("kwargs", [{"filters": [("score", ">", 0)]}, {"use_threads": False}])
def test_extra_read_options_match_pandas(tmp_path: Path, kwargs: dict):
    paths = []
    for i in range(2):
        path = str(tmp_path / f"{i}.parquet")
        pd.DataFrame({"text": ["a", "b"], "score": [0, i + 1]}).to_parquet(path, index=False)
        paths.append(path)
    expected = pd.concat(
        [pd.read_parquet(p, engine="pyarrow", dtype_backend="pyarrow", **kwargs) for p in paths],
        ignore_index=True,
    )
    pd.testing.assert_frame_equal(ParquetReaderStage().read_data(paths, read_kwargs=kwargs), expected)


def test_memory_protocol_matches_pandas(tmp_path: Path):
    paths = [f"memory://{tmp_path.name}/{i}.parquet" for i in range(2)]
    for i, path in enumerate(paths):
        pd.DataFrame({"text": [str(i)], "score": [i]}).to_parquet(path, index=False)
    expected = pd.concat(
        [pd.read_parquet(p, engine="pyarrow", dtype_backend="pyarrow") for p in paths], ignore_index=True
    )
    pd.testing.assert_frame_equal(ParquetReaderStage().read_data(paths), expected)
