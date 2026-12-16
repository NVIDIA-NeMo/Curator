# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import pickle
import struct
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "benchmarking/scripts"))
from text_metrics import MeasureText, collect_text_metrics, count_registry_documents

from nemo_curator.stages.text.io.reader.jsonl import JsonlReaderStage
from nemo_curator.tasks import DocumentBatch, FileGroupTask


@pytest.fixture(scope="session")
def shared_ray_cluster() -> None:
    """These measurement and registry checks do not use a scheduler."""


@pytest.mark.parametrize("arrow", [False, True])
def test_fully_filtered_batch_retains_input_volume_after_serialization(arrow: bool) -> None:
    data = {"body": ["é", "🙂", ""]}
    task = DocumentBatch(dataset_name="test", data=pa.table(data) if arrow else pd.DataFrame(data))
    MeasureText("input", "body").process(task)
    task.data = task.data.slice(0, 0) if arrow else task.data.iloc[:0]
    MeasureText("output", "body").process(task)
    result = FileGroupTask(dataset_name="output", data=["empty.parquet"], _metadata=task._metadata)
    result = pickle.loads(pickle.dumps(result))  # noqa: S301
    assert collect_text_metrics([result]) == {
        "num_input_documents": 3,
        "num_output_documents": 0,
        "input_text_bytes": 6,
        "output_text_bytes": 0,
    }
    with pytest.raises(ValueError, match="changed the document count"):
        collect_text_metrics([result], preserve_document_count=True)


def test_missing_measurement_is_not_zero() -> None:
    with pytest.raises(ValueError, match="No completed"):
        collect_text_metrics([])
    with pytest.raises(KeyError):
        collect_text_metrics([FileGroupTask(dataset_name="output", data=["unknown.parquet"])])


@pytest.mark.parametrize("string_type", [pa.string(), pa.large_string()])
def test_arrow_measurement_counts_only_selected_utf8_values(string_type: pa.DataType) -> None:
    column = pa.chunked_array(
        [pa.array(["unused", "é", "🙂"], type=string_type), pa.array(["", "a", "unused"], type=string_type)]
    ).slice(1, 4)
    task = DocumentBatch(dataset_name="test", data=pa.table({"body": column}), _metadata={"retained": True})
    MeasureText("input", "body").process(task)
    assert task._metadata["text_volume"] == {"num_input_documents": 4, "input_text_bytes": 7}
    assert task._metadata["retained"] is True


def test_measurement_uses_real_jsonl_reader_output(tmp_path: Path) -> None:
    source = tmp_path / "input.jsonl"
    source.write_text("".join(json.dumps({"text": text}) + "\n" for text in ["é", "🙂", ""]))
    data = JsonlReaderStage().read_data([str(source)])
    assert isinstance(data, pa.Table)
    task = DocumentBatch(dataset_name="test", data=data)
    MeasureText("input").process(task)
    assert task._metadata["text_volume"] == {"num_input_documents": 3, "input_text_bytes": 6}


@pytest.mark.parametrize("values", [["valid", None], [1, 2]])
def test_arrow_measurement_rejects_missing_or_nontext_values(values: list) -> None:
    task = DocumentBatch(dataset_name="test", data=pa.table({"text": values}))
    with pytest.raises(TypeError, match="non-null strings"):
        MeasureText("input").process(task)
    assert "text_volume" not in task._metadata


def test_arrow_measurement_rejects_unchecked_invalid_utf8() -> None:
    invalid = pa.Array.from_buffers(
        pa.string(), 1, [None, pa.py_buffer(struct.pack("<ii", 0, 1)), pa.py_buffer(b"\xff")]
    )
    task = DocumentBatch(dataset_name="test", data=pa.table({"text": invalid}))
    with pytest.raises(pa.ArrowInvalid, match="UTF8"):
        MeasureText("input").process(task)
    assert "text_volume" not in task._metadata


def test_document_denominator_uses_inclusive_registry_ranges(tmp_path: Path) -> None:
    registry = tmp_path / "registry.json"
    registry.write_text(json.dumps({"next_id": 109, "batch_registry": {"file1": [100, 102], "file2": [103, 108]}}))
    assert count_registry_documents(str(registry)) == 9
    assert count_registry_documents(None) is None


@pytest.mark.parametrize("ranges", [{"a": [0, 2], "b": [2, 4]}, {"a": [4, 1]}, {"a": ["0", 2]}])
def test_corrupt_registry_cannot_produce_document_throughput(tmp_path: Path, ranges: dict) -> None:
    registry = tmp_path / "registry.json"
    registry.write_text(json.dumps({"next_id": 5, "batch_registry": ranges}))
    with pytest.raises((TypeError, ValueError)):
        count_registry_documents(str(registry))


@pytest.mark.parametrize("output_filetype", ["jsonl", "parquet"])
@pytest.mark.parametrize("texts", [["123", "é", "🙂"], []])
def test_post_run_measurement_reads_exact_groups_and_keeps_original_tasks(
    tmp_path: Path, output_filetype: str, texts: list[str]
) -> None:
    import pyarrow.parquet as pq
    from text_metrics import measure_written_text

    from tests.benchmarking.scripts.test_modifier_benchmark import SerialExecutor

    source = tmp_path / "selected.jsonl"
    source.write_text("".join(json.dumps({"body": text}) + "\n" for text in ["123", "é", "🙂"]))
    (tmp_path / "unselected.jsonl").write_text('{"body": null}\n')
    output = tmp_path / ("output." + output_filetype)
    if output_filetype == "parquet":
        pq.write_table(pa.table({"body": pa.array(texts, type=pa.string())}), output)
    else:
        output.write_text("".join(json.dumps({"body": text}) + "\n" for text in texts))
    task = FileGroupTask(dataset_name="test", data=[str(output)], _metadata={"source_files": [str(source)]})
    before = pickle.dumps(task)
    metrics = measure_written_text([task], SerialExecutor(), JsonlReaderStage(), output_filetype, text_field="body")
    assert metrics == {
        "num_input_documents": 3,
        "num_output_documents": len(texts),
        "input_text_bytes": 9,
        "output_text_bytes": sum(len(text.encode("utf-8")) for text in texts),
        "text_measurement_time_s": metrics["text_measurement_time_s"],
    }
    assert metrics["text_measurement_time_s"] >= 0
    assert pickle.dumps(task) == before


def test_post_run_measurement_rejects_ambiguous_source_groups() -> None:
    from text_metrics import measure_written_text

    tasks = [
        FileGroupTask(dataset_name="test", data=["output"], _metadata={"source_files": ["input"]}) for _ in range(2)
    ]
    with pytest.raises(ValueError, match="disjoint"):
        measure_written_text(tasks, object(), JsonlReaderStage(), "parquet")
