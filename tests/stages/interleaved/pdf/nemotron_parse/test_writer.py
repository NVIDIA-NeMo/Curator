# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nemo_curator.stages.file_partitioning import FilePartitioningStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.reassembly import PDFDocumentMergeStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.schema import PAGE_OUTPUT_SCHEMA
from nemo_curator.stages.interleaved.pdf.nemotron_parse.writer import PDFMergeAndWriteStage, PDFPageParquetWriter
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import EmptyTask, InterleavedBatch
from tests.stages.interleaved.pdf.nemotron_parse._page_budget_helpers import pdf, projected_ranges, stage_lifecycle


@pytest.fixture
def document(tmp_path: Path) -> InterleavedBatch:
    _, ranges = projected_ranges(tmp_path, [pdf("published.pdf", 2)])
    (document,) = PDFDocumentMergeStage().process_batch(ranges)
    return document


def test_streamed_files_match_grouped_outputs_and_keep_component_metrics(tmp_path: Path):
    manifest, (a1, a2, b1) = projected_ranges(tmp_path, [pdf("a.pdf", 2), pdf("b.pdf")], 1, failed={1})
    writer = PDFPageParquetWriter(str(tmp_path / "streamed"))
    merger = PDFDocumentMergeStage(manifest_path=str(manifest))
    sink = PDFMergeAndWriteStage(merger, writer)
    a1.task_id, a2.task_id, b1.task_id = "a1", "a2", "b1"
    with stage_lifecycle(sink, setup=True):
        assert sink.process_batch([a2]) == []
        assert list((tmp_path / "streamed").iterdir()) == []
        (b_file,) = sink.process_batch([b1])
        (a_file,) = sink.process_batch([a1])
    assert (a_file.task_id, b_file.task_id) == ("a1_0_0", "b1_0_0")

    separate_writer = PDFPageParquetWriter(str(tmp_path / "grouped"))
    for delivered, ranges in ((a_file, [a1, a2]), (b_file, [b1])):
        (expected,) = PDFDocumentMergeStage().process_batch(ranges)
        reference = Path(separate_writer.process(expected).data[0])
        path = Path(delivered.data[0])
        assert path.name == reference.name == f"{expected._metadata['output_file_id']}.parquet"
        assert path.read_bytes() == reference.read_bytes()
        assert pq.read_schema(path).equals(PAGE_OUTPUT_SCHEMA)
        assert delivered._metadata == {**expected._metadata, "format": "parquet"}
        stats = {stat.stage_name: stat.custom_metrics for stat in delivered._stage_perf}
        assert stats[merger.name]["merged_chunks"] == len(ranges)
        assert stats[merger.name]["merge_buffer_peak_bytes"] > 0
        assert stats[writer.name]["rows_out"] == expected.to_pyarrow().num_rows
        assert "parquet_write_s" in stats[writer.name]


@pytest.mark.parametrize(("prior", "complete"), [(False, False), (True, False), (True, True)])
def test_interrupted_publication_preserves_last_complete_document(
    tmp_path: Path, document: InterleavedBatch, monkeypatch: pytest.MonkeyPatch, *, prior: bool, complete: bool
):
    directory = tmp_path / "output"
    writer = PDFPageParquetWriter(str(directory))
    original = writer.write_data
    prior_files = writer.process(document).data if prior else []

    def interrupt(document: InterleavedBatch, path: str) -> None:
        if complete:
            original(document, path)
        else:
            Path(path).write_bytes(b"truncated")
        msg = "interrupted publication"
        raise OSError(msg)

    with monkeypatch.context() as patch:
        patch.setattr(writer, "write_data", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            writer.process(document)
    (temporary,) = directory.glob(".*.parquet.partial")
    assert temporary.exists()
    partitioner = FilePartitioningStage(file_paths=str(directory), file_extensions=[".parquet"])
    assert [path for group in partitioner.process(EmptyTask()) for path in group.data] == prior_files
    if prior:
        assert pq.read_table(directory).to_pylist() == document.to_pyarrow().to_pylist()
    document.task_id = "retried-fan-in"
    (path,) = writer.process(document).data
    assert list(directory.glob("*.parquet")) == [Path(path)]
    assert pq.read_table(path).to_pylist() == document.to_pyarrow().to_pylist()
    with pytest.raises(FileExistsError):
        PDFPageParquetWriter(str(directory))


def test_concurrent_replacements_publish_one_whole_document(
    tmp_path: Path, document: InterleavedBatch, monkeypatch: pytest.MonkeyPatch
):
    writer = PDFPageParquetWriter(str(tmp_path / "outputs"))
    original = writer.write_data
    barrier = Barrier(2)

    def wait_to_publish(task: InterleavedBatch, path: str) -> None:
        original(task, path)
        barrier.wait(timeout=10)

    monkeypatch.setattr(writer, "write_data", wait_to_publish)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(writer.process, [document, document])
    assert first.data == second.data
    assert list((tmp_path / "outputs").iterdir()) == [Path(first.data[0])]
    assert pq.read_table(first.data[0]).to_pylist() == document.to_pyarrow().to_pylist()


@pytest.mark.parametrize("bad_id", [None, "invalid", "A" * 64, 42])
def test_file_names_require_versioned_document_identity(tmp_path: Path, document: InterleavedBatch, bad_id: object):
    writer = PDFPageParquetWriter(str(tmp_path / "out"))
    document._metadata["output_file_id"] = bad_id
    with pytest.raises(ValueError, match="output_file_id"):
        writer.process(document)


def test_pdf_writer_refuses_undeclared_columns(tmp_path: Path, document: InterleavedBatch):
    writer = PDFPageParquetWriter(str(tmp_path / "out"))
    table = document.to_pyarrow()
    document.data = table.append_column("customer_metadata", pa.nulls(table.num_rows))
    with pytest.raises(ValueError, match="customer_metadata"):
        writer.process(document)


def test_pdf_output_requires_a_local_filesystem():
    with pytest.raises(ValueError, match="local filesystem"):
        PDFPageParquetWriter("memory://outputs")


@pytest.mark.parametrize(
    ("child", "settings"),
    [
        ("writer", {"resources": Resources(cpus=3), "runtime_env": {"env_vars": {"WRITER_MODE": "test"}}}),
        ("writer", {"num_workers_per_node": 2}),
        ("writer", {"batch_size": 2}),
        ("writer", {"ray_stage_spec": {"ray_num_cpus": 0.5}}),
        ("merger", {"num_workers": 2}),
    ],
)
def test_combined_stage_refuses_child_worker_overrides(tmp_path: Path, child: str, settings: dict):
    merger = PDFDocumentMergeStage(manifest_path=str(tmp_path / "manifest"))
    writer = PDFPageParquetWriter(str(tmp_path / "out"))
    if child == "writer":
        writer = writer.with_(**settings)
    else:
        merger = merger.with_(**settings)
    with pytest.raises(ValueError, match="custom worker settings"):
        PDFMergeAndWriteStage(merger, writer)
