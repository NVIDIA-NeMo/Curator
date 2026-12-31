# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nemo_curator.backends.base import BaseStageAdapter
from nemo_curator.stages.file_partitioning import FilePartitioningStage
from nemo_curator.stages.interleaved.io.readers.parquet import InterleavedParquetReaderStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.reassembly import PDFDocumentMergeStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.validation import PAGE_OUTPUT_SCHEMA
from nemo_curator.stages.interleaved.pdf.nemotron_parse.writer import PDFPageParquetWriter
from nemo_curator.tasks import EmptyTask, FileGroupTask, InterleavedBatch
from tests.stages.interleaved.pdf.nemotron_parse.utils import pdf, projected_ranges, stage_lifecycle


@pytest.fixture
def document(tmp_path: Path) -> InterleavedBatch:
    _, ranges = projected_ranges(tmp_path, [pdf("published.pdf", 2)])
    (document,) = PDFDocumentMergeStage().process_batch(ranges)
    return document


def test_heterogeneous_document_files_can_be_read_together(tmp_path: Path):
    writer = PDFPageParquetWriter(str(tmp_path / "outputs"))
    paths, expected = [], []
    for name, kwargs in [
        ("ordinary", {}),
        ("text", {"text_only": {0}}),
        ("failed", {"failed": {0}}),
        ("empty", {"no_elements": {0}}),
    ]:
        _, ranges = projected_ranges(tmp_path, [pdf(f"{name}.pdf")], **kwargs)
        (document,) = PDFDocumentMergeStage().process_batch(ranges)
        expected.extend(document.data.to_pylist())
        paths.extend(writer.process(document).data)
    for path in paths:
        assert pq.read_schema(path).equals(PAGE_OUTPUT_SCHEMA, check_metadata=False)
    output = InterleavedParquetReaderStage().process(FileGroupTask(dataset_name="test", data=paths))
    assert output.data.to_pylist() == expected


def test_streamed_files_match_grouped_outputs_and_keep_component_metrics(tmp_path: Path):
    manifest, (a1, a2, b1) = projected_ranges(tmp_path, [pdf("a.pdf", 2), pdf("b.pdf")], 1, failed={1})
    writer = PDFPageParquetWriter(str(tmp_path / "streamed"))
    merger = PDFDocumentMergeStage(manifest_path=str(manifest))
    merge = BaseStageAdapter(merger)
    write = BaseStageAdapter(writer)
    a1.task_id, a2.task_id, b1.task_id = "a1", "a2", "b1"
    with stage_lifecycle(merger, setup=True):
        assert merge.process_batch([a2]) == []
        assert list((tmp_path / "streamed").iterdir()) == []
        (b_file,) = write.process_batch(merge.process_batch([b1]))
        (a_file,) = write.process_batch(merge.process_batch([a1]))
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
