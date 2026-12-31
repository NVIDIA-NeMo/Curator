# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reassembly of page-range tasks into one published sample per PDF."""

import json
from pathlib import Path

import pyarrow as pa
import pytest
from PIL import Image

from nemo_curator.stages.interleaved.io import InterleavedParquetWriterStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse import reassembly
from nemo_curator.stages.interleaved.pdf.nemotron_parse.postprocess import NemotronParsePostprocessStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.reassembly import PDFDocumentMergeStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.utils import image_to_bytes
from nemo_curator.stages.interleaved.pdf.nemotron_parse.validation import validate_page_outputs
from nemo_curator.tasks import InterleavedBatch
from nemo_curator.utils.performance_utils import StagePerfStats

_PNG = image_to_bytes(Image.new("RGB", (64, 64), "blue"))


@pytest.fixture(autouse=True)
def _blocks(parse_blocks: list[dict]) -> None:
    parse_blocks.append({"class": "Text", "bbox": [0.0, 0.0, 1.0, 1.0], "content": "Test"})
    parse_blocks.append({"class": "Picture", "bbox": [0.0, 0.0, 0.5, 0.5], "content": ""})


def _extracted(*ranges: tuple[str, int, int, int]) -> InterleavedBatch:
    """Postprocess a task holding ``(file_name, page_start, page_stop, selected_pages)`` ranges."""
    entries = [
        json.dumps({"file_name": n, "num_pages": t, "page_start": a, "page_stop": b, "selected_pages": t})
        for n, a, b, t in ranges
    ]
    rows = [
        {
            "sample_id": name.removesuffix(".pdf"),
            "pdf_name": name,
            "url": "",
            "position": number,
            "modality": "page_image",
            "binary_content": _PNG,
            "text_content": "raw",
            "source_ref": None,
            "materialize_error": None,
        }
        for name, start, stop, _ in ranges
        for number in range(start, stop)
    ]
    task = InterleavedBatch(
        dataset_name="test",
        data=pa.Table.from_pylist(rows),
        _metadata={"track_pages": True, "source_files": entries},
    )
    result = NemotronParsePostprocessStage().process(task)
    assert result is not None
    return result


def _document(table: pa.Table, name: str) -> list[dict]:
    return [row for row in table.to_pylist() if row["pdf_name"] == name]


@pytest.mark.parametrize("reverse", [False, True])
def test_split_pdf_matches_whole_document_extraction(tmp_path: Path, reverse: bool) -> None:
    """Ranges may finish in any order; the published PDF equals one whole-document task."""
    tasks = [_extracted(("a.pdf", 0, 2, 3), ("b.pdf", 0, 1, 1)), _extracted(("a.pdf", 2, 3, 3))]
    stage = PDFDocumentMergeStage()
    outputs = [out for task in (tasks[::-1] if reverse else tasks) if (out := stage.process(task)) is not None]

    published = pa.concat_tables([out.to_pyarrow() for out in outputs])
    assert _document(published, "a.pdf") == _extracted(("a.pdf", 0, 3, 3)).to_pyarrow().to_pylist()
    assert _document(published, "b.pdf") == _document(tasks[0].to_pyarrow(), "b.pdf")
    assert stage._held == {}

    writer = InterleavedParquetWriterStage(path=str(tmp_path), materialize_on_write=False)
    for out in outputs:
        writer.process(out)
    paths = [str(path) for path in tmp_path.glob("*.parquet")]
    assert validate_page_outputs({"a.pdf": 3, "b.pdf": 1}, paths) == {"populated": 4}


def test_inputs_that_complete_nothing_keep_their_metrics() -> None:
    first, second = _extracted(("a.pdf", 0, 2, 3)), _extracted(("a.pdf", 2, 3, 3))
    first._stage_perf, second._stage_perf = [StagePerfStats("first")], [StagePerfStats("second")]
    stage = PDFDocumentMergeStage()

    assert stage.process(first) is None
    out = stage.process(second)

    assert out is not None
    assert [stats.stage_name for stats in out._stage_perf] == ["first", "second"]


def test_duplicate_range_is_rejected() -> None:
    stage = PDFDocumentMergeStage()
    stage.process(_extracted(("a.pdf", 0, 2, 3)))
    with pytest.raises(ValueError, match="Duplicate page range"):
        stage.process(_extracted(("a.pdf", 0, 2, 3)))


def test_held_ranges_are_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(reassembly, "_MERGE_BUFFER_BYTES", 1024)
    with pytest.raises(MemoryError, match=r"a\.pdf"):
        PDFDocumentMergeStage().process(_extracted(("a.pdf", 0, 2, 3)))
