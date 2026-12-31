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

"""Tests for model content and interleaved row projection."""

import io
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from nemo_curator.stages.interleaved.io import InterleavedParquetWriterStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse._image_transport import image_to_bytes
from nemo_curator.stages.interleaved.pdf.nemotron_parse.executor import PDFPageExecutor
from nemo_curator.stages.interleaved.pdf.nemotron_parse.postprocess import (
    NemotronParsePostprocessStage,
    build_interleaved_rows,
    crop_to_bbox,
)
from nemo_curator.stages.interleaved.stages import BaseInterleavedFilterStage
from nemo_curator.tasks import FileGroupTask, InterleavedBatch
from nemo_curator.tasks.utils import TaskPerfUtils
from nemo_curator.utils.performance_utils import StagePerfStats
from tests.stages.interleaved.pdf.nemotron_parse.utils import (
    page_output_stages,
    parsed_pages,
    partition,
    pdf,
    projected_ranges,
    warn_writer,
)

TOKEN_LIMIT_ERROR = json.dumps({"stage": "fullpage", "type": "GenerationError", "message": "cut off"})


def text_document(*contents: str) -> str:
    blocks = [{"class": "Text", "bbox": [0.1, 0.1, 0.9, 0.9], "content": text} for text in contents]
    return json.dumps({"blocks": blocks})


def page_batch(sample_id: str, pages: list[dict], *, parse_mode: str = "single") -> InterleavedBatch:
    rows = [{"sample_id": sample_id, "url": "source", "pdf_name": f"{sample_id}.pdf", **page} for page in pages]
    return InterleavedBatch(dataset_name="test", data=pa.Table.from_pylist(rows), _metadata={"parse_mode": parse_mode})


def parsed_page(page: int | None, image: bytes | None, document: str | None, error: str | None = None) -> dict:
    return {"page_number": page, "binary_content": image, "parse_document": document, "materialize_error": error}


def test_landscape_picture_crops_original_content_not_center_padding():
    package = pytest.importorskip("nemotron_parse.inference")
    image = Image.new("RGB", (2200, 1700), "red")
    image.paste("blue", (220, 170, 1980, 1530))
    raw = "<x_0.1><y_0.1><x_0.9><y_0.9><class_Picture>"
    parser = package.DocumentParser(backend=lambda *_a, **_k: {"raw_out": raw, "finish_reason": "stop"})
    document = parser.parse(image)
    assert document["blocks"][0]["bbox_pixels"] == [220, 170, 1980, 1530]
    batch = page_batch("wide", [parsed_page(4, image_to_bytes(image), json.dumps(document))])
    metadata, row = NemotronParsePostprocessStage().process(batch).to_pyarrow().to_pylist()
    assert (metadata["position"], json.loads(metadata["text_content"])["num_pages"]) == (-1, 1)
    with Image.open(io.BytesIO(row["binary_content"])) as crop:
        assert crop.size == (1760, 1360)
        assert crop.getextrema() == ((0, 0), (0, 0), (255, 255))
    assert row["page_number"] == 4


@pytest.mark.parametrize("parse_mode", ["single", "double", "triple"])
@pytest.mark.parametrize("failed_page", [None, 0, 2])
def test_served_selected_pages_keep_pdf_reading_order_and_failures(
    tmp_path: Path, parse_mode: str, failed_page: int | None
):
    image = image_to_bytes(Image.new("RGB", (220, 170), "red"))
    batch = page_batch(
        "selected",
        [
            parsed_page(
                page,
                image,
                text_document(f"page {page}, block 0", f"page {page}, block 1"),
                TOKEN_LIMIT_ERROR if page == failed_page else None,
            )
            for page in (2, 0)
        ],
        parse_mode=parse_mode,
    )
    original = batch.to_pyarrow()
    projected = NemotronParsePostprocessStage().process(batch)
    files = warn_writer(tmp_path).process(projected).data
    metadata, *rows = pq.read_table(files).to_pylist()
    expected_pages = [page for page in (0, 2) for _ in range(1 if page == failed_page else 2)]
    assert [row["page_number"] for row in rows] == expected_pages
    assert [json.loads(row["source_ref"])["page"] for row in rows] == expected_pages
    assert [row["position"] for row in rows] == list(range(len(rows)))
    assert [row["text_content"] for row in rows if not row["materialize_error"]] == [
        f"page {page}, block {block}" for page in (0, 2) if page != failed_page for block in (0, 1)
    ]
    assert [row["materialize_error"] for row in rows if row["materialize_error"]] == (
        [] if failed_page is None else [TOKEN_LIMIT_ERROR]
    )
    assert json.loads(metadata["text_content"])["num_pages"] == 2
    assert batch.to_pyarrow().equals(original)


def test_error_row_roundtrip_uses_writer_warn_policy(tmp_path: Path):
    page = {**parsed_page(5, None, None, TOKEN_LIMIT_ERROR), "position": 5, "modality": "page_image"}
    batch = page_batch("failed", [page])
    projected = NemotronParsePostprocessStage().process(batch)
    assert BaseInterleavedFilterStage._basic_row_validity_mask(projected.to_pandas()).all()
    strict = InterleavedParquetWriterStage(path=str(tmp_path / "strict"), materialize_on_write=False)
    with pytest.raises(RuntimeError, match="Materialization failed"):
        strict.process(projected)
    warn_writer(tmp_path / "warn").process(projected)
    files = list((tmp_path / "warn").glob("*.parquet"))
    assert len(files) == 1
    metadata, failed = pq.read_table(files[0]).to_pylist()
    assert (metadata["position"], metadata["materialize_error"]) == (-1, None)
    assert (failed["position"], failed["modality"], failed["page_number"]) == (0, "text", 5)
    assert failed["materialize_error"] == TOKEN_LIMIT_ERROR


def test_outputs_with_and_without_errors_read_back_together(tmp_path: Path):
    from nemo_curator.stages.interleaved.io.readers.parquet import InterleavedParquetReaderStage

    pages = {
        "parsed": parsed_page(0, image_to_bytes(Image.new("RGB", (220, 170))), text_document("Hello")),
        "failed": parsed_page(0, None, None, TOKEN_LIMIT_ERROR),
        "unopened": parsed_page(None, None, None, TOKEN_LIMIT_ERROR),
    }
    writer = warn_writer(tmp_path)
    files = []
    for sample_id, page in pages.items():
        batch = page_batch(sample_id, [page])
        files.extend(writer.process(NemotronParsePostprocessStage().process(batch)).data)
    read = InterleavedParquetReaderStage().process(FileGroupTask(dataset_name="test", data=files))
    rows = read.to_pyarrow().to_pylist()
    errors = {row["sample_id"]: row["materialize_error"] for row in rows if row["materialize_error"]}
    assert errors == {"failed": TOKEN_LIMIT_ERROR, "unopened": TOKEN_LIMIT_ERROR}
    assert any(row["sample_id"] == "parsed" and row["text_content"] == "Hello" for row in rows)


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "wrong", "wrong_document"])
def test_postprocessing_verifies_actual_physical_identity(tmp_path: Path, mutation: str):
    _, (source,) = partition(tmp_path, [pdf("a.pdf", 3)])
    batch = parsed_pages(source, lambda _page: {})
    rows = batch.data.drop(["url"]).to_pylist()
    if mutation == "missing":
        rows.pop()
    elif mutation == "duplicate":
        rows[-1] = rows[0]
    elif mutation == "wrong":
        rows[-1]["page_number"] = 99
    else:
        rows[-1]["document_id"] = "another-document"
    batch.data = pa.Table.from_pylist(rows)
    with pytest.raises(ValueError, match=r"Missing|physical"):
        NemotronParsePostprocessStage().process(batch)


def test_fanout_does_not_repeat_other_documents_metadata(tmp_path: Path):
    _, output = projected_ranges(tmp_path, [pdf(f"{i}.pdf") for i in range(4)])
    for task in output:
        assert "pdf_page_chunks" not in task._metadata
        assert task._metadata["source_files"] == [task._metadata["pdf_chunk"]["source_locator"]]


@pytest.mark.usefixtures("shared_ray_client")
def test_page_fanout_metrics_survive_real_ray_regrouping(tmp_path: Path):
    entries = [pdf(f"short-{index}.pdf", 2) for index in range(8)]
    manifest, tasks = partition(tmp_path, [*entries, pdf("long.pdf", 40)], size=16)
    source_stats = StagePerfStats("source", process_time=0.25)
    initial = []
    image = image_to_bytes(Image.new("RGB", (20, 20)))
    document = text_document("text")

    def content(page: int) -> dict:
        if page == 0:
            return parsed_page(page, image, None, json.dumps({"message": "retained failure"}))
        return parsed_page(page, image, document)

    for task in tasks:
        batch = parsed_pages(task, content)
        pages = batch.data.num_rows
        valid = batch.data["materialize_error"].null_count
        batch._stage_perf = [
            source_stats,
            StagePerfStats(
                "nemotron_parse_inference",
                process_time=1.0,
                num_items_processed=pages,
                custom_metrics={
                    "num_input_pages": float(pages),
                    "num_valid_pages": float(valid),
                    "num_error_pages": float(pages - valid),
                    "total_prompt_tokens": float(pages * 10),
                    "total_output_tokens": float(valid * 4),
                },
            ),
        ]
        initial.append(batch)
    results = PDFPageExecutor().execute(
        [NemotronParsePostprocessStage(), *page_output_stages(tmp_path, manifest, streaming_merge=False)],
        initial_tasks=initial,
    )
    assert len(results) == 9
    validation = results[0]._metadata["pdf_page_budget_validation"]
    assert validation["pages"] == 56
    assert validation["successful_pages"] == 47
    assert validation["failed_pages"] == 9
    metrics = TaskPerfUtils.aggregate_task_metrics(results)
    assert metrics["source_process_time_sum"] == 0.25
    assert metrics["nemotron_parse_inference_process_time_sum"] == 4.0
    for name, expected in {
        "num_input_pages": 56,
        "num_valid_pages": 47,
        "num_error_pages": 9,
        "total_prompt_tokens": 560,
        "total_output_tokens": 188,
    }.items():
        assert metrics[f"nemotron_parse_inference_custom.{name}_sum"] == expected
    stages = TaskPerfUtils.collect_stage_metrics(results)
    assert len(stages["nemotron_parse_postprocess"]["process_time"]) == len(initial)
    # InterleavedBatch.num_items counts unique documents, not page rows.
    assert stages["nemotron_parse_postprocess"]["num_items_processed"].sum() == sum(task.num_items for task in initial)
    assert (stages["nemotron_parse_postprocess"]["process_time"] > 0).all()


class TestCropToBbox:
    def test_none_bbox_returns_full_canvas(self):
        canvas = Image.new("RGB", (100, 100))
        result = crop_to_bbox(canvas, None, (100, 100))
        assert result is not None
        assert result.size == (100, 100)

    def test_valid_bbox_crops(self):
        canvas = Image.new("RGB", (100, 100), color="green")
        result = crop_to_bbox(canvas, [0.0, 0.0, 0.5, 0.5], (100, 100))
        assert result is not None
        assert result.size == (50, 50)

    def test_tiny_bbox_returns_none(self):
        canvas = Image.new("RGB", (100, 100))
        result = crop_to_bbox(canvas, [0.0, 0.0, 0.01, 0.01], (100, 100), min_crop_px=10)
        assert result is None


class TestBuildInterleavedRows:
    @staticmethod
    def one_page(blocks: list[dict]) -> list[dict]:
        with Image.new("RGB", (100, 100), color="white") as image:
            return build_interleaved_rows("s1", "http://example.com", "test.pdf", [image], [blocks])

    def test_basic_output(self):
        blocks = [{"class": "Text", "bbox": [0.0, 0.0, 1.0, 1.0], "content": "Hello"}]
        rows = self.one_page(blocks)
        assert len(rows) >= 2
        assert rows[0]["modality"] == "metadata"
        assert rows[0]["sample_id"] == "s1"
        text_rows = [r for r in rows if r["modality"] == "text"]
        assert len(text_rows) == 1
        assert text_rows[0]["text_content"] == "Hello"

    def test_empty_pages(self):
        rows = build_interleaved_rows("s1", "http://example.com", "test.pdf", [], [])
        assert len(rows) == 1
        assert rows[0]["modality"] == "metadata"

    def test_table_element(self):
        blocks = [{"class": "Table", "bbox": [0.0, 0.0, 1.0, 1.0], "content": "<table><tr><td>A</td></tr></table>"}]
        rows = self.one_page(blocks)
        assert rows[1]["modality"] == "table"
        assert rows[1]["content_type"] == "text/html"
        assert rows[1]["text_content"] == blocks[0]["content"]

    def test_picture_and_caption_keep_reading_order(self):
        blocks = [
            {"class": "Text", "bbox": [0.0, 0.0, 1.0, 0.1], "content": "Intro"},
            {"class": "Picture", "bbox": [0.1, 0.2, 0.9, 0.5], "content": ""},
            {"class": "Caption", "bbox": [0.1, 0.55, 0.9, 0.6], "content": "Fig. 1"},
        ]
        rows = self.one_page(blocks)
        assert [row["modality"] for row in rows] == ["metadata", "text", "image", "text"]
        assert rows[1]["text_content"] == "Intro"
        assert rows[2]["binary_content"]
        assert rows[3]["text_content"] == "Fig. 1"
