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

"""Tests for Nemotron-Parse pipeline stages (CPU-only, no GPU required)."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
import zipfile
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

import pyarrow as pa
import pytest
from PIL import Image

from nemo_curator.backends.utils import RayStageSpecKeys
from nemo_curator.stages.interleaved.pdf.nemotron_parse.composite import NemotronParsePDFReader
from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import NemotronParseHTTPClientStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.partitioning import PDFPartitioningStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.postprocess import NemotronParsePostprocessStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.preprocess import PDFPreprocessStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.reassembly import PDFDocumentMergeStage
from nemo_curator.tasks import EmptyTask, FileGroupTask, InterleavedBatch

if TYPE_CHECKING:
    from pathlib import Path


def _empty_task() -> EmptyTask:
    return EmptyTask(dataset_name="test", data=None)


class TestPDFPartitioningStage:
    def test_worker_defaults(self, tmp_path: Path):
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text(json.dumps({"file_name": "a.pdf"}) + "\n")

        stage = PDFPartitioningStage(manifest_path=str(manifest))

        assert stage.ray_stage_spec()[RayStageSpecKeys.IS_FANOUT_STAGE] is True
        assert stage.num_workers() == 1
        assert stage.xenna_stage_spec() == {}

    def test_simple_manifest(self, tmp_path: Path):
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text(
            json.dumps({"file_name": "a.pdf", "url": "http://a"})
            + "\n"
            + json.dumps({"file_name": "b.pdf", "url": "http://b"})
            + "\n"
        )

        stage = PDFPartitioningStage(
            manifest_path=str(manifest),
            pdfs_per_task=2,
        )
        tasks = stage.process(_empty_task())
        assert len(tasks) == 1
        assert len(tasks[0].data) == 2

    def test_cc_main_manifest_format(self, tmp_path: Path):
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text(json.dumps({"cc_pdf_file_names": ["001.pdf", "002.pdf"], "url": "http://x"}) + "\n")

        stage = PDFPartitioningStage(
            manifest_path=str(manifest),
            pdfs_per_task=5,
        )
        tasks = stage.process(_empty_task())
        assert len(tasks) == 1
        entries = [json.loads(e) for e in tasks[0].data]
        assert len(entries) == 2
        assert entries[0]["file_name"] == "001.pdf"

    def test_max_pdfs_limit(self, tmp_path: Path):
        manifest = tmp_path / "manifest.jsonl"
        lines = [json.dumps({"file_name": f"{i}.pdf"}) for i in range(20)]
        manifest.write_text("\n".join(lines) + "\n")

        stage = PDFPartitioningStage(
            manifest_path=str(manifest),
            pdfs_per_task=5,
            max_pdfs=7,
        )
        tasks = stage.process(_empty_task())
        total_pdfs = sum(len(t.data) for t in tasks)
        assert total_pdfs == 7

    def test_multiple_tasks(self, tmp_path: Path):
        manifest = tmp_path / "manifest.jsonl"
        lines = [json.dumps({"file_name": f"{i}.pdf"}) for i in range(5)]
        manifest.write_text("\n".join(lines) + "\n")

        stage = PDFPartitioningStage(
            manifest_path=str(manifest),
            pdfs_per_task=2,
        )
        tasks = stage.process(_empty_task())
        assert len(tasks) == 3
        assert len(tasks[0].data) == 2
        assert len(tasks[2].data) == 1

    def test_extra_fields_preserved_in_single_file_entry(self, tmp_path: Path):
        """Extra fields like jsonl_file and byte_offset must be forwarded downstream."""
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text(
            json.dumps({"file_name": "a.pdf", "url": "http://a", "jsonl_file": "x.jsonl", "byte_offset": 42}) + "\n"
        )
        stage = PDFPartitioningStage(manifest_path=str(manifest), pdfs_per_task=5)
        tasks = stage.process(_empty_task())
        assert len(tasks) == 1
        entry = json.loads(tasks[0].data[0])
        assert entry["jsonl_file"] == "x.jsonl"
        assert entry["byte_offset"] == 42

    def test_unrecognized_line_is_skipped(self, tmp_path: Path):
        """Lines without file_name or cc_pdf_file_names should be skipped with a warning."""
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text(json.dumps({"unknown_key": "value"}) + "\n" + json.dumps({"file_name": "b.pdf"}) + "\n")
        stage = PDFPartitioningStage(manifest_path=str(manifest), pdfs_per_task=5)
        tasks = stage.process(_empty_task())
        total = sum(len(t.data) for t in tasks)
        assert total == 1
        assert json.loads(tasks[0].data[0])["file_name"] == "b.pdf"

    def test_duplicate_filenames_deduplicated(self, tmp_path: Path):
        """dict.fromkeys deduplication should collapse repeated filenames."""
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text(json.dumps({"cc_pdf_file_names": ["a.pdf", "a.pdf", "b.pdf"], "url": "http://x"}) + "\n")
        stage = PDFPartitioningStage(manifest_path=str(manifest), pdfs_per_task=5)
        tasks = stage.process(_empty_task())
        entries = [json.loads(e) for e in tasks[0].data]
        assert len(entries) == 2
        assert entries[0]["file_name"] == "a.pdf"
        assert entries[1]["file_name"] == "b.pdf"

    def test_blank_lines_ignored(self, tmp_path: Path):
        """Blank lines in the manifest should be silently skipped."""
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text("\n" + json.dumps({"file_name": "a.pdf"}) + "\n\n")
        stage = PDFPartitioningStage(manifest_path=str(manifest), pdfs_per_task=5)
        tasks = stage.process(_empty_task())
        assert sum(len(t.data) for t in tasks) == 1

    def test_pages_per_task_packs_consecutive_ranges(self, tmp_path: Path):
        manifest = tmp_path / "manifest.jsonl"
        counts = {"a.pdf": 5, "b.pdf": 2, "c.pdf": 4}
        manifest.write_text("".join(json.dumps({"file_name": n, "num_pages": c}) + "\n" for n, c in counts.items()))

        tasks = PDFPartitioningStage(manifest_path=str(manifest), pages_per_task=3, max_pages=4).process(_empty_task())

        ranges = [
            [(e["file_name"], e["page_start"], e["page_stop"], e["selected_pages"]) for e in map(json.loads, t.data)]
            for t in tasks
        ]
        assert ranges == [
            [("a.pdf", 0, 3, 4)],
            [("a.pdf", 3, 4, 4), ("b.pdf", 0, 2, 2)],
            [("c.pdf", 0, 3, 4)],
            [("c.pdf", 3, 4, 4)],
        ]
        assert [t._metadata["partition_index"] for t in tasks] == [0, 1, 2, 3]
        assert all(t._metadata["source_files"] == t.data for t in tasks)

    @pytest.mark.parametrize("count", [None, 0, "3", 2.0])
    def test_pages_per_task_requires_positive_counts(self, tmp_path: Path, count: object):
        manifest = tmp_path / "manifest.jsonl"
        entry = {"file_name": "a.pdf"} if count is None else {"file_name": "a.pdf", "num_pages": count}
        manifest.write_text(json.dumps(entry) + "\n")

        with pytest.raises(ValueError, match=r"num_pages for a\.pdf"):
            PDFPartitioningStage(manifest_path=str(manifest), pages_per_task=3).process(_empty_task())

    def test_pages_per_task_must_be_positive(self):
        with pytest.raises(ValueError, match="pages_per_task"):
            PDFPartitioningStage(manifest_path="manifest.jsonl", pages_per_task=0)


def _has_pypdfium2() -> bool:
    try:
        import pypdfium2  # noqa: F401
    except ImportError:
        return False
    else:
        return True


@pytest.mark.skipif(not _has_pypdfium2(), reason="pypdfium2 not installed")
class TestPDFPreprocessStage:
    @staticmethod
    def _make_minimal_pdf() -> bytes:
        import pypdfium2 as pdfium

        doc = pdfium.PdfDocument.new()
        doc.new_page(width=100, height=100)
        buf = io.BytesIO()
        doc.save(buf)
        doc.close()
        return buf.getvalue()

    def test_pdf_dir_mode(self, tmp_path: Path):
        pdf_dir = tmp_path / "pdfs"
        pdf_dir.mkdir()
        (pdf_dir / "test.pdf").write_bytes(self._make_minimal_pdf())

        entry = json.dumps({"file_name": "test.pdf", "url": "http://test"})
        task = FileGroupTask(
            dataset_name="test",
            data=[entry],
        )

        stage = PDFPreprocessStage(pdf_dir=str(pdf_dir))
        result = stage.process(task)
        assert result is not None
        result_df = result.to_pandas()
        assert len(result_df) == 1
        assert result_df["sample_id"].iloc[0] == "test"
        assert result_df["modality"].iloc[0] == "page_image"
        assert len(result_df["binary_content"].iloc[0]) > 0

    def test_max_size_bounds_the_rendered_page(self, tmp_path: Path):
        (tmp_path / "test.pdf").write_bytes(self._make_minimal_pdf())
        task = FileGroupTask(dataset_name="test", data=[json.dumps({"file_name": "test.pdf"})])

        result = PDFPreprocessStage(pdf_dir=str(tmp_path), max_size=(50, 80)).process(task)

        page_png = result.to_pandas()["binary_content"].iloc[0]
        assert Image.open(io.BytesIO(page_png)).size == (50, 50)

    def test_missing_pdf_returns_none(self, tmp_path: Path):
        pdf_dir = tmp_path / "empty"
        pdf_dir.mkdir()

        entry = json.dumps({"file_name": "missing.pdf"})
        task = FileGroupTask(
            dataset_name="test",
            data=[entry],
        )

        stage = PDFPreprocessStage(pdf_dir=str(pdf_dir))
        result = stage.process(task)
        assert result is None

    def test_zip_mode(self, tmp_path: Path):
        """PDFs extracted from CC-MAIN zip archives."""
        zip_dir = tmp_path / "0000-0999"
        zip_dir.mkdir(parents=True)
        pdf_bytes = self._make_minimal_pdf()
        with zipfile.ZipFile(zip_dir / "0001.zip", "w") as zf:
            zf.writestr("0001234.pdf", pdf_bytes)

        entry = json.dumps({"file_name": "0001234.pdf", "url": "http://test"})
        task = FileGroupTask(dataset_name="test", data=[entry])
        stage = PDFPreprocessStage(zip_base_dir=str(tmp_path))
        result = stage.process(task)
        assert result is not None
        assert len(result.to_pandas()) >= 1

    def test_jsonl_mode_with_byte_offset(self, tmp_path: Path):
        """PDFs decoded from base64 JSONL (GitHub-style) using byte_offset fast path."""
        pdf_bytes = self._make_minimal_pdf()
        content = base64.b64encode(pdf_bytes).decode()
        line = json.dumps({"content": content}) + "\n"

        jsonl_dir = tmp_path / "jsonl"
        jsonl_dir.mkdir()
        (jsonl_dir / "data.jsonl").write_bytes(line.encode())

        entry = json.dumps(
            {"file_name": "test.pdf", "url": "http://test", "jsonl_file": "data.jsonl", "byte_offset": 0}
        )
        task = FileGroupTask(dataset_name="test", data=[entry])
        stage = PDFPreprocessStage(jsonl_base_dir=str(jsonl_dir))
        result = stage.process(task)
        assert result is not None
        assert len(result.to_pandas()) >= 1

    def test_jsonl_mode_with_line_idx(self, tmp_path: Path):
        """PDFs decoded from base64 JSONL using legacy line_idx fallback path."""
        pdf_bytes = self._make_minimal_pdf()
        content = base64.b64encode(pdf_bytes).decode()
        # Two lines; target is line 1
        line0 = json.dumps({"content": base64.b64encode(b"other").decode()}) + "\n"
        line1 = json.dumps({"content": content}) + "\n"

        jsonl_dir = tmp_path / "jsonl"
        jsonl_dir.mkdir()
        (jsonl_dir / "data.jsonl").write_bytes((line0 + line1).encode())

        # No byte_offset → falls back to line_idx scan
        entry = json.dumps({"file_name": "test.pdf", "url": "http://test", "jsonl_file": "data.jsonl", "line_idx": 1})
        task = FileGroupTask(dataset_name="test", data=[entry])
        stage = PDFPreprocessStage(jsonl_base_dir=str(jsonl_dir))
        result = stage.process(task)
        assert result is not None

    def test_no_mode_raises_value_error(self):
        """When no source mode is configured, process() should raise ValueError."""
        entry = json.dumps({"file_name": "test.pdf"})
        task = FileGroupTask(dataset_name="test", data=[entry])
        stage = PDFPreprocessStage()
        with pytest.raises(ValueError, match="One of"):
            stage.process(task)


class TestNemotronParsePostprocessStage:
    @staticmethod
    def _page_task(raw_output: str) -> InterleavedBatch:
        buf = io.BytesIO()
        Image.new("RGB", (100, 100), color="white").save(buf, format="PNG")
        page = {
            "sample_id": "s1",
            "position": 0,
            "modality": "page_image",
            "content_type": "image/png",
            "text_content": raw_output,
            "binary_content": buf.getvalue(),
            "source_ref": None,
            "url": "http://test",
            "pdf_name": "test.pdf",
        }
        return InterleavedBatch(dataset_name="test", data=pa.Table.from_pylist([page]))

    def test_postprocess_basic(self, parse_blocks: list[dict]):
        parse_blocks.append({"class": "Text", "bbox": [0.0, 0.0, 1.0, 1.0], "content": "Hello"})

        out_df = NemotronParsePostprocessStage().process(self._page_task("raw")).to_pandas()

        assert out_df.iloc[0]["modality"] == "metadata"
        text_rows = out_df[out_df["modality"] == "text"]
        assert len(text_rows) == 1
        assert text_rows.iloc[0]["text_content"] == "Hello"

    def test_empty_model_output_keeps_the_metadata_row(self, parse_blocks: list[dict]):
        out_df = NemotronParsePostprocessStage().process(self._page_task("")).to_pandas()

        assert out_df["modality"].tolist() == ["metadata"]


class TestNemotronParsePDFReader:
    def test_stages_get_the_reader_settings(self) -> None:
        reader = NemotronParsePDFReader(
            manifest_path="manifest.jsonl",
            pdf_dir="/pdfs",
            inference_server_endpoint="http://localhost:8000/v1",
            inference_server_client_num_workers=8,
            inference_server_concurrent_tasks=4,
            max_page_size=(1024, 1024),
            track_pages=True,
            verify_blank_pages=True,
            recover_partial_pages=True,
        )

        _, preprocess, inference, _ = reader.decompose()

        assert preprocess.max_size == (1024, 1024)
        assert (preprocess.track_pages, preprocess.verify_blank_pages) == (True, True)
        assert inference.recover_partial_pages
        assert inference.endpoint == "http://localhost:8000/v1"
        assert inference.num_workers() == 8
        assert inference.ray_stage_spec() == {"is_actor_stage": True, "actor_concurrency": 4}

    def test_requires_an_endpoint(self) -> None:
        with pytest.raises(ValueError, match="inference_server_endpoint"):
            NemotronParsePDFReader(manifest_path="manifest.jsonl", pdf_dir="/pdfs")

    @pytest.mark.parametrize(
        ("flag", "value"), [("verify_blank_pages", True), ("recover_partial_pages", True), ("pages_per_task", 64)]
    )
    def test_page_options_require_tracking(self, flag: str, value: object) -> None:
        with pytest.raises(ValueError, match=r"requires? track_pages"):
            NemotronParsePDFReader(
                manifest_path="manifest.jsonl",
                pdf_dir="/pdfs",
                inference_server_endpoint="http://localhost:8000/v1",
                **{flag: value},
            )

    def test_pages_per_task_reassembles_each_pdf(self) -> None:
        reader = NemotronParsePDFReader(
            manifest_path="manifest.jsonl",
            pdf_dir="/pdfs",
            inference_server_endpoint="http://localhost:8000/v1",
            max_pages=100,
            track_pages=True,
            pages_per_task=64,
        )

        partitioner, *_, merge = reader.decompose()

        assert (partitioner.pages_per_task, partitioner.max_pages) == (64, 100)
        assert isinstance(merge, PDFDocumentMergeStage)
        assert merge.num_workers() == 1


class TestNemotronParseHTTPClientStage:
    def test_sampling_params_override_defaults(self) -> None:
        config = NemotronParseHTTPClientStage(
            endpoint="http://localhost:8000/v1",
            sampling_params={"temperature": 0.0, "repetition_detection": {"min_count": 200}},
        )._generation_config

        assert config.temperature == 0.0
        assert config.extra_kwargs["extra_body"]["repetition_detection"] == {"min_count": 200}

    def test_rejects_non_positive_inference_batch_size(self) -> None:
        with pytest.raises(ValueError, match="inference_batch_size must be at least 1"):
            NemotronParseHTTPClientStage(
                endpoint="http://localhost:8000/v1",
                model_name="nemotron-parse",
                inference_batch_size=0,
            )

    @pytest.mark.parametrize("limit", [0, -1, True, 1.5])
    def test_rejects_invalid_concurrent_tasks(self, limit: object) -> None:
        with pytest.raises(ValueError, match="concurrent_tasks must be a positive integer"):
            NemotronParseHTTPClientStage(endpoint="http://localhost:8000/v1", concurrent_tasks=limit)

    def test_query_pages_runs_up_to_inference_batch_size_concurrently(self) -> None:
        active_requests = 0
        max_active_requests = 0
        two_requests_started = asyncio.Event()

        async def create_response(**create_kwargs: object) -> SimpleNamespace:
            nonlocal active_requests, max_active_requests
            active_requests += 1
            max_active_requests = max(max_active_requests, active_requests)
            if active_requests == 2:
                two_requests_started.set()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(two_requests_started.wait(), timeout=0.05)

            messages = create_kwargs["messages"]
            image_url = messages[0]["content"][1]["image_url"]["url"]  # type: ignore[index]
            page_text = base64.b64decode(image_url.split(",", 1)[1]).decode()
            active_requests -= 1
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=page_text), finish_reason="stop")],
                usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
            )

        sdk_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create_response)),
            close=AsyncMock(),
        )
        stage = NemotronParseHTTPClientStage(
            endpoint="http://localhost:8000/v1",
            model_name="nemotron-parse",
        )
        stage.inference_batch_size = 2

        with patch("nemo_curator.models.client.openai_client.AsyncOpenAI", return_value=sdk_client):
            results = asyncio.run(stage._query_pages([(f"page-{index}".encode(), "image/png") for index in range(3)]))

        assert max_active_requests == 2
        assert [result.text for result in results] == ["page-0", "page-1", "page-2"]

    def test_terminal_request_failure_raises(self) -> None:
        stage = NemotronParseHTTPClientStage(
            endpoint="http://localhost:8000/v1",
            model_name="nemotron-parse",
        )
        client = SimpleNamespace(query_model_response=AsyncMock(side_effect=RuntimeError("request failed")))

        with pytest.raises(RuntimeError, match="request failed"):
            asyncio.run(stage._query_page(client, b"png-bytes", "image/png"))

    def test_process_records_usage_and_drops_incomplete_pages(self) -> None:
        pages = [
            {
                "sample_id": "s1",
                "position": i,
                "content_type": "image/png",
                "text_content": None,
                "binary_content": b"p",
            }
            for i in range(2)
        ]
        task = InterleavedBatch(dataset_name="test", data=pa.Table.from_pylist(pages))
        responses = [
            SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=reason)],
                usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
            )
            for text, reason in [("looped looped looped", "length"), ("parsed page", "stop")]
        ]
        stage = NemotronParseHTTPClientStage(endpoint="http://localhost:8000/v1")
        stage.inference_batch_size = 1  # one request at a time keeps the responses in page order

        with patch(
            "nemo_curator.stages.interleaved.pdf.nemotron_parse.inference.AsyncOpenAIClient.query_model_response",
            new_callable=AsyncMock,
            side_effect=responses,
        ):
            result = stage.process(task)

        assert result.to_pandas()["text_content"].tolist() == ["", "parsed page"]
        assert stage._custom_metrics["num_incomplete_outputs"] == 1.0
        assert stage._custom_metrics["total_prompt_tokens"] == 2.0
        assert stage._custom_metrics["total_output_tokens"] == 2.0
