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

"""Retain rendering failures only for the opted-in served pipeline."""

import base64
import io
import json
import multiprocessing
import os
import queue
import signal
import threading
import time
import zipfile
from collections.abc import Callable
from functools import partial
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cloudpickle
import pyarrow as pa
import pytest
from PIL import Image

from nemo_curator.stages.interleaved.pdf.nemotron_parse import preprocess, utils
from nemo_curator.stages.interleaved.pdf.nemotron_parse._image_transport import (
    PNG_METADATA_KEY,
    has_png_batch_provenance,
    png_batch_provenance,
)
from nemo_curator.stages.interleaved.pdf.nemotron_parse._pdf_renderer import RenderCancelledError
from nemo_curator.stages.interleaved.pdf.nemotron_parse.page_budget import ExtractionConfigMismatchError
from nemo_curator.tasks import FileGroupTask
from tests.stages.interleaved.pdf.nemotron_parse.utils import blank_pdf, manifest_task, page_reader, partition


@pytest.fixture(scope="module")
def three_page_pdf() -> bytes:
    return blank_pdf([(220, 170)] * 3)


@pytest.fixture
def pdf_stage(tmp_path: Path, three_page_pdf: bytes) -> Callable:
    (tmp_path / "three.pdf").write_bytes(three_page_pdf)
    return partial(preprocess.PDFPreprocessStage, pdf_dir=str(tmp_path), retain_failures=True)


def render_rows(stage: preprocess.PDFPreprocessStage, *tasks: FileGroupTask) -> list[dict]:
    return [row for task in tasks for row in stage.process(task).to_pyarrow().to_pylist()]


def test_failure_retention_does_not_rebind_existing_positional_stage_name():
    stage = preprocess.PDFPreprocessStage(None, "pdfs", None, 300, 50, "custom_preprocess")
    assert stage.name == "custom_preprocess"
    assert not stage.retain_failures


def test_legacy_whole_pdf_does_not_require_a_page_count(monkeypatch: pytest.MonkeyPatch, three_page_pdf: bytes):
    monkeypatch.setattr(preprocess, "pdf_page_count", Mock(side_effect=AssertionError("unexpected extra PDF open")))
    images = preprocess.PDFPreprocessStage()._render_with_timeout(three_page_pdf, "three.pdf")
    assert len(images) == 3


def test_unopened_document_keeps_integer_page_numbers(pdf_stage: Callable):
    task = manifest_task({"file_name": "missing.pdf"}, {"file_name": "three.pdf"})
    table = pdf_stage().process(task).to_pyarrow()
    assert table.schema.field("page_number").type == pa.int64()
    assert table.column("page_number").to_pylist() == [None, 0, 1, 2]


@pytest.mark.parametrize(
    ("selection", "retain", "expected"),
    [(None, True, [0, 1, 2]), ([2, 1, 0], True, [2, 1, 0]), ([2, 1, 0], False, [2, 0])],
    ids=["whole-retained", "selected-retained", "selected-skipped"],
)
def test_render_failure_preserves_sibling_page_positions(
    monkeypatch: pytest.MonkeyPatch,
    pdf_stage: Callable,
    selection: list[int] | None,
    retain: bool,
    expected: list[int],
):
    def render(_document: object, index: int, scale: float, max_size: tuple[int, int]) -> Image.Image | None:
        assert scale == 300 / 72.0
        assert max_size == (1664, 2048)
        return None if index == 1 else Image.new("RGB", (220, 170), "red")

    monkeypatch.setattr(utils, "_render_page", render)
    entry = {"file_name": "three.pdf"}
    if selection is not None:
        entry["selected_page_indices"] = selection
    rows = render_rows(pdf_stage(retain_failures=retain), manifest_task(entry))
    assert [row["position"] for row in rows] == expected
    assert all(row["binary_content"] for row in rows if row["position"] != 1)
    if retain:
        assert [row["page_number"] for row in rows] == expected
        assert rows[1]["binary_content"] is None
        assert json.loads(rows[1]["materialize_error"])["stage"] == "render_pdf"


def test_manifest_selected_pages_only_preserve_physical_indexes(pdf_stage: Callable):
    task = manifest_task({"file_name": "three.pdf", "selected_page_indices": [2, 0]})
    rows = render_rows(pdf_stage(), task)
    assert [(row["position"], row["page_number"]) for row in rows] == [(2, 2), (0, 0)]


@pytest.mark.parametrize(
    ("selection", "count", "attempts", "expected"),
    [
        (None, 4, [(None, "timeout"), ([0, 1], "ok"), ([2, 3], "ok")], [0, 1, 2, 3]),
        ([0], None, [([0], "timeout"), ([0], "ok")], [0]),
        ([0], None, [([0], "timeout"), ([0], "timeout")], [None]),
        (
            [0, 1, 2],
            None,
            [([0, 1, 2], "timeout"), ([0], "ok"), ([1, 2], "timeout"), ([1], "timeout"), ([2], "ok")],
            [0, None, 2],
        ),
        (
            None,
            4,
            [(None, "timeout"), ([0, 1], "crash"), ([0], "crash"), ([1], "crash"), ([2, 3], "ok")],
            [None, None, 2, 3],
        ),
        (
            [8, 2, 5, 1],
            4,
            [([8, 2, 5, 1], "timeout"), ([8, 2], "crash"), ([8], "crash"), ([2], "crash"), ([5, 1], "ok")],
            [None, None, 5, 1],
        ),
    ],
    ids=[
        "split-full-document",
        "single-page-retry-succeeds",
        "single-page-retry-times-out",
        "one-page-times-out",
        "crashed-document-window",
        "crashed-selection-window",
    ],
)
def test_render_recovery_keeps_each_physical_page(
    monkeypatch: pytest.MonkeyPatch,
    selection: list[int] | None,
    count: int | None,
    attempts: list[tuple[list[int] | None, str]],
    expected: list[int | None],
):
    stage = preprocess.PDFPreprocessStage(retain_failures=True)
    script = iter(attempts)

    def render_once(_data: bytes, indexes: list[int] | None, **_kwargs) -> tuple:
        expected_indexes, outcome = next(script)
        assert indexes == expected_indexes
        if outcome == "timeout":
            return [], True, count
        if outcome == "crash":
            return [], False, None
        assert indexes is not None
        return [Image.new("RGB", (1, 1), (index, 0, 0)) for index in indexes], False, None

    monkeypatch.setattr(stage, "_render_once", render_once)
    pages = stage._render_with_timeout(b"pdf", "slow.pdf", selection)
    assert [None if image is None else image.getpixel((0, 0))[0] for image in pages] == expected
    assert list(script) == []


@pytest.mark.parametrize("indexes", [[], [-1], [1, 1], [True]])
def test_invalid_manifest_selected_pages_are_retained_as_failures(pdf_stage: Callable, indexes: list[int]):
    task = manifest_task({"file_name": "three.pdf", "selected_page_indices": indexes})
    (row,) = render_rows(pdf_stage(), task)
    assert json.loads(row["materialize_error"])["stage"] == "manifest"


@pytest.mark.parametrize("bad_result", [[], [None], [None] * 3, ["not an image"] * 2])
def test_malformed_render_window_never_reassigns_page_identity(monkeypatch: pytest.MonkeyPatch, bad_result: list):
    stage = preprocess.PDFPreprocessStage(retain_failures=True)
    monkeypatch.setattr(stage, "_render_once", lambda *_args, **_kwargs: (bad_result, False, None))
    assert stage._render_with_timeout(b"pdf", "bad.pdf", [5, 2]) == [None, None]


@pytest.mark.parametrize(
    ("retain", "count", "expired", "expected"),
    [
        (True, 20, False, ([None] * 20, preprocess.PDFPreprocessStage._RENDER_MAX_ATTEMPTS)),
        (True, 4, True, ([None] * 4, 1)),
        (False, 4, False, ([], 1)),
        (True, None, False, ([], 1)),
    ],
    ids=["shared-across-siblings", "deadline-exhausted", "recovery-disabled", "unknown-page-count"],
)
def test_render_timeout_obeys_recovery_limits(
    monkeypatch: pytest.MonkeyPatch, retain: bool, count: int | None, expired: bool, expected: tuple[list, int]
):
    stage = preprocess.PDFPreprocessStage(retain_failures=retain)
    render_once = Mock(return_value=([], True, count))
    monkeypatch.setattr(stage, "_render_once", render_once)
    if expired:
        monkeypatch.setattr(preprocess.time, "monotonic", iter([0, 121, 122]).__next__)
    pages = stage._render_with_timeout(b"pdf", "slow.pdf")
    assert (pages, render_once.call_count) == expected
    assert all(0 < call.kwargs["timeout_s"] <= 60 for call in render_once.call_args_list[1:])


@pytest.mark.parametrize(
    ("resumes_after", "past_deadline"),
    [("empty_poll", False), ("empty_poll", True), ("liveness_check", True)],
)
def test_result_of_a_child_that_exits_between_parent_checks_is_kept(
    monkeypatch: pytest.MonkeyPatch, three_page_pdf: bytes, resumes_after: str, past_deadline: bool
):
    stage = preprocess.PDFPreprocessStage(retain_failures=True, dpi=72, raster_max_size=(64, 64))
    expected, _, _ = stage._render_once(three_page_pdf, [0])
    fork = multiprocessing.get_context("fork")
    release = fork.Event()
    render = preprocess.render_pdf_pages
    result = fork.Queue()
    get = result.get
    observed = SimpleNamespace(child=None, empty_poll=False, resume_at=0.0)

    def render_when_released(*args: object, **kwargs: object) -> list[Image.Image | None]:
        assert release.wait(10)
        return render(*args, **kwargs)

    def child_delivers_and_exits() -> None:
        release.set()
        observed.child.join(10)
        assert observed.child.exitcode == 0
        time.sleep(max(0.0, observed.resume_at - time.monotonic()))

    def poll(*args: object, **kwargs: object) -> list[Image.Image | None]:
        try:
            return get(*args, **kwargs)
        except queue.Empty:
            if resumes_after == "empty_poll" and not observed.empty_poll:
                child_delivers_and_exits()
            observed.empty_poll = True
            raise

    class WatchedChild(fork.Process):
        def is_alive(self) -> bool:
            observed.child = self
            alive = super().is_alive()
            if resumes_after == "liveness_check" and observed.empty_poll and not release.is_set():
                child_delivers_and_exits()
            return alive

    result.get = poll
    monkeypatch.setattr(fork, "Queue", iter([result, fork.Queue()]).__next__)
    monkeypatch.setattr(fork, "Process", WatchedChild)
    monkeypatch.setattr(preprocess, "render_pdf_pages", render_when_released)
    observed.resume_at = time.monotonic() + 1.05 if past_deadline else 0.0
    pages, timed_out, _ = stage._render_once(three_page_pdf, [0], timeout_s=1)
    assert not timed_out
    assert [page.tobytes() for page in pages] == [page.tobytes() for page in expected]


@pytest.mark.parametrize(("crash", "exit_code"), [(True, 2), (False, -signal.SIGKILL)], ids=["crash", "timeout"])
def test_real_render_child_returns_promptly_and_is_reaped(
    monkeypatch: pytest.MonkeyPatch, three_page_pdf: bytes, crash: bool, exit_code: int
):
    process = multiprocessing.get_context("fork").Process
    render = partial(os._exit, 2) if crash else partial(time.sleep, 60)
    monkeypatch.setattr(preprocess, "render_pdf_pages", lambda *_a, **_k: render())
    stage = preprocess.PDFPreprocessStage(retain_failures=True)
    with patch.object(process, "start", autospec=True, side_effect=process.start) as start:
        started = time.monotonic()
        result = stage._render_once(three_page_pdf, [2], timeout_s=stage._RENDER_TIMEOUT_S if crash else 0.3)
        assert result == ([], not crash, None)
        assert time.monotonic() - started < 5
    start.assert_called_once()
    (child,) = start.call_args.args
    assert child.exitcode == exit_code


@pytest.mark.parametrize("failure", ["start", "join", "kill", "surviving_child"])
def test_render_queues_close_even_when_process_cleanup_fails(monkeypatch: pytest.MonkeyPatch, failure: str):
    queues = [Mock(spec=["get", "close"], **{"get.return_value": []}) for _ in range(2)]
    process = Mock(spec=multiprocessing.Process, pid=None if failure == "start" else 42)
    process.is_alive.return_value = True
    if failure != "surviving_child":
        getattr(process, failure).side_effect = RuntimeError(f"{failure} failed")
    context = SimpleNamespace(Queue=Mock(side_effect=queues), Process=lambda **_kwargs: process)
    monkeypatch.setattr(preprocess.multiprocessing, "get_context", lambda *_args: context)
    expected = "did not exit after being killed" if failure == "surviving_child" else f"{failure} failed"
    with pytest.raises(RuntimeError, match=expected):
        preprocess.PDFPreprocessStage(retain_failures=True)._render_once(b"pdf", [2])
    assert context.Queue.call_count == 2
    for result in queues:
        result.close.assert_called_once()


@pytest.mark.parametrize("value", [None, 0, 1, "false", "true"])
def test_encoded_png_reuse_rejects_nonboolean_options(value: object):
    with pytest.raises(TypeError, match="reuse_encoded_images must be a boolean"):
        preprocess.PDFPreprocessStage(reuse_encoded_images=value)


def test_encoded_png_provenance_binds_actual_producer_and_survives_serialization(rendered_pdfs: Callable):
    images = [Image.new("RGB", (13, 9), "red"), None, Image.new("RGB", (7, 11), "blue")]
    stage = rendered_pdfs({"three.pdf": images}, retain_failures=True, reuse_encoded_images=True)
    metadata = {"source": {"name": "test"}, PNG_METADATA_KEY: {"stale": "marker"}}
    task = manifest_task({"file_name": "three.pdf", "selected_page_indices": [5, 1, 9]}, metadata=metadata)

    result = stage.process(task)
    rows = result.to_pyarrow().to_pylist()
    assert [row["position"] for row in rows] == [5, 1, 9]
    assert has_png_batch_provenance(result._metadata, (row["binary_content"] for row in rows))
    assert result._metadata is not metadata
    assert metadata == {"source": {"name": "test"}, PNG_METADATA_KEY: {"stale": "marker"}}
    assert set(rows[0]) == set(stage._page_row("three", "three.pdf", "", 5, images[0]))
    assert json.loads(rows[1]["materialize_error"])["stage"] == "render_pdf"
    with Image.open(io.BytesIO(rows[0]["binary_content"])) as restored_image:
        assert restored_image.mode == "RGB"
        assert restored_image.size == images[0].size
        assert restored_image.tobytes() == images[0].tobytes()
    restored = cloudpickle.loads(cloudpickle.dumps(result))
    assert restored.to_pyarrow().equals(result.to_pyarrow())
    assert has_png_batch_provenance(restored._metadata, restored.to_pyarrow().column("binary_content").to_pylist())


@pytest.mark.parametrize("stale_marker", [False, True])
def test_disabled_png_reuse_preserves_content_and_drops_stale_provenance(rendered_pdfs: Callable, stale_marker: bool):
    image = Image.new("RGB", (5, 3), "green")
    stage = rendered_pdfs({"one.pdf": [image]}, retain_failures=True)
    metadata = {"source": "test"}
    if stale_marker:
        metadata[PNG_METADATA_KEY] = png_batch_provenance([b"old payload"])
    original_metadata = metadata.copy()
    task = manifest_task({"file_name": "one.pdf"}, metadata=metadata)

    result = stage.process(task)
    assert PNG_METADATA_KEY not in result._metadata
    assert result._metadata == {"source": "test"}
    assert result.to_pyarrow().column("binary_content").to_pylist() == [utils.image_to_bytes(image)]
    assert task._metadata == original_metadata


@pytest.mark.parametrize(
    ("rendered", "reuse"),
    [(None, False), (None, True), ([], True), ([None], True)],
    ids=["missing", "missing-with-reuse", "empty-render", "failed-page"],
)
@pytest.mark.parametrize("retain_failures", [False, True])
def test_unreadable_and_unrenderable_documents_respect_failure_and_png_options(
    rendered_pdfs: Callable, retain_failures: bool, rendered: list[None] | None, reuse: bool
):
    documents = {} if rendered is None else {"doc.pdf": rendered}
    stage = rendered_pdfs(documents, retain_failures=retain_failures, reuse_encoded_images=reuse)
    task = manifest_task({"file_name": "doc.pdf"})

    result = stage.process(task)
    assert task._metadata == {}
    if retain_failures:
        (row,) = result.to_pyarrow().to_pylist()
        assert row["binary_content"] is None
        assert has_png_batch_provenance(result._metadata, [None]) is reuse
        assert json.loads(row["materialize_error"])["stage"] == ("read_pdf" if rendered is None else "render_pdf")
        if rendered is None:
            assert row["page_number"] is None
    else:
        assert result is None


def test_page_budget_unreadable_source_retains_each_expected_physical_page(tmp_path: Path):
    _, tasks = partition(tmp_path, [{"file_name": "missing.pdf", "num_pages": 3}], 2)
    rows = render_rows(preprocess.PDFPreprocessStage(pdf_dir=str(tmp_path), retain_failures=True), *tasks)
    assert [row["page_number"] for row in rows] == [0, 1, 2]
    assert all(row["document_id"] for row in rows)
    assert all(json.loads(row["materialize_error"])["stage"] == "read_pdf" for row in rows)


def test_page_budget_stale_count_fails_before_inference(monkeypatch: pytest.MonkeyPatch):
    stage = preprocess.PDFPreprocessStage(retain_failures=True)
    monkeypatch.setattr(stage, "_render_once", lambda *_a, **_k: ([None] * 3, False, 3))
    with pytest.raises(ValueError, match="Stale num_pages"):
        stage._render_with_timeout(b"pdf", "three.pdf", [0, 1], expected_page_count=4)


def test_real_pdf_page_budget_preserves_full_document_and_render_hashes(tmp_path: Path, pdf_stage: Callable):
    _, tasks = partition(tmp_path, [{"file_name": "three.pdf", "num_pages": 3}], 2, pdfs=1)
    split_rows = render_rows(pdf_stage(max_pages=1), *tasks)
    # Legacy max_pages=1 must not truncate explicit page-mode ranges.
    assert [row["page_number"] for row in split_rows] == [0, 1, 2]
    whole_rows = render_rows(pdf_stage(max_pages=3), manifest_task({"file_name": "three.pdf"}))
    assert [row["binary_content"] for row in split_rows] == [row["binary_content"] for row in whole_rows]


def test_streamed_ranges_preserve_failures_and_deliver_payloads_before_parent_completion(pdf_stage: Callable) -> None:
    stage = pdf_stage(reuse_encoded_images=True, raster_max_size=(110, 110))
    task = manifest_task({"file_name": "three.pdf", "selected_page_indices": [2, 0]}, {"file_name": "missing.pdf"})
    delivered = []
    rendered = stage._process(task, range_sink=delivered.append)
    assert [[row["page_number"] for row in batch] for batch in delivered] == [[2, 0], [None]]
    assert json.loads(delivered[1][0]["materialize_error"])["stage"] == "read_pdf"
    assert all(row["binary_content"] for row in delivered[0])
    for row in delivered[0]:
        with Image.open(io.BytesIO(row["binary_content"])) as image:
            assert image.width == 110
            assert image.height <= 110
    stubs = rendered.to_pyarrow().to_pylist()
    assert stubs == [{**row, "binary_content": None} for batch in delivered for row in batch]
    assert PNG_METADATA_KEY not in rendered._metadata


def test_cancel_after_first_range_does_not_deliver_sibling_ranges(pdf_stage: Callable) -> None:
    task = manifest_task({"file_name": "three.pdf"}, {"file_name": "missing.pdf"})
    cancel_event = threading.Event()
    batches = []

    def cancel_after_delivery(batch: list[dict]) -> None:
        batches.append(batch)
        cancel_event.set()

    with pytest.raises(RenderCancelledError, match="cancelled"):
        pdf_stage()._process(task, range_sink=cancel_after_delivery, cancel_event=cancel_event)
    assert [row["page_number"] for batch in batches for row in batch] == [0, 1, 2]


def test_render_contract_checks_final_harness_settings_before_work(extraction_contract: dict):
    from nemo_curator.backends.ray_data.utils import is_actor_stage

    config = extraction_contract
    config["render"]["timeout_s"] = 600
    reader = page_reader(manifest_path="unused.jsonl", page_budget_extraction_config=config)
    renderer = reader._preprocessor
    assert not is_actor_stage(renderer)
    with pytest.raises(ExtractionConfigMismatchError, match="rendering"):
        renderer._check_extraction_settings()
    renderer._RENDER_TIMEOUT_S = 600
    renderer._check_extraction_settings()
    renderer._RENDER_TIMEOUT_S = 601
    with pytest.raises(ExtractionConfigMismatchError, match="rendering"):
        renderer.process(FileGroupTask(dataset_name="test", data=[]))


@pytest.mark.skipif(find_spec("pypdfium2") is None, reason="pypdfium2 not installed")
class TestPDFPreprocessStage:
    def test_pdf_dir_mode(self, tmp_path: Path):
        pdf_dir = tmp_path / "pdfs"
        pdf_dir.mkdir()
        (pdf_dir / "test.pdf").write_bytes(blank_pdf([(100, 100)]))

        task = manifest_task({"file_name": "test.pdf", "url": "http://test"})

        stage = preprocess.PDFPreprocessStage(pdf_dir=str(pdf_dir))
        result = stage.process(task)
        assert result is not None
        result_df = result.to_pandas()
        assert len(result_df) == 1
        assert result_df["sample_id"].iloc[0] == "test"
        assert result_df["modality"].iloc[0] == "page_image"
        assert len(result_df["binary_content"].iloc[0]) > 0

    def test_missing_pdf_returns_none(self, tmp_path: Path):
        pdf_dir = tmp_path / "empty"
        pdf_dir.mkdir()

        task = manifest_task({"file_name": "missing.pdf"})

        stage = preprocess.PDFPreprocessStage(pdf_dir=str(pdf_dir))
        result = stage.process(task)
        assert result is None

    def test_zip_mode(self, tmp_path: Path):
        """PDFs extracted from CC-MAIN zip archives."""
        zip_dir = tmp_path / "0000-0999"
        zip_dir.mkdir(parents=True)
        pdf_bytes = blank_pdf([(100, 100)])
        with zipfile.ZipFile(zip_dir / "0001.zip", "w") as zf:
            zf.writestr("0001234.pdf", pdf_bytes)

        task = manifest_task({"file_name": "0001234.pdf", "url": "http://test"})
        stage = preprocess.PDFPreprocessStage(zip_base_dir=str(tmp_path))
        result = stage.process(task)
        assert result is not None
        assert len(result.to_pandas()) >= 1

    def test_jsonl_mode_with_byte_offset(self, tmp_path: Path):
        """PDFs decoded from base64 JSONL (GitHub-style) using byte_offset fast path."""
        pdf_bytes = blank_pdf([(100, 100)])
        content = base64.b64encode(pdf_bytes).decode()
        line = json.dumps({"content": content}) + "\n"

        jsonl_dir = tmp_path / "jsonl"
        jsonl_dir.mkdir()
        (jsonl_dir / "data.jsonl").write_bytes(line.encode())

        task = manifest_task(
            {"file_name": "test.pdf", "url": "http://test", "jsonl_file": "data.jsonl", "byte_offset": 0}
        )
        stage = preprocess.PDFPreprocessStage(jsonl_base_dir=str(jsonl_dir))
        result = stage.process(task)
        assert result is not None
        assert len(result.to_pandas()) >= 1

    def test_jsonl_mode_with_line_idx(self, tmp_path: Path):
        """PDFs decoded from base64 JSONL using legacy line_idx fallback path."""
        pdf_bytes = blank_pdf([(100, 100)])
        content = base64.b64encode(pdf_bytes).decode()
        # Two lines; target is line 1
        line0 = json.dumps({"content": base64.b64encode(b"other").decode()}) + "\n"
        line1 = json.dumps({"content": content}) + "\n"

        jsonl_dir = tmp_path / "jsonl"
        jsonl_dir.mkdir()
        (jsonl_dir / "data.jsonl").write_bytes((line0 + line1).encode())

        # No byte_offset → falls back to line_idx scan
        task = manifest_task(
            {"file_name": "test.pdf", "url": "http://test", "jsonl_file": "data.jsonl", "line_idx": 1}
        )
        stage = preprocess.PDFPreprocessStage(jsonl_base_dir=str(jsonl_dir))
        result = stage.process(task)
        assert result is not None

    def test_no_mode_raises_value_error(self):
        """When no source mode is configured, process() should raise ValueError."""
        task = manifest_task({"file_name": "test.pdf"})
        stage = preprocess.PDFPreprocessStage()
        with pytest.raises(ValueError, match="One of"):
            stage.process(task)


def test_recovery_verifies_page_count_after_first_renderer_exits(
    pdf_stage: Callable, three_page_pdf: bytes, monkeypatch: pytest.MonkeyPatch
):
    stage = pdf_stage()
    render = stage._render_once
    calls = Mock(side_effect=[([], True, None), render(three_page_pdf, [0], expected_page_count=2)])
    monkeypatch.setattr(stage, "_render_once", calls)
    with pytest.raises(ValueError, match="manifest=2, actual=3"):
        stage._render_with_timeout(three_page_pdf, "three.pdf", [0, 1], expected_page_count=2)
    assert calls.call_args.kwargs["expected_page_count"] == 2
