# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise early render admission through the same served Parse HTTP path."""

import base64
import io
import json
import os
import threading
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from nemo_curator.backends.base import NodeInfo, WorkerMetadata
from nemo_curator.backends.ray_data import adapter
from nemo_curator.stages.interleaved.pdf.nemotron_parse import _early_admission, _pdf_renderer, inference
from nemo_curator.stages.interleaved.pdf.nemotron_parse.extraction import parser_package_identity
from nemo_curator.stages.interleaved.pdf.nemotron_parse.preprocess import PDFPreprocessStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.utils import image_to_bytes
from nemo_curator.tasks import FileGroupTask
from tests.stages.interleaved.pdf.nemotron_parse._page_budget_helpers import (
    TEST_EXTRACTION_CONFIG,
    fullpage_request,
    partition,
    teardown_after,
)


@pytest.fixture
def colour_pdfs(tmp_path: Path) -> Callable:
    for name in ("red", "blue"):
        with Image.new("RGB", (40, 25), name) as image:
            image.save(tmp_path / f"{name}.pdf")
    return lambda name, **_: None if name == "missing.pdf" else (tmp_path / name).read_bytes()


# Three four-page parents holding a document that cannot be read, a render that always times out and a refused page.
_BOOK = {"a": 5, "missing": 2, "slow": 2, "b": 3}
_ANSWER = "<x_0.1><y_0.1>CELL-{}-{}-{}<x_0.9><y_0.9><class_Text>"
_Page = tuple[int, int, int]


def _colour(name: str, page: int) -> _Page:
    return ord(name[0]), 40 * (page + 1), 0


def _served_page(image_url: str) -> _Page:
    with Image.open(io.BytesIO(base64.b64decode(image_url.split(",", 1)[1]))) as image:
        return image.convert("RGB").getpixel((0, 0))


@dataclass
class AdmissionRun:
    """Exercise rendering and admission on the served parser or its local Ray actor."""

    directory: Path
    patch: pytest.MonkeyPatch
    http: SimpleNamespace

    def stages(
        self, *, pages: dict[str, int] | None = None, size: int = 64
    ) -> tuple[PDFPreprocessStage, inference.NemotronParseHTTPClientStage, list[FileGroupTask]]:
        package = pytest.importorskip("nemotron_parse.inference")
        pages = pages or {"red": 1, "blue": 1, "missing": 1}
        _, parents = partition(
            self.directory,
            [{"file_name": f"{name}.pdf", "num_pages": count} for name, count in pages.items()],
            size=size,
        )
        renderer = PDFPreprocessStage(retain_failures=True, reuse_encoded_images=True)
        self.patch.setattr(
            renderer, "_get_pdf_bytes", lambda name, **_: None if name == "missing.pdf" else name.encode()
        )
        parser = inference.NemotronParseHTTPClientStage(
            endpoint=self.http.endpoint,
            model_name="served",
            parse_mode="single",
            inference_batch_size=2,
            reuse_encoded_images=True,
        )
        with closing(package.DocumentParser(model="served", backend=parser._parse_backend)) as defaults:
            request = fullpage_request("served", package.PROMPT, asdict(defaults.settings["fullpage"]))
        config = {
            **TEST_EXTRACTION_CONFIG,
            "parser": parser_package_identity(),
            "request": request,
        }
        renderer._extraction_config = config
        parser.extraction_config = config
        for task in parents:
            task._metadata["pdf_extraction_config"] = config
        return renderer, parser, parents

    def parents(
        self, pages: dict[str, int] | None = None
    ) -> tuple[_early_admission.EarlyAdmissionStage, list[FileGroupTask], dict[_Page, int]]:
        """Pack solid pages into four-page parents; the map names the parent that owns each page colour."""
        renderer, parser, parents = self.stages(pages=pages or _BOOK, size=4)

        def render_once(
            data: bytes, indexes: list[int], *, expected_page_count: int | None = None, **_: object
        ) -> tuple:
            name = data.decode().removesuffix(".pdf")
            if name == "slow":
                return [], True, None
            count = -1 if name == "stale" else expected_page_count
            return [Image.new("RGB", (40, 25), _colour(name, page)) for page in indexes], False, count

        self.patch.setattr(renderer, "_render_once", render_once)
        owner = {
            _colour(name, page): index
            for index, parent in enumerate(parents)
            for name, chunk in parent._metadata["pdf_page_chunks"].items()
            for page in chunk["page_indices"]
        }
        return _early_admission.EarlyAdmissionStage(renderer, parser, stream_page_tasks=True), parents, owner

    def serve_pages(
        self, before_reply: Callable[[_Page], None] | None = None, *, refused: _Page | None = None
    ) -> None:
        """Return the colour-coded response after a test has observed or held this request."""

        def respond(image_url: str) -> tuple[int, str]:
            page = _served_page(image_url)
            if before_reply is not None:
                before_reply(page)
            return (400 if page == refused else 200), _ANSWER.format(*page)

        self.http.respond = respond

    def requested_pages(self) -> list[_Page]:
        return [_served_page(body["messages"][0]["content"][1]["image_url"]["url"]) for body in self.http.requests]

    def request_counts(self, *, reset: bool = False) -> Counter:
        requests = Counter(json.dumps(body, sort_keys=True) for body in self.http.requests)
        if reset:
            self.http.requests.clear()
            self.http.entered.clear()
        return requests

    def actor(self, fused: _early_admission.EarlyAdmissionStage) -> Callable:
        self.patch.setattr(adapter, "get_worker_metadata_and_node_id", lambda: (NodeInfo(), WorkerMetadata()))
        return adapter.create_actor_from_stage(fused)()

    def call_as_ray_data(
        self, fused: _early_admission.EarlyAdmissionStage, parents: list[FileGroupTask]
    ) -> list[Future]:
        """Run the actor with two calls in flight, each arriving while the call before it is being served."""
        actor = self.actor(fused)
        with teardown_after(fused), ThreadPoolExecutor(max_workers=2) as pool:
            calls = [pool.submit(actor, {"item": [parents[0]]})]
            assert self.http.entered.wait(10)
            calls += [pool.submit(actor, {"item": [parent]}) for parent in parents[1:]]
        return calls

    def render_events(self, renderer: PDFPreprocessStage, parents: list[FileGroupTask]) -> list[threading.Event]:
        signals = {id(parent): threading.Event() for parent in parents}
        render = renderer._process

        def observe(task: FileGroupTask, **kwargs: object) -> object:
            try:
                return render(task, **kwargs)
            finally:
                if event := signals.get(id(task)):
                    event.set()

        self.patch.setattr(renderer, "_process", observe)
        return list(signals.values())

    def intercept_ranges(self, renderer: PDFPreprocessStage, intercept: Callable) -> None:
        """Let a test observe or inject ranges before handing them to the production sink."""
        render = renderer._process

        def render_parent(task: FileGroupTask, *, range_sink: Callable, **kwargs: object) -> object:
            return render(task, range_sink=partial(intercept, task, range_sink), **kwargs)

        self.patch.setattr(renderer, "_process", render_parent)

    @contextmanager
    def actor_shutdown(
        self, fused: _early_admission.EarlyAdmissionStage, parents: list[FileGroupTask]
    ) -> Iterator[Callable[[], None]]:
        """Hold the first request open while the actor receives its next parent."""
        actor = self.actor(fused)
        self.http.release = threading.Event()
        with ThreadPoolExecutor(max_workers=3) as pool:
            current = pool.submit(actor, {"item": [parents[0]]})
            try:
                assert self.http.entered.wait(10)
                following = pool.submit(actor, {"item": [parents[1]]})

                def shutdown() -> None:
                    stopping = pool.submit(fused.teardown)
                    with pytest.raises(RuntimeError, match="worker cancelled"):
                        current.result(timeout=10)
                    with pytest.raises(RuntimeError, match="worker is closed"):
                        following.result(timeout=10)
                    stopping.result(timeout=10)

                yield shutdown
            finally:
                self.http.release.set()


@pytest.fixture
def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, http_endpoint: SimpleNamespace) -> AdmissionRun:
    return AdmissionRun(tmp_path, monkeypatch, http_endpoint)


def _render_threads() -> list[threading.Thread]:
    return [thread for thread in threading.enumerate() if thread.name == "curator-pdf-render"]


def test_actor_lookahead_requires_stream_page_tasks() -> None:
    renderer = PDFPreprocessStage()
    parser = inference.NemotronParseHTTPClientStage(endpoint="http://localhost:8000/v1", model_name="served")

    assert _early_admission.EarlyAdmissionStage(renderer, parser).ray_stage_spec() == {"is_actor_stage": True}
    assert _early_admission.EarlyAdmissionStage(renderer, parser, stream_page_tasks=True).ray_stage_spec() == {
        "is_actor_stage": True,
        "task_lookahead": True,
    }


@pytest.mark.parametrize("disable_pdfium_reuse", [False, True])
def test_completed_range_starts_http_before_sibling_and_retains_parent(
    run: AdmissionRun, colour_pdfs: Callable, disable_pdfium_reuse: bool
) -> None:
    pytest.importorskip("pypdfium2")
    if disable_pdfium_reuse:
        run.patch.setattr(_pdf_renderer, "_supports_pdfium_reset", lambda: False)
    renderer, parser, parents = run.stages()
    (parent,) = parents
    run.patch.setattr(renderer, "_get_pdf_bytes", colour_pdfs)
    standard_render = renderer._render_with_timeout
    overlap = False

    def render(data: bytes, name: str, *args: object, **kwargs: object) -> list[Image.Image | None]:
        if overlap and name == "blue.pdf":
            assert run.http.entered.wait(3)
        return standard_render(data, name, *args, **kwargs)

    run.patch.setattr(renderer, "_render_with_timeout", render)
    parser.setup()
    with teardown_after(parser):
        baseline = parser.process(renderer.process(parent))
    requests = run.request_counts(reset=True)

    overlap = True
    renderer.persistent_rendering = os.name == "posix"
    fused = _early_admission.EarlyAdmissionStage(renderer, parser)
    fused.setup()
    with teardown_after(fused):
        actual = fused.process(parent)
        if renderer.persistent_rendering:
            assert (renderer._persistent_renderer.worker_pid is not None) == _pdf_renderer._supports_pdfium_reset()

    assert actual.to_pyarrow().equals(baseline.to_pyarrow())
    assert actual._metadata == baseline._metadata
    assert requests.total() == 2
    assert requests == run.request_counts()
    assert fused._custom_metrics["num_valid_pages"] == 2
    assert fused._custom_metrics["num_error_pages"] == 1
    assert fused._custom_metrics["image_reuse_count"] == 2
    assert "render_ahead_pages" not in fused._custom_metrics
    assert fused._last is None


def test_cancelling_active_http_closes_worker_even_if_source_read_is_stuck(run: AdmissionRun) -> None:
    renderer, parser, parents = run.stages()
    (parent,) = parents
    allow_read = threading.Event()
    waiting = threading.Event()
    run.http.release = threading.Event()

    def render(_data: bytes, name: str, *_args: object, **_kwargs: object) -> list[Image.Image]:
        if name == "blue.pdf":
            waiting.set()
            assert allow_read.wait(10)
        return [Image.new("RGB", (40, 25), Path(name).stem)]

    run.patch.setattr(renderer, "_render_with_timeout", render)
    run.patch.setattr(_early_admission, "_RENDER_JOIN_SECONDS", 0.01)
    fused = _early_admission.EarlyAdmissionStage(renderer, parser)
    fused.setup()
    with ThreadPoolExecutor(max_workers=2) as pool:
        processing = pool.submit(fused.process, parent)
        try:
            assert run.http.entered.wait(3)
            assert waiting.wait(3)
            stopping = pool.submit(fused.teardown)
            with pytest.raises(RuntimeError, match="worker cancelled"):
                processing.result(timeout=3)
            stopping.result(timeout=3)
            assert len(run.http.requests) == 1
            with pytest.raises(RuntimeError, match="worker is closed"):
                fused.process(parent)
        finally:
            allow_read.set()
            run.http.release.set()


def test_next_parent_renders_ahead_while_its_requests_wait_for_the_current_parent(run: AdmissionRun) -> None:
    fused, parents, owner = run.parents()
    events: list[tuple[str, int]] = []
    rendered = run.render_events(fused.renderer, parents)
    late: list[_Page] = []
    hold = False

    def before_reply(page: _Page) -> None:
        events.append(("request", owner[page]))
        # Each parent stays open until the parent after it has been rendered.
        if hold and owner[page] + 1 < len(parents) and not rendered[owner[page] + 1].wait(10):
            late.append(page)

    serve = fused.process

    def serve_parent(task: FileGroupTask) -> object:
        try:
            return serve(task)
        finally:
            events.append(("closed", next(index for index, parent in enumerate(parents) if parent is task)))

    run.serve_pages(before_reply, refused=_colour("b", 1))
    run.patch.setattr(fused, "process", serve_parent)
    serial, ahead_pages = [], []
    fused.setup()
    with teardown_after(fused):
        for parent in parents:
            serial.append(fused.process(parent))
            ahead_pages.append(fused._consume_custom_metrics()["render_ahead_pages"])
    requests = run.request_counts(reset=True)
    events.clear()
    for event in rendered:
        event.clear()

    hold = True
    ahead = [call.result()["item"][0] for call in run.call_as_ray_data(fused, parents)]

    assert not late
    assert sum(requests.values()) == 8
    assert run.request_counts() == requests
    for before, after in zip(serial, ahead, strict=True):
        assert after.to_pyarrow().equals(before.to_pyarrow())
        assert after._metadata == before._metadata
    failures = [json.loads(row["materialize_error"])["type"] for row in ahead[1].to_pyarrow().to_pylist()[1:]]
    assert failures == ["PDFError", "PDFError", "RenderError"]
    for index in range(1, len(parents)):
        assert events.index(("closed", index - 1)) < events.index(("request", index))
    assert ahead_pages == [0, 0, 0]
    assert [task._stage_perf[-1].custom_metrics["render_ahead_pages"] for task in ahead[1:]] == [4, 4]
    assert not _render_threads()


def test_two_parents_share_one_input_credit(run: AdmissionRun) -> None:
    class Credit(_early_admission._InputCredit):
        peak = 0

        @property
        def input_bytes(self) -> int:
            return self._held

        @input_bytes.setter
        def input_bytes(self, held: int) -> None:
            self._held = held
            self.peak = max(self.peak, held)

    run.patch.setattr(_early_admission, "_InputCredit", Credit)
    fused, parents, owner = run.parents(dict.fromkeys("abcdefgh", 1))
    sizes = {page: len(image_to_bytes(Image.new("RGB", (40, 25), page))) for page in owner}
    # Three pages fit and a fourth never does.
    run.patch.setattr(_early_admission, "_INPUT_BYTES", 3 * max(sizes.values()))
    assert 4 * min(sizes.values()) > _early_admission._INPUT_BYTES
    ahead = threading.Event()
    held: list[int] = []

    def intercept(task: FileGroupTask, range_sink: Callable, rows: list[dict]) -> None:
        range_sink(rows)
        if task is parents[1]:
            ahead.set()

    def before_reply(page: _Page) -> None:
        # The first parent's last two requests stay open until the next parent holds a page as well.
        if page in (_colour("c", 0), _colour("d", 0)):
            held.append(fused._credit.input_bytes if ahead.wait(10) else -1)

    run.serve_pages(before_reply)
    run.intercept_ranges(fused.renderer, intercept)
    results = [call.result()["item"][0] for call in run.call_as_ray_data(fused, parents)]

    assert held[0] == sum(sizes[_colour(name, 0)] for name in "cde")
    assert 0 < fused._credit.peak <= _early_admission._INPUT_BYTES
    assert fused._credit.input_bytes == 0
    assert [[row["sample_id"] for row in batch.to_pyarrow().to_pylist()] for batch in results] == [
        list("abcd"),
        list("efgh"),
    ]
    assert len(run.http.requests) == len(owner)


@pytest.mark.parametrize("fail_at", [1, 2])
def test_lookahead_start_failure_rolls_back_only_its_own_renders(run: AdmissionRun, fail_at: int) -> None:
    fused, parents, _ = run.parents()
    start = threading.Thread.start
    attempts = 0

    def fail_start(thread: threading.Thread) -> None:
        nonlocal attempts
        if thread.name == "curator-pdf-render":
            attempts += 1
            if attempts == fail_at:
                msg = "Unable to start render thread"
                raise RuntimeError(msg)
        start(thread)

    fused.setup()
    with ThreadPoolExecutor(max_workers=1) as pool, teardown_after(fused):
        fused.lookahead(parents[:1])
        previous = fused._last
        with run.patch.context() as patch:
            patch.setattr(threading.Thread, "start", fail_start)
            with pytest.raises(RuntimeError, match="Unable to start render thread"):
                fused.lookahead(parents[1:])
        assert list(fused._ahead) == [previous]
        assert fused._last is previous
        fused.lookahead(parents[1:])
        for parent in parents:
            assert pool.submit(fused.process, parent).result(timeout=10).to_pyarrow().num_rows == 4
    assert fused._credit.input_bytes == 0
    assert not _render_threads()


def test_cancelled_page_holds_input_credit_until_parser_thread_exits(run: AdmissionRun) -> None:
    fused, parents, owner = run.parents(dict.fromkeys("abcdefgh", 1))
    sizes = [len(image_to_bytes(Image.new("RGB", (40, 25), page))) for page in owner]
    run.patch.setattr(_early_admission, "_INPUT_BYTES", 2 * max(sizes))
    run.http.release = threading.Event()
    settled, following_admitted = threading.Event(), threading.Event()
    released_after_settlement = []
    release = _early_admission._RangeBuffer.release
    parse = fused.inference._parse_page

    def observe_release(buffer: _early_admission._RangeBuffer, size: int) -> None:
        if buffer.task is parents[0] and size:
            released_after_settlement.append(settled.is_set())
        release(buffer, size)

    def intercept(task: FileGroupTask, range_sink: Callable, rows: list[dict]) -> None:
        if task is parents[0]:
            if rows[0]["pdf_name"] == "a.pdf":
                range_sink(rows)
                assert run.http.entered.wait(5)
                # Fail the other consumer with a duplicate carrying no charged bytes.
                range_sink([{**rows[0], "binary_content": b""}])
        else:
            range_sink(rows)
            following_admitted.set()

    def delayed_parse(row: dict, reuse: bool) -> dict:
        try:
            return parse(row, reuse)
        finally:
            if row["pdf_name"] == "a.pdf":
                assert following_admitted.wait(5)
                settled.set()

    run.patch.setattr(_early_admission._RangeBuffer, "release", observe_release)
    run.intercept_ranges(fused.renderer, intercept)
    run.patch.setattr(fused.inference, "_parse_page", delayed_parse)
    fused.setup()
    try:
        fused.lookahead(parents)
        with pytest.raises(ValueError, match="duplicate"):
            fused.process(parents[0])
        assert released_after_settlement == [True]
        run.http.release.set()
        assert fused.process(parents[1]).to_pyarrow().num_rows == 4
    finally:
        run.http.release.set()
        fused.teardown()
    assert fused._credit.input_bytes == 0
    assert not _render_threads()


def test_shutdown_while_rendering_ahead_leaves_no_request_thread_or_renderer_process(
    run: AdmissionRun, colour_pdfs: Callable
) -> None:
    pytest.importorskip("pypdfium2")
    renderer, parser, parents = run.stages(pages={"red": 1, "blue": 1}, size=1)
    run.patch.setattr(renderer, "_get_pdf_bytes", colour_pdfs)
    renderer.persistent_rendering = os.name == "posix"
    (rendered,) = run.render_events(renderer, parents[1:2])
    fused = _early_admission.EarlyAdmissionStage(renderer, parser, stream_page_tasks=True)
    with run.actor_shutdown(fused, parents) as shutdown:
        assert rendered.wait(10)
        helper = renderer._persistent_renderer.worker_pid if renderer.persistent_rendering else None
        shutdown()

    assert len(run.http.requests) == 1
    assert not _render_threads()
    assert fused._credit.input_bytes == 0
    assert renderer._persistent_renderer is None
    if helper is not None:
        with pytest.raises(ProcessLookupError):
            os.kill(helper, 0)


def test_shutdown_does_not_wait_for_a_source_read_stuck_while_rendering_ahead(run: AdmissionRun) -> None:
    fused, parents, owner = run.parents({"a": 4, "b": 4})
    read = fused.renderer._get_pdf_bytes
    allow_read, reading = threading.Event(), threading.Event()

    def stuck_read(name: str, **kwargs: object) -> bytes | None:
        if name == "b.pdf":
            reading.set()
            assert allow_read.wait(10)
        return read(name, **kwargs)

    run.patch.setattr(fused.renderer, "_get_pdf_bytes", stuck_read)
    run.patch.setattr(_early_admission, "_RENDER_JOIN_SECONDS", 0.01)
    with run.actor_shutdown(fused, parents) as shutdown:
        try:
            assert reading.wait(4)
            shutdown()
            (stuck,) = _render_threads()
        finally:
            allow_read.set()

    stuck.join(10)
    assert not _render_threads()
    assert fused._credit.input_bytes == 0
    served = run.requested_pages()
    assert served
    assert {owner[page] for page in served} == {0}


def test_failed_parent_leaves_the_parent_rendered_ahead_whole(run: AdmissionRun) -> None:
    fused, parents, owner = run.parents()
    served: Counter[_Page] = Counter()
    late: list[_Page] = []
    duplicate = False

    def intercept(task: FileGroupTask, range_sink: Callable, rows: list[dict]) -> None:
        range_sink(rows)
        if duplicate and task is parents[0]:
            range_sink(rows[:1])

    def before_reply(page: _Page) -> None:
        served[page] += 1
        # The failing parent stays open until the parent after it has been rendered.
        if duplicate and owner[page] == 0 and not rendered.wait(10):
            late.append(page)

    run.serve_pages(before_reply)
    run.intercept_ranges(fused.renderer, intercept)
    (rendered,) = run.render_events(fused.renderer, parents[1:2])
    fused.setup()
    with teardown_after(fused):
        whole = fused.process(parents[1])
    served.clear()
    run.http.entered.clear()
    rendered.clear()

    duplicate = True
    failed, following = run.call_as_ray_data(fused, parents[:2])

    assert not late
    with pytest.raises(ValueError, match="Unexpected or duplicate physical page"):
        failed.result()
    (after,) = following.result()["item"]
    assert after.to_pyarrow().equals(whole.to_pyarrow())
    assert after._stage_perf[-1].custom_metrics["render_ahead_pages"] == 4
    assert {page: count for page, count in served.items() if owner[page] == 1} == {_colour("a", 4): 1}
    assert not _render_threads()
    assert fused._credit.input_bytes == 0


def test_render_error_ahead_fails_its_own_parent_only(run: AdmissionRun) -> None:
    fused, parents, owner = run.parents({"a": 4, "stale": 4, "b": 4})
    (failed,) = run.render_events(fused.renderer, parents[1:2])
    late: list[_Page] = []
    hold = False

    def before_reply(page: _Page) -> None:
        # The first parent stays open until the render after it has failed.
        if hold and owner[page] == 0 and not failed.wait(10):
            late.append(page)

    run.serve_pages(before_reply)
    fused.setup()
    with teardown_after(fused):
        first = fused.process(parents[0])
        with pytest.raises(ValueError, match="Stale num_pages for stale"):
            fused.process(parents[1])
        last = fused.process(parents[2])
    requests = run.request_counts(reset=True)
    failed.clear()

    hold = True
    calls = run.call_as_ray_data(fused, parents)

    assert not late
    assert calls[0].result()["item"][0].to_pyarrow().equals(first.to_pyarrow())
    with pytest.raises(ValueError, match="Stale num_pages for stale"):
        calls[1].result()
    assert calls[2].result()["item"][0].to_pyarrow().equals(last.to_pyarrow())
    assert run.request_counts() == requests
    assert sum(requests.values()) == 8


def test_render_left_by_a_call_that_never_ran_is_discarded(run: AdmissionRun) -> None:
    fused, parents, owner = run.parents()
    run.serve_pages()
    fused.setup()
    with teardown_after(fused):
        whole = fused.process(parents[2])
        run.http.requests.clear()
        fused.lookahead(parents[1:])
        with run.patch.context() as patch:
            patch.setattr(fused, "_start", lambda *_: pytest.fail("Previously queued parent was rendered twice"))
            after = fused.process(parents[2])
        assert fused._last is None
        assert not _render_threads()
        assert fused._credit.input_bytes == 0

    assert after.to_pyarrow().equals(whole.to_pyarrow())
    served = run.requested_pages()
    assert sorted(owner[page] for page in served) == [2, 2, 2]


def test_page_the_server_stops_for_repetition_is_a_counted_failure_beside_its_task_s_other_pages(
    run: AdmissionRun,
) -> None:
    renderer, parser, (parent,) = run.stages()
    setting = {"max_pattern_size": 128, "min_count": 200, "min_pattern_size": 8}
    parser.repetition_detection = (128, 200, 8)
    parser.extraction_config["request"]["generation"]["extra_kwargs"]["extra_body"]["repetition_detection"] = setting
    run.patch.setattr(
        renderer, "_render_with_timeout", lambda _data, name, *_a, **_k: [Image.new("RGB", (40, 25), Path(name).stem)]
    )
    blue = base64.b64encode(image_to_bytes(Image.new("RGB", (40, 25), "blue"))).decode("ascii")
    run.http.outputs["data:image/png;base64," + blue] = ("<x_0.1><y_0.1>" + "0 " * 50, "repetition")

    fused = _early_admission.EarlyAdmissionStage(renderer, parser, stream_page_tasks=True)
    fused.setup()
    with teardown_after(fused):
        rows = {row["pdf_name"]: row for row in fused.process(parent).to_pyarrow().to_pylist()}
        metrics = dict(fused._custom_metrics)

    assert [body["repetition_detection"] for body in run.http.requests] == 2 * [setting]
    stopped = json.loads(rows["blue.pdf"]["materialize_error"])
    assert (stopped["stage"], stopped["type"]) == ("fullpage", "GenerationError")
    assert [request["finish_reason"] for request in stopped["requests"]] == ["repetition"]
    assert rows["blue.pdf"]["parse_document"] is None
    assert json.loads(rows["red.pdf"]["parse_document"])["blocks"]
    assert not rows["red.pdf"]["materialize_error"]
    assert json.loads(rows["missing.pdf"]["materialize_error"])["type"] == "PDFError"
    assert (metrics["repetition_stops"], metrics["num_valid_pages"], metrics["num_error_pages"]) == (1, 1, 2)
