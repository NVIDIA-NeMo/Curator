# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise page-task entry points through the real pipeline/writer builder."""

import re
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from nemo_curator.pipeline import Pipeline
from nemo_curator.stages.interleaved.pdf.nemotron_parse.executor import PDFPageExecutor
from tests.backends.utils import capture_logs
from tests.stages.interleaved.pdf.nemotron_parse.utils import write_manifest
from tests.utils.nemotron_parse_pdf_helpers import (
    completed_pdf,
    invoke_pdf,
    load_benchmark,
    load_tutorial,
)


@pytest.fixture(params=["main", "benchmark"])
def entry_point(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    """Run the real CLI and pipeline builders against one shared on-disk two-page input."""
    tutorial = request.param == "main"
    module = load_tutorial(monkeypatch, "main") if tutorial else load_benchmark(monkeypatch)
    monkeypatch.setattr(module, "RayDataExecutor" if tutorial else "setup_executor", Mock())
    output = tmp_path / "output"
    manifest = write_manifest(tmp_path, [{"file_name": "sample.pdf", "num_pages": 2}])
    report = Mock()
    if not tutorial:
        monkeypatch.setattr(module, "write_benchmark_results", report)
    build_name = "_run_pipeline" if tutorial else "create_nemotron_parse_pdf_pipeline"
    hooks = Mock()
    hooks.build.side_effect = getattr(module, build_name)
    hooks.run.return_value = [completed_pdf("sample.parquet", num_valid_pages=2)]
    hooks.probe.side_effect = AssertionError("unexpected GPU discovery")
    hooks.server.side_effect = AssertionError("unexpected managed server")
    monkeypatch.setattr(module, build_name, hooks.build)
    monkeypatch.setattr(Pipeline, "run", hooks.run)
    monkeypatch.setattr(module, "get_available_cpu_gpu_resources" if tutorial else "_available_gpu_count", hooks.probe)
    monkeypatch.setattr(module, "create_nemotron_parse_inference_server", hooks.server)

    def invoke(*options: str, page_mode: bool = True, source: Path = manifest, **settings) -> int | None:
        flags = request.getfixturevalue("page_task_flags").copy() if page_mode else []
        if not tutorial:
            flags.extend(["--benchmark-results-path", str(tmp_path / "results"), "--executor", "ray_data"])
            if not page_mode:
                flags.extend(["--num-replicas", "1"])
        return invoke_pdf(module, monkeypatch, output, *flags, *options, manifest=source, pdf_dir=tmp_path, **settings)

    return SimpleNamespace(tutorial=tutorial, output=output, invoke=invoke, hooks=hooks, report=report)


@pytest.mark.parametrize("existing_output", [False, True])
def test_page_task_entry_points_require_fresh_output(entry_point: SimpleNamespace, existing_output: bool):
    if existing_output:
        entry_point.output.mkdir()
    options = ["--parse-mode", "single", "--inference-server-endpoint", "http://served/v1"]
    if not entry_point.tutorial:
        options.extend(["--num-replicas", "1", "--inference-server-num-gpus", "1"])
    raises = entry_point.tutorial and existing_output
    with pytest.raises(FileExistsError, match="already exists") if raises else nullcontext():
        entry_point.invoke(*options)
    assert entry_point.hooks.run.call_count == int(not existing_output)
    if not existing_output:
        assert isinstance(entry_point.hooks.run.call_args.args[0], PDFPageExecutor)
    assert entry_point.output.is_dir()


@pytest.mark.parametrize(
    ("mode", "fault"),
    [
        ("document", "missing-manifest"),
        ("document", "manifest-directory"),
        ("document", "unwritable-output"),
        ("page", "existing-output"),
        ("page", "unwritable-output"),
    ],
)
def test_invalid_input_fails_before_managed_serving(
    monkeypatch: pytest.MonkeyPatch,
    entry_point: SimpleNamespace,
    mode: str,
    fault: str,
):
    page_mode = mode == "page"
    tmp_path = entry_point.output.parent
    settings = {"nemotron_parse_path": tmp_path / "model"}
    if fault in {"missing-manifest", "manifest-directory"}:
        error, message = OSError, r"input\.jsonl"
        manifest = tmp_path / "input.jsonl"
        if fault == "manifest-directory":
            manifest.mkdir()
        settings["source"] = manifest
    elif fault == "existing-output":
        error, message = FileExistsError, "already exists"
        entry_point.output.mkdir()
    else:
        error, message = PermissionError, "output denied"
        probe = Mock(side_effect=PermissionError("output denied"))
        monkeypatch.setattr("pipeline_utils.make_named_temporary_file", probe)

    invoke = partial(entry_point.invoke, page_mode=page_mode, **settings)
    if entry_point.tutorial or (not page_mode and fault == "unwritable-output"):
        with pytest.raises(error, match=message):
            invoke()
    else:
        with capture_logs() as logs:
            assert invoke() == 1
        assert re.search(message, logs.getvalue())
    if not entry_point.tutorial:
        results = entry_point.report.call_args.args[0]
        assert not results["metrics"]["is_success"]
    if page_mode:
        assert entry_point.output.exists() == (fault == "existing-output")
    assert entry_point.hooks.mock_calls == []


@pytest.mark.parametrize(("payload", "message"), [("{}", "resolved pdf-page-extraction.v1"), ("{", "Expecting")])
def test_invalid_extraction_config_rejected_before_gpu_discovery(
    entry_point: SimpleNamespace, tmp_path: Path, capsys: pytest.CaptureFixture, payload: str, message: str
):
    config = tmp_path / "invalid-extraction.json"
    config.write_text(payload)

    with pytest.raises(SystemExit) as error:
        entry_point.invoke(nemotron_parse_path=tmp_path / "model", page_budget_extraction_config=config)

    assert error.value.code == 2
    assert message in capsys.readouterr().err
    assert entry_point.hooks.mock_calls == []
    assert not entry_point.output.exists()
