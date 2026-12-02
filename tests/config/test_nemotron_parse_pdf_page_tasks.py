# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise page-task entry points through the real pipeline/writer builder."""

from contextlib import nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from nemo_curator.pipeline import Pipeline
from tests.backends.utils import capture_logs
from tests.config._parse_pdf_cli import (
    completed_pdf,
    deny_output_write,
    invoke_pdf,
    load_benchmark,
    load_tutorial,
    page_task_options,
)
from tests.stages.interleaved.pdf.nemotron_parse._page_budget_helpers import write_manifest


@pytest.fixture(params=["main", "benchmark"])
def entry_point(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    """Run the real CLI and pipeline builders against one shared on-disk two-page input."""
    tutorial = request.param == "main"
    module = load_tutorial(monkeypatch, "main") if tutorial else load_benchmark(monkeypatch)
    monkeypatch.setattr(module, "RayDataExecutor" if tutorial else "setup_executor", Mock())
    flags = page_task_options(tmp_path / "extraction.json")
    if not tutorial:
        monkeypatch.setattr(module, "write_benchmark_results", Mock())
        flags.extend(["--benchmark-results-path", str(tmp_path / "results")])
    output = tmp_path / "output"
    manifest = write_manifest(tmp_path, [{"file_name": "sample.pdf", "num_pages": 2}])
    invoke = partial(invoke_pdf, module, monkeypatch, output, *flags, manifest=manifest, pdf_dir=tmp_path)
    run = Mock(return_value=[completed_pdf("sample.parquet", num_valid_pages=2)])
    probe = Mock(side_effect=AssertionError("unexpected GPU discovery"))
    server = Mock(side_effect=AssertionError("unexpected managed server"))
    monkeypatch.setattr(Pipeline, "run", run)
    monkeypatch.setattr(module, "get_available_cpu_gpu_resources" if tutorial else "_available_gpu_count", probe)
    monkeypatch.setattr(module, "create_nemotron_parse_inference_server", server)
    return SimpleNamespace(tutorial=tutorial, output=output, invoke=invoke, run=run, probe=probe, server=server)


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
    assert entry_point.run.call_count == int(not existing_output)
    assert entry_point.output.is_dir()


@pytest.mark.parametrize("existing", [True, False], ids=["existing-output", "unwritable-parent"])
def test_invalid_page_output_fails_before_managed_serving(
    monkeypatch: pytest.MonkeyPatch, entry_point: SimpleNamespace, existing: bool
):
    if existing:
        entry_point.output.mkdir()
        error, message = FileExistsError, "already exists"
    else:
        error, message = PermissionError, "output denied"
        deny_output_write(monkeypatch)

    if entry_point.tutorial:
        with pytest.raises(error, match=message):
            entry_point.invoke("--nemotron-parse-path", "model")
    else:
        with capture_logs() as logs:
            assert entry_point.invoke("--nemotron-parse-path", "model") == 1
        assert message in logs.getvalue()
    assert entry_point.output.exists() == existing
    entry_point.probe.assert_not_called()
    entry_point.server.assert_not_called()
    entry_point.run.assert_not_called()
