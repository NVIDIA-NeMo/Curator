# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise page-task entry points through the real pipeline/writer builder."""

import importlib
import json
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest

from nemo_curator.pipeline import Pipeline
from nemo_curator.tasks import FileGroupTask
from nemo_curator.utils.performance_utils import StagePerfStats
from tests.backends.utils import capture_logs
from tests.config._parse_pdf_cli import TUTORIAL, invoke_cli, load_tutorial, pdf_args
from tests.stages.interleaved.pdf.nemotron_parse._page_budget_helpers import TEST_EXTRACTION_CONFIG, write_manifest


@pytest.fixture(params=["main", "benchmark"])
def entry_point(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    if request.param == "main":
        module = load_tutorial(monkeypatch, "main")
        monkeypatch.setattr(module, "RayDataExecutor", Mock())
        return module
    monkeypatch.syspath_prepend(str(TUTORIAL))
    monkeypatch.syspath_prepend(str(TUTORIAL.parents[2] / "benchmarking/scripts"))
    module = importlib.import_module("nemotron_parse_pdf_benchmark")
    monkeypatch.setattr(module, "setup_executor", Mock())
    monkeypatch.setattr(module, "write_benchmark_results", Mock())
    return module


def run_page_cli(module: ModuleType, monkeypatch: pytest.MonkeyPatch, directory: Path, output: Path, *options: str):
    manifest = write_manifest(directory, [{"file_name": "sample.pdf", "num_pages": 2}])
    config = directory / "extraction.json"
    config.write_text(json.dumps(TEST_EXTRACTION_CONFIG))
    args = pdf_args(
        output,
        "--pages-per-task",
        "64",
        "--page-budget-extraction-config",
        config,
        *options,
        manifest=manifest,
        pdf_dir=directory,
    )
    if module.__name__ != "main":
        args.extend(["--benchmark-results-path", str(directory / "results")])
    return invoke_cli(module, monkeypatch, args)


@pytest.mark.parametrize("existing_output", [False, True])
def test_page_task_entry_points_require_fresh_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, entry_point: ModuleType, existing_output: bool
):
    completed = FileGroupTask(
        dataset_name="pdf",
        data=["sample.parquet"],
        _metadata={"source_files": ["sample.pdf"]},
        _stage_perf=[StagePerfStats(stage_name="nemotron_parse_inference", custom_metrics={"num_valid_pages": 2})],
    )
    run = Mock(return_value=[completed])
    monkeypatch.setattr(Pipeline, "run", run)
    output = tmp_path / "output"
    if existing_output:
        output.mkdir()
    options = ["--parse-mode", "single", "--inference-server-endpoint", "http://served/v1"]
    if entry_point.__name__ != "main":
        monkeypatch.setattr(entry_point, "_available_gpu_count", Mock(side_effect=AssertionError("no GPU probe")))
        options.extend(["--num-replicas", "1", "--inference-server-num-gpus", "1"])
    raises = entry_point.__name__ == "main" and existing_output
    with pytest.raises(FileExistsError, match="already exists") if raises else nullcontext():
        run_page_cli(entry_point, monkeypatch, tmp_path, output, *options)
    assert run.call_count == int(not existing_output)
    assert output.is_dir()


@pytest.mark.parametrize("existing", [True, False], ids=["existing-output", "unwritable-parent"])
def test_invalid_page_output_fails_before_managed_serving(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, entry_point: ModuleType, existing: bool
):
    import pipeline_utils

    output = tmp_path / "output"
    if existing:
        output.mkdir()
        error, message = FileExistsError, "already exists"
    else:
        error, message = PermissionError, "output denied"
        monkeypatch.setattr(pipeline_utils, "make_named_temporary_file", Mock(side_effect=error(message)))
    probe, factory, run = Mock(), Mock(), Mock()
    tutorial = entry_point.__name__ == "main"
    monkeypatch.setattr(entry_point, "get_available_cpu_gpu_resources" if tutorial else "_available_gpu_count", probe)
    monkeypatch.setattr(entry_point, "create_nemotron_parse_inference_server", factory)
    monkeypatch.setattr(Pipeline, "run", run)

    def invoke() -> int | None:
        return run_page_cli(entry_point, monkeypatch, tmp_path, output, "--nemotron-parse-path", "model")

    if tutorial:
        with pytest.raises(error, match=message):
            invoke()
    else:
        with capture_logs() as logs:
            assert invoke() == 1
        assert message in logs.getvalue()
    assert output.exists() == existing
    probe.assert_not_called()
    factory.assert_not_called()
    run.assert_not_called()
