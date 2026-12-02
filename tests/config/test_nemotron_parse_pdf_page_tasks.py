# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise page-task entry points through the real pipeline/writer builder."""

import importlib
import importlib.util
import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest

from nemo_curator.pipeline import Pipeline
from nemo_curator.tasks import FileGroupTask
from nemo_curator.utils.performance_utils import StagePerfStats
from tests.stages.interleaved.pdf.nemotron_parse._page_budget_helpers import TEST_EXTRACTION_CONFIG, write_manifest

ROOT = Path(__file__).parents[2]


@pytest.fixture
def cli_module(monkeypatch: pytest.MonkeyPatch, entry_point: str):
    tutorial = ROOT / "tutorials/interleaved/nemotron_parse_pdf"
    monkeypatch.syspath_prepend(str(ROOT / "benchmarking/scripts"))
    monkeypatch.syspath_prepend(str(tutorial))
    if entry_point == "main":
        spec = importlib.util.spec_from_file_location("page_task_main", tutorial / "main.py")
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
        monkeypatch.setattr(module, "RayDataExecutor", Mock())
    else:
        module = importlib.import_module("nemotron_parse_pdf_benchmark")
        monkeypatch.setattr(module, "setup_executor", Mock())
        monkeypatch.setattr(module, "write_benchmark_results", Mock())
        monkeypatch.setattr(module, "_available_gpu_count", Mock(side_effect=AssertionError("no GPU probe")))
    return module


@pytest.fixture
def serving_mocks(monkeypatch: pytest.MonkeyPatch, cli_module: ModuleType, entry_point: str):
    probe = Mock(side_effect=AssertionError("output validation must precede GPU discovery"))
    factory = Mock(side_effect=AssertionError("output validation must precede serving"))
    probe_name = "get_available_cpu_gpu_resources" if entry_point == "main" else "_available_gpu_count"
    monkeypatch.setattr(cli_module, probe_name, probe)
    monkeypatch.setattr(cli_module, "create_nemotron_parse_inference_server", factory)
    return probe, factory


@pytest.fixture
def page_cli(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cli_module: ModuleType, entry_point: str):
    def run(manifest: Path, output: Path, *options: str) -> None:
        argv = [entry_point, "--manifest", str(manifest), "--pdf-dir", str(tmp_path), "--output-dir", str(output)]
        argv.extend(["--pages-per-task", "64", "--page-budget-extraction-config", str(tmp_path / "extraction.json")])
        if entry_point == "benchmark":
            argv.extend(["--benchmark-results-path", str(tmp_path / "results")])
        monkeypatch.setattr(sys, "argv", [*argv, *options])
        cli_module.main()

    return run


@pytest.mark.parametrize("entry_point", ["main", "benchmark"])
@pytest.mark.parametrize("existing_output", [False, True])
def test_page_task_entry_points_require_fresh_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, entry_point: str, existing_output: bool, page_cli: Callable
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
    manifest = write_manifest(tmp_path, [{"file_name": "sample.pdf", "num_pages": 2}])
    (tmp_path / "extraction.json").write_text(json.dumps(TEST_EXTRACTION_CONFIG))
    options = ["--parse-mode", "single", "--inference-server-endpoint", "http://served/v1"]
    if entry_point == "benchmark":
        options.extend(["--num-replicas", "1", "--inference-server-num-gpus", "1"])
    if entry_point == "main" and existing_output:
        with pytest.raises(FileExistsError, match="already exists"):
            page_cli(manifest, output, *options)
    else:
        page_cli(manifest, output, *options)
    assert run.call_count == int(not existing_output)
    assert output.is_dir()


@pytest.mark.parametrize("entry_point", ["main", "benchmark"])
def test_managed_page_mode_rejects_existing_output_before_serving(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    entry_point: str,
    page_cli: Callable,
    serving_mocks: tuple[Mock, Mock],
):
    probe, factory = serving_mocks
    run = Mock(side_effect=AssertionError("existing output cannot be reused"))
    monkeypatch.setattr(Pipeline, "run", run)
    manifest = tmp_path / "manifest.jsonl"
    manifest.touch()
    options = ["--nemotron-parse-path", str(tmp_path / "model")]
    if entry_point == "main":
        with pytest.raises(FileExistsError, match="already exists"):
            page_cli(manifest, tmp_path, *options)
    else:
        page_cli(manifest, tmp_path, *options)
    probe.assert_not_called()
    factory.assert_not_called()
    run.assert_not_called()


@pytest.mark.parametrize("entry_point", ["main", "benchmark"])
def test_page_mode_unwritable_parent_fails_before_serving(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    entry_point: str,
    page_cli: Callable,
    serving_mocks: tuple[Mock, Mock],
):
    import pipeline_utils

    probe, factory = serving_mocks
    manifest = tmp_path / "manifest.jsonl"
    manifest.touch()
    output = tmp_path / "fresh-output"
    monkeypatch.setattr(
        pipeline_utils, "make_named_temporary_file", Mock(side_effect=PermissionError("output denied"))
    )
    options = ["--nemotron-parse-path", str(tmp_path / "model")]
    if entry_point == "main":
        with pytest.raises(PermissionError, match="output denied"):
            page_cli(manifest, output, *options)
    else:
        page_cli(manifest, output, *options)
    assert not output.exists()
    probe.assert_not_called()
    factory.assert_not_called()
