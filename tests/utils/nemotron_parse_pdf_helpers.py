# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from nemo_curator.core.serve.dynamo.infra import engine_kwargs_to_cli_flags
from nemo_curator.tasks.file_group import FileGroupTask
from nemo_curator.utils.performance_utils import StagePerfStats

REPO_ROOT = Path(__file__).parents[2]
TUTORIAL = REPO_ROOT / "tutorials/interleaved/nemotron_parse_pdf"

TEST_EXTRACTION_CONFIG = {
    "schema": "pdf-page-extraction.v1",
    "parser": {"version": "test-parser", "source_sha256": "a" * 64},
    "model": {"revision": "test-immutable-model", "artifacts_sha256": "b" * 64},
    "request": {
        "model": "model@immutable",
        "stage": "fullpage",
        "prompt": "test prompt",
        "generation": {"max_tokens": 8744, "temperature": 0.2, "seed": 0},
    },
    "render": {
        "dpi": 300,
        "proc_size": [2048, 1664],
        "timeout_s": 60,
        "recovery_budget_s": 120,
        "retry_timeout_s": 60,
        "max_attempts": 7,
    },
    "transport": {"request_timeout_s": 300.0, "max_retries": 3, "retry_base_delay_s": 1.0},
    "projection": {"schema": "pdf-page-budget.v1", "min_crop_px": 10},
}


def write_manifest(tmp_path: Path, entries: list[dict]) -> Path:
    manifest = tmp_path / "manifest.jsonl"
    records = [
        {
            "source_locator": f"file:///corpus/{entry['file_name']}",
            "source_version": "test-immutable-version",
            "url": "https://example.test/document",
            **entry,
        }
        for entry in entries
    ]
    manifest.write_text("".join(json.dumps(entry) + "\n" for entry in records))
    return manifest


def completed_pdf(path: str | Path, *, process_time: float = 0.0, **metrics: int) -> FileGroupTask:
    return FileGroupTask(
        dataset_name="pdf",
        data=[str(path)],
        _metadata={"source_files": ["sample.pdf"]},
        _stage_perf=[
            StagePerfStats(stage_name="nemotron_parse_inference", process_time=process_time, custom_metrics=metrics)
        ],
    )


def load_benchmark(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(TUTORIAL))
    monkeypatch.syspath_prepend(str(REPO_ROOT / "benchmarking/scripts"))
    return importlib.import_module("nemotron_parse_pdf_benchmark")


def load_tutorial(monkeypatch: pytest.MonkeyPatch, name: str) -> ModuleType:
    monkeypatch.syspath_prepend(str(TUTORIAL))
    spec = importlib.util.spec_from_file_location(name, TUTORIAL / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def pdf_args(
    output: Path,
    *options: str | Path,
    manifest: str | Path = "input.jsonl",
    pdf_dir: str | Path = ".",
    **named_options: str | Path | int,
) -> list[str]:
    paths = {"manifest": manifest, "pdf_dir": pdf_dir, "output_dir": output}
    return [*engine_kwargs_to_cli_flags(paths), *map(str, options), *engine_kwargs_to_cli_flags(named_options)]


def invoke_pdf(
    module: ModuleType, monkeypatch: pytest.MonkeyPatch, output: Path, *options: str, **settings
) -> int | None:
    monkeypatch.setattr(sys, "argv", [module.__file__, *pdf_args(output, *options, **settings)])
    return module.main()
