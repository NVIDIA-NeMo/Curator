# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest

from nemo_curator.tasks.file_group import FileGroupTask
from nemo_curator.utils.performance_utils import StagePerfStats

TUTORIAL = Path(__file__).parents[2] / "tutorials/interleaved/nemotron_parse_pdf"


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
    monkeypatch.syspath_prepend(str(TUTORIAL.parents[2] / "benchmarking/scripts"))
    return importlib.import_module("nemotron_parse_pdf_benchmark")


def load_tutorial(monkeypatch: pytest.MonkeyPatch, name: str) -> ModuleType:
    monkeypatch.syspath_prepend(str(TUTORIAL))
    spec = importlib.util.spec_from_file_location(name, TUTORIAL / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def cli_options(**named_options: str | Path | int | None) -> list[str]:
    """Build ordered CLI arguments. A value of None represents a flag without a value."""
    args = []
    for name, value in named_options.items():
        args.append("--" + name.replace("_", "-"))
        if value is not None:
            args.append(str(value))
    return args


def pdf_args(
    output: Path,
    *options: str | Path,
    manifest: str | Path = "input.jsonl",
    pdf_dir: str | Path = ".",
    **named_options: str | Path | int,
) -> list[str]:
    return [
        *cli_options(manifest=manifest, pdf_dir=pdf_dir, output_dir=output),
        *map(str, options),
        *cli_options(**named_options),
    ]


def invoke_cli(module: ModuleType, monkeypatch: pytest.MonkeyPatch, args: list[str]) -> int | None:
    monkeypatch.setattr(sys, "argv", [module.__file__, *args])
    return module.main()


def invoke_pdf(
    module: ModuleType, monkeypatch: pytest.MonkeyPatch, output: Path, *options: str, **settings
) -> int | None:
    return invoke_cli(module, monkeypatch, pdf_args(output, *options, **settings))


def page_task_options(config: Path) -> list[str]:
    from tests.stages.interleaved.pdf.nemotron_parse._page_budget_helpers import TEST_EXTRACTION_CONFIG

    config.write_text(json.dumps(TEST_EXTRACTION_CONFIG))
    return cli_options(pages_per_task=64, page_budget_extraction_config=config)


def deny_output_write(monkeypatch: pytest.MonkeyPatch) -> None:
    probe = Mock(side_effect=PermissionError("output denied"))
    monkeypatch.setattr("pipeline_utils.make_named_temporary_file", probe)
