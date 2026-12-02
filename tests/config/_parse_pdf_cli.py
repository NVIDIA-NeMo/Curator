# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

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
