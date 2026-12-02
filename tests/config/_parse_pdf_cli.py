# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

TUTORIAL = Path(__file__).parents[2] / "tutorials/interleaved/nemotron_parse_pdf"


def load_tutorial(monkeypatch: pytest.MonkeyPatch, name: str) -> ModuleType:
    monkeypatch.syspath_prepend(str(TUTORIAL))
    spec = importlib.util.spec_from_file_location(name, TUTORIAL / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def pdf_args(
    output: Path, *options: str | Path, manifest: str | Path = "input.jsonl", pdf_dir: str | Path = "."
) -> list[str]:
    return ["--manifest", str(manifest), "--pdf-dir", str(pdf_dir), "--output-dir", str(output), *map(str, options)]


def invoke_cli(module: ModuleType, monkeypatch: pytest.MonkeyPatch, args: list[str]) -> int | None:
    monkeypatch.setattr(sys, "argv", [module.__file__, *args])
    return module.main()
