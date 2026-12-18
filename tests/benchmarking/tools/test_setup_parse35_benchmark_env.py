# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest

SOURCE = Path(__file__).resolve().parents[3] / "benchmarking/tools/setup_parse35_benchmark_env.py"
spec = importlib.util.spec_from_file_location("parse35_setup", SOURCE)
setup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(setup)


@pytest.fixture
def model(tmp_path: Path) -> Path:
    model = tmp_path / "model with spaces"
    model.mkdir()
    (model / "pyproject.toml").write_text('[project]\nname="nemotron-parse"\nversion="3.5.0.post7"\n')
    return model


def test_install_keeps_serving_dependencies_out_of_driver(model: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    install = Mock()
    check = Mock()
    monkeypatch.setattr(setup.subprocess, "run", install)
    monkeypatch.setattr(setup, "check_environment", check)
    monkeypatch.setattr(setup.importlib.metadata, "version", lambda _: "2.57.0")
    monkeypatch.setattr(setup.shutil, "which", lambda _: "/usr/bin/uv")

    setup.setup_environment(model)

    assert [call.args[0] for call in install.call_args_list] == [
        [
            "/usr/bin/uv",
            "--no-config",
            "pip",
            "install",
            "--python",
            sys.executable,
            "ai-dynamo==1.4.2",
            "ray==2.57.0",
        ],
        ["/usr/bin/uv", "--no-config", "pip", "install", "--python", sys.executable, "--no-deps", str(model)],
    ]
    assert all(call.kwargs == {"check": True} for call in install.call_args_list)
    check.assert_called_once()


def test_check_only_never_installs(model: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    install = Mock(side_effect=AssertionError("check must not install"))
    check = Mock()
    monkeypatch.setattr(setup.subprocess, "run", install)
    monkeypatch.setattr(setup, "check_environment", check)
    setup.setup_environment(model, check_only=True)
    check.assert_called_once()
    install.assert_not_called()


def test_missing_model_fails_before_install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    install = Mock()
    monkeypatch.setattr(setup.subprocess, "run", install)
    with pytest.raises(ValueError, match="complete local model repository"):
        setup.setup_environment(tmp_path)
    install.assert_not_called()


def test_install_failure_stops_before_parser_install(model: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    install = Mock(side_effect=subprocess.CalledProcessError(1, "uv"))
    monkeypatch.setattr(setup.subprocess, "run", install)
    monkeypatch.setattr(setup.importlib.metadata, "version", lambda _: "2.57.0")
    monkeypatch.setattr(setup.shutil, "which", lambda _: "/usr/bin/uv")
    with pytest.raises(subprocess.CalledProcessError):
        setup.setup_environment(model)
    assert install.call_count == 1


@pytest.mark.parametrize("package", ["ai-dynamo", "ai-dynamo-runtime", "nemotron-parse"])
def test_check_rejects_incompatible_packages(package: str, monkeypatch: pytest.MonkeyPatch) -> None:
    versions = {"ai-dynamo": "1.4.2", "ai-dynamo-runtime": "1.4.2", "nemotron-parse": "3.5.0.post7"}
    versions[package] = "0"
    monkeypatch.setattr(setup.importlib.metadata, "version", versions.__getitem__)
    with pytest.raises(RuntimeError, match=package):
        setup.check_environment()


def test_check_requires_client_import(monkeypatch: pytest.MonkeyPatch) -> None:
    versions = {"ai-dynamo": "1.4.2", "ai-dynamo-runtime": "1.4.2", "nemotron-parse": "3.5.0.post7"}
    monkeypatch.setattr(setup.importlib.metadata, "version", versions.__getitem__)
    original_import = setup.importlib.import_module

    def missing_client(name: str) -> ModuleType:
        if name == "nemotron_parse.inference":
            raise ModuleNotFoundError(name)
        return original_import(name)

    monkeypatch.setattr(setup.importlib, "import_module", missing_client)
    with pytest.raises(ModuleNotFoundError, match=r"nemotron_parse\.inference"):
        setup.check_environment()
