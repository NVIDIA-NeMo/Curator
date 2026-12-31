# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare the Parse 3.5 driver/client environment before starting Ray."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import shutil
import subprocess
import sys
from pathlib import Path


def check_environment() -> None:
    """Check installed driver packages without installing or starting serving."""
    for package, expected in (
        ("ai-dynamo", "1.4.2"),
        ("ai-dynamo-runtime", "1.4.2"),
        ("nemotron-parse", "3.5.0.post7"),
    ):
        actual = importlib.metadata.version(package)
        if actual != expected:
            msg = f"{package}=={expected} required for Parse 3.5, found {actual}"
            raise RuntimeError(msg)
    for module in ("nemotron_parse.inference", "bs4", "cv2", "pypdfium2"):
        importlib.import_module(module)
    from nemo_curator.core.serve.dynamo.vllm import _dynamo_runtime_packages, _vllm_cu130_index_url

    if (
        _dynamo_runtime_packages() != ["ai-dynamo[vllm]==1.4.2"]
        or _vllm_cu130_index_url() != "https://wheels.vllm.ai/0.26.0/cu130"
    ):
        msg = "Parse 3.5 requires the Dynamo 1.4.2 / vLLM 0.26.0 CUDA 13 worker environment"
        raise RuntimeError(msg)
    print(
        json.dumps(
            {
                "driver_versions": {
                    name: importlib.metadata.version(name)
                    for name in ("ai-dynamo", "ai-dynamo-runtime", "nemotron-parse", "ray", "vllm", "torch")
                }
            }
        )
    )


def setup_environment(model_path: Path, *, check_only: bool = False) -> None:
    """Install the model's client package without resolving its serving extras."""
    model_path = model_path.resolve()
    if not (model_path / "pyproject.toml").is_file():
        msg = f"Parse setup requires a complete local model repository with pyproject.toml: {model_path}"
        raise ValueError(msg)
    if not check_only:
        ray_version = importlib.metadata.version("ray")
        uv = shutil.which("uv")
        if uv is None:
            msg = "uv is required to install Parse 3.5 benchmark dependencies"
            raise RuntimeError(msg)
        subprocess.run(  # noqa: S603
            [
                uv,
                "--no-config",
                "pip",
                "install",
                "--python",
                sys.executable,
                "ai-dynamo==1.4.2",
                f"ray=={ray_version}",
            ],
            check=True,
        )
        # The model's serving dependencies belong in the isolated GPU actor environment.
        subprocess.run(  # noqa: S603
            [uv, "--no-config", "pip", "install", "--python", sys.executable, "--no-deps", str(model_path)],
            check=True,
        )
    check_environment()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="Verify only; do not install packages.")
    args = parser.parse_args()
    setup_environment(args.model_path, check_only=args.check)


if __name__ == "__main__":
    main()
