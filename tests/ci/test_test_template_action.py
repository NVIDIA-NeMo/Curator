# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# /// script
# dependencies = ["pyyaml>=6.0,<7"]
# ///
"""Run the test-template container steps against a recording docker, without Docker or GPUs.

Only shell steps from this checkout and the scripts they generate are executed."""

# ruff: noqa: S105, S603

import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
ACTION = yaml.safe_load((ROOT / ".github/actions/test-template/action.yml").read_text())
STEPS = {step.get("name"): step for step in ACTION["runs"]["steps"]}
GPU_GROUPS = json.loads((ROOT / "tests/gpu_test_groups.json").read_text())
EXPRESSION = re.compile(r"\$\{\{\s*(.*?)\s*\}\}")
COMPOSITE_BASH = ["bash", "--noprofile", "--norc", "-eo", "pipefail"]
RUN_ID = "46516704949"
CONTAINER = f"nemo_container_{RUN_ID}"
IMAGE = "registry.example.com/curator:634b9ef0374010203bc3d6abce060db555b6fbab"
DATA_PATHS = ("/data/TestData/sub/TestData", "/data/TestData")
HF_TOKEN = "hf_recordedTokenValue"
VENV_ENV = "/opt/venv/env.sh"
BODY = (
    "\n  set -e\n\n  . /opt/venv/env.sh\n"
    '  GPU_TEST_EXTRAS="{extras}" \\\n'
    '  GPU_TEST_PATHS="{paths}" \\\n'
    "  bash tests/{script}.sh\n"
)

DOCKER = r"""#!/bin/bash
record="$CALLS/$(printf '%04d' "$(find "$CALLS" -type f | wc -l)")"
printf '%s\0' docker "$@" > "$record"
if [[ "$1" == exec ]]; then
  shift
  while [[ "$1" == -* ]]; do shift; done
  shift
  if [[ "$1" == bash && "$2" == -c ]]; then
    PATH="$INNER_BIN:$PATH" /bin/bash -c "${3//"$VENV_ENV"/$FAKE_VENV_ENV}"
  fi
fi
exit 0
"""

INNER_BASH = r"""#!/bin/bash
record="$CALLS/$(printf '%04d' "$(find "$CALLS" -type f | wc -l)")"
printf '%s\0' inner-bash "$@" "GPU_TEST_EXTRAS=$GPU_TEST_EXTRAS" "GPU_TEST_PATHS=$GPU_TEST_PATHS" > "$record"
exit 0
"""


def caller(**overrides: str) -> dict[str, str]:
    """Return the expression values the cicd-main GPU job passes, with overrides.

    Args:
        **overrides: Expression names mapped to replacement values.

    Returns:
        The rendered expression context for one test-template call.
    """
    group = GPU_GROUPS["text"]
    context = {
        "github.run_id": RUN_ID,
        "inputs.HF_TOKEN": HF_TOKEN,
        "inputs.cpu-only": "false",
        "inputs.test-data-path": DATA_PATHS[0],
        "inputs.container-image": IMAGE,
        "inputs.timeout": "40",
        "inputs.is_unit_test": "false",
        "inputs.gpu-test-extras": " ".join(group["extras"]),
        "inputs.gpu-test-paths": " ".join(group["paths"]),
        "inputs.script": "L0_Unit_Test_GPU",
    }
    context.update(overrides)
    return context


def render(text: str, context: dict[str, str]) -> str:
    """Substitute `${{ }}` expressions the way the runner does before a step starts.

    Args:
        text: Step text containing expressions.
        context: Expression names mapped to values.

    Returns:
        The text with every expression replaced.
    """
    return EXPRESSION.sub(lambda match: context[match[1]], text)


def write_executable(path: Path, content: str) -> None:
    """Write an executable script.

    Args:
        path: Destination file.
        content: Script text.
    """
    path.write_text(content)
    path.chmod(0o755)


def read_calls(calls: Path) -> list[list[str]]:
    """Return every recorded command line as its exact argument list.

    Args:
        calls: Directory with one record file per command.

    Returns:
        The recorded argument lists in call order.
    """
    return [path.read_bytes().decode().split("\0")[:-1] for path in sorted(calls.iterdir())]


def expected_calls(context: dict[str, str]) -> list[list[str]]:
    """Build the exact command lines a caller with these inputs produces today.

    Args:
        context: Expression values of the call.

    Returns:
        The docker, docker exec and inner test-script command lines.
    """
    gpu = [] if context["inputs.cpu-only"] == "true" else ["--runtime=nvidia", "--gpus", "all"]
    sleep = int(context["inputs.timeout"]) * 60 + 60
    run = ["docker", "run", "--rm", "-d", "--name", CONTAINER, *gpu, "--shm-size=64g"]
    run += ["--env", f"HF_TOKEN={HF_TOKEN}", "--env", f"RUN_ID={RUN_ID}", "--env", "UV_HTTP_TIMEOUT=60"]
    run += ["--workdir", "/opt/Curator", "--volume", f"{context['inputs.test-data-path']}:/home/TestData"]
    run += [context["inputs.container-image"], "bash", "-c", f"sleep {sleep}"]
    body = BODY.format(
        extras=context["inputs.gpu-test-extras"],
        paths=context["inputs.gpu-test-paths"],
        script=context["inputs.script"],
    )
    return [
        ["docker", "container", "rm", "-f", CONTAINER],
        run,
        ["docker", "exec", "-t", CONTAINER, "bash", "-c", body],
        [
            "inner-bash",
            f"tests/{context['inputs.script']}.sh",
            f"GPU_TEST_EXTRAS={context['inputs.gpu-test-extras']}",
            f"GPU_TEST_PATHS={context['inputs.gpu-test-paths']}",
        ],
    ]


class TemplateRun:
    """Scratch directory with a recording docker for running test-template steps."""

    def __init__(self) -> None:
        """Create the scratch directory, the recorders and the step environment."""
        self.workdir = Path(tempfile.mkdtemp())
        self.calls = self.workdir / "_calls"
        self.calls.mkdir()
        outer, inner = self.workdir / "_bin", self.workdir / "_inner_bin"
        outer.mkdir()
        inner.mkdir()
        write_executable(outer / "docker", DOCKER)
        write_executable(inner / "bash", INNER_BASH)
        fake_venv_env = self.workdir / "_venv_env.sh"
        fake_venv_env.touch()
        self.output = self.workdir / "_github_output"
        self.output.touch()
        self.env = {
            "PATH": f"{outer}:{os.environ['PATH']}",
            "HOME": str(self.workdir),
            "GITHUB_OUTPUT": str(self.output),
            "CALLS": str(self.calls),
            "INNER_BIN": str(inner),
            "VENV_ENV": VENV_ENV,
            "FAKE_VENV_ENV": str(fake_venv_env),
        }

    def step(self, name: str, context: dict[str, str]) -> int:
        """Run one composite `run:` step with its rendered `env:` like the runner.

        Args:
            name: Step name in the action.
            context: Expression values of the call.

        Returns:
            The step's exit code.
        """
        step = STEPS[name]
        env = dict(self.env, **{key: render(str(value), context) for key, value in step.get("env", {}).items()})
        script = self.workdir / "_step.sh"
        script.write_text(render(step["run"], context))
        return subprocess.run(
            [*COMPOSITE_BASH, str(script)], cwd=self.workdir, env=env, capture_output=True, check=False
        ).returncode

    def run_all(self, context: dict[str, str]) -> list[int]:
        """Run Start container, Create run-script and the generated job.sh, stopping at a failure.

        Args:
            context: Expression values of the call.

        Returns:
            The exit code of each command that ran.
        """
        codes = []
        for name in ("Start container", "Create run-script"):
            codes.append(self.step(name, context))
            if codes[-1]:
                return codes
        job = subprocess.run(["/bin/bash", "job.sh"], cwd=self.workdir, env=self.env, capture_output=True, check=False)
        codes.append(job.returncode)
        return codes

    def outputs(self) -> list[str]:
        """Return the lines written to GITHUB_OUTPUT."""
        return self.output.read_text().splitlines()

    def cleanup(self) -> None:
        """Remove the scratch directory."""
        shutil.rmtree(self.workdir, ignore_errors=True)


class TestTemplateInputs(unittest.TestCase):
    """Pin the generated container commands and keep caller inputs out of shell syntax."""

    def scratch(self) -> TemplateRun:
        """Create a scratch run that is removed after the test."""
        run = TemplateRun()
        self.addCleanup(run.cleanup)
        return run

    def sentinel(self) -> Path:
        """Return a fresh path that only an injected command would create."""
        directory = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, directory, True)
        return directory / "sentinel"

    def test_valid_inputs_keep_docker_arguments(self) -> None:
        """Every GPU test group produces today's exact docker, exec and test-script arguments."""
        for group, config in GPU_GROUPS.items():
            for data_path in DATA_PATHS:
                for cpu_only in ("false", "true"):
                    context = caller(
                        **{
                            "inputs.gpu-test-extras": " ".join(config["extras"]),
                            "inputs.gpu-test-paths": " ".join(config["paths"]),
                            "inputs.test-data-path": data_path,
                            "inputs.cpu-only": cpu_only,
                        }
                    )
                    with self.subTest(group=group, data_path=data_path, cpu_only=cpu_only):
                        run = self.scratch()
                        assert run.run_all(context) == [0, 0, 0]
                        assert read_calls(run.calls) == expected_calls(context)
                        assert run.outputs() == ["coverage-prefix=e2e", "timeout_in_seconds=2400"]

    def test_unit_test_prefix_and_timeout(self) -> None:
        """The coverage prefix and timeout outputs follow is_unit_test and timeout."""
        run = self.scratch()
        assert run.step("Create run-script", caller(**{"inputs.is_unit_test": "true", "inputs.timeout": "10"})) == 0
        assert run.outputs() == ["coverage-prefix=unit-test", "timeout_in_seconds=600"]

    def test_hostile_inputs_reach_commands_literally(self) -> None:
        """Quotes, substitutions and newlines arrive as literal values and run nothing.

        The `docker exec` body is shell code, so it carries the escaped form; the inner
        `bash` call receives the literal script path and environment values.
        """
        payloads = (
            "it's",
            "x'; touch {0}; '",
            "x$(touch {0})",
            "x`touch {0}`",
            "x\ntouch {0}",
            'x"; touch {0}; "',
            "a b; touch {0}",
            "x\\",
        )
        fields = (
            "inputs.container-image",
            "inputs.test-data-path",
            "inputs.gpu-test-extras",
            "inputs.gpu-test-paths",
            "inputs.script",
        )
        for field in fields:
            for template in payloads:
                sentinel = self.sentinel()
                context = caller(**{field: template.format(sentinel)})
                with self.subTest(field=field, payload=template):
                    run = self.scratch()
                    assert run.run_all(context) == [0, 0, 0]
                    assert not sentinel.exists()
                    calls, expected = read_calls(run.calls), expected_calls(context)
                    assert len(calls) == len(expected)
                    for index, (call, wanted) in enumerate(zip(calls, expected, strict=True)):
                        end = -1 if call[:2] == ["docker", "exec"] else None
                        assert call[:end] == wanted[:end], f"command {index}"

    def test_invalid_timeouts_fail_before_docker(self) -> None:
        """Non-integer timeouts stop both steps before any arithmetic or docker call."""
        for template in ("a[$(touch {0})]", "1.5", "", "10; touch {0}", "1 0", "40\n"):
            for name in ("Start container", "Create run-script"):
                sentinel = self.sentinel()
                with self.subTest(timeout=template, step=name):
                    run = self.scratch()
                    assert run.step(name, caller(**{"inputs.timeout": template.format(sentinel)})) != 0
                    assert read_calls(run.calls) == []
                    assert not sentinel.exists()
                    assert not (run.workdir / "retry_job.sh").exists()
                    assert not (run.workdir / "job.sh").exists()
                    assert run.outputs() == []


if __name__ == "__main__":
    unittest.main()
