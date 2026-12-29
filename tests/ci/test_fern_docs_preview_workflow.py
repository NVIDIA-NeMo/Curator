# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# /// script
# dependencies = ["pyyaml>=6.0,<7"]
# ///
"""Run the Fern preview workflow's input check and its pull request status against a recording gh.

Only shell steps from this checkout and the fake gh they call are executed."""

# ruff: noqa: S603, S607

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = yaml.safe_load((ROOT / ".github/workflows/fern-docs-preview.yml").read_text())
JOBS = WORKFLOW["jobs"]
REPORT = JOBS["report"]
VALIDATE = JOBS["changed-files"]["steps"][0]
REPOSITORY = "NVIDIA-NeMo/Curator"
HEAD_SHA = "ab12" * 10
RUN_URL = f"https://github.com/{REPOSITORY}/actions/runs/1"
RECORDING_GH = '#!/bin/sh\nprintf \'%s\\0\' "$@" > "$GH_CALL"\n'


def run_step(script: str, env: dict[str, str]) -> subprocess.CompletedProcess:
    """Run one step script the way Actions runs a bash step without a shell setting."""
    return subprocess.run(
        ["bash", "--noprofile", "--norc", "-e", "-c", script],
        env=dict(os.environ, **env),
        capture_output=True,
        text=True,
        check=False,
    )


def run_validation(pr_number: str, sha: str) -> tuple[subprocess.CompletedProcess, str]:
    """Run the input check and return the process and its GITHUB_OUTPUT text."""
    with tempfile.TemporaryDirectory() as scratch:
        output = Path(scratch, "output")
        output.touch()
        env = {"PR_NUMBER": pr_number, "HEAD_SHA": sha, "GITHUB_OUTPUT": str(output)}
        return run_step(VALIDATE["run"], env), output.read_text()


def run_report(results: dict[str, str]) -> tuple[subprocess.CompletedProcess, list[str]]:
    """Run the report step for the given job results and return the process and the gh argv.

    Args:
        results: Result of each needed job; a job left out was skipped.

    Returns:
        The finished process and the arguments the step passed to gh.
    """
    needs = {job: {"result": results.get(job, "skipped"), "outputs": {}} for job in REPORT["needs"]}
    with tempfile.TemporaryDirectory() as scratch:
        gh = Path(scratch, "gh")
        gh.write_text(RECORDING_GH)
        gh.chmod(0o755)
        call = Path(scratch, "call")
        env = {
            "PATH": f"{scratch}{os.pathsep}{os.environ['PATH']}",
            "GITHUB_REPOSITORY": REPOSITORY,
            "HEAD_SHA": HEAD_SHA,
            "NEEDS": json.dumps(needs),
            "CONTEXT": WORKFLOW["name"],
            "TARGET_URL": RUN_URL,
            "GH_CALL": str(call),
        }
        result = run_step(REPORT["steps"][0]["run"], env)
        argv = call.read_text().split("\0")[:-1] if call.exists() else []
        return result, argv


@unittest.skipUnless(shutil.which("jq"), "jq reads the needed job results")
class PreviewReport(unittest.TestCase):
    """Report each dispatched preview run as one status on the pull request commit."""

    def test_report_follows_every_job_with_only_statuses_write(self) -> None:
        """The report waits for every job, posts only for valid inputs and gets the SHA through env."""
        assert set(REPORT["needs"]) == set(JOBS) - {"report"}
        assert REPORT["if"] == "always() && needs.changed-files.outputs.inputs-valid == 'true'"
        assert REPORT["permissions"] == {"statuses": "write"}
        assert JOBS["changed-files"]["outputs"]["inputs-valid"] == "${{ steps.inputs.outputs.valid }}"
        assert VALIDATE["id"] == "inputs"
        step = REPORT["steps"][0]
        assert step["env"]["HEAD_SHA"] == "${{ inputs.sha }}"
        assert step["env"]["CONTEXT"] == "${{ github.workflow }}"
        assert "${{" not in step["run"]
        assert WORKFLOW["name"] == "Preview Fern Docs"

    def test_validation_marks_only_valid_inputs(self) -> None:
        """Only a positive PR number and a full lowercase SHA let the report post."""
        cases = {
            ("2710", HEAD_SHA): True,
            ("0", HEAD_SHA): False,
            ("2710", HEAD_SHA.upper()): False,
            ("2710", HEAD_SHA[:12]): False,
            ("2710", HEAD_SHA + "\n"): False,
        }
        for (pr_number, sha), valid in cases.items():
            with self.subTest(pr_number=pr_number, sha=sha):
                result, output = run_validation(pr_number, sha)
                assert (result.returncode == 0) == valid
                assert output == ("valid=true\n" if valid else "")

    def test_status_state_follows_the_needed_jobs(self) -> None:
        """Success when every job passed or was skipped, failure on any failure, error on cancellation."""
        cases = [
            ({"changed-files": "success"}, "success"),
            ({"changed-files": "success", "preview": "success"}, "success"),
            ({"changed-files": "cancelled", "preview": "failure"}, "failure"),
        ]
        for job in REPORT["needs"]:
            cases.append(({"changed-files": "success", job: "failure"}, "failure"))
            cases.append(({"changed-files": "success", job: "cancelled"}, "error"))
        for results, state in cases:
            with self.subTest(results=results):
                result, argv = run_report(results)
                assert result.returncode == 0, result.stderr
                assert argv[:2] == ["api", f"repos/{REPOSITORY}/statuses/{HEAD_SHA}"]
                assert set(argv[2::2]) == {"-f"}
                fields = dict(field.split("=", 1) for field in argv[3::2])
                assert fields["state"] == state
                assert fields["context"] == "Preview Fern Docs"
                assert fields["target_url"] == RUN_URL
                assert fields["description"].startswith("The Fern docs preview ")


if __name__ == "__main__":
    unittest.main()
