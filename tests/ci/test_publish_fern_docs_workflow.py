# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# /// script
# dependencies = ["pyyaml>=6.0,<7"]
# ///
"""Run the Fern publish workflow's docs tag guard against a fake gh, without network access.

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
WORKFLOW = yaml.safe_load((ROOT / ".github/workflows/publish-fern-docs.yml").read_text())
STEPS = WORKFLOW["jobs"]["publish"]["steps"]
GUARD = next(step for step in STEPS if step.get("id") == "tag")
REPOSITORY = "NVIDIA-NeMo/Curator"
TAG = "refs/tags/docs/v26.09"
TAG_SHA = "1" * 40
MAIN_SHA = "2" * 40
RELEASE_SHA = "3" * 40
OTHER_SHA = "4" * 40
OFF_BRANCH_ERROR = "::error::The tagged commit is not on main or a protected release branch."
UNRESOLVED_ERROR = "::error::Input tag does not name a commit in this repository."

FAKE_GH = r'''#!/usr/bin/env python3
"""Answer `gh api` calls from FAKE_GH_ROUTES like gh does, and record each call."""
import json
import os
import subprocess
import sys

with open(os.environ["FAKE_GH_CALLS"], "a", encoding="utf-8") as calls:
    calls.write(json.dumps(sys.argv[1:]) + "\n")
args = sys.argv[2:]
jq = args[args.index("--jq") + 1] if "--jq" in args else None
path = next(arg for arg in args if not arg.startswith("-") and arg != jq)
default = [422, {"message": f"No commit found for SHA: {path}"}]
status, body = json.loads(os.environ["FAKE_GH_ROUTES"]).get(path, default)
if status != 200:
    print(json.dumps(body))
    print(f"gh: {body['message']} (HTTP {status})", file=sys.stderr)
    sys.exit(1)
if jq is None:
    print(json.dumps(body))
    sys.exit(0)
sys.exit(subprocess.run(["jq", "-r", jq], input=json.dumps(body), text=True, check=False).returncode)
'''


def api(path: str) -> str:
    """Return the REST path of one repository endpoint."""
    return f"repos/{REPOSITORY}/{path}"


def routes(
    statuses: dict[str, str],
    *,
    resolved: str = TAG_SHA,
    main_protected: bool = True,
    protected: tuple[tuple[str, str], ...] = (("main", MAIN_SHA),),
) -> dict[str, list[object]]:
    """Build the API answers for one scenario.

    Args:
        statuses: Compare status of the tagged commit against each branch head SHA.
        resolved: The SHA the commits endpoint returns for the tag.
        main_protected: Whether main reports branch protection.
        protected: ``(name, head SHA)`` of each protected branch the listing returns.

    Returns:
        ``{path: [HTTP status, JSON body]}``.
    """
    listing = [{"name": name, "protected": True, "commit": {"sha": sha}} for name, sha in protected]
    answers: dict[str, list[object]] = {
        api(f"commits/{TAG}"): [200, {"sha": resolved}],
        api("branches/main"): [200, {"name": "main", "protected": main_protected, "commit": {"sha": MAIN_SHA}}],
        api("branches?protected=true&per_page=100"): [200, listing],
    }
    for branch_sha, status in statuses.items():
        answers[api(f"compare/{TAG_SHA}...{branch_sha}")] = [200, {"status": status}]
    return answers


def run_guard(answers: dict[str, list[object]], tag: str = TAG) -> tuple[subprocess.CompletedProcess, str, list]:
    """Run the guard step the way Actions runs a bash step without a shell setting.

    Args:
        answers: The fake gh's API answers.
        tag: The workflow's tag input.

    Returns:
        The finished process, the step's GITHUB_OUTPUT text and the recorded gh calls.
    """
    with tempfile.TemporaryDirectory() as scratch:
        gh = Path(scratch, "gh")
        gh.write_text(FAKE_GH)
        gh.chmod(0o755)
        output = Path(scratch, "output")
        output.touch()
        calls = Path(scratch, "calls")
        calls.touch()
        env = dict(
            os.environ,
            PATH=f"{scratch}{os.pathsep}{os.environ['PATH']}",
            GITHUB_REPOSITORY=REPOSITORY,
            GITHUB_OUTPUT=str(output),
            TAG=tag,
            FAKE_GH_ROUTES=json.dumps(answers),
            FAKE_GH_CALLS=str(calls),
        )
        result = subprocess.run(
            ["bash", "--noprofile", "--norc", "-e", "-c", GUARD["run"]],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        return result, output.read_text(), [json.loads(line) for line in calls.read_text().splitlines()]


@unittest.skipUnless(shutil.which("jq"), "jq applies the gh --jq filters")
class DocsTagGuard(unittest.TestCase):
    """Publish a docs tag only from a commit on main or a protected release branch."""

    def test_guard_feeds_the_only_checkout(self) -> None:
        """The guard runs for a tag, before the only checkout, which uses its verified SHA."""
        checkouts = [index for index, step in enumerate(STEPS) if "actions/checkout" in step.get("uses", "")]
        assert len(checkouts) == 1
        assert STEPS.index(GUARD) < checkouts[0]
        assert all("uses" not in step for step in STEPS[: STEPS.index(GUARD)])
        assert GUARD["if"] == "inputs.tag != ''"
        assert STEPS[checkouts[0]]["with"]["ref"] == "${{ steps.tag.outputs.sha }}"
        for step in STEPS:
            with self.subTest(step=step.get("name")):
                assert "inputs.tag" not in json.dumps(step.get("with", {}))

    def test_commit_on_main_passes_without_listing_branches(self) -> None:
        """A tag on main's history publishes its commit and never lists other branches."""
        for status in ("identical", "ahead"):
            with self.subTest(status=status):
                result, output, calls = run_guard(routes({MAIN_SHA: status}))
                assert result.returncode == 0, result.stdout + result.stderr
                assert output == f"sha={TAG_SHA}\n"
                assert not any(api("branches?protected=true&per_page=100") in call for call in calls)

    def test_commit_on_a_release_branch_passes(self) -> None:
        """A tag on a protected rX.Y.Z release branch, with any number of digits, publishes its commit."""
        for name in ("r1.4.0", "r0.10.0"):
            with self.subTest(branch=name):
                answers = routes(
                    {MAIN_SHA: "diverged", RELEASE_SHA: "ahead"},
                    protected=(("main", MAIN_SHA), (name, RELEASE_SHA)),
                )
                result, output, _ = run_guard(answers)
                assert result.returncode == 0, result.stdout + result.stderr
                assert output == f"sha={TAG_SHA}\n"

    def test_commit_only_on_another_protected_branch_fails(self) -> None:
        """A protected branch that is neither main nor a release branch never vouches for a tag."""
        names = (
            "deploy-release/982ddf9f-d016-43ce-935f-ef7d9552bb60",
            "nemo-rl-bump-1234",
            "fake-release/982ddf9f-d016-43ce-935f-ef7d9552bb60",
            "main-legacy",
            "dev/0.3.0",
            "r1.4.0rc0",
            "r0.1.0-rc",
            "core_r1.4.0",
            "v1.4.0",
        )
        for name in names:
            with self.subTest(branch=name):
                answers = routes(
                    {MAIN_SHA: "diverged", RELEASE_SHA: "behind", OTHER_SHA: "ahead"},
                    protected=(("main", MAIN_SHA), ("r1.4.0", RELEASE_SHA), (name, OTHER_SHA)),
                )
                result, output, calls = run_guard(answers)
                assert result.returncode != 0
                assert output == ""
                assert OFF_BRANCH_ERROR in result.stdout
                assert not any(OTHER_SHA in json.dumps(call) for call in calls)

    def test_commit_off_protected_branches_fails(self) -> None:
        """A tag on no release branch, or on an unprotected main, fails before any checkout."""
        scenarios = {
            "diverged": routes(
                {MAIN_SHA: "diverged", RELEASE_SHA: "behind"},
                protected=(("main", MAIN_SHA), ("r1.4.0", RELEASE_SHA)),
            ),
            "unprotected main": routes({MAIN_SHA: "ahead"}, main_protected=False, protected=()),
        }
        for name, answers in scenarios.items():
            with self.subTest(scenario=name):
                result, output, _ = run_guard(answers)
                assert result.returncode != 0
                assert output == ""
                assert OFF_BRANCH_ERROR in result.stdout

    def test_unresolved_tag_fails_without_echoing_input(self) -> None:
        """A tag that names no commit fails with a fixed message that does not repeat the input."""
        payload = "::warning::injected"
        cases = {
            "unknown tag": (f"{TAG}\n{payload}", routes({})),
            "short sha": (TAG, routes({}, resolved="1234567")),
        }
        for name, (tag, answers) in cases.items():
            with self.subTest(case=name):
                result, output, _ = run_guard(answers, tag=tag)
                assert result.returncode != 0
                assert output == ""
                assert UNRESOLVED_ERROR in result.stdout
                assert payload not in result.stdout + result.stderr


if __name__ == "__main__":
    unittest.main()
