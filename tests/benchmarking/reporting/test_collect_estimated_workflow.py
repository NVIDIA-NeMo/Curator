# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the staged-file boundary using the renderer's synthetic example."""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarking.reporting import collect_estimated_workflow as collector
from benchmarking.reporting.estimated_workflow import calculate

ROOT = Path(__file__).resolve().parents[3]
REPORTING = ROOT / "benchmarking/reporting"


@pytest.fixture(scope="session")
def shared_ray_cluster() -> None:
    """File collection and rendering do not use Ray."""


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def update(path: Path, change) -> None:  # noqa: ANN001
    value = json.loads(path.read_text())
    change(value)
    write_json(path, value)


@pytest.fixture
def staged(tmp_path: Path) -> Path:
    example = json.loads((REPORTING / "example-input.json").read_text())
    bindings = []
    for index, original in enumerate(example["runs"]):
        run = dict(original)
        entries = run.pop("entries")
        run_path = tmp_path / f"run-{index}.json"
        write_json(run_path, run)
        binding = {"metadata_path": run_path.name, "entries": {}, "entry_metadata": {}}
        for entry in entries:
            name = entry["name"]
            binding["entries"][name] = {}
            for filename, value in entry["artifacts"].items():
                path = tmp_path / f"{index}-{name}-{filename}"
                write_json(path, value)
                binding["entries"][name][filename] = path.name
            params = entry["artifacts"]["results.json"]["params"]
            metadata = {key: params[key] for key in ("measurement_contract", "dataset_identity", "comparison_config")}
            path = tmp_path / f"{index}-{name}-entry.json"
            write_json(path, metadata)
            binding["entry_metadata"][name] = path.name
        bindings.append(binding)
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {"schema_version": 1, "campaign": example["campaign"], "runs": bindings})
    return manifest


def artifact_path(staged: Path, filename: str = "results.json") -> Path:
    binding = json.loads(staged.read_text())["runs"][0]
    return staged.parent / binding["entries"]["modifier_xenna"][filename]


def test_collects_example_and_preserves_measurement_fields(staged: Path):
    source = collector.collect(staged)
    example = json.loads((REPORTING / "example-input.json").read_text())
    assert source["collection"]["status"] == "complete"
    actual = calculate(source)
    expected = calculate(example)
    assert actual["complete"]
    assert actual["totals"] == expected["totals"]
    entry = source["runs"][0]["entries"][0]
    params = entry["artifacts"]["results.json"]["params"]
    for field in ("measurement_contract", "dataset_identity", "comparison_config"):
        assert entry[field] == params[field]
    path = staged.parent / entry["sources"]["results.json"]["path"]
    assert entry["sources"]["results.json"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_preserves_failed_outcome_and_missing_platform(staged: Path):
    update(staged, lambda x: x["runs"].pop())
    update(artifact_path(staged), lambda x: x.update(success=False))
    source = collector.collect(staged)
    assert source["collection"]["status"] == "incomplete"
    assert "Missing current platform: platform-b" in source["collection"]["diagnostics"]
    entry = next(e for e in source["runs"][0]["entries"] if e["name"] == "modifier_xenna")
    assert entry["artifacts"]["results.json"]["success"] is False
    assert not calculate(source)["complete"]


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "1e999"])
def test_rejects_nonfinite(staged: Path, bad: str):
    artifact_path(staged).write_text('{"metrics":{"time_taken_s":' + bad + "}}")
    with pytest.raises(ValueError, match="Out of range float"):
        collector.collect(staged)


def test_duplicate_attempt_is_rejected(staged: Path):
    update(staged, lambda x: x["runs"].append(x["runs"][0]))
    with pytest.raises(ValueError, match="Duplicate run_key"):
        collector.collect(staged)


def test_unknown_artifacts_and_entry_fields_are_rejected(staged: Path):
    update(staged, lambda x: x["runs"][0]["entries"]["modifier_xenna"].update({"unselected.json": "absent.json"}))
    with pytest.raises(ValueError, match="allowlisted"):
        collector.collect(staged)
    update(staged, lambda x: x["runs"][0]["entries"]["modifier_xenna"].pop("unselected.json"))
    path = staged.parent / json.loads(staged.read_text())["runs"][0]["entry_metadata"]["modifier_xenna"]
    update(path, lambda x: x.update(unknown_field="unexpected"))
    with pytest.raises(ValueError, match="Unexpected entry metadata"):
        collector.collect(staged)


def test_collection_coverage_is_separate_from_valid_metrics(staged: Path):
    update(artifact_path(staged), lambda x: x["metrics"].update(time_taken_s=0, input_text_bytes=None))
    source = collector.collect(staged)
    assert source["collection"]["status"] == "complete"
    assert not calculate(source)["complete"]


def test_deadline_preserves_missing_data_and_refuses_overwrite(staged: Path, tmp_path: Path):
    update(staged.parent / "run-0.json", lambda x: x.update(role="history"))
    artifact_path(staged).unlink()
    output = tmp_path / "out"
    assert collector.main(["--manifest", str(staged), "--output-dir", str(output), "--collect-only"]) == 0
    source = json.loads((output / "input.json").read_text())
    assert source["collection"]["status"] == "incomplete"
    assert source["collection"]["wait_limit_seconds"] == 0
    assert "Missing current platform: platform-a" in source["collection"]["diagnostics"]
    entry = next(e for e in source["runs"][0]["entries"] if e["name"] == "modifier_xenna")
    assert "results.json" not in entry["artifacts"]
    with pytest.raises(SystemExit):
        collector.main(["--manifest", str(staged), "--output-dir", str(output), "--collect-only"])


def test_revision_is_optional_and_ci_completion_stays_with_caller(staged: Path):
    update(staged, lambda x: x["campaign"].pop("curator_revision"))
    assert calculate(collector.collect(staged))["complete"]
    update(staged, lambda x: x["runs"][0].update(ci_provenance={"modifier_xenna": "unstaged.json"}))
    with pytest.raises(ValueError, match="Stage CI-completed provenance"):
        collector.collect(staged)


def test_copied_cli_collects_and_renders_without_checkout(staged: Path, tmp_path: Path):
    copied = tmp_path / "portable"
    copied.mkdir()
    for name in (
        "collect_estimated_workflow.py",
        "estimated_workflow.py",
        "estimated_workflow.css",
        "estimated_workflow.js",
    ):
        shutil.copyfile(REPORTING / name, copied / name)
    output = tmp_path / "report"
    subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(copied / "collect_estimated_workflow.py"),
            "--manifest",
            str(staged),
            "--output-dir",
            str(output),
        ],
        check=True,
        cwd=tmp_path,
    )
    analysis = json.loads((output / "analysis.json").read_text())
    assert analysis["complete"]
    assert "SYNTHETIC-EXAMPLE-NOT-A-NIGHTLY" in (output / "report.html").read_text()
    assert not (copied / ".git").exists()


def test_separate_params_metrics_and_retained_json(staged: Path):
    path = artifact_path(staged)
    result = json.loads(path.read_text())
    bindings = json.loads(staged.read_text())
    binding = bindings["runs"][0]
    for field in ("params", "metrics"):
        separate = staged.parent / f"separate-{field}.json"
        write_json(separate, result.pop(field))
        binding["entries"]["modifier_xenna"][f"{field}.json"] = separate.name
    write_json(path, result)
    retained = staged.parent / "identity.json"
    write_json(retained, {"scope": "synthetic-raw-evidence"})
    binding["retained_evidence"] = {"modifier_xenna": {"identity.json": retained.name}}
    write_json(staged, bindings)
    source = collector.collect(staged)
    assert calculate(source)["complete"]
    entry = next(e for e in source["runs"][0]["entries"] if e["name"] == "modifier_xenna")
    assert "identity.json" not in entry["artifacts"]
    assert entry["sources"]["identity.json"]["sha256"] == hashlib.sha256(retained.read_bytes()).hexdigest()


def test_missing_optional_metadata_does_not_block_valid_estimates(staged: Path):
    binding = json.loads(staged.read_text())["runs"][0]
    (staged.parent / binding["entry_metadata"]["modifier_xenna"]).unlink()
    source = collector.collect(staged)
    assert source["collection"]["status"] == "incomplete"
    assert any("Missing entry metadata:" in reason for reason in source["collection"]["diagnostics"])
    assert calculate(source)["complete"]


def test_invalid_json_is_not_treated_as_missing(staged: Path):
    artifact_path(staged).write_text("{truncated")
    with pytest.raises(json.JSONDecodeError):
        collector.collect(staged)
