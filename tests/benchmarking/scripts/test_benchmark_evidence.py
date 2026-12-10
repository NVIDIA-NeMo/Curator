# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "benchmarking/scripts"))
import benchmark_evidence as evidence


@pytest.fixture(scope="session")
def shared_ray_cluster() -> None:
    """These identity checks do not start a cluster."""


def test_source_attestation_checks_imported_files_and_dirty_checkout(tmp_path: Path) -> None:
    root, imported = tmp_path / "checkout", tmp_path / "installed"
    (root / "nemo_curator").mkdir(parents=True)
    imported.mkdir()
    for p in (root / "nemo_curator/module.py", imported / "module.py"):
        p.write_text("value = 1\n")
    for cmd in (
        ["git", "init", "-q"],
        ["git", "add", "."],
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.test", "commit", "-qm", "fixture"],
    ):
        subprocess.run(cmd, cwd=root, check=True)  # noqa: S603
    result = evidence.verify_library(root, imported)
    assert result["source_verified"]
    assert len(result["library_revision"]) == 40
    (imported / "module.py").write_text("value = 2\n")
    assert evidence.verify_library(root, imported)["library_revision"] is None
    (root / "nemo_curator/module.py").write_text("value = 3\n")
    assert evidence.verify_library(root, imported)["benchmark_revision"] is None


def test_selection_uses_actual_groups_and_relative_names_not_rescanning(tmp_path: Path) -> None:
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "unused.jsonl").write_text("not selected")
    groups = [[[str(root / "selected.jsonl"), 17]]]
    key, detail = evidence.selection_identity([{"groups": groups}], str(root))
    assert key == evidence.runtime.digest([[["selected.jsonl", 17]]])
    assert "no corpus content hashes" in detail["coverage"]
    assert evidence.selection_identity([], str(root))[0] is None
    assert (
        evidence.selection_identity([{"groups": groups}, {"groups": [[[str(root / "other.jsonl"), 17]]]}], str(root))[
            0
        ]
        is None
    )
    assert evidence.selection_identity([{"groups": [[[str(root / "unknown.jsonl"), -1]]]}], str(root))[0] is None


def test_model_identity_only_hashes_selected_resolved_model_and_preserves_settings(tmp_path: Path) -> None:
    model = tmp_path / "language.bin"
    model.write_bytes(b"actual test model bytes")
    record = {
        "arguments": {
            "input_path": str(tmp_path / "corpus"),
            "fasttext_quality_model_path": str(tmp_path / "unused-missing.bin"),
        },
        "params": {
            "input_path": str(tmp_path / "corpus"),
            "resolved_pipeline": {"stages": [{"filter_obj": {"model_path": str(model), "min_langid_score": 0.3}}]},
        },
        "function": "run_fasttext_filter_benchmark",
        "source_sha256": "test-source",
    }
    receipts = [{"groups": [[[str(tmp_path / "corpus/a.jsonl"), 7]]]}]
    identity, detail = evidence.build_identity(
        record, receipts, {"source_verified": True, "library_revision": "a" * 40}
    )
    assert identity["model_sha256"] == [evidence.runtime.file_digest(model)]
    assert detail["model_files"] == [str(model)]
    previous = identity["recipe_sha256"]
    record["params"]["resolved_pipeline"]["stages"][0]["filter_obj"]["min_langid_score"] = 0.7
    assert (
        evidence.build_identity(record, receipts, {"source_verified": True, "library_revision": "a" * 40})[0][
            "recipe_sha256"
        ]
        != previous
    )
    record["arguments"]["ids_to_remove_path"] = str(tmp_path / "ids")
    identity, detail = evidence.build_identity(
        record, receipts, {"source_verified": True, "library_revision": "a" * 40}
    )
    assert identity["dataset_sha256"] is None
    assert "ID/registry" in detail["limitation"]


def test_disabled_capture_does_not_probe_or_require_output(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CURATOR_BENCHMARK_CAPTURE_EVIDENCE", raising=False)

    @evidence.capture_benchmark
    def workload() -> dict:
        return {"metrics": {"is_success": True}}

    assert workload() == {"metrics": {"is_success": True}}


def test_capture_failure_does_not_change_workload_outcome(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CURATOR_BENCHMARK_CAPTURE_EVIDENCE", "1")
    monkeypatch.setenv("CURATOR_BENCHMARK_EVIDENCE_DIR", str(tmp_path))

    @evidence.capture_benchmark
    def workload() -> dict:
        return {"metrics": {"is_success": True}}

    # This test module is outside the benchmark checkout shape, so capture fails closed.
    assert workload()["metrics"]["is_success"]
    assert json.loads((tmp_path / "evidence-error.json").read_text())["error"]


def test_recipe_separates_source_provenance_and_unknown_workflow_defaults() -> None:
    record = {
        "arguments": {"input_path": "/corpus", "limit": 1},
        "params": {"modifier_recipe": [{"name": "normalize", "setting": 1}]},
        "function": "run_modify_benchmark",
        "source_sha256": "old-source",
    }
    source = {"source_verified": True, "library_revision": "a" * 40}
    first, _ = evidence.build_identity(record, [], source)
    record["source_sha256"] = "new-source"
    source["library_revision"] = "b" * 40
    second, _ = evidence.build_identity(record, [], source)
    assert first["recipe_sha256"] == second["recipe_sha256"]
    record["arguments"]["limit"] = 2
    assert evidence.build_identity(record, [], source)[0]["recipe_sha256"] != first["recipe_sha256"]
    record["params"] = {}
    identity, detail = evidence.build_identity(record, [], source)
    assert identity["recipe_sha256"] is None
    assert "not fully resolved" in detail["recipe_limitation"]
