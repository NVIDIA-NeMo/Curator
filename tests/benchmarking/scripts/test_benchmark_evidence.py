# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "benchmarking/scripts"))
import benchmark_evidence as evidence


@pytest.fixture(scope="session")
def shared_ray_cluster() -> None:
    """Capture tests do not start a cluster."""


def test_installed_version_without_git_or_module_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(evidence.metadata, "version", lambda _name: "1.2.3")
    assert evidence.imported_library() == {"installed_distribution_version": "1.2.3"}


def test_missing_version_falls_back_to_imported_module(monkeypatch: pytest.MonkeyPatch) -> None:
    import nemo_curator

    def missing(name: str) -> str:
        raise evidence.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(evidence.metadata, "version", missing)
    assert evidence.imported_library() == {
        "installed_distribution_version": None,
        "imported_module_path": nemo_curator.__file__,
    }
    monkeypatch.setattr(nemo_curator, "__file__", None)
    assert evidence.imported_library()["imported_module_path"] is None


def test_workload_compares_paths_and_settings_without_reading_inputs(tmp_path: Path) -> None:
    record = {
        "function": "run_filter",
        "arguments": {
            "input_path": "/not-mounted/data",
            "model_path": "/not-mounted/model",
            "limit": 1,
            "output_path": str(tmp_path / "one"),
            "threshold": 0.3,
        },
    }
    first = evidence.workload_identity(record)
    record["arguments"].update(limit=2, output_path=str(tmp_path / "two"))
    assert evidence.workload_identity(record) == first
    record["arguments"]["model_path"] = "/other/model"
    assert evidence.workload_identity(record) != first
    record["arguments"]["model_path"] = "/not-mounted/model"
    record["arguments"]["threshold"] = 0.7
    assert evidence.workload_identity(record) != first


def test_copied_runtime_without_git_captures_real_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Reproduce CI's copied script tree, outside a checkout. Git must never be called.
    copied = tmp_path / "runtime.py"
    copied.write_text("""from benchmark_evidence import capture_benchmark
from nemo_curator.backends.base import BaseStageAdapter
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.tasks import FileGroupTask
class Work(ProcessingStage):
    name = "actual_work"
    def process(self, task):
        task._metadata["done"] = True
        return task
@capture_benchmark
def workload(input_path, benchmark_results_path=None):
    from nemo_curator.utils import benchmark_evidence as runtime
    stage = Work()
    runtime.bind_stages([stage], "actual")
    result = BaseStageAdapter(stage).process_batch([FileGroupTask(dataset_name="test", data=[input_path])])
    assert result[0]._metadata["done"]
    return {"metrics": {"is_success": True}, "params": {"timing_boundary": "actual test workload"}}
@capture_benchmark
def run_removal_benchmark(input_path):
    return workload.__wrapped__(input_path)
@capture_benchmark
def run_sample(source, work, max_text_bytes):
    return run_removal_benchmark(str(work / "corpus"))
""")
    spec = importlib.util.spec_from_file_location("copied_runtime", copied)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    monkeypatch.delenv("CURATOR_BENCHMARK_EVIDENCE_DIR", raising=False)

    # Observe real current-process resources; any subprocess would indicate a regression.
    def forbidden(*_args, **_kwargs) -> None:
        message = "capture must not run Git or other subprocesses"
        raise AssertionError(message)

    monkeypatch.setattr(subprocess, "check_output", forbidden)
    assert module.workload("/unmounted/corpus", tmp_path / "results")["metrics"]["is_success"]
    output = tmp_path / "results"
    assert not (output / "evidence-error.json").exists()
    resources = json.loads((output / "resources.json").read_text())
    assert resources["workers"][0]["stage"] == "actual_work"
    assert "worker_source_verified" not in resources
    provenance = json.loads((output / "provenance.json").read_text())
    assert "source_verified" not in provenance
    assert "installed_distribution_version" in provenance
    entry = json.loads((output / "entry.json").read_text())
    assert entry["workload_identity"]["arguments"]["input_path"] == "/unmounted/corpus"
    assert entry["timer_identity"]["version"] == 4
    assert list((output / "evidence").glob("*/worker-*.json"))
    identities = []
    for label in ("first", "second"):
        monkeypatch.setenv("CURATOR_BENCHMARK_EVIDENCE_DIR", str(output))
        assert module.run_sample("/configured/source", tmp_path / label, 1024)["metrics"]["is_success"]
        metadata = json.loads((output / "entry.json").read_text())
        identities.append(metadata["workload_identity"])
        assert json.loads((output / "resources.json").read_text())["workers"]
    assert identities[0] == identities[1]
    assert identities[0]["arguments"] == {"source": "/configured/source", "max_text_bytes": 1024}
    sys.modules.pop(spec.name)


def test_observation_failure_preserves_workload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CURATOR_BENCHMARK_EVIDENCE_DIR", str(tmp_path))

    def broken() -> dict:
        message = "resource observation unavailable"
        raise RuntimeError(message)

    monkeypatch.setattr(evidence.runtime, "observe_process", broken)

    @evidence.capture_benchmark
    def workload() -> dict:
        return {"metrics": {"is_success": True}}

    assert workload()["metrics"]["is_success"]
    assert "resource observation unavailable" in (tmp_path / "evidence-error.json").read_text()


def test_unwritable_capture_destination_does_not_change_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "not-a-directory"
    output.write_text("existing data")
    monkeypatch.setenv("CURATOR_BENCHMARK_EVIDENCE_DIR", str(output))

    @evidence.capture_benchmark
    def workload() -> dict:
        return {"metrics": {"is_success": True}}

    assert workload()["metrics"]["is_success"]
    assert output.read_text() == "existing data"
