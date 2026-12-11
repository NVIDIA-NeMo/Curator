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


def test_declared_comparison_values_do_not_read_inputs(tmp_path: Path) -> None:
    contract = evidence.measurement_contract(
        "cc.unit-test",
        version=1,
        timing="unit test timer",
        comparison_keys=("model_path", "threshold"),
    )
    arguments = {"input_path": "/not-mounted/data", "model_path": "/not-mounted/model", "threshold": 0.3, "limit": 1}
    first = evidence.measurement_metadata(contract, arguments)
    arguments.update(limit=2, output_path=str(tmp_path))
    assert evidence.measurement_metadata(contract, arguments) == first
    arguments["model_path"] = "/other/model"
    assert evidence.measurement_metadata(contract, arguments)["comparison_config"] != first["comparison_config"]
    assert first["dataset_identity"] == {"input_path": "/not-mounted/data"}


def test_copied_runtime_without_git_captures_real_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Reproduce CI's copied script tree, outside a checkout. Git must never be called.
    copied = tmp_path / "runtime.py"
    copied.write_text("""from benchmark_evidence import capture_benchmark
from modifier_benchmark import MEASUREMENT_CONTRACT as NORMAL
from dedup_removal_benchmark import MEASUREMENT_CONTRACT as REMOVAL
from exact_removal_sample_benchmark import MEASUREMENT_CONTRACT as SAMPLE
from nemo_curator.backends.base import BaseStageAdapter
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.tasks import FileGroupTask
class Work(ProcessingStage):
    name = "actual_work"
    def process(self, task):
        task._metadata["done"] = True
        return task
@capture_benchmark(NORMAL)
def workload(input_path, benchmark_results_path=None):
    from nemo_curator.utils.worker_metadata import bind_worker_metadata
    stage = Work()
    with bind_worker_metadata([stage]):
        result = BaseStageAdapter(stage).process_batch([FileGroupTask(dataset_name="test", data=[input_path])])
    assert result[0]._metadata["done"]
    return {"metrics": {"is_success": True}, "params": {"timing_boundary": "actual test workload"}, "tasks": result}
@capture_benchmark(REMOVAL)
def run_removal_benchmark(input_path):
    return workload.__wrapped__(input_path)
@capture_benchmark(SAMPLE, timed_function="run_removal_benchmark")
def run_sample(source, work, max_text_bytes, benchmark_results_path):
    return run_removal_benchmark(str(work / "corpus"))
""")
    spec = importlib.util.spec_from_file_location("copied_runtime", copied)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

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
    assert entry["dataset_identity"]["input_path"] == "/unmounted/corpus"
    assert entry["measurement_contract"] == module.NORMAL
    assert not list((output / "evidence").glob("*/worker-*.json"))
    assert list((output / "evidence").glob("*/identity.json"))
    identities = []
    for label in ("first", "second"):
        assert module.run_sample("/configured/source", tmp_path / label, 1024, output)["metrics"]["is_success"]
        metadata = json.loads((output / "entry.json").read_text())
        identities.append(metadata["dataset_identity"])
        assert json.loads((output / "resources.json").read_text())["workers"]
    assert identities[0] == identities[1]
    assert identities[0] == {"source": "/configured/source"}
    assert metadata["comparison_config"] == {"max_text_bytes": 1024}
    assert metadata["measurement_contract"] == module.SAMPLE
    sys.modules.pop(spec.name)


def test_observation_failure_preserves_workload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken() -> dict:
        message = "resource observation unavailable"
        raise RuntimeError(message)

    monkeypatch.setattr(evidence.runtime, "observe_process", broken)

    @evidence.capture_benchmark(evidence.measurement_contract("cc.test", version=1, timing="test", comparison_keys=()))
    def workload(benchmark_results_path: Path) -> dict:  # noqa: ARG001
        return {"metrics": {"is_success": True}}

    result = workload(tmp_path)
    assert result["metrics"]["is_success"]
    assert result["params"]["measurement_contract"]["id"] == "cc.test"
    assert (
        json.loads((tmp_path / "entry.json").read_text())["measurement_contract"]
        == result["params"]["measurement_contract"]
    )
    assert "resource observation unavailable" in (tmp_path / "evidence-error.json").read_text()


def test_unwritable_capture_destination_does_not_change_result(tmp_path: Path) -> None:
    output = tmp_path / "not-a-directory"
    output.write_text("existing data")

    @evidence.capture_benchmark(evidence.measurement_contract("cc.test", version=1, timing="test", comparison_keys=()))
    def workload(benchmark_results_path: Path) -> dict:  # noqa: ARG001
        return {"metrics": {"is_success": True}}

    assert workload(output)["metrics"]["is_success"]
    assert output.read_text() == "existing data"


def test_recorded_paths_resolve_local_context_without_scanning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    contract = evidence.measurement_contract("cc.test", version=1, timing="test", comparison_keys=("model_path",))
    metadata = evidence.measurement_metadata(contract, {"input_path": "corpus", "model_path": "models/ft.bin"})
    assert metadata["dataset_identity"] == {"input_path": str(tmp_path / "corpus")}
    assert metadata["comparison_config"] == {"model_path": str(tmp_path / "models/ft.bin")}
    metadata = evidence.measurement_metadata(contract, {"input_path": "s3://bucket/corpus", "model_path": None})
    assert metadata["dataset_identity"] == {"input_path": "s3://bucket/corpus"}
    assert metadata["comparison_config"] == {"model_path": None}


def test_export_failure_preserves_measurement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_args) -> list:
        message = "structured export unavailable"
        raise RuntimeError(message)

    monkeypatch.setattr(evidence.TaskPerfUtils, "collect_worker_metadata", broken)

    @evidence.capture_benchmark(evidence.measurement_contract("cc.test", version=1, timing="test", comparison_keys=()))
    def workload(benchmark_results_path: Path) -> dict:  # noqa: ARG001
        return {"metrics": {"is_success": True}}

    result = workload(tmp_path)
    assert result["metrics"]["is_success"]
    assert result["params"]["measurement_contract"]["id"] == "cc.test"
    assert "structured export unavailable" in (tmp_path / "evidence-error.json").read_text()
    assert json.loads((tmp_path / "resources.json").read_text())["workers"] == []
