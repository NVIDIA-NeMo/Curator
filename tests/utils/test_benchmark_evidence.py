# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path

import pytest

from nemo_curator.backends.base import BaseStageAdapter
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.file_partitioning import FilePartitioningStage
from nemo_curator.tasks import EmptyTask, FileGroupTask
from nemo_curator.utils import benchmark_evidence as evidence


@pytest.fixture(scope="session")
def shared_ray_cluster() -> None:
    """These real adapter/partitioner checks run in the current process."""


class Work(ProcessingStage):
    name = "actual_work"

    def process(self, task: FileGroupTask) -> FileGroupTask:
        task._metadata["did_work"] = True
        return task


def test_observation_comes_from_completed_stage_not_probe_actor(tmp_path: Path) -> None:
    stage = Work()
    stage._benchmark_capture = {"directory": str(tmp_path), "scope": "test", "pipeline": "real"}
    task = FileGroupTask(dataset_name="test", data=["file"])
    result = BaseStageAdapter(stage).process_batch([task])
    assert result[0]._metadata["did_work"]
    receipts = list(tmp_path.glob("worker-*.json"))
    assert len(receipts) == 1
    observed = json.loads(receipts[0].read_text())
    assert observed["pid"] == os.getpid()
    assert observed["affinity"] == sorted(os.sched_getaffinity(0))
    assert observed["stage"] == stage.name
    assert observed["stage_source_sha256"] == evidence.file_digest(__file__)
    BaseStageAdapter(stage).process_batch([task])
    assert len(list(tmp_path.glob("worker-*.json"))) == 1


def test_observer_error_preserves_actual_stage_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stage = Work()
    stage._benchmark_capture = {"directory": str(tmp_path), "scope": "error", "pipeline": "real"}

    def broken() -> dict:
        message = "observer unavailable"
        raise RuntimeError(message)

    monkeypatch.setattr(evidence, "observe_process", broken)
    result = BaseStageAdapter(stage).process_batch([FileGroupTask(dataset_name="test", data=["file"])])
    assert result[0]._metadata["did_work"]
    for _ in range(3):
        repeated = BaseStageAdapter(stage).process_batch([FileGroupTask(dataset_name="test", data=["file"])])
        assert repeated[0]._metadata["did_work"]
    assert len(list(tmp_path.glob("error-*.json"))) == 1


def test_partitioner_receipt_matches_emitted_limited_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs, outputs = tmp_path / "input", tmp_path / "receipts"
    inputs.mkdir()
    for n in range(3):
        (inputs / f"{n}.jsonl").write_text('{"text":"hello"}\n')
    stage = FilePartitioningStage(str(inputs), files_per_partition=1, limit=1)
    monkeypatch.setattr(evidence, "active_capture", {"directory": str(outputs), "scope": "test"})
    evidence.bind_stages([stage], "actual_partition")
    tasks = stage.process(EmptyTask())
    receipt = json.loads(next(outputs.glob("selection-*.json")).read_text())
    assert [[row[0] for row in group] for group in receipt["groups"]] == [t.data for t in tasks]
    assert len(receipt["groups"]) == 1
    assert receipt["groups"][0][0][1] == Path(tasks[0].data[0]).stat().st_size


def test_bounded_ids_preserve_types_order_and_stop_after_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time

    import pandas as pd

    from nemo_curator.stages.text.io.reader.parquet import ParquetReaderStage
    from nemo_curator.tasks import DocumentBatch

    assert evidence.id_digest(pd.Series([1, 2]), time.perf_counter()) != evidence.id_digest(
        pd.Series([2, 1]), time.perf_counter()
    )
    assert evidence.id_digest(pd.Series([1]), time.perf_counter()) != evidence.id_digest(
        pd.Series(["1"]), time.perf_counter()
    )
    stage = ParquetReaderStage()
    stage._benchmark_capture = {"directory": str(tmp_path), "scope": "bounded", "removal_id_field": "id"}
    task = FileGroupTask(dataset_name="test", data=["input.parquet"])
    batch = DocumentBatch(dataset_name="test", data=pd.DataFrame({"id": [1, 2]}))
    monkeypatch.setattr(evidence, "_MAX_ATTEST_ROWS", 1)
    evidence.record_reader(stage, task, batch, None)
    evidence.record_reader(stage, task, batch, None)
    assert batch.data["id"].tolist() == [1, 2]
    assert len(list(tmp_path.glob("attestation-error-*.json"))) == 1
    assert not list(tmp_path.glob("reader-ids-*.json"))


def test_real_registry_bytes_ranges_and_raw_cross_root_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from nemo_curator.stages.deduplication.id_generator import IdGeneratorBase

    registries = []
    for label, root, count in (("first", "/root-one", 2), ("changed", "/root-one", 3), ("other-root", "/root-two", 2)):
        directory = tmp_path / label
        monkeypatch.setattr(
            evidence, "active_capture", {"directory": str(directory), "scope": label, "removal_id_field": "id"}
        )
        path = tmp_path / "registry.json"
        original = IdGeneratorBase()
        files = [root + "/input.parquet"]
        original.register_batch(files, count)
        original.to_disk(str(path))
        loaded = IdGeneratorBase.from_disk(str(path))
        assert loaded.get_batch_range(files, None) == [0, count - 1]
        registry = json.loads(next(directory.glob("registry-*.json")).read_text())
        lookup = json.loads(next(directory.glob("lookup-*.json")).read_text())
        assert lookup["key"] == original.hash_files(files)
        assert lookup["registry_sha256"] == registry["registry_sha256"]
        registries.append(registry["registry_sha256"])
    assert len(set(registries)) == 3


@pytest.mark.parametrize(
    "bound", ["_MAX_ATTEST_BYTES", "_MAX_ATTEST_SECONDS", "_MAX_PROCESS_SECONDS", "_MAX_REGISTRY_GROUPS"]
)
def test_evidence_budget_leaves_real_registry_read_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bound: str
) -> None:
    from nemo_curator.stages.deduplication.id_generator import IdGeneratorBase

    generator = IdGeneratorBase()
    generator.register_batch(["input"], 2)
    path = tmp_path / "registry.json"
    generator.to_disk(str(path))
    monkeypatch.setattr(
        evidence, "active_capture", {"directory": str(tmp_path / "proof"), "scope": bound, "removal_id_field": "id"}
    )
    monkeypatch.setattr(evidence, bound, -1)
    loaded = IdGeneratorBase.from_disk(str(path))
    assert loaded.get_batch_range(["input"], None) == [0, 1]
    assert len(list((tmp_path / "proof").glob("attestation-error-*.json"))) == 1


def test_disabled_attestation_does_not_mutate_metadata_or_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pandas as pd

    from nemo_curator.stages.text.io.reader.parquet import ParquetReaderStage
    from nemo_curator.tasks import DocumentBatch

    monkeypatch.setattr(evidence, "active_capture", None)
    stage = ParquetReaderStage()
    task = FileGroupTask(dataset_name="test", data=["input.parquet"])
    batch = DocumentBatch(dataset_name="test", data=pd.DataFrame({"id": [1]}))
    evidence.record_reader(stage, task, batch, None)
    assert batch._metadata == {}
    assert evidence.record_registry({"next_id": 1, "batch_registry": {}}) is None
    assert not list(tmp_path.iterdir())
