# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import json
import os
import subprocess
import sys
import tempfile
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


def read_receipts(directory: Path) -> list[dict]:
    return [dict(json.loads(p.read_text()), kind=p.stem.rsplit("-", 1)[0]) for p in directory.glob("*.json")]


def test_actual_workflow_and_built_stage_defaults_are_known(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from nemo_curator.stages.deduplication.exact.workflow import ExactDeduplicationWorkflow
    from nemo_curator.stages.deduplication.fuzzy.workflow import FuzzyDeduplicationWorkflow

    for kind in ("exact", "fuzzy"):
        directory = tmp_path / kind
        directory.mkdir()
        context = {"directory": str(directory / "evidence"), "scope": kind, "workflow_evidence": True}
        monkeypatch.setattr(evidence.runtime, "active_capture", context)
        if kind == "exact":
            workflow = ExactDeduplicationWorkflow(
                output_path=str(directory / "output"), input_path=str(directory / "input")
            )
            pipelines = [workflow._create_input_filegroups(), workflow._create_identification_pipeline(6)]
            function = "run_exact_duplicate_identification_benchmark"
        else:
            workflow = FuzzyDeduplicationWorkflow(
                cache_path=str(directory / "cache"),
                output_path=str(directory / "output"),
                input_path=str(directory / "input"),
            )
            pipelines = [
                workflow._create_minhash_pipeline(True),
                workflow._create_lsh_pipeline(),
                workflow._create_connected_components_pipeline(),
            ]
            function = "run_duplicate_identification_benchmark"
        evidence.runtime.record_workflow(workflow)
        for pipeline in pipelines:
            pipeline.build()
            evidence.runtime.bind_stages(pipeline.stages, pipeline.name)
        receipts = read_receipts(Path(context["directory"]))
        assert not [r for r in receipts if r["kind"] == "attestation-error"], receipts
        resolved = evidence.workflow_identity(receipts, {}, function)
        assert resolved
        record = {"function": function, "arguments": {"input_path": str(directory / "input")}, "params": {}}
        identity, detail = evidence.build_identity(record, [], {"source_verified": True}, receipts)
        assert identity["recipe_sha256"], detail
        if kind == "exact":
            stages = next(v for k, v in resolved["pipelines"].items() if "deduplication" in k)
            assert stages[0]["settings"]["total_nparts"] == 2
        else:
            assert resolved["workflow"]["settings"]["seed"] == 42
            assert resolved["workflow"]["settings"]["char_ngrams"] == 24
            assert resolved["workflow"]["settings"]["minhashes_per_band"] == 13
        changed = json.loads(json.dumps(receipts))
        next(r for r in changed if "workflow" in r)["workflow"]["settings"]["text_field"] = "changed"
        assert evidence.workflow_identity(changed, {}, function) != resolved
        assert evidence.workflow_identity(receipts[:-1], {}, function) is None


def tiny_removal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple:
    import pandas as pd
    from dedup_removal_benchmark import MeasuredRemovalWorkflow

    from nemo_curator.stages.file_partitioning import FilePartitioningStage
    from nemo_curator.stages.text.deduplication.removal import TextDuplicatesRemovalStage
    from nemo_curator.stages.text.io.reader.parquet import ParquetReaderStage
    from nemo_curator.tasks import EmptyTask

    corpus, receipt_dir = tmp_path / "corpus", tmp_path / "receipts"
    corpus.mkdir()
    pd.DataFrame({"text": ["a", "b", "c"], "_curator_dedup_id": [0, 1, 2]}).to_parquet(corpus / "input.parquet")
    ids = tmp_path / "ids.parquet"
    pd.DataFrame({"id": [1, 999]}).to_parquet(ids)
    calls = []
    original_read = pd.read_parquet

    def observed_read(path: str | Path, **kwargs) -> pd.DataFrame:
        calls.append(str(path))
        return original_read(path, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", observed_read)
    context = {
        "directory": str(receipt_dir),
        "scope": "removal",
        "workflow_evidence": True,
        "removal_id_field": "_curator_dedup_id",
    }
    monkeypatch.setattr(evidence.runtime, "active_capture", context)
    workflow = MeasuredRemovalWorkflow(
        input_path=str(corpus), ids_to_remove_path=str(ids), output_path=str(tmp_path / "output")
    )
    evidence.runtime.record_workflow(workflow)
    partitioner = FilePartitioningStage(str(corpus), files_per_partition=1, file_extensions=[".parquet"])
    reader = ParquetReaderStage()
    removal = TextDuplicatesRemovalStage(str(ids))
    evidence.runtime.bind_stages([partitioner, reader, removal], "actual-removal")
    task = partitioner.process(EmptyTask())[0]
    batch = reader.process(task)
    result = removal.process(batch)
    assert calls == [str(corpus / "input.parquet"), str(ids)]
    assert result.data["text"].tolist() == ["a", "c"]
    receipts = read_receipts(receipt_dir)
    record = {
        "function": "run_removal_benchmark",
        "arguments": {"input_path": str(corpus), "ids_to_remove_path": str(ids)},
        "params": {},
        "metrics": {"num_input_documents": 3},
    }
    selections = [r for r in receipts if r["kind"] == "selection"]
    return record, selections, receipts


def test_real_parquet_and_registry_inputs_attest_only_actual_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pandas as pd

    record, selections, receipts = tiny_removal(tmp_path, monkeypatch)
    source = {"source_verified": True}
    first, coverage = evidence.build_identity(record, selections, source, receipts)
    assert first["dataset_sha256"], coverage
    assert first["recipe_sha256"], coverage
    assert coverage["removal_attestation"]["groups"] == 1
    assert first == evidence.build_identity(record, selections, source, list(reversed(receipts)))[0]
    from nemo_curator.stages.text.deduplication.removal import TextDuplicatesRemovalStage
    from nemo_curator.stages.text.io.reader.parquet import ParquetReaderStage
    from nemo_curator.tasks import FileGroupTask

    for label, selected, expected in (
        ("unused", [1, 888], ["a", "c"]),
        ("selected", [2, 888], ["a", "b"]),
        ("all", [0, 1, 2], []),
    ):
        pd.DataFrame({"id": selected}).to_parquet(record["arguments"]["ids_to_remove_path"])
        context = dict(evidence.runtime.active_capture, directory=str(tmp_path / label))
        monkeypatch.setattr(evidence.runtime, "active_capture", context)
        reader, removal = ParquetReaderStage(), TextDuplicatesRemovalStage(record["arguments"]["ids_to_remove_path"])
        evidence.runtime.bind_stages([reader, removal], "actual-removal")
        task = FileGroupTask(dataset_name="test", data=[str(tmp_path / "corpus/input.parquet")])
        batch = reader.process(task)
        assert removal.process(batch).data["text"].tolist() == expected
        latest = read_receipts(Path(context["directory"]))
        combined = [r for r in receipts if r["kind"] not in ("reader-ids", "removal-ids")]
        combined += [r for r in latest if r["kind"] in ("reader-ids", "removal-ids")]
        identity, detail = evidence.build_identity(record, selections, source, combined)
        assert identity["dataset_sha256"], detail
        if label == "unused":
            assert identity["dataset_sha256"] == first["dataset_sha256"]
        else:
            assert identity["dataset_sha256"] != first["dataset_sha256"]
    for kind in ["reader-ids", "removal-ids"]:
        missing = [r for r in receipts if r["kind"] != kind]
        assert evidence.build_identity(record, selections, source, missing)[0]["dataset_sha256"] is None
    record["metrics"]["num_input_documents"] = 4
    assert evidence.build_identity(record, selections, source, receipts)[0]["dataset_sha256"] is None


@pytest.mark.skipif(
    os.getenv("CURATOR_TEST_REAL_ID_ACTOR") != "1", reason="Explicit local Ray actor integration check"
)
def test_actual_registry_actor_and_tiny_jsonl_parquet_readers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: PLR0915
    import pandas as pd
    import ray
    from dedup_removal_benchmark import MeasuredRemovalWorkflow

    from nemo_curator.core.client import RayClient
    from nemo_curator.stages.deduplication.id_generator import (
        IdGeneratorBase,
        create_id_generator_actor,
        kill_id_generator_actor,
    )
    from nemo_curator.stages.file_partitioning import FilePartitioningStage
    from nemo_curator.stages.text.deduplication.removal import TextDuplicatesRemovalStage
    from nemo_curator.stages.text.io.reader.jsonl import JsonlReaderStage
    from nemo_curator.stages.text.io.reader.parquet import ParquetReaderStage
    from nemo_curator.tasks import EmptyTask

    ray_directory = tempfile.TemporaryDirectory(prefix="nmc-id-")
    client = RayClient(
        num_cpus=2,
        num_gpus=0,
        object_store_memory=256 * 1024**2,
        include_dashboard=False,
        enable_object_spilling=False,
        ray_temp_dir=ray_directory.name,
        ray_stdouterr_capture_file=str(tmp_path / "ray.log"),
    )
    client.start()
    try:
        identities, raw_registries = [], []
        for label, format_name, reader_type in (
            ("one", "jsonl", JsonlReaderStage),
            ("parquet", "parquet", ParquetReaderStage),
            ("two", "jsonl", JsonlReaderStage),
        ):
            directory = tmp_path / label
            corpus = directory / "corpus"
            corpus.mkdir(parents=True)
            input_file = corpus / ("input." + format_name)
            frame = pd.DataFrame({"text": ["a", "b", "c"]})
            if format_name == "jsonl":
                frame.to_json(input_file, orient="records", lines=True)
            else:
                frame.to_parquet(input_file)
            ids = directory / "ids.parquet"
            pd.DataFrame({"id": [1, 999]}).to_parquet(ids)
            context = {
                "directory": str(directory / "receipts"),
                "scope": label,
                "workflow_evidence": True,
                "removal_id_field": "_curator_dedup_id",
            }
            monkeypatch.setattr(evidence.runtime, "active_capture", context)
            generator = IdGeneratorBase()
            generator.register_batch([str(input_file)], 3)
            registry_path = directory / "registry.json"
            generator.to_disk(str(registry_path))
            workflow = MeasuredRemovalWorkflow(
                input_path=str(corpus),
                ids_to_remove_path=str(ids),
                output_path=str(directory / "output"),
                input_filetype=format_name,
                id_generator_path=str(registry_path),
                input_files_per_partition=1,
            )
            evidence.runtime.record_workflow(workflow)
            create_id_generator_actor(str(registry_path))
            ray.init(address="auto", ignore_reinit_error=True)
            try:
                partitioner = FilePartitioningStage(
                    str(corpus), files_per_partition=1, file_extensions=["." + format_name]
                )
                reader, removal = reader_type(_assign_ids=True), TextDuplicatesRemovalStage(str(ids))
                evidence.runtime.bind_stages([partitioner, reader, removal], "actual-removal")
                reader.setup()
                batch = reader.process(partitioner.process(EmptyTask())[0])
                assert batch.to_pandas()["_curator_dedup_id"].tolist() == [0, 1, 2]
                result = removal.process(batch)
                assert result.data["text"].tolist() == ["a", "c"]
                receipts = read_receipts(Path(context["directory"]))
                assert not [r for r in receipts if r["kind"] == "attestation-error"], receipts
                assert next(r for r in receipts if r["kind"] == "reader-ids")["mode"] == "registry"
                record = {
                    "function": "run_removal_benchmark",
                    "arguments": {
                        "input_path": str(corpus),
                        "ids_to_remove_path": str(ids),
                        "output_path": str(directory / "output"),
                        "id_generator_path": str(registry_path),
                    },
                    "params": {},
                    "metrics": {"num_input_documents": 3},
                }
                selection = [r for r in receipts if r["kind"] == "selection"]
                identity, coverage = evidence.build_identity(record, selection, {"source_verified": True}, receipts)
                assert identity["dataset_sha256"], coverage
                assert identity["recipe_sha256"], coverage
                if format_name == "jsonl":
                    identities.append(identity)
                    raw_registries.append(next(r["registry_sha256"] for r in receipts if r["kind"] == "registry"))
                contradictory = copy.deepcopy(receipts)
                extra = copy.deepcopy(next(r for r in receipts if r["kind"] == "lookup"))
                extra["range"] = [10, 12]
                contradictory.append(extra)
                assert (
                    evidence.build_identity(record, selection, {"source_verified": True}, contradictory)[0][
                        "dataset_sha256"
                    ]
                    is None
                )
                for kind in ("registry", "lookup", "reader-ids", "removal-ids"):
                    missing = [r for r in receipts if r["kind"] != kind]
                    assert (
                        evidence.build_identity(record, selection, {"source_verified": True}, missing)[0][
                            "dataset_sha256"
                        ]
                        is None
                    )
            finally:
                kill_id_generator_actor()
                ray.shutdown()
        assert identities[0] == identities[1]
        assert raw_registries[0] != raw_registries[1]
    finally:
        ray.shutdown()
        client.stop()
        ray_directory.cleanup()


def test_bounded_real_removal_preserves_output_and_leaves_identity_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(evidence.runtime, "_MAX_ATTEST_ROWS", 1)
    record, selection, receipts = tiny_removal(tmp_path, monkeypatch)
    identity, coverage = evidence.build_identity(record, selection, {"source_verified": True}, receipts)
    assert identity["dataset_sha256"] is None
    assert "failed/bounded" in coverage["limitation"]
    assert len([r for r in receipts if r["kind"] == "attestation-error"]) == 1
