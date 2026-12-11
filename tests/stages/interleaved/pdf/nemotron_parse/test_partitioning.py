# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest

from nemo_curator.backends.ray_actor_pool import RayActorPoolExecutor
from nemo_curator.backends.utils import RayStageSpecKeys
from nemo_curator.backends.xenna import XennaExecutor
from nemo_curator.pipeline import Pipeline
from nemo_curator.stages.interleaved.pdf.nemotron_parse.partitioning import PDFPartitioningStage
from nemo_curator.tasks import EmptyTask
from tests.stages.interleaved.pdf.nemotron_parse.utils import partition, pdf
from tests.utils.nemotron_parse_pdf_helpers import write_manifest


@pytest.mark.parametrize("size", [64, 128])
def test_page_cap_covers_long_and_short_documents_exactly(tmp_path: Path, size: int):
    _, tasks = partition(tmp_path, [pdf("long.pdf", 257), pdf("short.pdf", 3)], size)
    observed = {"long.pdf": [], "short.pdf": []}
    for task in tasks:
        entries = [json.loads(value) for value in task.data]
        assert sum(len(entry["selected_page_indices"]) for entry in entries) <= size
        assert len(entries) <= size
        for entry in entries:
            observed[entry["file_name"]].extend(entry["selected_page_indices"])
    assert observed == {"long.pdf": list(range(257)), "short.pdf": [0, 1, 2]}


@pytest.mark.parametrize("legacy_pdfs_per_task", [1, 8, 100])
def test_pages_are_the_only_packing_limit(tmp_path: Path, legacy_pdfs_per_task: int):
    _, tasks = partition(tmp_path, [pdf(f"{i}.pdf") for i in range(130)], pdfs=legacy_pdfs_per_task)
    assert [len(task.data) for task in tasks] == [64, 64, 2]


def test_range_tasks_preserve_packed_page_identities(tmp_path: Path):
    entries = [pdf("a.pdf", 3), pdf("b.pdf", 5), pdf("c.pdf", 1)]
    manifest = str(write_manifest(tmp_path, entries))
    packed = PDFPartitioningStage(manifest, pages_per_task=4).process(EmptyTask())
    ranges = PDFPartitioningStage(manifest, pages_per_task=4, range_per_task=True).process(EmptyTask())
    assert [task.data[0] for task in ranges] == [entry for task in packed for entry in task.data]
    for task in ranges:
        (raw,) = task.data
        row = json.loads(raw)
        assert task._metadata["pdf_page_chunks"] == {row["file_name"]: row["_page_chunk"]}
        assert task._metadata["source_files"] == [raw]


def test_noncontiguous_selection_is_not_renumbered_or_sorted(tmp_path: Path):
    _, tasks = partition(tmp_path, [{"file_name": "a.pdf", "selected_page_indices": [19, 2, 7, 0]}], 2)
    assert [json.loads(task.data[0])["selected_page_indices"] for task in tasks] == [[19, 2], [7, 0]]


@pytest.mark.parametrize("size", [0, -1, True, 1.5])
def test_invalid_page_cap_fails_before_work(tmp_path: Path, size: int):
    with pytest.raises(ValueError, match="pages_per_task"):
        partition(tmp_path, [pdf("a.pdf")], size)


@pytest.mark.parametrize("other_name", ["a.pdf", "a.png"])
def test_duplicate_document_and_legacy_sample_identity_fail(tmp_path: Path, other_name: str):
    with pytest.raises(ValueError, match="ambiguous sample_id"):
        partition(tmp_path, [pdf("a.pdf"), pdf(other_name)])


def test_default_partitioning_keeps_existing_manifest_contract(tmp_path: Path):
    manifest = write_manifest(tmp_path, [{"file_name": "a.pdf"}, {"file_name": "b.pdf"}])
    stage = PDFPartitioningStage(manifest_path=str(manifest), pdfs_per_task=2)
    tasks = stage.process(EmptyTask())
    assert len(tasks) == 1
    assert "pdf_page_chunks" not in tasks[0]._metadata
    assert [json.loads(entry)["file_name"] for entry in tasks[0].data] == ["a.pdf", "b.pdf"]


@pytest.mark.parametrize("executor_type", [XennaExecutor, RayActorPoolExecutor])
def test_standalone_page_partitioner_can_run_on_other_backends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, executor_type: type
):
    manifest = write_manifest(tmp_path, [pdf("p.pdf", 3)])
    stage = PDFPartitioningStage(manifest_path=str(manifest), pages_per_task=2)
    executor = executor_type()
    # Exercise public pipeline admission and the real stage without launching a cluster.
    monkeypatch.setattr(executor, "execute", lambda stages, _initial_tasks: stages[0].process(EmptyTask()))
    tasks = Pipeline(name="partition", stages=[stage]).run(executor)
    assert [task._metadata["partition_index"] for task in tasks] == [0, 1]


def test_page_mode_does_not_silently_skip_malformed_manifest_records(tmp_path: Path):
    manifest = tmp_path / "bad.jsonl"
    manifest.write_text('{"something_else": "missing.pdf"}\n')
    with pytest.raises(ValueError, match="lacks"):
        PDFPartitioningStage(manifest_path=str(manifest), pages_per_task=64).process(EmptyTask())


@pytest.mark.parametrize("page_budget", [None, 64])
def test_configured_fields_take_precedence_over_manifest_metadata(tmp_path: Path, page_budget: int | None):
    entry = {
        "file_name": "legacy.pdf",
        "local_name": "selected.pdf",
        "original_url": "https://example.test/selected",
        "num_pages": 1,
        "byte_offset": 100,
    }
    stage = PDFPartitioningStage(
        manifest_path=str(write_manifest(tmp_path, [entry])),
        file_name_field="local_name",
        url_field="original_url",
        pages_per_task=page_budget,
    )
    (task,) = stage.process(EmptyTask())
    row = json.loads(task.data[0])
    assert (row["file_name"], row["url"], row["byte_offset"]) == ("selected.pdf", entry["original_url"], 100)


def test_page_budget_does_not_rebind_legacy_positional_partitioner_arguments():
    from nemo_curator.stages.resources import Resources

    stage = PDFPartitioningStage("input.jsonl", 8, 17, "dataset", "file", "files", "url", "legacy", Resources(cpus=2))
    assert (stage.max_pdfs, stage.dataset_name, stage.name) == (17, "dataset", "legacy")
    assert stage.resources.cpus == 2
    assert stage.pages_per_task is None


class TestPDFPartitioningStage:
    def test_worker_defaults(self, tmp_path: Path):
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text(json.dumps({"file_name": "a.pdf"}) + "\n")

        stage = PDFPartitioningStage(manifest_path=str(manifest))

        assert stage.ray_stage_spec()[RayStageSpecKeys.IS_FANOUT_STAGE] is True
        assert stage.num_workers() == 1
        assert stage.xenna_stage_spec() == {}

    def test_simple_manifest(self, tmp_path: Path):
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text(
            json.dumps({"file_name": "a.pdf", "url": "http://a"})
            + "\n"
            + json.dumps({"file_name": "b.pdf", "url": "http://b"})
            + "\n"
        )

        stage = PDFPartitioningStage(
            manifest_path=str(manifest),
            pdfs_per_task=2,
        )
        tasks = stage.process(EmptyTask())
        assert len(tasks) == 1
        assert len(tasks[0].data) == 2

    def test_cc_main_manifest_format(self, tmp_path: Path):
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text(json.dumps({"cc_pdf_file_names": ["001.pdf", "002.pdf"], "url": "http://x"}) + "\n")

        stage = PDFPartitioningStage(
            manifest_path=str(manifest),
            pdfs_per_task=5,
        )
        tasks = stage.process(EmptyTask())
        assert len(tasks) == 1
        entries = [json.loads(e) for e in tasks[0].data]
        assert len(entries) == 2
        assert entries[0]["file_name"] == "001.pdf"

    def test_max_pdfs_limit(self, tmp_path: Path):
        manifest = tmp_path / "manifest.jsonl"
        lines = [json.dumps({"file_name": f"{i}.pdf"}) for i in range(20)]
        manifest.write_text("\n".join(lines) + "\n")

        stage = PDFPartitioningStage(
            manifest_path=str(manifest),
            pdfs_per_task=5,
            max_pdfs=7,
        )
        tasks = stage.process(EmptyTask())
        total_pdfs = sum(len(t.data) for t in tasks)
        assert total_pdfs == 7

    def test_multiple_tasks(self, tmp_path: Path):
        manifest = tmp_path / "manifest.jsonl"
        lines = [json.dumps({"file_name": f"{i}.pdf"}) for i in range(5)]
        manifest.write_text("\n".join(lines) + "\n")

        stage = PDFPartitioningStage(
            manifest_path=str(manifest),
            pdfs_per_task=2,
        )
        tasks = stage.process(EmptyTask())
        assert len(tasks) == 3
        assert len(tasks[0].data) == 2
        assert len(tasks[2].data) == 1

    def test_extra_fields_preserved_in_single_file_entry(self, tmp_path: Path):
        """Extra fields like jsonl_file and byte_offset must be forwarded downstream."""
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text(
            json.dumps({"file_name": "a.pdf", "url": "http://a", "jsonl_file": "x.jsonl", "byte_offset": 42}) + "\n"
        )
        stage = PDFPartitioningStage(manifest_path=str(manifest), pdfs_per_task=5)
        tasks = stage.process(EmptyTask())
        assert len(tasks) == 1
        entry = json.loads(tasks[0].data[0])
        assert entry["jsonl_file"] == "x.jsonl"
        assert entry["byte_offset"] == 42

    def test_unrecognized_line_is_skipped(self, tmp_path: Path):
        """Lines without file_name or cc_pdf_file_names should be skipped with a warning."""
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text(json.dumps({"unknown_key": "value"}) + "\n" + json.dumps({"file_name": "b.pdf"}) + "\n")
        stage = PDFPartitioningStage(manifest_path=str(manifest), pdfs_per_task=5)
        tasks = stage.process(EmptyTask())
        total = sum(len(t.data) for t in tasks)
        assert total == 1
        assert json.loads(tasks[0].data[0])["file_name"] == "b.pdf"

    def test_duplicate_filenames_deduplicated(self, tmp_path: Path):
        """dict.fromkeys deduplication should collapse repeated filenames."""
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text(json.dumps({"cc_pdf_file_names": ["a.pdf", "a.pdf", "b.pdf"], "url": "http://x"}) + "\n")
        stage = PDFPartitioningStage(manifest_path=str(manifest), pdfs_per_task=5)
        tasks = stage.process(EmptyTask())
        entries = [json.loads(e) for e in tasks[0].data]
        assert len(entries) == 2
        assert entries[0]["file_name"] == "a.pdf"
        assert entries[1]["file_name"] == "b.pdf"

    def test_blank_lines_ignored(self, tmp_path: Path):
        """Blank lines in the manifest should be silently skipped."""
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text("\n" + json.dumps({"file_name": "a.pdf"}) + "\n\n")
        stage = PDFPartitioningStage(manifest_path=str(manifest), pdfs_per_task=5)
        tasks = stage.process(EmptyTask())
        assert sum(len(t.data) for t in tasks) == 1
