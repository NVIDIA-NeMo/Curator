# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import os
import re
from collections.abc import Callable
from pathlib import Path
from unittest.mock import Mock

import pyarrow.parquet as pq
import pytest
import ray
from ray import cloudpickle
from ray.data import ActorPoolStrategy, Dataset

from nemo_curator.backends.ray_actor_pool import RayActorPoolExecutor
from nemo_curator.backends.ray_data.executor import RayDataExecutor
from nemo_curator.backends.xenna import XennaExecutor
from nemo_curator.pipeline import Pipeline
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse._early_admission import EarlyAdmissionStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.composite import NemotronParsePDFReader
from nemo_curator.stages.interleaved.pdf.nemotron_parse.executor import (
    PDFPageExecutor,
    PDFRenderAheadAdapter,
    _prepack_source,
)
from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import NemotronParseHTTPClientStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.partitioning import PDFPartitioningStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.postprocess import NemotronParsePostprocessStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.preprocess import PDFPreprocessStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.reassembly import PDFDocumentMergeStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.writer import PDFMergeAndWriteStage
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import EmptyTask, InterleavedBatch, Task
from tests.backends.utils import capture_logs
from tests.stages.interleaved.pdf.nemotron_parse.utils import (
    page_output_writer,
    page_reader,
    page_validator,
    pdf,
    projected_ranges,
    write_manifest,
)


class PassThroughStage(ProcessingStage[Task, Task]):
    name = "pass_through"

    def process(self, task: Task) -> Task:
        return task


def _page_reader(manifest: Path) -> NemotronParsePDFReader:
    return page_reader(manifest_path=str(manifest), pages_per_task=4, overlap_rendering=True, stream_page_tasks=True)


def test_driver_validation_must_follow_distributed_stages(single_pdf_manifest: Path):
    manifest = single_pdf_manifest
    with pytest.raises(ValueError, match="must follow"):
        PDFPageExecutor().execute([page_validator(manifest), PDFDocumentMergeStage()])


def test_page_merge_cannot_execute_without_final_validation():
    with pytest.raises(ValueError, match="Required final driver validation"):
        PDFPageExecutor().execute([PDFDocumentMergeStage()])


@pytest.mark.usefixtures("shared_ray_client")
@pytest.mark.parametrize("executor", [RayDataExecutor, RayActorPoolExecutor, XennaExecutor])
@pytest.mark.parametrize("through_pipeline", [True, False])
def test_real_ray_other_backends_reject_page_stages_before_publishing(
    tmp_path: Path, executor: type, through_pipeline: bool
):
    manifest, chunks = projected_ranges(tmp_path, [pdf("long.pdf", 130), pdf("short.pdf", 3)])
    del chunks[1]
    merger, writer, validator = _page_output_stages(tmp_path, manifest)

    def run(stages: list[ProcessingStage]) -> list[Task] | None:
        if through_pipeline:
            return Pipeline(name="test", stages=stages).run(executor(), chunks)
        return executor().execute(stages, initial_tasks=chunks)

    # Without the final check, a backend that ran these stages would publish short.pdf and report success.
    for stages in ([merger, writer], [PDFMergeAndWriteStage(merger, writer)], [PassThroughStage(), validator]):
        with pytest.raises(TypeError, match="requires PDFPageExecutor"):
            run(stages)
    assert not list((tmp_path / "out").glob("*.parquet"))


@pytest.mark.usefixtures("shared_ray_client")
@pytest.mark.parametrize("stage", ["grouped-merger", "streaming-merger", "validator"])
def test_real_ray_page_stages_refuse_a_backend_that_skips_node_setup(tmp_path: Path, stage: str):
    manifest, chunks = projected_ranges(tmp_path, [pdf(f"{index}.pdf", 2) for index in range(5)])
    del chunks[2]
    writer = page_output_writer(tmp_path / "out")
    if stage == "validator":
        stages = [PassThroughStage(), page_validator(manifest)]
    else:
        stages = [PDFDocumentMergeStage(manifest_path=str(manifest) if stage == "streaming-merger" else None), writer]
    # The test cluster has one node. Ignoring it leaves no node to run setup_on_node, and a task stage has no
    # other setup, so the refusal has to come from the worker that receives the first batch.
    with pytest.raises(ray.exceptions.RayError, match="requires PDFPageExecutor"):
        RayDataExecutor(ignore_head_node=True).execute(stages, initial_tasks=chunks)
    assert not list((tmp_path / "out").glob("*.parquet"))


def test_page_stages_reject_checkpointing_before_processing(tmp_path: Path, single_pdf_stages: list[ProcessingStage]):
    merger, writer, validator = single_pdf_stages
    # A resumed run would replay ranges into a merger that no longer holds their siblings.
    for stages in ([merger, writer, validator], [PDFMergeAndWriteStage(merger, writer), validator]):
        with pytest.raises(ValueError, match="not marked resumable"):
            Pipeline(name="test", stages=stages).run(PDFPageExecutor(), checkpoint_path=tmp_path / "checkpoint")
    assert not list((tmp_path / "out").glob("*.parquet"))


def test_page_executor_admits_its_stages_only_for_its_own_run(
    single_pdf_stages: list[ProcessingStage], monkeypatch: pytest.MonkeyPatch
):
    merger, writer, validator = single_pdf_stages
    fused = PDFMergeAndWriteStage(merger, writer)
    admitted = Mock(side_effect=lambda *_: [fused.setup_on_node(), validator.require_page_executor()])
    monkeypatch.setattr(RayDataExecutor, "execute", admitted)
    PDFPageExecutor().execute([fused, validator])
    admitted.assert_called_once()
    for stage in (merger, fused, validator):
        with pytest.raises(TypeError, match="requires PDFPageExecutor"):
            stage.setup_on_node()
    with pytest.raises(TypeError, match="requires PDFPageExecutor"):
        Pipeline(name="test", stages=[merger]).run()


@pytest.mark.parametrize("streaming", [False, True])
def test_slurm_array_requires_a_complete_pdf_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, streaming: bool
):
    manifest = write_manifest(tmp_path, [pdf("a.pdf", 4)])
    source = PDFPartitioningStage(manifest_path=str(manifest), pages_per_task=2)
    stages = [
        source,
        PDFDocumentMergeStage(manifest_path=str(manifest) if streaming else None),
        page_validator(manifest),
    ]
    execute = Mock(return_value=[])
    monkeypatch.setattr(RayDataExecutor, "execute", execute)
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "0")
    monkeypatch.setenv("SLURM_ARRAY_TASK_COUNT", "2")
    with pytest.raises(ValueError, match="complete document manifest"):
        PDFPageExecutor().execute(stages)
    with pytest.raises(ValueError, match="complete document manifest"):
        PDFPageExecutor().execute([source])
    execute.assert_not_called()

    monkeypatch.setenv("SLURM_ARRAY_TASK_COUNT", "1")
    PDFPageExecutor().execute(stages)
    monkeypatch.setenv("SLURM_ARRAY_TASK_COUNT", "2")
    monkeypatch.setenv("NEMO_CURATOR_SLURM_ARRAY_ENABLED", "0")
    PDFPageExecutor().execute(stages)
    assert execute.call_count == 2


@pytest.mark.parametrize("option", ["max_restarts", "max_task_retries", "num_workers"])
def test_streaming_merge_rejects_replay_or_multiple_workers(single_pdf_manifest: Path, option: str):
    manifest = single_pdf_manifest
    merger = PDFDocumentMergeStage(manifest_path=str(manifest))
    if option == "num_workers":
        merger = merger.with_(num_workers=2)
    else:
        spec = merger.ray_stage_spec()
        spec["ray_remote_args"][option] = 1
        merger = merger.with_(ray_stage_spec=spec)
    message = "one actor" if option == "num_workers" else "max_restarts=0 and max_task_retries=0"
    with pytest.raises(ValueError, match=message):
        PDFPageExecutor().execute([merger, page_validator(manifest)])


@pytest.mark.parametrize("write_in_actor", [False, True])
def test_streaming_merge_forwards_placement_but_prevents_retries(tmp_path: Path, write_in_actor: bool):
    dynamic = iter([{"scheduling_strategy": "SPREAD"}, {"max_task_retries": 1}])
    merger = PDFDocumentMergeStage(manifest_path=str(tmp_path / "manifest.jsonl")).with_(
        ray_stage_spec={"ray_remote_args": {"memory": 1024**3, "ray_remote_args_fn": lambda: next(dynamic)}}
    )
    stage = PDFMergeAndWriteStage(merger, page_output_writer(tmp_path / "out")) if write_in_actor else merger
    dataset = Mock(spec=Dataset)
    PDFPageExecutor()._stage_adapter(stage).process_dataset(dataset)
    options = dataset.map_batches.call_args.kwargs
    assert options["max_task_retries"] == options["max_restarts"] == 0
    assert options["memory"] == 1024**3
    assert options["ray_remote_args_fn"]() == {"scheduling_strategy": "SPREAD"}
    with pytest.raises(ValueError, match="max_task_retries=0"):
        options["ray_remote_args_fn"]()


def test_prefixed_pdf_source_is_left_in_the_distributed_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    source = _page_reader(tmp_path / "manifest.jsonl").decompose_and_apply_with()[0]
    stages = [PassThroughStage(), source, PassThroughStage()]
    distributed = Mock(return_value=[])
    monkeypatch.setattr(RayDataExecutor, "_execute_stages", distributed)
    PDFPageExecutor()._execute_stages(stages, [EmptyTask()])
    assert distributed.call_args.args == (stages, [EmptyTask()])


@pytest.mark.parametrize(
    "options",
    [
        {"runtime_env": {"env_vars": {"PDF_WORKER": "custom"}}},
        {"resources": Resources(cpus=2.0), "num_workers": 2},
        {"ray_stage_spec": {"ray_num_cpus": 0.5}},
    ],
)
def test_pdf_source_with_worker_settings_runs_in_the_distributed_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, options: dict
):
    reader = _page_reader(tmp_path / "manifest.jsonl")
    reader.with_({"pdf_partitioning": options})
    source = reader.decompose_and_apply_with()[0]
    distributed = Mock(return_value=[])
    monkeypatch.setattr(RayDataExecutor, "_execute_stages", distributed)
    stages = [source, PassThroughStage()]
    PDFPageExecutor()._execute_stages(stages, [EmptyTask()])
    assert distributed.call_args.args == (stages, [EmptyTask()])


@pytest.mark.parametrize(("batch_size", "sizes"), [(None, [1, 1, 1]), (2, [2, 1])])
def test_prepacked_pdf_source_processes_each_seed_in_its_configured_batch(
    single_pdf_manifest: Path, batch_size: int | None, sizes: list[int]
):
    source = _page_reader(single_pdf_manifest).decompose_and_apply_with()[0]
    source.batch_size = batch_size
    source.process_batch = Mock(wraps=source.process_batch)
    seeds = [EmptyTask() for _ in range(3)]
    assert len(_prepack_source(source, seeds)) == 3
    assert [len(call.args[0]) for call in source.process_batch.call_args_list] == sizes


@pytest.mark.usefixtures("shared_ray_client")
@pytest.mark.parametrize("actor_source", [False, True])
def test_real_ray_page_partitioner_on_driver_delivers_the_distributed_fanout_without_repartition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, actor_source: bool
):
    manifest = write_manifest(tmp_path, [pdf(f"{i}.pdf", 5) for i in range(6)])
    on_driver = _page_reader(manifest).decompose_and_apply_with()[0]
    on_driver.is_source_stage = True
    slurm_worker_env = {
        "env_vars": {
            "NEMO_CURATOR_SLURM_ARRAY_ENABLED": "1",
            "SLURM_ARRAY_TASK_ID": "0",
            "SLURM_ARRAY_TASK_COUNT": "2",
        },
    }
    if actor_source:
        in_worker = on_driver.with_(
            ray_stage_spec={
                "is_actor_stage": True,
                "ray_num_cpus": 0.5,
                "ray_remote_args": {"ray_remote_args_fn": lambda: {"runtime_env": slurm_worker_env}},
            },
        )
    else:
        in_worker = on_driver.with_(ray_stage_spec={"ray_num_cpus": 0.5}, runtime_env=slurm_worker_env)
    seeds, plans, delivered = {}, {}, {}
    for placement, source in {"driver": on_driver, "worker": in_worker}.items():
        runner = PDFPageExecutor()

        def to_dataset(
            tasks: list[Task], placement: str = placement, build: Callable = runner._tasks_to_dataset
        ) -> Dataset:
            dataset = build(tasks)
            seeds[placement] = (tasks, dataset.num_blocks())
            return dataset

        monkeypatch.setattr(runner, "_tasks_to_dataset", to_dataset)
        with capture_logs() as logs:
            tasks = runner.execute([source, PassThroughStage()])
        plans[placement] = re.findall(r"Execution plan of Dataset.*?:\s*(.+)", logs.getvalue())[-1]
        delivered[placement] = [
            (task._metadata["partition_index"], task.task_id, task.data, task._metadata)
            for task in sorted(tasks, key=lambda task: task._metadata["partition_index"])
        ]

    kind = "Actor" if actor_source else "Task"
    assert plans["worker"].split(" -> ")[:3] == [
        "InputDataBuffer[Input]",
        f"{kind}PoolMapOperator[MapBatches(PDFPartitioningStage{kind})]",
        "TaskPoolMapOperator[StreamingRepartition[num_rows_per_block=1,strict=False]]",
    ]
    assert plans["driver"] == "InputDataBuffer[Input] -> TaskPoolMapOperator[MapBatches(PassThroughStageTask)]"
    seeded, blocks = seeds["driver"]
    assert blocks == len(seeded) == 8
    assert seeds["worker"] == ([EmptyTask()], 1)
    assert [task._metadata["partition_index"] for task in seeded] == list(range(8))
    assert delivered["driver"] == delivered["worker"]
    assert [index for index, *_ in delivered["driver"]] == list(range(8))


@pytest.mark.usefixtures("shared_ray_client")
@pytest.mark.parametrize("on_driver", [True, False])
def test_real_ray_fanout_without_tasks_yields_no_results_on_either_placement(tmp_path: Path, on_driver: bool):
    manifest = tmp_path / "empty.jsonl"
    manifest.write_text("")
    source = _page_reader(manifest).decompose_and_apply_with()[0]
    if not on_driver:
        source = source.with_(ray_stage_spec={"ray_num_cpus": 0.5})
    assert PDFPageExecutor().execute([source, PassThroughStage()]) == []


@pytest.mark.usefixtures("shared_ray_client")
@pytest.mark.parametrize("large", [True, False], ids=["2227-page-document", "five-single-range-documents"])
def test_real_ray_fanin_publishes_and_validates_all_documents(tmp_path: Path, large: bool):
    if large:
        entries = [
            pdf("largest.pdf", 2227),
            pdf("tail.pdf", 3),
            pdf("failed.pdf"),
            {**pdf("empty.pdf", 2), "selected_page_indices": [1]},
        ]
        manifest, chunks = projected_ranges(
            tmp_path, entries, failed={0}, no_elements={1}, text_only=set(range(2, 64))
        )
        chunks.reverse()
        expected_documents, expected_pages = 4, 2232
    else:
        entries = [pdf(f"{index}.pdf", 2) for index in range(5)]
        manifest, chunks = projected_ranges(tmp_path, entries)
        assert len(chunks) == 5
        expected_documents, expected_pages = 5, 10

    merger, writer, validator = _page_output_stages(tmp_path, manifest)
    if large:
        stages = [PDFMergeAndWriteStage(merger, writer), validator]
    else:
        stages = [merger, writer.with_(resources=Resources(cpus=0.5)), validator]
    with capture_logs() as logs:
        results = PDFPageExecutor().execute(stages, initial_tasks=chunks)
    plan = re.findall(r"Execution plan of Dataset.*?:\s*(.+)", logs.getvalue())[-1]
    assert ("PDFMergeAndWriteActor" in plan) is large
    assert ("PDFPageParquetWriterTask" in plan) is not large
    assert len(results) == len({path for task in results for path in task.data}) == expected_documents
    assert all(task._metadata["pdf_page_budget_validation"]["pages"] == expected_pages for task in results)
    # Writing has its own timing in either placement.
    for task in results:
        assert [stats.stage_name for stats in task._stage_perf] == [
            "pdf_document_merge",
            "interleaved_parquet_writer",
            "pdf_page_budget_validation",
        ]


def _page_output_stages(tmp_path: Path, manifest: Path) -> list[ProcessingStage]:
    return [
        PDFDocumentMergeStage(manifest_path=str(manifest)),
        page_output_writer(tmp_path / "out"),
        page_validator(manifest),
    ]


@pytest.fixture
def single_pdf_stages(tmp_path: Path, single_pdf_manifest: Path) -> list[ProcessingStage]:
    return _page_output_stages(tmp_path, single_pdf_manifest)


@pytest.mark.usefixtures("shared_ray_client")
@pytest.mark.parametrize(
    ("missing", "error", "message"),
    [(True, ValueError, "Missing whole PDFs"), (False, ray.exceptions.RayTaskError, "nonoverlapping ranges")],
    ids=["missing-range", "duplicate-range"],
)
def test_real_ray_rejects_missing_or_duplicate_ranges(tmp_path: Path, missing: bool, error: type, message: str):
    manifest, chunks = projected_ranges(tmp_path, [pdf("long.pdf", 130), pdf("short.pdf", 3)])
    assert [chunk._metadata["pdf_chunk"]["pdf_name"] for chunk in chunks] == ["long.pdf"] * 3 + ["short.pdf"]
    if missing:
        del chunks[1]
    else:
        chunks.append(copy.deepcopy(chunks[1]))
    with pytest.raises(error, match=message):
        PDFPageExecutor().execute(_page_output_stages(tmp_path, manifest), initial_tasks=chunks)
    if missing:
        (published,) = (tmp_path / "out").glob("*.parquet")
        assert pq.read_table(published, columns=["pdf_name"])["pdf_name"][0].as_py() == "short.pdf"


class _ExitWithBufferedPDF(PDFDocumentMergeStage):
    def process_batch(self, tasks: list[InterleavedBatch]) -> list[InterleavedBatch]:
        if self._held:
            os._exit(1)
        return super().process_batch(tasks)


@pytest.mark.usefixtures("shared_ray_client")
def test_real_ray_loss_of_buffered_pdf_actor_fails_the_run(tmp_path: Path):
    manifest, chunks = projected_ranges(tmp_path, [pdf("partial.pdf", 4)], size=2)
    _, writer, validator = _page_output_stages(tmp_path, manifest)
    merger = _ExitWithBufferedPDF(manifest_path=str(manifest)).with_(
        ray_stage_spec={"ray_remote_args": {"scheduling_strategy": "SPREAD"}}
    )
    with pytest.raises(ray.exceptions.RayActorError):
        PDFPageExecutor().execute([PDFMergeAndWriteStage(merger, writer), validator], initial_tasks=chunks)
    assert not list((tmp_path / "out").glob("*.parquet"))


@pytest.mark.usefixtures("shared_ray_client")
def test_real_ray_incomplete_unlisted_document_fails_even_when_expected_outputs_exist(tmp_path: Path):
    admitted, unlisted = tmp_path / "admitted", tmp_path / "unlisted"
    admitted.mkdir()
    unlisted.mkdir()
    manifest, expected = projected_ranges(admitted, [pdf("expected.pdf", 2)])
    _, extra = projected_ranges(unlisted, [pdf("unlisted.pdf", 3)], 2)
    with pytest.raises(ray.exceptions.RayTaskError, match="outside the admitted manifest"):
        PDFPageExecutor().execute(_page_output_stages(tmp_path, manifest), initial_tasks=[*expected, extra[0]])


def test_streaming_merge_requires_final_validation_of_the_same_manifest_selection(tmp_path: Path):
    manifest = write_manifest(tmp_path, [pdf("expected.pdf", 2)])
    merge, writer, _ = _page_output_stages(tmp_path, manifest)
    shorter = page_validator(manifest, max_pdfs=1)
    with pytest.raises(ValueError, match="Required final driver validation is missing"):
        PDFPageExecutor().execute([merge, writer, shorter])


def test_grouped_merge_requires_validation_of_the_source_selection(tmp_path: Path):
    manifest = write_manifest(tmp_path, [pdf("first.pdf"), pdf("second.pdf")])
    source = _page_reader(manifest).decompose_and_apply_with()[0]
    with pytest.raises(ValueError, match="Required final driver validation"):
        PDFPageExecutor().execute([source, PDFDocumentMergeStage(), page_validator(manifest, max_pdfs=1)])


def test_explicit_merger_and_default_writer_stay_separate(
    single_pdf_stages: list[ProcessingStage], monkeypatch: pytest.MonkeyPatch
):
    merger, writer, _ = single_pdf_stages
    distributed = Mock(return_value=[])
    monkeypatch.setattr(RayDataExecutor, "_execute_stages", distributed)
    PDFPageExecutor()._execute_stages([merger, writer], [EmptyTask()])
    assert distributed.call_args.args == ([merger, writer], [EmptyTask()])


@pytest.mark.usefixtures("shared_ray_client")
def test_real_ray_empty_upstream_still_fails_final_inventory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    manifest, chunks = projected_ranges(tmp_path, [pdf("lost.pdf", 2)])

    def lose_output(task: InterleavedBatch) -> None:
        assert task.data.num_rows > 0

    stage = NemotronParsePostprocessStage(resources=Resources(cpus=1))
    monkeypatch.setattr(stage, "process", lose_output)
    with pytest.raises(ValueError, match="Missing whole PDFs"):
        PDFPageExecutor().execute([stage, page_validator(manifest)], initial_tasks=chunks)


@pytest.fixture
def render_ahead_stage() -> EarlyAdmissionStage:
    parser = NemotronParseHTTPClientStage(endpoint="http://localhost:8000/v1", model_name="served")
    return EarlyAdmissionStage(PDFPreprocessStage(), parser, stream_page_tasks=True)


@pytest.mark.parametrize("in_flight", [None, 3])
def test_fixed_pool_renders_one_parent_ahead_and_preserves_worker_options(
    render_ahead_stage: EarlyAdmissionStage, in_flight: int | None
) -> None:
    env = {"env_vars": {"EXAMPLE": "1"}}
    stage = render_ahead_stage.with_(num_workers=16, resources=Resources(cpus=3), runtime_env=env)
    dataset = Mock(spec=Dataset)
    dataset.context.max_tasks_in_flight_per_actor = in_flight
    PDFRenderAheadAdapter(stage).process_dataset(dataset)
    (actor_type,) = dataset.map_batches.call_args.args

    assert cloudpickle.loads(cloudpickle.dumps(actor_type)).__name__ == "EarlyAdmissionStageActor"
    assert dataset.map_batches.call_args.kwargs == {
        "batch_size": 1,
        "compute": ActorPoolStrategy(
            size=16, max_tasks_in_flight_per_actor=in_flight or 2, enable_true_multi_threading=True
        ),
        "max_concurrency": 2,
        "num_cpus": 3,
        "runtime_env": env,
    }


def test_autoscaling_pool_retains_rays_in_flight_limit(render_ahead_stage: EarlyAdmissionStage) -> None:
    stage = render_ahead_stage.with_(ray_stage_spec={"min_workers": 2, "max_workers": 8, "initial_workers": 4})
    dataset = Mock(spec=Dataset)
    PDFRenderAheadAdapter(stage).process_dataset(dataset)
    options = dataset.map_batches.call_args.kwargs

    assert options["max_concurrency"] == 2
    assert options["compute"] == ActorPoolStrategy(
        min_size=2, max_size=8, initial_size=4, enable_true_multi_threading=True
    )


@pytest.mark.parametrize(
    ("spec", "message"),
    [({"is_actor_stage": False}, "actor stage"), ({"ray_remote_args": {"max_concurrency": 3}}, "max_concurrency")],
)
def test_incompatible_worker_settings_fail_before_submission(
    render_ahead_stage: EarlyAdmissionStage, spec: dict, message: str
) -> None:
    dataset = Mock(spec=Dataset)
    with pytest.raises(ValueError, match=message):
        PDFRenderAheadAdapter(render_ahead_stage.with_(ray_stage_spec=spec)).process_dataset(dataset)
    dataset.map_batches.assert_not_called()
