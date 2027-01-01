# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Duplicates removal benchmarking script for nightly benchmarking framework."""

import argparse
import time
from pathlib import Path
from typing import Any

from benchmark_metadata import capture_benchmark, measurement_contract
from loguru import logger
from text_metrics import measure_written_text
from utils import write_benchmark_results

from nemo_curator.stages.file_partitioning import FilePartitioningStage
from nemo_curator.stages.text.deduplication.removal_workflow import TextDuplicatesRemovalWorkflow
from nemo_curator.stages.text.io.reader.base import BaseFileReader
from nemo_curator.tasks import EmptyTask
from nemo_curator.tasks.utils import TaskPerfUtils


class MeasuredRemovalWorkflow(TextDuplicatesRemovalWorkflow):
    def _generate_stages(self, initial_tasks: list | None = None) -> list:
        stages = super()._generate_stages(initial_tasks)
        self.measurement_reader = next(stage for stage in stages if isinstance(stage, BaseFileReader))
        return stages


# Bump version for operation/metric/timer changes; review comparison_keys for new settings.
# Maintenance guidance: benchmarking/AGENTS.md.
MEASUREMENT_CONTRACT = measurement_contract(
    "cc.fuzzy-removal",
    version=1,
    timing="workflow construction and run including read/remove/write; excludes post-run text measurement, result aggregation/serialization",
    comparison_keys=(
        "executor",
        "input_filetype",
        "output_filetype",
        "id_field",
        "duplicate_id_field",
        "files_per_partition",
        "blocksize",
        "id_generator_path",
        "ids_to_remove_path",
        "use_initial_tasks",
        "use_ray_data_settings",
    ),
)


@capture_benchmark(MEASUREMENT_CONTRACT)
def run_removal_benchmark(  # noqa: PLR0913
    input_path: str,
    ids_to_remove_path: str,
    output_path: str,
    executor: str,
    input_filetype: str = "jsonl",
    output_filetype: str = "parquet",
    id_field: str = "_curator_dedup_id",
    duplicate_id_field: str = "id",
    files_per_partition: int | None = None,
    blocksize: str | None = None,
    id_generator_path: str | None = None,
    use_initial_tasks: bool = False,
    limit: int | None = None,
    use_ray_data_settings: bool = False,
    **kwargs,  # noqa: ARG001
) -> dict[str, Any]:
    """Run the removal benchmark and collect comprehensive metrics."""

    # Setup executor
    # TODO: refactor utils.setup_executor to support this and remove this code
    if executor == "ray_data":
        from nemo_curator.backends.ray_data import RayDataExecutor

        executor_obj = RayDataExecutor()
        if use_ray_data_settings:
            from ray.data import DataContext

            DataContext.get_current().target_max_block_size = 1

    elif executor == "xenna":
        from nemo_curator.backends.xenna import XennaExecutor

        executor_obj = XennaExecutor()
    else:
        msg = f"Executor {executor} not supported"
        raise ValueError(msg)

    # Ensure output directory
    Path(output_path).mkdir(parents=True, exist_ok=True)

    logger.info("Starting removal benchmark")
    run_start_time = time.perf_counter()

    # Validate partitioning: exactly one of files_per_partition or blocksize must be provided
    if (files_per_partition is None) == (blocksize is None):
        msg = "Exactly one of --files-per-partition or --blocksize must be provided"
        raise ValueError(msg)

    # Create and run workflow-backed pipeline
    workflow = MeasuredRemovalWorkflow(
        input_path=input_path,
        ids_to_remove_path=ids_to_remove_path,
        output_path=output_path,
        input_filetype=input_filetype,  # jsonl or parquet
        id_field=id_field,
        input_files_per_partition=files_per_partition,
        input_blocksize=blocksize,
        input_task_limit=limit,
        duplicate_id_field=duplicate_id_field,
        output_filetype=output_filetype,
        id_generator_path=id_generator_path,
        input_kwargs={},
        output_kwargs={},
    )

    initial_tasks = None
    if use_initial_tasks:
        logger.info("Using initial tasks produced by FilePartitioningStage on driver")
        partitioner = FilePartitioningStage(
            file_paths=input_path,
            files_per_partition=files_per_partition,
            blocksize=blocksize,
            file_extensions=[".jsonl", ".json", ".parquet"],
            storage_options=None,
        )
        initial_tasks = partitioner.process(EmptyTask)
        log_msg = f"Initial tasks: {len(initial_tasks)}"
        if limit:
            initial_tasks = initial_tasks[:limit]
            log_msg += f" (limited to {limit})"
        logger.info(log_msg)

    # Run the workflow, extract metrics from the WorkflowRunResult object
    workflow_run_result = workflow.run(executor_obj, initial_tasks=initial_tasks)

    run_time_taken = time.perf_counter() - run_start_time
    num_duplicates_removed = workflow_run_result.get_metadata("num_duplicates_removed") or 0
    text_metrics = measure_written_text(
        workflow_run_result.pipeline_tasks["removal"], executor_obj, workflow.measurement_reader, output_filetype
    )
    removed_documents = text_metrics["num_input_documents"] - text_metrics["num_output_documents"]

    logger.success(f"Benchmark completed in {run_time_taken:.2f}s, removed {num_duplicates_removed} duplicates")
    # Measuring I/O time
    task_metrics = {
        k.replace("_process_time_mean", ""): v
        for k, v in TaskPerfUtils.aggregate_task_metrics(workflow_run_result).items()
        if k.endswith("_process_time_mean")
    }
    reader_key = f"{input_filetype}_reader"
    writer_key = f"{output_filetype}_writer"
    io_time = task_metrics.get(reader_key, 0) + task_metrics.get(writer_key, 0)
    # Keep the legacy I/O ratio independent of the added measurement stages.
    total_time = sum(v for k, v in task_metrics.items() if k not in {"measure_input_text", "measure_output_text"})
    io_percentage = round(io_time * 100 / total_time, 2) if total_time > 0 else 0

    return {
        "params": {
            "input_path": input_path,
            "ids_to_remove_path": ids_to_remove_path,
            "id_generator_path": id_generator_path,
            "input_filetype": input_filetype,
            "output_filetype": output_filetype,
            "text_field": "text",
            "timing_boundary": "workflow construction and run including read/remove/write; excludes post-run text measurement, result aggregation/serialization",
            "fixture_semantics": "IDs/registry supplied by caller; exact-vs-fuzzy lineage must be verified externally",
        },
        "metrics": {
            "is_success": True,
            **text_metrics,
            "num_removed_documents": removed_documents,
            "removal_fraction": removed_documents / text_metrics["num_input_documents"]
            if text_metrics["num_input_documents"]
            else None,
            "time_taken_s": run_time_taken,
            "num_duplicates_removed": num_duplicates_removed,
            "io_percentage": io_percentage,
        },
        "tasks": workflow_run_result,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Removal logic benchmark for nightly benchmarking")
    parser.add_argument("--benchmark-results-path", type=str, required=True, help="Path to benchmark results")
    parser.add_argument("--input-path", type=str, required=True, help="Path to input data")
    parser.add_argument(
        "--ids-to-remove-path", type=str, required=True, help="Path to parquet file with IDs to remove"
    )
    parser.add_argument("--output-path", type=str, required=True, help="Output directory for results")
    parser.add_argument("--executor", default="xenna", choices=["xenna", "ray_data"], help="Executor to use")
    parser.add_argument("--input-filetype", default="jsonl", choices=["jsonl", "parquet"], help="Input filetype")
    parser.add_argument("--output-filetype", default="parquet", choices=["parquet", "jsonl"], help="Output filetype")
    parser.add_argument("--id-field", default="_curator_dedup_id", help="ID field in input data")
    parser.add_argument("--duplicate-id-field", default="id", help="ID field in removal file")
    parser.add_argument(
        "--files-per-partition",
        type=int,
        default=None,
        help="Files per partition (mutually exclusive with --blocksize)",
    )
    parser.add_argument(
        "--blocksize",
        type=str,
        default=None,
        help="Target partition size (e.g. '512MB', '1GiB'); mutually exclusive with --files-per-partition",
    )
    parser.add_argument("--id-generator-path", type=str, default=None, help="Path to ID generator JSON (optional)")
    parser.add_argument(
        "--use-initial-tasks",
        action="store_true",
        help="If set, pre-compute initial FileGroupTasks via FilePartitioningStage and pass to workflow",
    )
    parser.add_argument("--use-ray-data-settings", action="store_true", help="If set, use ray data settings")
    parser.add_argument("--limit", type=int, default=None, help="Limit the number of tasks to process")

    parser.add_argument(
        "--save-tasks", action=argparse.BooleanOptionalAction, default=True, help="Save completed tasks in tasks.pkl"
    )
    args = parser.parse_args()
    save_tasks = vars(args).pop("save_tasks")

    logger.info("=== Removal Benchmark Starting ===")
    logger.info(f"Arguments: {vars(args)}")

    success_code = 1  # assume failure until benchmark succeeds

    # This dictionary will contain benchmark metadata and results, written to files for the benchmark framework to read.
    result_dict = {
        "params": vars(args),
        "metrics": {
            "is_success": False,
        },
        "tasks": [],
    }
    try:
        measured = run_removal_benchmark(**vars(args))
        measured["params"] = {**result_dict["params"], **measured["params"]}
        result_dict.update(measured)
        success_code = 0 if result_dict["metrics"]["is_success"] else 1
    finally:
        write_benchmark_results(result_dict, args.benchmark_results_path, save_tasks=save_tasks)
    return success_code


if __name__ == "__main__":
    raise SystemExit(main())
