# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

# ruff: noqa: ANN401, E402, PLR0915

"""Nemotron-Parse PDF pipeline benchmarking script.

Reuses the pipeline and argparser from
tutorials/interleaved/nemotron_parse_pdf/pipeline_utils.py with comprehensive
metrics collection. The tutorial's Dynamo and direct-vLLM reproduction runners
use this module for their shared Parse throughput and output metrics.
"""

import argparse
import contextlib
import json
import sys
import time
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Any

from inference_server_utils import InferenceServerBackend, parse_json_object
from loguru import logger
from utils import setup_executor, write_benchmark_results

REPO_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "tutorials" / "interleaved" / "nemotron_parse_pdf"))

from pipeline_utils import (
    create_nemotron_parse_pdf_argparser,
    create_nemotron_parse_pdf_pipeline,
    validate_manifest_path,
    validate_output_directory,
)

from nemo_curator.backends.utils import get_available_cpu_gpu_resources
from nemo_curator.stages.interleaved.pdf.nemotron_parse import create_nemotron_parse_inference_server
from nemo_curator.tasks.utils import TaskPerfUtils

if TYPE_CHECKING:
    from nemo_curator.backends.base import BaseExecutor


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _resolve_num_replicas(configured_num_replicas: int | None) -> int:
    num_replicas = int(configured_num_replicas) if configured_num_replicas is not None else _available_gpu_count()
    if num_replicas < 1:
        msg = f"--num-replicas must be at least 1, got {num_replicas}."
        raise ValueError(msg)
    return num_replicas


def _available_gpu_count() -> int:
    num_gpus = int(get_available_cpu_gpu_resources(init_and_shutdown=True)[1])
    if num_gpus < 1:
        msg = f"Nemotron-Parse inference needs at least one GPU, found {num_gpus}."
        raise RuntimeError(msg)
    return num_gpus


def _external_server_topology(args: argparse.Namespace) -> tuple[int, int]:
    """Use caller-declared remote resources without inspecting the client GPU host."""
    if args.num_replicas is None or args.inference_server_num_gpus is None:
        msg = "External endpoints require --num-replicas and --inference-server-num-gpus."
        raise ValueError(msg)
    num_replicas = _resolve_num_replicas(args.num_replicas)
    num_gpus = int(args.inference_server_num_gpus)
    if num_gpus < 1:
        msg = f"--inference-server-num-gpus must be at least 1, got {num_gpus}."
        raise ValueError(msg)
    return num_replicas, num_gpus


def _sample_ids_from_table(data: Any) -> set[str]:
    """Pull sample ids from an in-memory Arrow table, if that is what the task carries."""
    if data is None or not hasattr(data, "column"):
        return set()
    try:
        return set(data.column("sample_id").to_pylist())
    except Exception:  # column may be absent for non-interleaved payloads
        return set()


def _sample_ids_from_metadata(task: Any) -> set[str]:
    """Derive sample ids from the manifest entries recorded in task metadata.

    The parquet writer returns a ``FileGroupTask`` whose ``data`` is a list of
    written file paths, so the sample ids only survive in ``_metadata``.
    """
    metadata = getattr(task, "_metadata", None) or {}
    ids: set[str] = set()
    for entry in metadata.get("source_files") or []:
        if not isinstance(entry, str):
            continue
        name = entry
        try:
            record = json.loads(entry)
        except ValueError:
            pass  # plain filename rather than a serialized manifest record
        else:
            if isinstance(record, dict) and record.get("file_name"):
                name = record["file_name"]
        # Mirror PDFPreprocessStage's sample_id convention exactly: strip only the
        # extension, keeping any directory prefix. Using Path().stem here would
        # collapse "a/x.pdf" and "b/x.pdf" onto the same id and undercount.
        ids.add(name.rsplit(".", 1)[0])
    return ids


def _count_unique_pdfs(output_tasks: list) -> int:
    """Count distinct source PDFs represented in the pipeline output.

    Handles both shapes the pipeline emits: a materialized Arrow table carrying
    ``sample_id``, and the default parquet-writer output where the ids are only
    recoverable from ``_metadata['source_files']``.
    """
    unique: set[str] = set()
    for task in output_tasks:
        ids = _sample_ids_from_table(getattr(task, "data", None))
        if not ids:
            ids = _sample_ids_from_metadata(task)
        unique |= ids
    return len(unique)


def _compute_pdf_parse_metrics(
    output_tasks: list,
    run_time_taken: float,
    num_inference_gpus: int,
    inference_stage_parallelism: int,
    *,
    overlap_rendering: bool = False,
) -> dict[str, float]:
    """Compute benchmark-level throughput metrics from additive task stats."""
    task_metrics = TaskPerfUtils.aggregate_task_metrics(output_tasks, prefix="task")
    metric_prefix = "task_nemotron_parse_inference_custom"

    num_valid_pages = task_metrics.get(f"{metric_prefix}.num_valid_pages_sum", 0.0)
    total_input_tokens = task_metrics.get(f"{metric_prefix}.total_prompt_tokens_sum", 0.0)
    total_output_tokens = task_metrics.get(f"{metric_prefix}.total_output_tokens_sum", 0.0)

    throughput_pages_per_sec = _safe_div(num_valid_pages, run_time_taken)
    throughput_output_tokens_per_sec = _safe_div(total_output_tokens, run_time_taken)
    metrics = {
        # Surfaced as first-class metrics (not just throughput denominators) so
        # entries can assert on work actually completed rather than on wall-clock
        # rates, which vary with cluster load. Page count is exactly reproducible
        # for a fixed input; token count is not (dynamic batching shifts where the
        # model emits EOS), so it is asserted as a band rather than an exact value.
        "num_pages_processed": num_valid_pages,
        "num_output_tokens": total_output_tokens,
        "throughput_pages_per_sec": throughput_pages_per_sec,
        "throughput_output_tokens_per_sec": throughput_output_tokens_per_sec,
        "throughput_pages_per_sec_per_gpu": _safe_div(throughput_pages_per_sec, num_inference_gpus),
        "throughput_output_tokens_per_sec_per_gpu": _safe_div(throughput_output_tokens_per_sec, num_inference_gpus),
    }
    # The fused actor's timer includes rendering, so only report inference-stage rates when stages are separate.
    if not overlap_rendering:
        inference_seconds = task_metrics.get("task_nemotron_parse_inference_process_time_sum", 0.0)
        gpu_seconds = _safe_div(inference_seconds, inference_stage_parallelism) * num_inference_gpus
        metrics.update(
            inference_stage_pages_per_sec_per_gpu=_safe_div(num_valid_pages, gpu_seconds),
            inference_stage_input_tokens_per_sec_per_gpu=_safe_div(total_input_tokens, gpu_seconds),
            inference_stage_output_tokens_per_sec_per_gpu=_safe_div(total_output_tokens, gpu_seconds),
        )
    return metrics


def _log_inference_stage_rates(metrics: dict[str, float]) -> None:
    if "inference_stage_pages_per_sec_per_gpu" in metrics:
        logger.success(
            "Inference-stage per-GPU throughput: "
            f"{metrics['inference_stage_pages_per_sec_per_gpu']:.2f} pages/s/GPU, "
            f"{metrics['inference_stage_output_tokens_per_sec_per_gpu']:.2f} output tokens/s/GPU, "
            f"{metrics['inference_stage_input_tokens_per_sec_per_gpu']:.2f} input tokens/s/GPU"
        )


def _validate_benchmark_inputs(args: argparse.Namespace, output_dir: Path) -> InferenceServerBackend | None:
    """Check inputs and resolve the serving mode before probing or starting the server."""
    validate_manifest_path(args.manifest)
    if args.pages_per_task is not None:
        validate_output_directory(output_dir, require_fresh=True)
    server_type = args.inference_server_type
    if getattr(args, "repetition_detection", None) is not None and args.inference_server_endpoint is None:
        msg = "--repetition-detection requires an external vLLM --inference-server-endpoint"
        raise ValueError(msg)
    if args.inference_server_endpoint is not None and server_type is not None:
        msg = "Choose --inference-server-endpoint or --inference-server-type, not both"
        raise ValueError(msg)
    if args.parse_mode is not None and args.inference_server_endpoint is None:
        if args.nemotron_parse_path is None:
            msg = "Parse 3.5 requires --inference-server-endpoint or --nemotron-parse-path"
            raise ValueError(msg)
        return server_type or "dynamo"
    return server_type


def _create_benchmark_executor(args: argparse.Namespace) -> "BaseExecutor":
    if args.executor != "ray_data" or args.pages_per_task is None:
        return setup_executor(args.executor)
    from nemo_curator.stages.interleaved.pdf.nemotron_parse.executor import PDFPageExecutor

    return PDFPageExecutor()


def run_nemotron_parse_pdf_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Run the Nemotron-Parse PDF benchmark and collect metrics."""
    executor = _create_benchmark_executor(args)

    output_dir = Path(args.output_dir).absolute()
    if args.pages_per_task is None:
        output_dir.mkdir(parents=True, exist_ok=True)
        validate_output_directory(output_dir)

    inference_server = None
    inference_server_startup_s = 0.0
    num_replicas = 0
    num_inference_gpus = 0
    inference_stage_parallelism = 0
    server_engine_kwargs: dict[str, Any] | None = None
    server_type: InferenceServerBackend | None = args.inference_server_type
    external_endpoint = args.inference_server_endpoint
    overlap_rendering = getattr(args, "overlap_rendering", False)

    logger.info(f"Manifest: {args.manifest}")
    logger.info(f"PDF source: zip_base_dir={args.zip_base_dir}, pdf_dir={args.pdf_dir}")
    logger.info(f"Output: {output_dir}")
    logger.info(f"Model: {args.model_path}, backend={args.backend}")
    logger.info(f"PDFs per task: {args.pdfs_per_task}, max PDFs: {args.max_pdfs}")

    run_start_time = time.perf_counter()
    success = False
    output_tasks: list = []

    try:
        server_type = _validate_benchmark_inputs(args, output_dir)
        if server_type is not None:
            if args.backend != "vllm":
                msg = f"--inference-server-type requires --backend=vllm, got {args.backend!r}."
                raise ValueError(msg)  # noqa: TRY301
            if args.inference_server_client_workers_per_replica < 1:
                msg = "--inference-server-client-workers-per-replica must be at least 1"
                raise ValueError(msg)  # noqa: TRY301
            num_replicas = _resolve_num_replicas(args.num_replicas)
            num_inference_gpus = num_replicas
            inference_stage_parallelism = args.inference_server_client_workers_per_replica * num_replicas
            model_name = args.model_id or args.model_path
            server_engine_kwargs = parse_json_object(args.engine_kwargs, argument="--engine-kwargs")
            if args.enforce_eager:
                server_engine_kwargs["enforce_eager"] = True
            logger.info(
                f"Starting {server_type} inference server with {num_replicas} replicas; "
                f"PDF client stage workers={inference_stage_parallelism}"
            )
            server_start = time.perf_counter()
            inference_server = create_nemotron_parse_inference_server(
                backend=server_type,
                model_path=args.model_path,
                model_name=model_name,
                num_replicas=num_replicas,
                engine_kwargs=server_engine_kwargs,
                request_timeout_s=args.inference_server_request_timeout_s,
                health_check_timeout_s=args.inference_server_health_timeout_s,
                nemotron_parse_path=args.nemotron_parse_path if args.parse_mode is not None else None,
            )
            server_engine_kwargs = inference_server.models[0].engine_kwargs
            inference_server.start()
            inference_server_startup_s = time.perf_counter() - server_start
            pipeline = create_nemotron_parse_pdf_pipeline(
                args,
                inprocess_backend=args.backend,
                inference_server_endpoint=inference_server.endpoint,
                inference_server_model_name=model_name,
                inference_server_client_num_workers=inference_stage_parallelism,
            )
            logger.info(
                f"Inference server ready at {inference_server.endpoint} after {inference_server_startup_s:.2f}s"
            )
        elif external_endpoint is not None:
            num_replicas, num_inference_gpus = _external_server_topology(args)
            inference_stage_parallelism = args.inference_server_client_workers_per_replica * num_replicas
            pipeline = create_nemotron_parse_pdf_pipeline(
                args,
                inference_server_endpoint=external_endpoint,
                inference_server_model_name=args.inference_server_model_name or args.model_id or args.model_path,
                inference_server_client_num_workers=inference_stage_parallelism,
            )
        else:
            num_inference_gpus = _available_gpu_count()
            inference_stage_parallelism = num_inference_gpus
            pipeline = create_nemotron_parse_pdf_pipeline(args, inprocess_backend=args.backend)

        run_start_time = time.perf_counter()
        logger.info("Running Nemotron-Parse PDF pipeline...")
        logger.info(f"Pipeline description:\n{pipeline.describe()}")

        output_tasks = pipeline.run(executor)
        run_time_taken = time.perf_counter() - run_start_time

        num_pdfs_processed = _count_unique_pdfs(output_tasks)
        pdf_parse_metrics = _compute_pdf_parse_metrics(
            output_tasks,
            run_time_taken,
            num_inference_gpus,
            inference_stage_parallelism,
            overlap_rendering=overlap_rendering,
        )

        logger.success(f"Benchmark completed in {run_time_taken:.2f}s")
        logger.success(f"Processed {num_pdfs_processed} PDFs")
        logger.success(f"Page throughput: {pdf_parse_metrics['throughput_pages_per_sec']:.2f} pages/s")
        logger.success(
            f"Output token throughput: {pdf_parse_metrics['throughput_output_tokens_per_sec']:.2f} tokens/s"
        )
        _log_inference_stage_rates(pdf_parse_metrics)
        if not num_pdfs_processed or not pdf_parse_metrics["num_pages_processed"]:
            logger.error("Benchmark produced no PDFs or pages")
        else:
            success = True

    except Exception as e:
        error_traceback = traceback.format_exc()
        logger.error(f"Benchmark failed: {e}")
        logger.debug(f"Full traceback:\n{error_traceback}")
        run_time_taken = time.perf_counter() - run_start_time
        num_pdfs_processed = 0
        pdf_parse_metrics = _compute_pdf_parse_metrics(
            [], run_time_taken, num_inference_gpus, inference_stage_parallelism, overlap_rendering=overlap_rendering
        )

    finally:
        if inference_server is not None:
            with contextlib.suppress(Exception):
                inference_server.stop()

    served = server_type is not None or external_endpoint is not None
    return {
        "params": {
            "executor": args.executor,
            "manifest": args.manifest,
            "pdf_dir": args.pdf_dir,
            "zip_base_dir": args.zip_base_dir,
            "output_dir": str(output_dir),
            "benchmark_results_path": str(args.benchmark_results_path),
            "model_path": args.model_path,
            "parse_mode": args.parse_mode,
            "nemotron_parse_path": args.nemotron_parse_path,
            "inference_server_endpoint": external_endpoint,
            "backend": args.backend,
            "inference_server_type": server_type,
            "num_replicas": num_replicas,
            "num_inference_gpus": num_inference_gpus,
            "inference_server_client_workers_per_replica": (
                args.inference_server_client_workers_per_replica if served else None
            ),
            "pdfs_per_task": args.pdfs_per_task,
            "max_pdfs": args.max_pdfs,
            "dpi": args.dpi,
            "raster_max_size": getattr(args, "raster_max_size", None),
            "persistent_rendering": getattr(args, "persistent_rendering", False),
            "overlap_rendering": overlap_rendering,
            "stream_page_tasks": getattr(args, "stream_page_tasks", False),
            "repetition_detection": getattr(args, "repetition_detection", None),
            "max_pages": args.max_pages,
            "inference_batch_size": args.inference_batch_size,
            "max_num_seqs": (server_engine_kwargs or {}).get("max_num_seqs") if served else args.max_num_seqs,
            "max_tokens": args.max_tokens,
            "enforce_eager": args.enforce_eager,
            "server_engine_kwargs": server_engine_kwargs,
        },
        "metrics": {
            "is_success": success,
            "time_taken_s": run_time_taken,
            "inference_server_startup_s": inference_server_startup_s,
            "num_pdfs_processed": num_pdfs_processed,
            "num_output_tasks": len(output_tasks),
            "throughput_pdfs_per_sec": num_pdfs_processed / run_time_taken if run_time_taken > 0 else 0,
            **pdf_parse_metrics,
        },
        "tasks": output_tasks,
    }


def create_benchmark_argparser() -> argparse.ArgumentParser:
    parser = create_nemotron_parse_pdf_argparser()

    parser.add_argument(
        "--benchmark-results-path",
        type=Path,
        required=True,
        help="Path to write benchmark results",
    )
    parser.add_argument(
        "--executor",
        default="xenna",
        choices=["xenna", "ray_data"],
        help="Executor to use for pipeline execution",
    )
    parser.add_argument(
        "--backend",
        default="vllm",
        choices=["hf", "vllm"],
        help="In-process inference backend; inference-server runs require vllm",
    )
    parser.add_argument(
        "--inference-server-type",
        choices=["ray-serve", "dynamo"],
        default=None,
        help="Run PDF inference through a managed vLLM Ray Serve or Dynamo server; requires --backend=vllm",
    )
    parser.add_argument(
        "--num-replicas",
        type=int,
        default=None,
        help="Inference-server replicas; required for external endpoints, otherwise defaults to Ray's GPU count",
    )
    parser.add_argument(
        "--inference-server-num-gpus",
        type=int,
        default=None,
        help="Actual remote GPU count for external-endpoint throughput accounting; required for external endpoints",
    )
    parser.add_argument(
        "--inference-server-client-workers-per-replica",
        type=int,
        default=4,
        help="Parallel HTTP client stage workers per inference-server replica",
    )
    parser.add_argument(
        "--model-id",
        default=None,
        help="Served model name; defaults to --model-path",
    )
    parser.add_argument(
        "--engine-kwargs",
        default=None,
        help="JSON object of additional vLLM engine arguments for the inference server",
    )
    parser.add_argument(
        "--inference-server-health-timeout-s",
        type=int,
        default=900,
        help="Seconds to wait for the inference server to become healthy",
    )
    parser.add_argument(
        "--inference-server-request-timeout-s",
        type=float,
        default=300.0,
        help="Timeout for each page inference request",
    )
    parser.add_argument(
        "--inference-server-max-retries",
        type=int,
        default=3,
        help="Retries after a failed page inference request",
    )
    parser.add_argument(
        "--save-tasks", action=argparse.BooleanOptionalAction, default=True, help="Save completed tasks in tasks.pkl"
    )
    return parser


def main() -> int:
    args = create_benchmark_argparser().parse_args()
    save_tasks = vars(args).pop("save_tasks")

    logger.info("=== Nemotron-Parse PDF Pipeline Benchmark Starting ===")
    logger.info(f"Arguments: {vars(args)}")

    results: dict[str, Any] = {
        "params": vars(args),
        "metrics": {"is_success": False},
        "tasks": [],
    }
    try:
        results = run_nemotron_parse_pdf_benchmark(args)
    finally:
        write_benchmark_results(results, args.benchmark_results_path, save_tasks=save_tasks)

    return 0 if results["metrics"]["is_success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
