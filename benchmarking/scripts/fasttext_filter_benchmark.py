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

"""FastText Filter benchmarking script.

This script benchmarks FastText-based document filters (language ID and quality)
using a Hydra-configured pipeline and various executors.
"""

import argparse
import time
import traceback
from pathlib import Path
from typing import Any

import hydra
from benchmark_metadata import capture_benchmark, measurement_contract
from hydra import compose, initialize_config_dir
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from text_metrics import VOLUME_KEYS, measure_written_text
from utils import load_dataset_files, setup_executor, write_benchmark_results

from nemo_curator.pipeline import Pipeline
from nemo_curator.stages.text.io.reader.base import BaseFileReader


def load_hydra_yaml(config_path: Path, overrides: list[str] | None = None) -> DictConfig:
    config_path = config_path.resolve()
    with initialize_config_dir(
        config_dir=str(config_path.parent),
        job_name="fasttext_filter_benchmark",
        version_base=None,
    ):
        return compose(config_name=config_path.stem, overrides=overrides)


def create_pipeline_from_yaml(cfg: DictConfig, file_paths: list[str] | None = None) -> Pipeline:
    pipeline = Pipeline(name="fasttext_filter_pipeline")
    for i, stage_cfg in enumerate(cfg.stages):
        stage = hydra.utils.instantiate(stage_cfg)
        if i == 0 and file_paths is not None:
            stage.file_paths = file_paths
        pipeline.add_stage(stage)
    return pipeline


def select_filter_mode(cfg: DictConfig, filter_mode: str) -> DictConfig:
    if filter_mode == "combined":
        return cfg
    targets = {
        "language": "nemo_curator.stages.text.filters.fasttext.fasttext_filters.FastTextLangId",
        "quality": "nemo_curator.stages.text.filters.fasttext.fasttext_filters.FastTextQualityFilter",
    }
    if filter_mode not in targets:
        msg = f"Unknown FastText filter mode: {filter_mode}"
        raise ValueError(msg)
    selected = []
    for stage in cfg.stages[1:-1]:
        target = stage.get("filter_obj", {}).get("_target_")
        if target not in targets.values():
            msg = f"Standalone FastText mode cannot omit an unrecognized stage: {target}"
            raise ValueError(msg)
        if target == targets[filter_mode]:
            selected.append(stage)
    if len(selected) != 1:
        msg = f"Expected exactly one configured {filter_mode} filter, found {len(selected)}"
        raise ValueError(msg)
    cfg.stages = [cfg.stages[0], *selected, cfg.stages[-1]]
    return cfg


# Bump version for operation/metric/timer changes; review comparison_keys for new settings.
# Maintenance guidance: benchmarking/AGENTS.md.
MEASUREMENT_CONTRACTS = {
    mode: measurement_contract(
        operation,
        version=2,
        timing="Pipeline.run including read/filter/write; excludes post-run text measurement, construction, selection and result aggregation/serialization",
        comparison_keys=("executor_name", "yaml_config", "overrides", "filter_mode", *models),
    )
    for mode, operation, models in (
        ("language", "cc.fasttext-language", ("fasttext_langid_model_path",)),
        ("quality", "cc.fasttext-quality", ("fasttext_quality_model_path",)),
        ("combined", "cc.fasttext-combined", ("fasttext_langid_model_path", "fasttext_quality_model_path")),
    )
}


@capture_benchmark(MEASUREMENT_CONTRACTS, variant="filter_mode")
def run_fasttext_filter_benchmark(  # noqa: PLR0913
    input_path: Path,
    output_path: Path,
    executor_name: str,
    benchmark_results_path: Path,
    yaml_config: Path,
    fasttext_langid_model_path: Path,
    fasttext_quality_model_path: Path,
    overrides: str | None = None,
    dataset_size_gb: float | None = None,
    filter_mode: str = "combined",
) -> dict[str, Any]:
    executor = setup_executor(executor_name)

    input_path = input_path.absolute()
    output_path = output_path.absolute()
    output_path.mkdir(parents=True, exist_ok=True)

    logger.info(f"Input path: {input_path}")
    logger.info(f"Output path: {output_path}")
    logger.info(f"Executor: {executor_name}")
    logger.info(f"FastText pipeline config: {yaml_config}")
    logger.info(f"FastText language ID model: {fasttext_langid_model_path}")
    logger.info(f"FastText quality model: {fasttext_quality_model_path}")

    overrides_list = [
        f"input_path={input_path}",
        f"output_path={output_path}",
        f"fasttext_langid_model_path={fasttext_langid_model_path}",
        f"fasttext_quality_model_path={fasttext_quality_model_path}",
    ]
    if overrides:
        overrides_list.extend(overrides.split(","))

    cfg = select_filter_mode(load_hydra_yaml(yaml_config, overrides_list), filter_mode)

    file_paths = None
    if dataset_size_gb is not None:
        reader_target = cfg.stages[0].get("_target_", "")
        ext = "jsonl" if "Jsonl" in reader_target else "parquet"
        file_paths = load_dataset_files(input_path, dataset_size_gb, keep_extensions=ext)
        logger.info(f"Dataset size limit: {dataset_size_gb} GB ({len(file_paths)} files selected)")

    pipeline = create_pipeline_from_yaml(cfg, file_paths=file_paths)

    run_time_taken = None
    run_start_time = time.perf_counter()

    try:
        logger.info("Running FastText filter pipeline...")
        output_tasks = pipeline.run(executor)
        run_time_taken = time.perf_counter() - run_start_time

        text_metrics = measure_written_text(
            output_tasks,
            executor,
            next(stage for stage in pipeline.stages if isinstance(stage, BaseFileReader)),
            pipeline.stages[-1].file_extension,
            text_field=cfg.get("text_field", "text"),
        )
        num_documents_processed = text_metrics["num_input_documents"]
        num_kept_documents = text_metrics["num_output_documents"]

        logger.success(f"Benchmark completed in {run_time_taken:.2f}s")
        logger.success(f"Processed {num_documents_processed} documents")
        logger.success(f"Kept {num_kept_documents} documents")

        success = True

    except Exception as e:
        logger.error(f"Benchmark failed: {e}")
        logger.debug(traceback.format_exc())
        output_tasks = []
        if run_time_taken is None:
            run_time_taken = time.perf_counter() - run_start_time
        num_documents_processed = 0
        num_kept_documents = 0
        text_metrics = dict.fromkeys(VOLUME_KEYS)
        success = False

    return {
        "params": {
            "executor": executor_name,
            "input_path": str(input_path),
            "output_path": str(output_path),
            "benchmark_results_path": str(benchmark_results_path),
            "dataset_size_gb": dataset_size_gb,
            "dataset_size_unit": "GiB file cap; not measured text bytes",
            "resolved_pipeline": OmegaConf.to_container(cfg, resolve=True),
            "timing_boundary": "Pipeline.run including read/filter/write; excludes post-run text measurement, construction, selection and result aggregation/serialization",
            "filter_mode": filter_mode,
            "measurement_semantics": {
                "combined": "combined language and quality filtering",
                "language": "standalone language confidence filtering; configured language policy retained",
                "quality": "standalone quality filtering; configured label, Pareto alpha and seed retained",
            }[filter_mode],
            "yaml_config": str(yaml_config),
            "fasttext_langid_model_path": str(fasttext_langid_model_path),
            "fasttext_quality_model_path": str(fasttext_quality_model_path),
        },
        "metrics": {
            "is_success": success,
            "time_taken_s": run_time_taken,
            "num_documents_processed": num_documents_processed,
            "num_kept_documents": num_kept_documents,
            "num_rejected_documents": num_documents_processed - num_kept_documents if success else None,
            **text_metrics,
            "num_output_tasks": len(output_tasks),
            "throughput_docs_per_sec": (num_documents_processed / run_time_taken if run_time_taken > 0 else 0),
        },
        "tasks": output_tasks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="FastText filter benchmark")
    parser.add_argument("--benchmark-results-path", type=Path, required=True)
    parser.add_argument("--input-path", type=Path, required=True)
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("./fasttext_filter_output"),
    )
    parser.add_argument(
        "--executor",
        default="ray_data",
        choices=["ray_data", "xenna"],
    )
    parser.add_argument("--yaml-config", type=Path, required=True)
    parser.add_argument(
        "--fasttext-langid-model-path", type=Path, required=True, help="Path to FastText language ID model"
    )
    parser.add_argument(
        "--fasttext-quality-model-path", type=Path, required=True, help="Path to FastText quality model"
    )
    parser.add_argument("--overrides", type=str)
    parser.add_argument("--filter-mode", choices=["combined", "language", "quality"], default="combined")
    parser.add_argument(
        "--dataset-size-gb", type=float, default=None, help="Limit input to approximately this many GB of files"
    )

    parser.add_argument(
        "--save-tasks", action=argparse.BooleanOptionalAction, default=True, help="Save completed tasks in tasks.pkl"
    )
    args = parser.parse_args()
    save_tasks = vars(args).pop("save_tasks")

    logger.info("=== FastText Filter Benchmark Starting ===")
    logger.info(f"Arguments: {vars(args)}")

    results = {
        "params": vars(args),
        "metrics": {"is_success": False},
        "tasks": [],
    }
    try:
        results = run_fasttext_filter_benchmark(
            input_path=args.input_path,
            output_path=args.output_path,
            executor_name=args.executor,
            benchmark_results_path=args.benchmark_results_path,
            yaml_config=args.yaml_config,
            fasttext_langid_model_path=args.fasttext_langid_model_path,
            fasttext_quality_model_path=args.fasttext_quality_model_path,
            overrides=args.overrides,
            dataset_size_gb=args.dataset_size_gb,
            filter_mode=args.filter_mode,
        )
    finally:
        write_benchmark_results(results, args.benchmark_results_path, save_tasks=save_tasks)

    return 0 if results["metrics"]["is_success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
