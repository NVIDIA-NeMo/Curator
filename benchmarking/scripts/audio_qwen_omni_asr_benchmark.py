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

"""Benchmark the Granary English ASR stage YAML (Qwen3-Omni, Qwen3-ASR recovery) on a metadata stage output."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from hydra import compose, initialize_config_dir
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from utils import write_benchmark_results

from nemo_curator.config.run import create_executor_from_yaml, create_pipeline_from_yaml, create_ray_client_from_yaml

_PIPELINE_CONFIG = (
    Path(__file__).resolve().parents[2] / "tutorials/audio/granary_v2/asr_pipeline/en_qwen_omni_qwen_asr/pipeline.yaml"
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _pipeline_languages(cfg: DictConfig) -> set[str]:
    """The ``source_lang`` values the YAML's language gate keeps."""
    languages: set[str] = set()
    for stage in OmegaConf.to_container(cfg.stages, resolve=True):
        if stage["_target_"].endswith(".PreserveByValueStage") and stage.get("input_value_key") == "source_lang":
            languages.add(stage["target_value"])
        elif stage["_target_"].endswith(".PreserveByValueConditionsStage"):
            languages.update(
                c["target_value"] for c in stage["conditions"] if c.get("input_value_key") == "source_lang"
            )
    if not languages:
        msg = "The pipeline YAML has no source_lang gate to take the language set from"
        raise ValueError(msg)
    return languages


def _collect_output_metrics(metadata_path: Path, output_path: Path, languages: set[str]) -> dict[str, float | int]:
    """Every metadata clip in the YAML's languages has one output row, with a transcript unless it is flagged."""
    metadata = _read_jsonl(metadata_path)
    rows = _read_jsonl(output_path)
    metadata_ids = {row["audio_item_id"] for row in metadata}
    expected = sum(row.get("source_lang") in languages for row in metadata)
    unique_ids = len({row["audio_item_id"] for row in rows})
    if not rows or unique_ids != len(rows) or len(rows) != expected:
        msg = f"{len(rows)} output rows (unique ids: {unique_ids}) for {expected} kept metadata clips"
        raise ValueError(msg)
    flagged = 0
    duration_s = 0.0
    for row in rows:
        if row["audio_item_id"] not in metadata_ids or row.get("source_lang") not in languages:
            msg = f"Output row does not match the metadata manifest: {row['audio_item_id']}"
            raise ValueError(msg)
        if row.get("_skipme"):
            flagged += 1
        elif not isinstance(row.get("best_prediction"), str) or not row["best_prediction"].strip():
            msg = f"Empty best_prediction for {row['audio_item_id']}"
            raise ValueError(msg)
        duration_s += float(row["duration"])
    if flagged == len(rows):
        msg = "Every output row is flagged"
        raise ValueError(msg)
    return {
        "num_metadata_rows": len(metadata),
        "num_tasks_processed": len(rows),
        "num_skipped_tasks": flagged,
        "total_audio_duration_hours": duration_s / 3600,
    }


def _resolved_config(cfg: DictConfig) -> dict[str, Any]:
    """Resolve every key but ``shared``, whose unused stage templates can refer to keys this YAML does not set."""
    return {
        key: OmegaConf.to_container(cfg[key], resolve=True) if OmegaConf.is_config(cfg[key]) else cfg[key]
        for key in cfg
        if key != "shared"
    }


def _check_fresh_outputs(benchmark_results_path: Path) -> None:
    # The runner precreates an empty scratch directory and params.json;
    # write_benchmark_results merges its metadata with our parameters.
    for name in ("results", "scratch", "metrics.json", "tasks.pkl"):
        path = benchmark_results_path / name
        if name == "scratch" and path.is_dir() and not path.is_symlink() and not any(path.iterdir()):
            continue
        if path.exists() or path.is_symlink():
            msg = f"Benchmark output already exists: {path}; choose a fresh results directory"
            raise FileExistsError(msg)


def run_asr_benchmark(
    config_path: Path,
    benchmark_results_path: str,
    input_manifest: str,
    model_dir: str,
    override: list[str],
) -> dict[str, Any]:
    """Run an ASR stage YAML on a metadata stage's metadata.jsonl and validate every kept clip's output."""
    results_path = Path(benchmark_results_path).resolve()
    _check_fresh_outputs(results_path)
    metadata_path = Path(input_manifest).resolve()
    if not Path(model_dir).is_dir():
        msg = f"Model directory does not exist: {model_dir}"
        raise FileNotFoundError(msg)
    overrides = [
        f"manifest_path={metadata_path}",
        f"output_dir={results_path / 'results'}",
        f"model_dir={Path(model_dir).resolve()}",
        *override,
    ]
    with initialize_config_dir(config_dir=str(config_path.parent), version_base=None):
        cfg = compose(config_path.stem, overrides=overrides)
    pipeline = create_pipeline_from_yaml(cfg)
    executor = create_executor_from_yaml(cfg)
    with create_ray_client_from_yaml(cfg):
        start = time.perf_counter()
        tasks = pipeline.run(executor=executor) or []
        run_time_s = time.perf_counter() - start
    metrics = _collect_output_metrics(metadata_path, Path(cfg.output_path), _pipeline_languages(cfg))
    return {
        "params": {
            "overrides": override,
            "backend": cfg.backend,
            "input_manifest": str(metadata_path),
            "model_dir": cfg.model_dir,
            "benchmark_results_path": str(results_path),
            "pipeline_config_path": str(config_path),
            "pipeline_config": _resolved_config(cfg),
        },
        "metrics": {
            "is_success": True,
            "time_taken_s": run_time_s,
            **metrics,
            "throughput_tasks_per_sec": metrics["num_tasks_processed"] / run_time_s if run_time_s else 0.0,
            "throughput_audio_hours_per_hour": (
                metrics["total_audio_duration_hours"] * 3600 / run_time_s if run_time_s else 0.0
            ),
        },
        "tasks": tasks,
    }


def main(config_path: Path = _PIPELINE_CONFIG) -> int:
    parser = argparse.ArgumentParser(description=f"Benchmark {config_path} on a metadata stage output.")
    parser.add_argument("--benchmark-results-path", required=True)
    parser.add_argument("--input-manifest", required=True, help="metadata.jsonl written by the metadata benchmark")
    parser.add_argument("--model-dir", required=True, help="Prepared models directory")
    parser.add_argument(
        "--override", action="append", default=[], help="Hydra override for the stage YAML, e.g. backend=xenna"
    )
    parser.add_argument("--save-tasks", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()
    save_tasks = vars(args).pop("save_tasks")

    try:
        _check_fresh_outputs(Path(args.benchmark_results_path))
    except FileExistsError as error:
        logger.error(str(error))
        return 1

    results: dict[str, Any] = {"params": vars(args), "metrics": {"is_success": False}, "tasks": []}
    try:
        results.update(run_asr_benchmark(config_path, **vars(args)))
    except Exception as error:
        logger.exception(f"ASR benchmark of {config_path} failed")
        results["metrics"]["error_message"] = str(error)
    finally:
        write_benchmark_results(results, args.benchmark_results_path, save_tasks=save_tasks)
    return 0 if results["metrics"]["is_success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
