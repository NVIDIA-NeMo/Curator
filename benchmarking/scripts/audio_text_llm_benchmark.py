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

"""Benchmark a Granary text stage YAML (English or Indic tree) on an ASR stage output, with its inference server."""

import argparse
import copy
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import hydra
from huggingface_hub import snapshot_download
from hydra import compose, initialize_config_dir
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from utils import write_benchmark_results

from nemo_curator.config.run import (
    create_executor_from_yaml,
    create_pipeline_from_yaml,
    create_ray_client_from_yaml,
)
from nemo_curator.stages.audio.common import ManifestReaderStage
from nemo_curator.stages.audio.text_filtering import AudioTextLLMStage
from nemo_curator.tasks import AudioTask, FileGroupTask

_AUDIO_DIR = Path(__file__).resolve().parents[2] / "tutorials/audio"
# granary_v2 serves the English (and European) ASR groups, granary_v3_indic the Indic one.
_TREES = ("granary_v2", "granary_v3_indic")
_ID_KEY = "audio_item_id"


def _collect_output_metrics(  # noqa: C901
    tasks: list[AudioTask], stages: list[AudioTextLLMStage], num_input_rows: int
) -> dict[str, Any]:
    if len(tasks) != num_input_rows:
        msg = f"Audio text benchmark returned {len(tasks)} rows for {num_input_rows} input rows"
        raise RuntimeError(msg)

    operations = {}
    for stage in stages:
        counts = {"num_applied": 0, "num_fallbacks": 0, "num_skipped": 0}
        for task in tasks:
            if not isinstance(task, AudioTask) or not isinstance(task.data.get(stage.output_text_key), str):
                msg = f"Audio text benchmark requires an AudioTask with string output {stage.output_text_key!r}"
                raise TypeError(msg)
            notes = task.data.get(stage.notes_key)
            note = notes.get(stage.name) if isinstance(notes, dict) else None
            if not isinstance(note, str):
                msg = f"Missing or invalid processing note for {stage.name}: {note!r}"
                raise RuntimeError(msg)  # noqa: TRY004
            if note in {"applied (modified)", "applied (unchanged)", "recovered", "unchanged"}:
                counts["num_applied"] += 1
            elif note.startswith("fallback ("):
                counts["num_fallbacks"] += 1
            elif note.startswith("skipped ("):
                counts["num_skipped"] += 1
            else:
                msg = f"Missing or invalid processing note for {stage.name}: {note!r}"
                raise RuntimeError(msg)
            if (
                stage.mode == "language_id"
                and not note.startswith("skipped (")
                and not isinstance(notes.get("LLMLanguageVerification"), str)
            ):
                msg = "Missing language verification result"
                raise RuntimeError(msg)
        counts["num_requests"] = counts["num_applied"] + counts["num_fallbacks"]
        operations[stage.name] = counts

    totals = {
        key: sum(counts[key] for counts in operations.values())
        for key in ("num_applied", "num_fallbacks", "num_skipped", "num_requests")
    }
    if totals["num_requests"] == 0:
        msg = "Audio text benchmark made no inference requests"
        raise RuntimeError(msg)
    return {
        "num_input_rows": num_input_rows,
        "num_output_rows": len(tasks),
        "input_output_coverage_ratio": 1.0,
        "num_operations": len(stages),
        **totals,
        "operations": operations,
    }


def _input_inventory(tasks: list[AudioTask]) -> dict[str, dict]:
    inventory = {}
    for task in tasks:
        if not isinstance(task.data, dict):
            msg = "Each input manifest row must be a JSON object"
            raise TypeError(msg)
        identity = task.data.get(_ID_KEY)
        if not isinstance(identity, str) or not identity.strip() or identity in inventory:
            msg = f"Each input must have a unique nonempty string {_ID_KEY!r}: {identity!r}"
            raise ValueError(msg)
        inventory[identity] = copy.deepcopy(task.data)
    return inventory


def _validate_preserved_inputs(
    tasks: list[AudioTask], inventory: dict[str, dict], stages: list[AudioTextLLMStage]
) -> None:
    output_inventory = _input_inventory(tasks)
    if output_inventory.keys() != inventory.keys():
        msg = "Audio text benchmark output identities do not match the input cohort"
        raise RuntimeError(msg)
    mutable = {stage.output_text_key for stage in stages} | {stage.skip_me_key for stage in stages}
    note_keys = {stage.notes_key for stage in stages}
    changed_notes = {stage.name for stage in stages} | {"LLMLanguageVerification"}
    for identity, original in inventory.items():
        output = output_inventory[identity]
        for key, value in original.items():
            if key in note_keys and isinstance(value, dict):
                if not isinstance(output.get(key), dict) or any(
                    name not in output[key] or output[key][name] != note
                    for name, note in value.items()
                    if name not in changed_notes
                ):
                    msg = f"Audio text benchmark changed existing notes for {identity!r}"
                    raise RuntimeError(msg)
            elif key not in mutable | note_keys and (key not in output or output[key] != value):
                msg = f"Audio text benchmark changed input field {key!r} for {identity!r}"
                raise RuntimeError(msg)


def _validate_workload_inputs(tasks: list[AudioTask], operations: list[AudioTextLLMStage]) -> None:
    if not operations or len({stage.name for stage in operations}) != len(operations):
        msg = "Audio text benchmark requires operations with unique names"
        raise ValueError(msg)
    produced = set()
    for stage in operations:
        if _ID_KEY in {stage.output_text_key, stage.notes_key, stage.skip_me_key}:
            msg = "The benchmark identity key must not be overwritten by the configured stages"
            raise ValueError(msg)
        required = set(stage.inputs()[1])
        # Every unflagged ASR row carries its language for the language check.
        if stage.mode == "language_id":
            required.add(stage.language_key)
        for task in tasks:
            if task.data.get(stage.skip_me_key):
                continue
            for key in required - produced:
                if not isinstance(task.data.get(key), str):
                    msg = f"Input {task.data[_ID_KEY]!r} requires string field {key!r} for {stage.name}"
                    raise TypeError(msg)
        produced.add(stage.output_text_key)


def _resolved_config(cfg: DictConfig) -> dict[str, Any]:
    """Resolve every key but ``shared``, whose unused stage templates can refer to keys this YAML does not set."""
    return {
        key: OmegaConf.to_container(cfg[key], resolve=True) if OmegaConf.is_config(cfg[key]) else cfg[key]
        for key in cfg
        if key != "shared"
    }


def _check_fresh_outputs(benchmark_results_path: Path) -> None:
    # The runner precreates params.json and an empty scratch directory.
    for name in ("results", "scratch", "metrics.json", "tasks.pkl"):
        path = benchmark_results_path / name
        if name == "scratch" and path.is_dir() and not path.is_symlink() and not any(path.iterdir()):
            continue
        if path.exists() or path.is_symlink():
            msg = f"Benchmark output already exists: {path}; choose a fresh results directory"
            raise FileExistsError(msg)


def run_audio_text_llm_benchmark(  # noqa: PLR0913
    benchmark_results_path: str,
    input_manifest: str,
    model_dir: str,
    cache_root: str,
    tree: str,
    override: list[str],
) -> dict[str, Any]:
    """Time the reader/processing/writer graph, excluding preflight and the inference server's start-up."""
    results_path = Path(benchmark_results_path).resolve()
    _check_fresh_outputs(results_path)
    input_path = Path(input_manifest).resolve()
    output_manifest = results_path / "results" / (input_path.name.removesuffix("_asr.jsonl") + ".jsonl")
    config_path = _AUDIO_DIR / tree / "text_pipeline/pipeline.yaml"
    overrides = [
        f"manifest_path={input_path}",
        f"output_path={output_manifest}",
        f"output_dir={output_manifest.parent}",
        f"model_dir={Path(model_dir).resolve()}",
        f"cache_root={Path(cache_root).resolve()}",
        *override,
    ]
    with initialize_config_dir(config_dir=str(config_path.parent), version_base=None):
        cfg = compose(config_path.stem, overrides=overrides)

    tasks = ManifestReaderStage().process(FileGroupTask(dataset_name="audio_text_benchmark", data=[str(input_path)]))
    if not tasks:
        msg = "Audio text benchmark requires a nonempty input manifest"
        raise ValueError(msg)
    inventory = _input_inventory(tasks)

    with ExitStack() as stack:
        stack.enter_context(create_ray_client_from_yaml(cfg))
        server_start = time.perf_counter()
        # Keep the served model name as the Hub id after model_identifier becomes a local snapshot path.
        cfg.model_name = str(cfg.model_name)
        if not Path(cfg.model_identifier).is_dir():
            cfg.model_identifier = snapshot_download(
                repo_id=cfg.model_identifier, revision=cfg.inference_server.models[0].engine_kwargs.revision
            )
        server = stack.enter_context(hydra.utils.instantiate(cfg.inference_server))
        cfg.endpoint = server.endpoint
        startup_time = time.perf_counter() - server_start

        pipeline = create_pipeline_from_yaml(cfg, log_config=False)
        operations = [
            operation
            for stage in pipeline.stages
            if isinstance(stage, AudioTextLLMStage)
            for operation in stage.operation_stages()
        ]
        _validate_workload_inputs(tasks, operations)
        executor = create_executor_from_yaml(cfg)
        logger.info(pipeline.describe())
        start = time.perf_counter()
        results = pipeline.run(executor=executor) or []
        elapsed = time.perf_counter() - start

    written = ManifestReaderStage().process(
        FileGroupTask(dataset_name="audio_text_benchmark_output", data=[str(output_manifest)])
    )
    metrics = _collect_output_metrics(written, operations, len(tasks))
    _validate_preserved_inputs(written, inventory, operations)
    return {
        "params": {
            "tree": tree,
            "overrides": override,
            "backend": cfg.backend,
            "input_manifest": str(input_path),
            "output_manifest": str(output_manifest),
            "timing_scope": "reader_processing_writer",
            "pipeline_config_path": str(config_path),
            "pipeline_config": _resolved_config(cfg),
        },
        "metrics": {
            "is_success": True,
            "time_taken_s": elapsed,
            "inference_server_startup_s": startup_time,
            **metrics,
            "throughput_rows_per_sec": len(tasks) / elapsed if elapsed > 0 else 0,
            "throughput_requests_per_sec": metrics["num_requests"] / elapsed if elapsed > 0 else 0,
            "fallback_ratio": metrics["num_fallbacks"] / metrics["num_requests"],
        },
        "tasks": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-results-path", required=True)
    parser.add_argument("--input-manifest", required=True, help="ASR output (*_asr.jsonl) written by an ASR benchmark")
    parser.add_argument("--model-dir", required=True, help="Prepared models directory")
    parser.add_argument("--cache-root", required=True, help="Persistent compilation cache directory")
    parser.add_argument("--tree", required=True, choices=_TREES, help="tutorials/audio folder whose text YAML runs")
    parser.add_argument(
        "--override", action="append", default=[], help="Hydra override for the stage YAML, e.g. backend=xenna"
    )
    parser.add_argument(
        "--save-tasks", action=argparse.BooleanOptionalAction, default=True, help="Save completed tasks in tasks.pkl"
    )
    args = parser.parse_args()
    save_tasks = vars(args).pop("save_tasks")
    try:
        _check_fresh_outputs(Path(args.benchmark_results_path))
    except FileExistsError as error:
        logger.error(str(error))
        return 1

    result: dict[str, Any] = {"params": vars(args), "metrics": {"is_success": False}, "tasks": []}
    try:
        result.update(run_audio_text_llm_benchmark(**vars(args)))
    except Exception as error:
        logger.exception("Audio text benchmark failed")
        result["metrics"]["error_message"] = str(error)
    finally:
        write_benchmark_results(result, args.benchmark_results_path, save_tasks=save_tasks)
    return 0 if result["metrics"]["is_success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
