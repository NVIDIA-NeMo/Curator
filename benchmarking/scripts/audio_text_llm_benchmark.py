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

"""Benchmark a Granary text stage YAML on an ASR stage output, with its inference server."""

import argparse
import copy
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import hydra
from audio_granary_metadata_benchmark import _capped_manifest, _check_fresh_outputs, _compose, _resolved_config
from huggingface_hub import snapshot_download
from loguru import logger
from utils import write_benchmark_results

from nemo_curator.config.run import (
    create_executor_from_yaml,
    create_pipeline_from_yaml,
    create_ray_client_from_yaml,
)
from nemo_curator.stages.audio.common import ManifestReaderStage
from nemo_curator.stages.audio.text_filtering import AudioTextLLMStage, TextLanguageIDStage
from nemo_curator.stages.audio.utils import GpuUtilizationMonitor
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.tasks import AudioTask, FileGroupTask

_ID_KEY = "audio_item_id"


def _collect_output_metrics(  # noqa: C901
    tasks: list[AudioTask], stages: list[AudioTextLLMStage | TextLanguageIDStage], num_input_rows: int
) -> dict[str, Any]:
    if len(tasks) != num_input_rows:
        msg = f"Audio text benchmark returned {len(tasks)} rows for {num_input_rows} input rows"
        raise RuntimeError(msg)

    operations = {}
    for stage in stages:
        # A CPU language-ID model checks only its languages; the LLM steps leave those rows to it.
        cpu_model = isinstance(stage, TextLanguageIDStage)
        language_key = stage.source_lang_key if cpu_model else stage.language_key
        languages = set(stage.languages) if cpu_model else stage._skip_languages
        counts = {"num_applied": 0, "num_fallbacks": 0, "num_skipped": 0}
        for task in tasks:
            language = str(task.data.get(language_key) or "").strip().lower()
            if (language in languages) != cpu_model:
                continue
            if not isinstance(task.data.get(stage.output_text_key), str):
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
                (cpu_model or stage.mode == "language_id")
                and not note.startswith("skipped (")
                and not isinstance(notes.get("LLMLanguageVerification"), str)
            ):
                msg = "Missing language verification result"
                raise RuntimeError(msg)
        counts["num_requests"] = counts["num_applied"] + counts["num_fallbacks"]
        operations[stage.name] = counts

    # The totals count requests to the inference server, so they leave out the CPU models.
    totals = {
        key: sum(operations[stage.name][key] for stage in stages if not isinstance(stage, TextLanguageIDStage))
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


def _validate_workload_inputs(tasks: list[AudioTask], stages: list[ProcessingStage]) -> None:
    # The pipeline's stages in order, a fused LLM stage as its operations.
    steps = [
        step
        for stage in stages
        for step in (stage.operation_stages() if isinstance(stage, AudioTextLLMStage) else [stage])
    ]
    operations = [step for step in steps if isinstance(step, AudioTextLLMStage)]
    if not operations or len({stage.name for stage in operations}) != len(operations):
        msg = "Audio text benchmark requires operations with unique names"
        raise ValueError(msg)
    produced = set()
    for stage in steps:
        if not isinstance(stage, AudioTextLLMStage):
            # A stage between the LLM operations, such as a field copy, also writes what a later one reads.
            produced.update(stage.outputs()[1])
            continue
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


def run_audio_text_llm_benchmark(  # noqa: PLR0913
    benchmark_results_path: str,
    input_manifest: str,
    model_dir: str,
    cache_root: str,
    yaml_config: Path,
    executor: str | None = None,
    max_input_hours: float | None = None,
    gpu_utilization: bool = False,
) -> dict[str, Any]:
    """Time the reader/processing/writer graph, excluding preflight and the inference server's start-up."""
    results_path = Path(benchmark_results_path).resolve()
    _check_fresh_outputs(results_path)
    input_path = _capped_manifest(Path(input_manifest).resolve(), max_input_hours, results_path)
    output_manifest = results_path / "results" / (input_path.name.removesuffix("_asr.jsonl") + ".jsonl")
    config_path = yaml_config.resolve()
    cfg = _compose(
        config_path,
        executor,
        manifest_path=input_path,
        output_path=output_manifest,
        output_dir=output_manifest.parent,
        model_dir=Path(model_dir).resolve(),
        cache_root=Path(cache_root).resolve(),
    )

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
        language_id_models = [s for s in pipeline.stages if isinstance(s, TextLanguageIDStage) and s.languages]
        _validate_workload_inputs(tasks, pipeline.stages)
        executor_obj = create_executor_from_yaml(cfg)
        logger.info(pipeline.describe())
        gpu_monitor = GpuUtilizationMonitor(enabled=gpu_utilization).start()
        start = time.perf_counter()
        results = pipeline.run(executor=executor_obj) or []
        elapsed = time.perf_counter() - start
        gpu_monitor.stop()

    written = ManifestReaderStage().process(
        FileGroupTask(dataset_name="audio_text_benchmark_output", data=[str(output_manifest)])
    )
    metrics = _collect_output_metrics(written, operations + language_id_models, len(tasks))
    _validate_preserved_inputs(written, inventory, operations)
    return {
        "params": {
            "executor": cfg.backend,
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
            **gpu_monitor.metrics(),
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
    parser.add_argument("--yaml-config", type=Path, required=True, help="Text stage YAML")
    parser.add_argument("--executor", choices=["xenna", "ray_data"], help="Defaults to the tutorial's backend")
    parser.add_argument(
        "--save-tasks", action=argparse.BooleanOptionalAction, default=True, help="Save completed tasks in tasks.pkl"
    )
    parser.add_argument("--max-input-hours", type=float, help="Run on a fixed-seed sample of this many input hours")
    parser.add_argument(
        "--gpu-utilization", action="store_true", help="Record this node's mean GPU utilization during the run"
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
