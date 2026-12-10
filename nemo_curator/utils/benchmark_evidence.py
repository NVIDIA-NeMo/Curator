# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in receipts from real pipeline execution; never schedules probe work."""

import hashlib
import inspect
import json
import os
import socket
import time
import uuid
from collections.abc import Callable
from contextlib import suppress
from dataclasses import asdict, is_dataclass
from pathlib import Path

# Set only by the opt-in benchmark driver; serialized onto its actual stages.
active_capture: dict | None = None
_observations: dict[tuple, dict] = {}
_failed_observations: set[tuple] = set()


def digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def file_digest(path: str | Path) -> str:
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def write_receipt(capture: dict, kind: str, value: dict) -> None:
    directory = Path(capture["directory"])
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{kind}-{uuid.uuid4().hex}.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, allow_nan=False))
    temporary.replace(path)


def observe_process() -> dict:
    started = time.perf_counter()
    import ray
    import torch

    spill = None
    resources = None
    if ray.is_initialized():
        # Read the running cluster's config, not the requested launch flag.
        config = ray._private.state.state.get_system_config()
        spill = config.get("automatic_object_spilling_enabled")
        resources = ray.cluster_resources()
    return {
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
        "affinity": sorted(os.sched_getaffinity(0)),
        "cuda_device_count": torch.cuda.device_count(),
        "cuda_count_method": "torch.cuda.device_count",
        "automatic_object_spilling_enabled_env": os.getenv("RAY_automatic_object_spilling_enabled"),  # noqa: SIM112
        "automatic_object_spilling_enabled": spill,
        "ray_resources": resources,
        "observation_seconds": time.perf_counter() - started,
    }


def bind_stages(stages: list, pipeline: str) -> None:
    if active_capture and active_capture.get("workflow_evidence"):
        attest(
            active_capture,
            "configuration",
            lambda: {
                "pipeline": pipeline,
                "stages": [dict(resolved_configuration(stage), batch_size=stage.batch_size) for stage in stages],
            },
        )
    for stage in stages:
        if active_capture is None:
            stage.__dict__.pop("_benchmark_capture", None)
        else:
            stage._benchmark_capture = dict(active_capture, pipeline=pipeline)


def record_worker(stage: object) -> None:
    capture = getattr(stage, "_benchmark_capture", None)
    if capture is None:
        return
    key = (capture["directory"], capture["scope"], capture["pipeline"], stage.name, os.getpid())
    if key in _observations:
        return
    started = time.perf_counter()
    process_key = (capture["directory"], os.getpid())
    observation = _observations.get(process_key)
    if observation is None:
        observation = observe_process()
        _observations[process_key] = observation
    module_path = Path(inspect.getfile(type(stage))).resolve()
    value = dict(
        observation,
        scope=capture["scope"],
        pipeline=capture["pipeline"],
        stage=stage.name,
        stage_class=f"{type(stage).__module__}.{type(stage).__qualname__}",
        stage_source=str(module_path),
        stage_source_sha256=file_digest(module_path),
        requested_cpus=stage.resources.cpus,
        requested_gpus=stage.resources.gpus,
        sampling="first successfully completed actual batch per process/stage; not an actor census",
    )
    value["receipt_seconds_before_write"] = time.perf_counter() - started
    write_receipt(capture, "worker", value)
    _observations[key] = value


def record_selection(stage: object, tasks: list, sizes: dict[str, int]) -> None:
    capture = getattr(stage, "_benchmark_capture", None)
    if capture is None:
        return
    started = time.perf_counter()
    # Reuse the partitioner's actual emitted groups, including limit/order.
    groups = [[[path, sizes[path]] for path in task.data] for task in tasks]
    write_receipt(
        capture,
        "selection",
        {
            "scope": capture["scope"],
            "pipeline": capture["pipeline"],
            "stage": stage.name,
            "groups": groups,
            "coverage": "selected paths and listing sizes; contents NOT hashed",
            "pre_write_seconds": time.perf_counter() - started,
        },
    )


def _best_effort(function: Callable) -> Callable:
    def observed(stage: object, *args) -> object:
        capture = getattr(stage, "_benchmark_capture", None)
        if capture is None:
            return None
        key = (capture["directory"], capture["scope"], capture["pipeline"], stage.name, os.getpid(), function.__name__)
        if key in _failed_observations:
            return None
        try:
            return function(stage, *args)
        except Exception as error:  # noqa: BLE001
            _failed_observations.add(key)
            if capture:
                with suppress(OSError):
                    write_receipt(
                        capture,
                        "error",
                        {"scope": capture["scope"], "stage": stage.name, "error": f"{type(error).__name__}: {error}"},
                    )
            return None

    return observed


record_worker = _best_effort(record_worker)
record_selection = _best_effort(record_selection)


# Bounds apply to optional evidence only; exceeding them never changes the workload.
_MAX_ATTEST_BYTES = 16 * 1024**2
_MAX_ATTEST_ROWS = 1_000_000
_MAX_REGISTRY_GROUPS = 100_000
_MAX_ATTEST_SECONDS = 1.0
_MAX_PROCESS_SECONDS = 10.0
_attestation_cost: dict[tuple, float] = {}


def attest(capture: dict | None, kind: str, observe: Callable) -> dict | None:
    if not capture:
        return None
    key = (capture["directory"], capture["scope"], os.getpid())
    failure_key = (*key, "attestation")
    if failure_key in _failed_observations:
        return None
    started = time.perf_counter()
    try:
        if _attestation_cost.get(key, 0) >= _MAX_PROCESS_SECONDS:
            message = "Evidence process/scope time budget exhausted"
            raise ValueError(message)  # noqa: TRY301
        value = observe()
        bounded_digest(value, started)
        value.update(scope=capture["scope"], observation_seconds=time.perf_counter() - started)
        write_receipt(capture, kind, value)
    except Exception as error:  # noqa: BLE001
        _failed_observations.add(failure_key)
        with suppress(OSError):
            write_receipt(
                capture,
                "attestation-error",
                {
                    "scope": capture["scope"],
                    "kind": kind,
                    "error": f"{type(error).__name__}: {error}",
                    "observation_seconds": time.perf_counter() - started,
                },
            )
        return None
    else:
        return value
    finally:
        _attestation_cost[key] = _attestation_cost.get(key, 0) + time.perf_counter() - started


def bounded_digest(value: object, started: float) -> str:
    result, size = hashlib.sha256(), 0
    for chunk in json.JSONEncoder(sort_keys=True, separators=(",", ":"), allow_nan=False).iterencode(value):
        encoded = chunk.encode()
        size += len(encoded)
        if size > _MAX_ATTEST_BYTES or time.perf_counter() - started > _MAX_ATTEST_SECONDS:
            message = "Evidence byte/time budget exceeded"
            raise ValueError(message)
        result.update(encoded)
    return result.hexdigest()


def id_digest(series: object, started: float) -> dict:
    if len(series) > _MAX_ATTEST_ROWS:
        message = "Evidence ID-row budget exceeded"
        raise ValueError(message)
    if hasattr(series, "to_pandas"):
        series = series.to_pandas()
    result, size = hashlib.sha256(), 0
    for offset in range(0, len(series), 1024):
        values = series.iloc[offset : offset + 1024].tolist()
        if sum(len(v) * 4 for v in values if isinstance(v, str)) > _MAX_ATTEST_BYTES - size:
            message = "Evidence string-ID byte budget exceeded"
            raise ValueError(message)
        encoded = json.dumps(values, allow_nan=False, separators=(",", ":")).encode()
        size += len(encoded)
        if size > _MAX_ATTEST_BYTES or time.perf_counter() - started > _MAX_ATTEST_SECONDS:
            message = "Evidence ID byte/time budget exceeded"
            raise ValueError(message)
        result.update(encoded)
    return {"sha256": result.hexdigest(), "dtype": str(series.dtype), "rows": len(series), "encoded_bytes": size}


def resolved_configuration(obj: object) -> dict:
    settings = {}
    for name, parameter in inspect.signature(type(obj).__init__).parameters.items():
        if name == "self":
            continue
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            message = "Unresolved variadic configuration"
            raise ValueError(message)
        attribute = "assign_id_field" if name == "assign_id" and hasattr(obj, "assign_id_field") else name
        if hasattr(obj, attribute):
            value = getattr(obj, attribute)
        elif name in ("read_kwargs", "write_kwargs") and hasattr(obj, name.replace("kwargs", "storage_options")):
            value = {"storage_options": getattr(obj, name.replace("kwargs", "storage_options"))}
        else:
            message = f"Unresolved configuration field {type(obj).__name__}.{name}"
            raise ValueError(message)
        if (name == "env_vars" and value) or (isinstance(value, dict) and value.get("storage_options")):
            message = "Credential-bearing environment/storage configuration is not captured"
            raise ValueError(message)
        settings[name] = asdict(value) if is_dataclass(value) else value
    return {"class": f"{type(obj).__module__}.{type(obj).__qualname__}", "settings": settings}


def record_workflow(workflow: object) -> None:
    if active_capture and active_capture.get("workflow_evidence"):
        attest(active_capture, "configuration", lambda: {"workflow": resolved_configuration(workflow)})


def record_registry(data: dict) -> dict | None:
    capture = active_capture
    if not capture or "removal_id_field" not in capture:
        return None

    def observe() -> dict:
        if len(data["batch_registry"]) > _MAX_REGISTRY_GROUPS:
            message = "Evidence registry-group budget exceeded"
            raise ValueError(message)
        return {
            "registry_sha256": bounded_digest(data, time.perf_counter()),
            "coverage": "actual parsed registry passed to ID actor; raw keys unchanged",
        }

    value = attest(capture, "registry", observe)
    return dict(capture, registry_sha256=value["registry_sha256"] if value else None)


def record_lookup(capture: dict | None, files: object, key: str, assigned: tuple) -> None:
    if capture and capture.get("registry_sha256"):
        attest(
            capture,
            "lookup",
            lambda: {
                "files": files,
                "key": key,
                "range": list(assigned),
                "registry_sha256": capture["registry_sha256"],
            },
        )


def record_reader(stage: object, task: object, batch: object, assigned: tuple | None) -> None:
    capture = getattr(stage, "_benchmark_capture", None)
    if not capture or "removal_id_field" not in capture:
        return

    def observe() -> dict:
        value = {
            "files": task.data,
            "input_ids": id_digest(batch.data[capture["removal_id_field"]], time.perf_counter()),
            "id_field": capture["removal_id_field"],
            "mode": "registry" if assigned is not None else "preexisting",
            "range": list(assigned) if assigned is not None else None,
        }
        batch._metadata = {**batch._metadata, "_benchmark_removal_input": value}
        return dict(value)

    attest(capture, "reader-ids", observe)


def record_removal(  # noqa: PLR0913
    stage: object, task: object, frame: object, selected: object, min_id: object, max_id: object
) -> None:
    capture = getattr(stage, "_benchmark_capture", None)
    if not capture or "removal_id_field" not in capture:
        return

    def observe() -> dict:
        started = time.perf_counter()
        origin = task._metadata["_benchmark_removal_input"]
        if origin["input_ids"] != id_digest(frame[stage.id_field], started):
            message = "Reader/removal input IDs differ"
            raise ValueError(message)
        return {
            "origin": origin,
            "selected_ids": id_digest(selected[stage.duplicate_id_field], started),
            "duplicate_id_field": stage.duplicate_id_field,
            "filter_range": [v.item() if hasattr(v, "item") else v for v in (min_id, max_id)],
        }

    attest(capture, "removal-ids", observe)
