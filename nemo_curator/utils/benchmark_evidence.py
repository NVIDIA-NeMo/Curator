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
