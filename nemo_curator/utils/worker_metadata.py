# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional structured observations attached to outputs of actual workers."""

import os
import socket
import time
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from nemo_curator.stages.base import ProcessingStage
    from nemo_curator.tasks import Task

_collection: ContextVar[str | None] = ContextVar("worker_metadata_collection", default=None)


@contextmanager
def collect_worker_metadata() -> Generator[str, None, None]:
    """Enable observations for pipelines run in this driver context, without I/O."""
    collection = uuid.uuid4().hex
    token = _collection.set(collection)
    try:
        yield collection
    finally:
        _collection.reset(token)


@contextmanager
def bind_worker_metadata(stages: list["ProcessingStage"]) -> Generator[None, None, None]:
    """Serialize the context onto stages; restore reusable stages after execution."""
    previous = [stage.worker_metadata_collection for stage in stages]
    for stage in stages:
        stage.worker_metadata_collection = _collection.get()
    try:
        yield
    finally:
        for stage, value in zip(stages, previous, strict=True):
            stage.worker_metadata_collection = value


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


@dataclass
class WorkerMetadata:
    """Worker setup identity and optional cached runtime observations.

    Allocation remains backend-specific. Structured export contains portable
    observed values, not the allocation object or a resource-allocation guarantee.
    """

    worker_id: str = ""
    allocation: Any = None
    observations: dict | None = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict:
        """Export identity and any observation without performing observation work."""
        return {"worker_id": self.worker_id, "observations": self.observations}

    def record_outputs(self, stage: "ProcessingStage", tasks: list["Task"], node_id: str = "") -> None:
        """Attach one cached sample to each surviving output; never perform file I/O.

        No output means no exported observation. Task replacement or metadata
        dropping downstream can lose observations; this is not a worker census.
        """
        collection = stage.worker_metadata_collection
        if collection is None or not tasks:
            return
        if self.observations is None:
            try:
                self.observations = observe_process()
            except Exception as error:  # noqa: BLE001
                self.observations = {"error": f"{type(error).__name__}: {error}"}
        value = dict(
            self.to_dict(),
            collection_id=collection,
            node_id=node_id,
            stage=stage.name,
            stage_class=f"{type(stage).__module__}.{type(stage).__qualname__}",
            requested_cpus=stage.resources.cpus,
            requested_gpus=stage.resources.gpus,
        )
        for task in tasks:
            existing = task._metadata.get("worker_metadata", [])
            if value not in existing:
                task._metadata["worker_metadata"] = [*existing, value]
