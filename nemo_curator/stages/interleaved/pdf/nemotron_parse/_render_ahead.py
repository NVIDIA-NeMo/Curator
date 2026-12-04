# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ray Data actor scheduling for overlapping renders across page-budgeted PDF tasks."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any

from ray.data import ActorPoolStrategy

from nemo_curator.backends.ray_data.adapter import RayDataStageAdapter

if TYPE_CHECKING:
    from collections.abc import Callable

    from ray.data import Dataset


class PDFRenderAheadAdapter(RayDataStageAdapter):
    """Let the next parent start rendering while its actor finishes serving the current parent."""

    def _map_batches(self, dataset: Dataset, fn: Callable, kwargs: dict[str, Any]) -> Dataset:
        compute = kwargs.get("compute")
        uses_actor_pool = isinstance(compute, ActorPoolStrategy) and isinstance(fn, type)
        if not uses_actor_pool:
            msg = "Rendering the next PDF parent ahead requires an actor stage"
            raise ValueError(msg)
        if "max_concurrency" in kwargs:
            msg = "ray_remote_args cannot override max_concurrency when rendering PDF parents ahead"
            raise ValueError(msg)
        compute.enable_true_multi_threading = True
        if compute.min_size == compute.max_size:
            # A fixed pool needs only the current and next parents. Autoscaling pools retain
            # Ray's higher in-flight limit so they can reach their scale-up threshold.
            compute.max_tasks_in_flight_per_actor = dataset.context.max_tasks_in_flight_per_actor or 2

        class EarlyAdmissionStageActor(fn):
            def __init__(self) -> None:
                super().__init__()
                self._calls = threading.Condition()
                self._arrived = self._served = 0

            def __call__(self, batch: dict[str, Any]) -> dict[str, Any]:
                with self._calls:
                    self.stage.queue_renders(batch["item"])
                    turn = self._arrived
                    self._arrived += 1
                    self._calls.wait_for(lambda: self._served == turn)
                try:
                    # The parser, task IDs and metrics belong to one batch at a time.
                    return super().__call__(batch)
                finally:
                    with self._calls:
                        self._served += 1
                        self._calls.notify_all()

        EarlyAdmissionStageActor.__name__ = fn.__name__
        EarlyAdmissionStageActor.__qualname__ = fn.__qualname__
        return super()._map_batches(dataset, EarlyAdmissionStageActor, {**kwargs, "max_concurrency": 2})
