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

"""Torch-free audio stage helpers: per-row notes and observational resource metrics."""

from __future__ import annotations

import statistics
import sys
import threading
from typing import Any

from loguru import logger


def set_note(data: dict[str, Any], key: str, value: Any, notes_key: str) -> None:  # noqa: ANN401
    """Write ``data[notes_key][key] = value``, replacing a missing or non-mapping notes field."""
    notes = data.get(notes_key)
    if not isinstance(notes, dict):
        notes = {}
        data[notes_key] = notes
    notes[key] = value


def begin_resource_probe(stage: Any) -> bool:  # noqa: ANN401
    """Reset CUDA peak accounting for a GPU-reserving stage when available.

    Returns whether a matching VRAM reading can be collected after processing.
    Every failure is observational only; resource telemetry must never change
    whether a stage can execute.
    """
    try:
        resources = getattr(stage, "resources", None)
        if float(getattr(resources, "gpus", 0.0) or 0.0) <= 0:
            return False
        import torch

        if not torch.cuda.is_available():
            return False
        torch.cuda.reset_peak_memory_stats()
        return True  # noqa: TRY300 - trivial guard, no else needed
    except Exception:  # noqa: BLE001 - metrics are best-effort
        return False


def resource_probe_metrics(
    *,
    gpu_probe_started: bool,
    process_time: float,
    num_items: int,
) -> dict[str, float]:
    """Best-effort worker high-water RSS, CUDA peak, and throughput metrics."""
    metrics: dict[str, float] = {}
    try:
        import resource

        peak_rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # Linux reports KiB; macOS reports bytes. This process-lifetime diagnostic
        # must remain distinct from the per-stage keys consumed by calibration.
        peak_rss_bytes = peak_rss if sys.platform == "darwin" else peak_rss * 1024
        if peak_rss_bytes >= 0:
            metrics["worker_lifetime_peak_host_mem_gb"] = peak_rss_bytes / (1024**3)
    except Exception:  # noqa: BLE001, S110 - unsupported platform/worker
        pass
    if gpu_probe_started:
        try:
            import torch

            metrics["peak_vram_gb"] = float(torch.cuda.max_memory_allocated()) / (1024**3)
        except Exception:  # noqa: BLE001, S110 - telemetry cannot fail execution
            pass
    if process_time > 0 and num_items >= 0:
        metrics["throughput"] = float(num_items) / process_time
    return metrics


class GpuUtilizationMonitor:
    """Samples the utilization of this node's visible GPUs in a background thread while a pipeline runs.

    It reads the hardware (NVML, through ``torch.cuda.utilization``), not the pipeline, so it works
    with any executor. Off unless ``enabled``; a sampling failure is logged and never fails the run.
    """

    # shortcut: sees only the GPUs of the node this process runs on; a multi-node run needs one monitor per node.
    def __init__(self, enabled: bool = True, interval_s: float = 1.0) -> None:
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._samples: list[list[int]] = []
        self._thread = threading.Thread(target=self._run, daemon=True) if enabled else None

    def start(self) -> GpuUtilizationMonitor:
        if self._thread is not None:
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join()

    def _run(self) -> None:
        try:
            import torch

            gpus = range(torch.cuda.device_count())
            while not self._stop.wait(self._interval_s):
                self._samples.append([torch.cuda.utilization(gpu) for gpu in gpus])
        except Exception as e:  # noqa: BLE001 - metrics are best-effort
            logger.warning(f"GPU utilization sampling stopped: {e}")

    def metrics(self) -> dict[str, float]:
        """Mean utilization (%) over the samples so far: all GPUs together and each GPU. Empty if none."""
        per_gpu = [statistics.fmean(values) for values in zip(*self._samples, strict=True)]
        if not per_gpu:
            return {}
        return {
            "gpu_utilization_mean_pct": statistics.fmean(per_gpu),
            "gpu_utilization_samples": len(self._samples),
            **{f"gpu_utilization_mean_pct_gpu{gpu}": mean for gpu, mean in enumerate(per_gpu)},
        }
