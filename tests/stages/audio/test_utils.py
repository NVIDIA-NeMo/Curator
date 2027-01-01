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

"""Audio worker resource observations and calibration boundaries."""

import time

import pytest
import torch

from nemo_curator.stages.audio.audio_agent import calibration
from nemo_curator.stages.audio.utils import GpuUtilizationMonitor, resource_probe_metrics


def test_runtime_resource_probe_keeps_worker_lifetime_memory_out_of_calibration() -> None:
    metrics = resource_probe_metrics(
        gpu_probe_started=False,
        process_time=2.0,
        num_items=5,
    )

    assert metrics["throughput"] == 2.5
    assert metrics["worker_lifetime_peak_host_mem_gb"] > 0
    assert "peak_host_mem_gb" not in metrics
    assert "peak_vram_gb" not in metrics
    measured = calibration.from_smoke(
        {
            "per_stage_metrics": {
                "scorer": {
                    "custom.worker_lifetime_peak_host_mem_gb": {"max": 8.0},
                    "custom.throughput": {"mean": 2.5},
                }
            }
        }
    )

    assert measured["scorer"] == {"throughput": 2.5, "source": "measured"}


def _sampled(monitor: GpuUtilizationMonitor) -> GpuUtilizationMonitor:
    """Start the monitor, wait for its first sample (or for sampling to give up), then stop it."""
    monitor.start()
    deadline = time.monotonic() + 5
    while not monitor._samples and monitor._thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.01)
    monitor.stop()
    return monitor


def test_gpu_utilization_monitor_reports_means_only_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "utilization", lambda gpu: (10, 30)[gpu])

    monitor = _sampled(GpuUtilizationMonitor(interval_s=0.01))

    assert monitor.metrics() == {
        "gpu_utilization_mean_pct": 20,
        "gpu_utilization_samples": len(monitor._samples),
        "gpu_utilization_mean_pct_gpu0": 10,
        "gpu_utilization_mean_pct_gpu1": 30,
    }

    disabled = GpuUtilizationMonitor(enabled=False).start()
    disabled.stop()
    assert disabled._thread is None
    assert disabled.metrics() == {}


def test_gpu_utilization_monitor_survives_a_sampling_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_nvml(_gpu: int) -> int:
        msg = "nvidia-ml-py does not seem to be installed"
        raise ModuleNotFoundError(msg)

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "utilization", no_nvml)

    assert _sampled(GpuUtilizationMonitor(interval_s=0.01)).metrics() == {}
