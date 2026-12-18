# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Summarize a finite allocation from Curator worker logs, GPU samples, and the export report."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def _stage_stats(log: Path) -> dict:
    stages = defaultdict(lambda: {"batches": 0, "items": 0, "process_s": 0.0, "idle_s": 0.0})
    decoder = json.JSONDecoder()
    with log.open() as stream:
        for line in stream:
            _, marker, payload = line.partition("Curator batch stats ")
            if marker:
                stats, _ = decoder.raw_decode(payload)
                stage = stages[stats["stage_name"]]
                stage["batches"] += 1
                stage["items"] += stats["num_items_processed"]
                stage["process_s"] += stats["process_time"]
                stage["idle_s"] += stats["actor_idle_time"]
    if not stages:
        msg = "No batch stats in worker logs; set NEMO_CURATOR_LOG_BATCH_STATS=1 before starting workers"
        raise ValueError(msg)
    for stage in stages.values():
        stage["mean_batch_items"] = stage["items"] / stage["batches"]

    return dict(stages)


def _gpu_stats(gpu_csv: list[Path]) -> dict:
    devices = defaultdict(lambda: {"samples": 0, "zero": 0, "missing": 0})
    for path in gpu_csv:
        with path.open() as stream:
            for uuid, utilization in csv.reader(stream, skipinitialspace=True):
                device = devices[uuid]
                if utilization.strip() in {"N/A", "[N/A]", "[Not Supported]"}:
                    device["missing"] += 1
                    continue
                value = int(utilization)
                if not 0 <= value <= 100:  # noqa: PLR2004 - utilization is a percentage
                    msg = f"Invalid GPU utilization in {path}: {value}"
                    raise ValueError(msg)
                device["samples"] += 1
                device["zero"] += int(value == 0)
    if not devices:
        msg = "No GPU utilization samples"
        raise ValueError(msg)
    for device in devices.values():
        device["zero_fraction"] = device["zero"] / device["samples"] if device["samples"] else None
    return dict(devices)


def summarize(log: Path, gpu_csv: list[Path], report: Path, allocated_gpu_hours: float) -> dict:
    if not math.isfinite(allocated_gpu_hours) or allocated_gpu_hours <= 0:
        msg = "allocated GPU-hours must be finite and positive"
        raise ValueError(msg)
    hours = json.loads(report.read_text())["hours"]
    return {
        "stages": _stage_stats(log),
        "gpus": _gpu_stats(gpu_csv),
        "accepted_hours": hours,
        "allocated_gpu_hours": allocated_gpu_hours,
        "accepted_hours_per_gpu_hour": hours / allocated_gpu_hours,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--gpu-csv", type=Path, nargs="+", required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--allocated-gpu-hours", type=float, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(args.log, args.gpu_csv, args.report, args.allocated_gpu_hours), indent=2))
