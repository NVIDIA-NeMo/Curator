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

import json
from pathlib import Path

from tutorials.audio.verified_nonspeech.summarize_profile import summarize


def test_profile_summary_uses_allocated_time_and_per_gpu_samples(tmp_path: Path) -> None:
    log = tmp_path / "stages.log"
    row = {"stage_name": "decode", "num_items_processed": 4, "process_time": 2, "actor_idle_time": 3}
    log.write_text(("worker: Curator batch stats " + json.dumps(row) + "\n") * 2)
    gpu = tmp_path / "samples.csv"
    gpu.write_text("GPU-a, 0\nGPU-a, 70\nGPU-b, 100\nGPU-b, [N/A]\n")
    report = tmp_path / "report.json"
    report.write_text('{"hours":12}')
    summary = summarize(log, [gpu], report, 4)
    assert summary["stages"]["decode"] == {
        "batches": 2,
        "items": 8,
        "process_s": 4,
        "idle_s": 6,
        "mean_batch_items": 4,
    }
    assert summary["gpus"]["GPU-a"]["zero_fraction"] == 0.5
    assert summary["gpus"]["GPU-b"]["missing"] == 1
    assert summary["accepted_hours_per_gpu_hour"] == 3
