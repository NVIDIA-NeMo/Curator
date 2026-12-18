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

from tutorials.audio.verified_nonspeech.prepare_partitions import prepare


def test_partition_ready_rows_by_channel_seconds(tmp_path: Path) -> None:
    source = tmp_path / "input.jsonl"
    rows = []
    for channels, frames, intervals in [(2, 50, [[0, 5]]), (1, 300, []), (1, 60, [[1, 5]]), (1, 40, [[0, 4]])]:
        ref = {
            "shard": "a.tar",
            "member": "a.wav",
            "start_byte": 0,
            "end_byte": 512,
            "sample_rate": 10,
            "num_frames": frames,
            "channels": channels,
        }
        rows.append({"audio_member": ref, "requests": intervals})
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    ready = tmp_path / "ready"
    assert prepare([str(source)], ready, 2, "requests") == [10, 10]
    files = sorted(ready.glob("*.jsonl"))
    assert [list(map(json.loads, f.read_text().splitlines())) for f in files] == [[rows[0]], rows[2:]]
    source.write_text(json.dumps(rows[1]))
    empty = tmp_path / "empty"
    assert prepare([str(source)], empty, 4, "requests") == []
    assert list(empty.iterdir()) == []
