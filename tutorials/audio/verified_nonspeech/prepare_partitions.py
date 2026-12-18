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

"""Prepare finite CPU-side manifest partitions weighted by full-recording channel-seconds."""

import argparse
import heapq
import json
import tempfile
from contextlib import ExitStack
from pathlib import Path

import fsspec

from nemo_curator.stages.audio.io.webdataset_reference import AudioMemberReference


def prepare(inputs: list[str], output: Path, partitions: int, requested_key: str | None = None) -> list[float]:
    if partitions < 1:
        msg = "partitions must be positive"
        raise ValueError(msg)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    loads = [(0.0, index) for index in range(partitions)]
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        ready = Path(tmp) / "ready"
        ready.mkdir()
        with ExitStack() as files:
            writers = {}
            for source in inputs:
                with fsspec.open(source, "rt", encoding="utf-8") as stream:
                    for line in stream:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        ref = AudioMemberReference(**row["audio_member"])
                        if requested_key is not None:
                            intervals = row[requested_key]
                            if not isinstance(intervals, list):
                                msg = f"Expected a list of native intervals in {requested_key!r}"
                                raise ValueError(msg)
                            if not intervals:
                                continue
                        seconds, index = loads[0]
                        if index not in writers:
                            writers[index] = files.enter_context((ready / f"part-{index:05d}.jsonl").open("x"))
                        writers[index].write(line.rstrip("\n") + "\n")
                        heapq.heapreplace(loads, (seconds + ref.num_frames * ref.channels / ref.sample_rate, index))
        ready.rename(output)
    return [seconds for seconds, index in sorted(loads, key=lambda entry: entry[1]) if seconds]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--partitions", type=int, required=True)
    parser.add_argument("--requested-intervals-key")
    args = parser.parse_args()
    loads = prepare(args.inputs, args.output, args.partitions, args.requested_intervals_key)
    print(json.dumps({"partitions": len(loads), "channel_seconds": loads}))
