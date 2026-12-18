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

"""Create a Curator input manifest from existing uncompressed WebDataset tars."""

from __future__ import annotations

import argparse
import io
import json
import os
import tarfile
import tempfile
from dataclasses import asdict
from pathlib import Path

import fsspec
import soundfile as sf

from nemo_curator.stages.audio.io.webdataset_reference import AudioMemberReference

AUDIO_SUFFIXES = {".wav", ".flac", ".ogg", ".opus", ".mp3", ".aif", ".aiff"}


def index_shards(shards: list[str], output: Path) -> int:
    """Store member coordinates and native geometry without creating any audio files."""
    if output.exists():
        raise FileExistsError(output)
    count = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=output.parent) as out:
        for shard in sorted(set(shards)):
            uri = shard if "://" in shard else str(Path(shard).resolve())
            with fsspec.open(uri, "rb") as f, tarfile.open(fileobj=f, mode="r:") as tar:
                for member in tar:
                    if not member.isfile() or Path(member.name).suffix.lower() not in AUDIO_SUFFIXES:
                        continue
                    stream = tar.extractfile(member)
                    if stream is None:
                        msg = f"Missing encoded audio for {member.name!r}"
                        raise ValueError(msg)
                    info = sf.info(io.BytesIO(stream.read()))
                    ref = AudioMemberReference(
                        uri, member.name, member.offset, tar.offset, info.samplerate, info.frames, info.channels
                    )
                    print(json.dumps({"audio_member": asdict(ref)}, ensure_ascii=False), file=out)
                    count += 1
        if not count:
            msg = "No supported audio members in the input shards"
            raise ValueError(msg)
        out.flush()
        os.link(out.name, output)
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(f"Indexed {index_shards(args.shards, args.output)} original audio members")
