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

"""Read indexed audio members from uncompressed WebDataset shards."""

from __future__ import annotations

import io
import tarfile
from dataclasses import dataclass
from urllib.parse import quote

import numpy as np
from fsspec.core import url_to_fs

from nemo_curator.stages.audio._agent._agent_ready import AgentReady, Gates, IOSpec, StageContract
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.tasks import AudioTask


@dataclass(frozen=True)
class AudioMemberReference:
    """Original tar header range [start_byte, end_byte) and native audio geometry.

    The range includes any extended headers and the final member's block padding.
    Member names are compared verbatim and never extracted to a filesystem.
    """

    shard: str
    member: str
    start_byte: int
    end_byte: int
    sample_rate: int
    num_frames: int
    channels: int

    def __post_init__(self) -> None:
        numbers = (self.start_byte, self.end_byte, self.sample_rate, self.num_frames, self.channels)
        if any(type(n) is not int for n in numbers) or not (
            self.shard
            and self.member
            and 0 <= self.start_byte < self.end_byte
            and self.start_byte % tarfile.BLOCKSIZE == self.end_byte % tarfile.BLOCKSIZE == 0
            and min(self.sample_rate, self.num_frames, self.channels) > 0
        ):
            msg = "Invalid tar member reference or native audio geometry"
            raise ValueError(msg)

    def shar_pointer(self) -> str:
        """Format the seekable Lhotse Shar audio source pointer for this member."""
        return f"{self.shard}?o={self.start_byte}&e={self.end_byte}&n={quote(self.member, safe='')}&s=1"

    def decode(self) -> np.ndarray:
        """Read only this range and return finite channel-first float32 samples."""
        import soundfile as sf

        filesystem, path = url_to_fs(self.shard)
        data = filesystem.cat_file(path, start=self.start_byte, end=self.end_byte)
        if len(data) != self.end_byte - self.start_byte:
            msg = f"Short read for {self.member!r}"
            raise OSError(msg)
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tar:
            member = tar.next()
            if member is None or not member.isfile() or member.name != self.member or member.size <= 0:
                msg = f"Unexpected tar member at byte {self.start_byte}: expected {self.member!r}"
                raise ValueError(msg)
            padded = -(-member.size // tarfile.BLOCKSIZE) * tarfile.BLOCKSIZE
            if member.offset != 0 or member.offset_data + padded != len(data):
                msg = f"Range does not enclose exactly one tar member: {self.member!r}"
                raise ValueError(msg)
            stream = tar.extractfile(member)
            if stream is None:
                msg = f"No audio stream for {self.member!r}"
                raise ValueError(msg)
            samples, rate = sf.read(io.BytesIO(stream.read()), dtype="float32", always_2d=True)
        if (
            rate != self.sample_rate
            or samples.shape != (self.num_frames, self.channels)
            or not np.isfinite(samples).all()
        ):
            msg = f"Decoded geometry or samples disagree with the source reference for {self.member!r}"
            raise ValueError(msg)
        return np.ascontiguousarray(samples.T)


@dataclass
class WebDatasetAudioReferenceStage(AgentReady, ProcessingStage[AudioTask, AudioTask]):
    """Hydrate one indexed original member, retaining all native channels and the reference.

    The reference is a dictionary with the fields of AudioMemberReference.
    The waveform is a channel-first float32 array at the native sample rate.
    Corrupt input raises before any downstream inference can certify its audio.
    """

    audio_member_key: str = "audio_member"
    waveform_key: str = "waveform"
    sample_rate_key: str = "sample_rate"
    name: str = "webdataset_audio_reference"

    def __post_init__(self) -> None:
        keys = (self.audio_member_key, self.waveform_key, self.sample_rate_key)
        if not all(keys) or len(set(keys)) != len(keys):
            msg = "Reference, waveform, and sample-rate keys must be nonempty and distinct"
            raise ValueError(msg)

    def inputs(self) -> tuple[list[str], list[str]]:
        return [], [self.audio_member_key]

    def outputs(self) -> tuple[list[str], list[str]]:
        return [], [self.waveform_key, self.sample_rate_key]

    def describe(self) -> StageContract:
        return StageContract(
            reads=IOSpec(data_keys=self.inputs()[1]),
            writes=IOSpec(data_keys=self.outputs()[1], produces=["tensor"]),
            cardinality="1:1",
            gates=Gates(per_row_independent=True),
        )

    def process(self, task: AudioTask) -> AudioTask:
        ref = AudioMemberReference(**task.data[self.audio_member_key])
        task.data[self.waveform_key] = ref.decode()
        task.data[self.sample_rate_key] = ref.sample_rate
        return task
