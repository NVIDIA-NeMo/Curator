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

"""Propose native nonspeech cuts and fan them out into verifiable ASR inputs."""

from __future__ import annotations

import hashlib
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from nemo_curator.stages.audio._agent._agent_ready import AgentReady, Gates, IOSpec, StageContract
from nemo_curator.stages.audio.io.webdataset_reference import AudioMemberReference
from nemo_curator.stages.audio.segmentation.nonspeech import crop_windows, native_gaps
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.tasks import AudioTask

if TYPE_CHECKING:
    from collections.abc import Iterator


@dataclass
class NonspeechWindowsStage(AgentReady, ProcessingStage[AudioTask, AudioTask]):
    """Emit one bounded mono ASR input per unique channel and physical window.

    By default, propose disjoint crops with log-uniform target lengths inside
    the detected gaps. Set requested_intervals_key to validate existing native
    intervals verbatim. Each emitted task carries the unchanged original member
    reference and the coordinates needed to reconstruct completeness at export.
    """

    policy_id: str
    audio_member_key: str = "audio_member"
    waveform_key: str = "waveform"
    sample_rate_key: str = "sample_rate"
    vad_channel_intervals_key: str = "vad_by_channel"
    diar_channel_intervals_key: str = "diar_by_channel"
    requested_intervals_key: str | None = None
    verification_window_key: str = "verification_window"
    guard_seconds: float = 0.25
    min_seconds: float = 0.5
    max_seconds: float = 3600
    window_seconds: float = 30
    stride_seconds: float = 25
    seed: int = 0
    name: str = "nonspeech_windows"

    def __post_init__(self) -> None:
        keys = [*self.inputs()[1], self.verification_window_key]
        if len(self.policy_id) != hashlib.sha256().digest_size * 2 or any(
            c not in "0123456789abcdef" for c in self.policy_id
        ):
            msg = "policy_id must identify the resolved verification policy by SHA-256"
            raise ValueError(msg)
        if len(set(keys)) != len(keys) or not all(isinstance(k, str) and k.strip() for k in keys):
            msg = "All input and evidence keys must be nonempty and distinct"
            raise ValueError(msg)
        if not (
            0 < self.min_seconds <= self.max_seconds
            and math.isfinite(self.max_seconds)
            and 0 <= self.guard_seconds < math.inf
            and 0 < self.stride_seconds <= self.window_seconds < math.inf
        ):
            msg = "Invalid candidate durations, speech guard, or verification window geometry"
            raise ValueError(msg)

    def inputs(self) -> tuple[list[str], list[str]]:
        keys = [
            self.audio_member_key,
            self.waveform_key,
            self.sample_rate_key,
            self.vad_channel_intervals_key,
            self.diar_channel_intervals_key,
        ]
        if self.requested_intervals_key is not None:
            keys.append(self.requested_intervals_key)
        return [], keys

    def outputs(self) -> tuple[list[str], list[str]]:
        return [], [self.audio_member_key, self.waveform_key, self.sample_rate_key, self.verification_window_key]

    def describe(self) -> StageContract:
        return StageContract(
            reads=IOSpec(data_keys=self.inputs()[1], accepts=["waveform"]),
            writes=IOSpec(data_keys=self.outputs()[1], produces=["tensor"]),
            cardinality="1:N fan-out",
            preserves_upstream_keys=False,
            gates=Gates(per_row_independent=True),
        )

    def _crops(
        self, task: AudioTask, gaps: list[tuple[int, int]], ref: AudioMemberReference, identity: str
    ) -> Iterator[tuple[int, int]]:
        minimum = math.ceil(self.min_seconds * ref.sample_rate)
        maximum = math.floor(self.max_seconds * ref.sample_rate)
        if minimum > maximum:
            msg = "No native sample length lies in the requested duration range"
            raise ValueError(msg)
        if self.requested_intervals_key is not None:
            last_stop = 0
            for start, stop in sorted(task.data[self.requested_intervals_key]):
                if type(start) is not int or type(stop) is not int or not last_stop <= start < stop <= ref.num_frames:
                    msg = "Requested intervals must be nonoverlapping native frame coordinates"
                    raise ValueError(msg)
                last_stop = stop
                if minimum <= stop - start <= maximum and any(a <= start and stop <= b for a, b in gaps):
                    yield start, stop
            return
        rng = random.Random(f"{self.seed}:{identity}")  # noqa: S311
        for gap_start, stop in gaps:
            start = gap_start
            while stop - start >= minimum:
                limit = min(maximum, stop - start)
                count = min(limit, max(minimum, round(math.exp(rng.uniform(math.log(minimum), math.log(limit))))))
                yield start, start + count
                start += count

    def process(self, task: AudioTask) -> list[AudioTask]:
        ref = AudioMemberReference(**task.data[self.audio_member_key])
        samples = np.asarray(task.data[self.waveform_key])
        if (
            samples.shape != (ref.channels, ref.num_frames)
            or task.data[self.sample_rate_key] != ref.sample_rate
            or samples.dtype != np.float32
            or not np.isfinite(samples).all()
        ):
            msg = "Verification received a different waveform from the referenced native recording"
            raise ValueError(msg)
        digest = hashlib.sha256(f"{ref.sample_rate}:{ref.channels}:".encode())
        digest.update(np.ascontiguousarray(samples, dtype="<f4").data)
        identity = digest.hexdigest()
        gaps = list(
            native_gaps(
                ref.num_frames,
                ref.channels,
                [task.data[self.vad_channel_intervals_key], task.data[self.diar_channel_intervals_key]],
                math.ceil(self.guard_seconds * ref.sample_rate),
            )
        )
        memberships = defaultdict(list)
        for start, stop in self._crops(task, gaps, ref, identity):
            for view, left, right in crop_windows(
                start, stop, ref.sample_rate, self.window_seconds, self.stride_seconds, recording_frames=ref.num_frames
            ):
                memberships[left, right].append((start, stop, view))
        children = []
        for (left, right), crops in memberships.items():
            for ch in range(ref.channels):
                evidence = {
                    "source": identity,
                    "policy": self.policy_id,
                    "crops": crops,
                    "left": left,
                    "right": right,
                    "channel": ch,
                }
                children.append(
                    AudioTask(
                        _metadata=dict(task._metadata),
                        _stage_perf=list(task._stage_perf),
                        dataset_name=task.dataset_name,
                        data={
                            self.verification_window_key: evidence,
                            self.audio_member_key: task.data[self.audio_member_key],
                            self.sample_rate_key: ref.sample_rate,
                            self.waveform_key: samples[ch, left:right].copy(),
                        },
                    )
                )
        return children
