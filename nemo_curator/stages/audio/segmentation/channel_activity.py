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

"""Collect speech evidence independently on each original channel."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import islice
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from nemo_curator.models.audio.speaker_diarization.base import DiarizationResult
from nemo_curator.models.audio.vad.base import VADResult
from nemo_curator.stages.audio._agent._agent_ready import AgentReady, Gates, IOSpec, StageContract
from nemo_curator.stages.audio.inference.base import AdapterInferenceStage
from nemo_curator.stages.audio.segmentation.nonspeech import verification_windows
from nemo_curator.stages.resources import Resources

if TYPE_CHECKING:
    from nemo_curator.models.audio.speaker_diarization.base import DiarizationAdapter
    from nemo_curator.models.audio.vad.base import VADAdapter
    from nemo_curator.tasks import AudioTask


_CHANNEL_FIRST_NDIM = 2


def _model_item(samples: np.ndarray, rate: int, model_rate: int) -> dict:
    if rate != model_rate:
        from scipy.signal import resample_poly

        divisor = math.gcd(rate, model_rate)
        samples = resample_poly(samples, model_rate // divisor, rate // divisor)
    return {"waveform": np.ascontiguousarray(samples), "sample_rate": model_rate}


@dataclass
class ChannelSpeechActivityStage(AgentReady, AdapterInferenceStage):
    """Run a VAD or diarization adapter on bounded windows of each native channel.

    The output has one list per channel. Each pair is a half-open speech interval
    in native frames, relative to the waveform supplied to this stage. An empty channel is emitted
    only after every planned window for that channel completed successfully.
    """

    adapter_target: str
    detector: Literal["vad", "diarization"]
    adapter_kwargs: dict[str, Any] = field(default_factory=dict)
    waveform_key: str = "waveform"
    sample_rate_key: str = "sample_rate"
    channel_intervals_key: str = "speech_by_channel"
    window_seconds: float = 30
    stride_seconds: float = 25
    inference_batch_size: int = 8
    prefetch_fail_on_error: bool = True
    resources: Resources = field(default_factory=lambda: Resources(gpus=1))
    name: str = "channel_speech_activity"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.detector not in ("vad", "diarization") or self.inference_batch_size < 1:
            msg = "Expected vad or diarization and a positive inference batch size"
            raise ValueError(msg)
        if not (0 < self.stride_seconds <= self.window_seconds and math.isfinite(self.window_seconds)):
            msg = "Expected finite window and stride durations with 0 < stride <= window"
            raise ValueError(msg)
        keys = (self.channel_intervals_key, self.waveform_key, self.sample_rate_key)
        if not all(keys) or len(set(keys)) != len(keys):
            msg = "Intervals, waveform and sample rate keys must be nonempty and distinct"
            raise ValueError(msg)

    def _create_adapter(self) -> VADAdapter | DiarizationAdapter:
        adapter = self._adapter_class()
        kwargs = self.adapter_kwargs
        if self.detector == "diarization":
            from nemo_curator.models.audio.speaker_diarization.sortformer import NeMoSortformerAdapter

            if issubclass(adapter, NeMoSortformerAdapter):
                kwargs = {**kwargs, "reject_malformed_segments": True}
        return adapter(**kwargs)

    def outputs(self) -> tuple[list[str], list[str]]:
        return [], [self.channel_intervals_key]

    def describe(self) -> StageContract:
        return StageContract(
            reads=IOSpec(data_keys=self.inputs()[1], accepts=["waveform"]),
            writes=IOSpec(data_keys=[self.channel_intervals_key]),
            cardinality="1:1",
            gates=Gates(
                requires_gpu=self.resources.requires_gpu, requires_internet_first_run=True, per_row_independent=True
            ),
        )

    def process(self, task: AudioTask) -> AudioTask:
        samples = np.asarray(task.data[self.waveform_key])
        if samples.ndim == 1:
            samples = samples[None, :]
        rate = task.data[self.sample_rate_key]
        if (
            samples.ndim != _CHANNEL_FIRST_NDIM
            or min(samples.shape) == 0
            or not np.isfinite(samples).all()
            or type(rate) is not int
            or rate <= 0
        ):
            msg = "Expected finite, nonempty channel-first native audio and a positive integer sample rate"
            raise ValueError(msg)
        if self._adapter is None:
            msg = "Speech activity adapter has not been loaded"
            raise RuntimeError(msg)
        inference_rate = self._adapter.sample_rate if self.detector == "diarization" else rate
        if type(inference_rate) is not int or inference_rate <= 0:
            msg = "Invalid adapter sample rate"
            raise ValueError(msg)
        channels, frames = samples.shape
        spans = [[] for _ in range(channels)]
        windows = verification_windows(
            0, frames, window_frames=round(self.window_seconds * rate), stride_frames=round(self.stride_seconds * rate)
        )
        coordinates = ((channel, start, stop) for start, stop in windows for channel in range(channels))
        while group := tuple(islice(coordinates, self.inference_batch_size)):
            items = [_model_item(samples[ch, start:stop], rate, inference_rate) for ch, start, stop in group]
            results = (
                self._adapter.detect_batch(items) if self.detector == "vad" else self._adapter.diarize_batch(items)
            )
            for (ch, start, stop), result in zip(group, results, strict=True):
                for low, high in self._intervals(result):
                    duration = (stop - start) / rate
                    # A resampled 16 kHz EOF may lie less than one model sample beyond native EOF.
                    if not (
                        0 <= low < min(high, duration)
                        and high <= duration + 1 / (inference_rate if self.detector == "diarization" else 16_000)
                    ):
                        msg = f"Speech detector returned an invalid interval: {(low, high)}"
                        raise ValueError(msg)
                    spans[ch].append((start + math.floor(low * rate), min(stop, start + math.ceil(high * rate))))
        task.data[self.channel_intervals_key] = spans
        return task

    def _intervals(self, result: VADResult | DiarizationResult) -> list[tuple[float, float]]:
        if not isinstance(result, (VADResult, DiarizationResult)) or not isinstance(result.segments, list):
            msg = "Speech detector returned a malformed segment list"
            raise TypeError(msg)
        if self.detector == "vad" and isinstance(result, VADResult) and result.error is None:
            return [(s.start, s.end) for s in result.segments]
        if self.detector == "diarization" and isinstance(result, DiarizationResult):
            return [(s["start"], s["end"]) for s in result.segments]
        msg = f"Unsuccessful or unexpected {self.detector} result"
        raise ValueError(msg)
