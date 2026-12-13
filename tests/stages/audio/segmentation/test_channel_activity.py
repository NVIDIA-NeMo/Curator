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

import numpy as np
import pytest

from nemo_curator.models.audio.speaker_diarization.base import DiarizationResult
from nemo_curator.models.audio.vad.base import VADResult, VADSegment
from nemo_curator.stages.audio._agent._conformance import assert_agent_ready
from nemo_curator.stages.audio.segmentation.channel_activity import ChannelSpeechActivityStage
from nemo_curator.tasks import AudioTask


class ThresholdAdapter:
    def detect_batch(self, items: list[dict]) -> list[VADResult]:
        results = []
        for item in items:
            active = np.flatnonzero(item["waveform"] > 0)
            results.append(
                VADResult(
                    [VADSegment(active[0] / item["sample_rate"], (active[-1] + 1) / item["sample_rate"])]
                    if active.size
                    else []
                )
            )
        return results


def test_native_channel_two_speech_activity() -> None:
    stage = ChannelSpeechActivityStage(adapter_target="test", detector="vad", window_seconds=2, stride_seconds=1)
    stage._adapter = ThresholdAdapter()

    def fixture() -> AudioTask:
        wav = np.zeros((2, 60), dtype="float32")
        wav[1, 19:22] = 1
        return AudioTask(data={"waveform": wav, "sample_rate": 10})

    assert_agent_ready(stage, fixture_factory=fixture)
    spans = stage.process(fixture()).data["speech_by_channel"]
    assert not spans[0]
    assert {n for a, b in spans[1] for n in range(a, b)} == {19, 20, 21}


@pytest.mark.parametrize("outcome", [VADResult([], error="model failed"), VADResult([VADSegment(0, float("nan"))])])
def test_failed_detector_cannot_certify_a_channel(outcome: VADResult) -> None:
    class FailedAdapter:
        def detect_batch(self, items: list[dict]) -> list[VADResult]:
            return [outcome] * len(items)

    stage = ChannelSpeechActivityStage(adapter_target="test", detector="vad")
    stage._adapter = FailedAdapter()
    with pytest.raises(ValueError, match=r"Unsuccessful|invalid interval"):
        stage.process(AudioTask(data={"waveform": np.zeros((1, 32), dtype="float32"), "sample_rate": 16_000}))


def test_resampled_eof_is_clamped_to_native_sample_count() -> None:
    class EOFAdapter:
        def detect_batch(self, _items: list[dict]) -> list[VADResult]:
            return [VADResult([VADSegment(0, 17 / 16000)])]

    stage = ChannelSpeechActivityStage(adapter_target="test", detector="vad")
    stage._adapter = EOFAdapter()
    task = AudioTask(data={"waveform": np.ones((1, 45), dtype="float32"), "sample_rate": 44100})
    assert stage.process(task).data["speech_by_channel"] == [[(0, 45)]]


def test_diarization_uses_model_rate_but_returns_native_coordinates() -> None:
    class Diarizer:
        sample_rate = 16000

        def diarize_batch(self, items: list[dict]) -> list[DiarizationResult]:
            assert [i["sample_rate"] for i in items] == [16000]
            assert items[0]["waveform"].shape == (16000,)
            return [DiarizationResult([{"start": 0.25, "end": 0.75, "speaker": "speaker0"}])]

    stage = ChannelSpeechActivityStage(adapter_target="test", detector="diarization")
    stage._adapter = Diarizer()
    task = AudioTask(data={"waveform": np.zeros((1, 44100), dtype="float32"), "sample_rate": 44100})
    assert stage.process(task).data["speech_by_channel"] == [[(11025, 33075)]]


@pytest.mark.parametrize(
    "target",
    [
        "nemo_curator.models.audio.speaker_diarization.NeMoSortformerAdapter",
        "nemo_curator.models.audio.speaker_diarization.sortformer.NeMoSortformerAdapter",
    ],
)
def test_strict_sortformer_on_public_and_module_targets(target: str) -> None:
    stage = ChannelSpeechActivityStage(
        adapter_target=target, detector="diarization", adapter_kwargs={"model_id": "test"}
    )
    assert stage._create_adapter().reject_malformed_segments


@pytest.mark.parametrize("result", [VADResult({}), DiarizationResult("")])
def test_malformed_empty_segments_rejected(result: VADResult | DiarizationResult) -> None:
    stage = ChannelSpeechActivityStage(adapter_target="test", detector="vad")
    with pytest.raises(TypeError, match="malformed segment list"):
        stage._intervals(result)
