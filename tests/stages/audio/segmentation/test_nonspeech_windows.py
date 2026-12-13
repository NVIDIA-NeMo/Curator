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

import itertools

import numpy as np
import pytest

from nemo_curator.stages.audio._agent._conformance import assert_agent_ready
from nemo_curator.stages.audio.segmentation.nonspeech_windows import NonspeechWindowsStage
from nemo_curator.tasks import AudioTask


def _fixture() -> AudioTask:
    ref = {
        "shard": "example.tar",
        "member": "sound.wav",
        "start_byte": 0,
        "end_byte": 512,
        "channels": 2,
        "sample_rate": 10,
        "num_frames": 100,
    }
    return AudioTask(
        data={
            "audio_member": ref,
            "waveform": np.full((2, 100), 0.25, dtype=np.float32),
            "sample_rate": 10,
            "vad_by_channel": [[], [[22, 27]]],
            "diar_by_channel": [[], []],
            "requests": [[1, 16], [20, 30], [33, 99]],
        }
    )


def test_replay_guards_right_channel_and_keeps_verified_waveform_geometry() -> None:
    stage = NonspeechWindowsStage(
        policy_id="a" * 64, requested_intervals_key="requests", window_seconds=3, stride_seconds=2
    )
    assert_agent_ready(stage, fixture_factory=_fixture, expected_cardinality="1:N fan-out")
    tasks = stage.process(_fixture())
    evidence = [t.data["verification_window"] for t in tasks]
    assert {(a, b) for e in evidence for a, b, _ in e["crops"]} == {(1, 16), (33, 99)}
    assert {(v, e["channel"]) for e in evidence for _, _, v in e["crops"]} == {
        (p, ch) for p in range(3) for ch in range(2)
    }
    for t, e in zip(tasks, evidence, strict=True):
        assert t.data["waveform"].shape == (e["right"] - e["left"],)
        assert e["policy"] == "a" * 64


def test_discovery_is_repeatable_and_crops_do_not_overlap() -> None:
    stage = NonspeechWindowsStage(policy_id="b" * 64, max_seconds=3)

    def coordinates() -> list[tuple[int, int]]:
        return sorted(
            {(a, b) for t in stage.process(_fixture()) for a, b, _ in t.data["verification_window"]["crops"]}
        )

    cuts = coordinates()
    assert cuts
    assert cuts == coordinates()
    assert all(0.5 <= (b - a) / 10 <= 3 and (b <= 19 or a >= 30) for a, b in cuts)
    assert all(b <= c for (_, b), (c, _) in itertools.pairwise(cuts))


def test_detector_columns_cannot_alias() -> None:
    with pytest.raises(ValueError, match="distinct"):
        NonspeechWindowsStage(policy_id="c" * 64, vad_channel_intervals_key="diar_by_channel")


def test_dense_short_crops_share_physical_context_inference() -> None:
    task = _fixture()
    task.data.update(vad_by_channel=[[], []], requests=[[i, i + 5] for i in range(0, 100, 5)])
    output = NonspeechWindowsStage(policy_id="a" * 64, requested_intervals_key="requests").process(task)
    assert len(output) == 42  # 20 short windows and one whole source, on two channels.
    full = [t.data["verification_window"] for t in output if t.data["waveform"].size == 100]
    assert all(len(e["crops"]) == 20 for e in full)


@pytest.mark.parametrize("requests", [[[10, 22], [20, 28]], [[-1, 10]], [[1, 101]], [[1.5, 10]]])
def test_replay_rejects_invalid_native_frame_coordinates(requests: list) -> None:
    task = _fixture()
    task.data["requests"] = requests
    stage = NonspeechWindowsStage(policy_id="a" * 64, requested_intervals_key="requests")
    with pytest.raises(ValueError, match="nonoverlapping native frame coordinates"):
        stage.process(task)


def test_changed_native_waveform_geometry_prevents_verification() -> None:
    task = _fixture()
    task.data["waveform"] = task.data["waveform"][:, :-1]
    stage = NonspeechWindowsStage(policy_id="a" * 64)
    with pytest.raises(ValueError, match="different waveform"):
        stage.process(task)
