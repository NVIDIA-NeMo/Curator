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

import io
import tarfile
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from nemo_curator.stages.audio._agent._conformance import assert_agent_ready
from nemo_curator.stages.audio.io.webdataset_reference import AudioMemberReference, WebDatasetAudioReferenceStage
from nemo_curator.tasks import AudioTask


@pytest.fixture
def stereo_member(tmp_path: Path) -> AudioMemberReference:
    shard = tmp_path / "input.tar"
    name = ("long-name/" * 16) + "stereo + #?%.wav"
    with tarfile.open(shard, "w") as tar:
        tar.addfile(tarfile.TarInfo("leading.json"))
        start = tar.offset
        wav = io.BytesIO()
        sf.write(wav, np.array([[0.25, -0.25], [0.5, -0.5]]), 48_000, format="WAV")
        member = tarfile.TarInfo(name)
        member.size = len(wav.getvalue())
        tar.addfile(member, io.BytesIO(wav.getvalue()))
        end = tar.offset
    return AudioMemberReference(str(shard), name, start, end, 48_000, 2, 2)


def test_indexed_stereo_is_never_downmixed(stereo_member: AudioMemberReference) -> None:
    stage = WebDatasetAudioReferenceStage(audio_member_key="ref", waveform_key="pcm", sample_rate_key="hz")

    def fixture() -> AudioTask:
        return AudioTask(data={"ref": asdict(stereo_member)})

    assert_agent_ready(stage, fixture_factory=fixture)
    result = stage.process(fixture())
    np.testing.assert_array_equal(result.data["pcm"], [[0.25, 0.5], [-0.25, -0.5]])
    assert result.data["hz"] == 48_000
    assert result.data["ref"] == asdict(stereo_member)
    assert "%23%3F%25.wav" in stereo_member.shar_pointer()


@pytest.mark.parametrize("change", [{"member": "wrong.wav"}, {"num_frames": 1}, {"sample_rate": 16_000}])
def test_wrong_index_or_geometry_fails(stereo_member: AudioMemberReference, change: dict) -> None:
    with pytest.raises(ValueError, match=r"tar member|geometry"):
        replace(stereo_member, **change).decode()


def test_range_spilling_into_next_member_is_rejected(stereo_member: AudioMemberReference) -> None:
    with pytest.raises(ValueError, match="exactly one"):
        replace(stereo_member, end_byte=stereo_member.end_byte + 512).decode()
