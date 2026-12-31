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

"""Credentials passed to audio stages must not reach the logged stage repr."""

from collections.abc import Callable

import pytest

from nemo_curator.stages.audio.alm.pretrain.planning import SnippetRepetitionFilterStage
from nemo_curator.stages.audio.filtering.band import BandFilterStage
from nemo_curator.stages.audio.filtering.sigmos import MOSDimensionsFilterStage
from nemo_curator.stages.audio.filtering.utmos import MOSFilterStage
from nemo_curator.stages.audio.inference.asr.stage import ASRStage
from nemo_curator.stages.audio.inference.lid.stage import AudioLIDInferenceStage
from nemo_curator.stages.audio.inference.sed.stage import SEDInferenceStage
from nemo_curator.stages.audio.inference.speaker_diarization.stage import InferenceDiarizationStage
from nemo_curator.stages.audio.metrics.squim import SpeechQualityMetricsStage
from nemo_curator.stages.audio.segmentation.speaker_separation import SpeakerSeparationStage
from nemo_curator.stages.audio.segmentation.vad_segmentation import VADSegmentationStage
from nemo_curator.stages.audio.tagging.split import SplitASRAlignJoinStage
from nemo_curator.stages.audio.tts.chatterbox_tts import TextToSpeechStage
from nemo_curator.stages.base import ProcessingStage

_SECRET = "hf_secret"  # noqa: S105  # pragma: allowlist secret
_KWARGS = {"hf_token": _SECRET}

_STAGES: dict[str, Callable[[], ProcessingStage]] = {
    "asr": lambda: ASRStage(
        adapter_target="nemo_curator.models.audio.asr.nemo_asr.NeMoASRAdapter",
        model_id="m",
        max_audio_sec_per_actor=2400.0,
        adapter_kwargs=_KWARGS,
    ),
    "lid": lambda: AudioLIDInferenceStage(
        adapter_target="nemo_curator.models.audio.lid.whisper.WhisperLIDAdapter",
        model_id="m",
        tag="t",
        sample_rate=16_000,
        adapter_kwargs=_KWARGS,
    ),
    "sed": lambda: SEDInferenceStage(
        adapter_target="nemo_curator.models.audio.sed.panns.PANNsSEDAdapter", adapter_kwargs=_KWARGS
    ),
    "diarization": lambda: InferenceDiarizationStage(adapter_kwargs=_KWARGS),
    "vad": lambda: VADSegmentationStage(adapter_kwargs=_KWARGS),
    "split_asr_align_join": lambda: SplitASRAlignJoinStage(adapter_kwargs=_KWARGS),
    "snippet_repetition_filter": lambda: SnippetRepetitionFilterStage(tokenizer_path="tokenizer", hf_token=_SECRET),
    "utmos": lambda: MOSFilterStage(adapter_kwargs=_KWARGS),
    "sigmos": lambda: MOSDimensionsFilterStage(adapter_kwargs=_KWARGS),
    "band": lambda: BandFilterStage(adapter_kwargs=_KWARGS),
    "squim": lambda: SpeechQualityMetricsStage(adapter_kwargs=_KWARGS),
    "speaker_separation": lambda: SpeakerSeparationStage(adapter_kwargs=_KWARGS),
    "tts": lambda: TextToSpeechStage(output_audio_dir="out", reference_voices_dataset="refs", adapter_kwargs=_KWARGS),
}


@pytest.mark.parametrize("make_stage", list(_STAGES.values()), ids=list(_STAGES))
def test_credentials_stay_out_of_the_logged_stage_repr(make_stage: Callable[[], ProcessingStage]) -> None:
    stage = make_stage()

    assert _SECRET not in repr(stage)
    assert _SECRET not in str(stage)
