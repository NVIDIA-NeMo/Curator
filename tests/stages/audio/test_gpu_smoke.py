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

"""Real-model GPU smoke tests for audio stages whose unit tests only use mocks.

Each test loads the default model on one GPU, runs one clip through the stage
lifecycle, and checks that the stage wrote its output. They download weights on
first run.
"""

import os
from pathlib import Path

import pytest
import soundfile as sf
from huggingface_hub.errors import GatedRepoError

from nemo_curator.models.audio.indic_conformer_hybrid import INDIC_CONFORMER_HYBRID_LANGS
from nemo_curator.stages.audio.filtering import BandFilterStage, MOSDimensionsFilterStage, MOSFilterStage
from nemo_curator.stages.audio.inference.asr.stage import ASRStage
from nemo_curator.stages.audio.inference.lid.stage import AudioLIDInferenceStage
from nemo_curator.stages.audio.inference.sed.stage import SEDInferenceStage
from nemo_curator.stages.audio.inference.speaker_diarization.stage import InferenceDiarizationStage
from nemo_curator.stages.audio.preprocessing.indic_asr import PrepareIndicASRInputStage
from nemo_curator.stages.audio.segmentation import SpeakerSeparationStage
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.tasks import AudioTask

pytestmark = pytest.mark.gpu


def _run(stage: ProcessingStage, task: AudioTask) -> list[AudioTask]:
    try:
        stage.setup_on_node()
        stage.setup()
        out = stage.process_batch([task])
        return [t for item in out for t in (item if isinstance(item, list) else [item])]
    finally:
        stage.teardown()  # frees the model before the next test in this process


@pytest.mark.parametrize(
    ("stage_cls", "key"),
    [(BandFilterStage, "band_prediction"), (MOSDimensionsFilterStage, "sigmos_ovrl"), (MOSFilterStage, "utmos_mos")],
    ids=["band", "sigmos", "utmos"],
)
def test_quality_filters_annotate(stage_cls: type[ProcessingStage], key: str, wav_filepath: Path) -> None:
    (out,) = _run(stage_cls(action="annotate"), AudioTask(data={"audio_filepath": str(wav_filepath)}))
    assert key in out.data


def test_sortformer_diarizes(wav_filepath: Path) -> None:
    (out,) = _run(InferenceDiarizationStage(), AudioTask(data={"audio_filepath": str(wav_filepath)}))
    assert out.data["diar_segments"]
    assert out.data["num_speakers"] >= 1


def test_speechbrain_lid(wav_filepath: Path) -> None:
    stage = AudioLIDInferenceStage(
        adapter_target="nemo_curator.models.audio.lid.speechbrain.SpeechBrainLIDAdapter",
        model_id="SpeechBrainLangID",
        tag="primary",
    )
    (out,) = _run(stage, AudioTask(data={"audio_filepath": str(wav_filepath)}))
    assert out.data["lid"]["SpeechBrainLangID"]["language"]


def test_panns_sed(wav_filepath: Path, tmp_path: Path) -> None:
    stage = SEDInferenceStage(
        adapter_target="nemo_curator.models.audio.sed.panns.PANNsSEDAdapter", output_dir=str(tmp_path)
    )
    (out,) = _run(stage, AudioTask(data={"audio_filepath": str(wav_filepath)}))
    assert out.data["sed_valid_frames"] > 0


def test_speaker_separation(wav_filepath: Path) -> None:
    out = _run(SpeakerSeparationStage(), AudioTask(data={"audio_filepath": str(wav_filepath)}))
    assert out
    assert all("speaker_id" in t.data for t in out)


# ``ASRStage`` settings for the in-memory rows ``PrepareIndicASRInputStage`` writes.
_INDIC_ASR = {
    "input_residency": "waveform",
    "audio_filepath_key": "",
    "pred_text_key": "asr_prediction",
    "language_key": "asr_language",
    "fail_on_audio_error": True,
    "max_audio_sec_per_actor": 2400.0,
}


def _hindi_task(wav_filepath: Path) -> AudioTask:
    info = sf.info(str(wav_filepath))
    task = AudioTask(
        data={
            "audio_filepath": str(wav_filepath),
            "audio_item_id": "clip",
            "duration": info.frames / info.samplerate,
            "source_lang": "hi",
            "text": "reference",
        }
    )
    return PrepareIndicASRInputStage().process(task)


def test_indic_conformer_hybrid(wav_filepath: Path) -> None:
    stage = ASRStage(
        adapter_target="nemo_curator.models.audio.indic_conformer_hybrid.IndicConformerHybridASR",
        model_id="ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large",
        name="IndicConformerHybrid_inference",
        adapter_kwargs={"decode_mode": "rnnt", "rnnt_precision": "fp32", "empty_audio_marks_skip": False},
        supported_language_codes=sorted(INDIC_CONFORMER_HYBRID_LANGS),
        missing_language_is_unsupported=True,
        unsupported_language_marks_skip=False,
        batch_size=128,
        **_INDIC_ASR,
    )
    try:
        (out,) = _run(stage, _hindi_task(wav_filepath))
    except RuntimeError as exc:
        if isinstance(exc.__cause__, GatedRepoError):
            pytest.skip("the default IndicConformer model is gated and this Hugging Face token has no access to it")
        raise
    assert out.data["asr_prediction"].strip()
    assert not out.data.get("_skipme")


@pytest.mark.skipif(
    not os.environ.get("INDIC_TRANSCRIBE_ENGINE_DIR"), reason="needs an Indic Transcribe TensorRT-LLM engine"
)
def test_indic_transcribe(wav_filepath: Path) -> None:
    stage = ASRStage(
        adapter_target="nemo_curator.models.audio.asr.indic_transcribe.IndicTranscribeTRTLLMASR",
        model_id=os.environ["INDIC_TRANSCRIBE_ENGINE_DIR"],
        name="IndicTranscribe_inference",
        unsupported_language_skip_reason="lang_not_supported:{stage_name}",
        preserve_existing_skip=True,
        batch_size=64,
        **_INDIC_ASR,
    )
    (out,) = _run(stage, _hindi_task(wav_filepath))
    assert out.data["asr_prediction"].strip()
    assert not out.data.get("_skipme")
