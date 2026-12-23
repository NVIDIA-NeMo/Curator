# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise manifest references through Chatterbox generation and cache I/O."""

import json
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf
import torch

from nemo_curator.models.audio.chatterbox_tts import ChatterboxTTSAdapter
from nemo_curator.stages.audio.tts import TextToSpeechStage
from nemo_curator.tasks import AudioTask


@pytest.fixture
def stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TextToSpeechStage]:
    monkeypatch.chdir(tmp_path)
    tts = TextToSpeechStage(
        output_audio_dir="tts",
        reference_audio_key="reference_audio",
        min_reference_duration=5,
        exaggeration=[0.5, 1.0],
        adapter_kwargs={"device": "cpu"},
    )
    model = Mock(sr=24000)
    model.generate.return_value = torch.sin(torch.arange(24000).reshape(1, -1) * 0.1) * 0.2
    monkeypatch.setattr(
        ChatterboxTTSAdapter, "load_model", lambda adapter, **_kwargs: setattr(adapter, "model", model)
    )
    tts.setup()
    try:
        yield tts
    finally:
        tts.teardown()


def job(tmp_path: Path, utterance: str = "first") -> AudioTask:
    reference = tmp_path / "reference.wav"
    if not reference.exists():
        sf.write(reference, np.zeros(16000 * 5), 16000)
    return AudioTask(
        data={
            "utterance_id": utterance,
            "speaker": "voice",
            "text": "Hello world",
            "reference_audio": str(reference),
            "chapter_id": "chapter",
            "source_duration": 12,
            "audio_filepath": "/original/source.wav",
            "duration": 12,
        }
    )


def test_preassigned_reference_and_verified_cache_preserve_provenance(stage: TextToSpeechStage, tmp_path: Path):
    result = stage.process_batch([job(tmp_path)])[0]
    assert Path(result.data["audio_filepath"]).is_absolute()
    assert result.data["duration"] == 1
    assert result.data["source_duration"] == 12
    assert result.data["utterance"] == result.data["text"]
    assert result.data["chapter_id"] == "chapter"
    assert result.data["reference_audio"] == str(tmp_path / "reference.wav")
    assert "conversation_id" not in result.data
    kwargs = stage._adapter.model.generate.call_args.kwargs
    assert kwargs["audio_prompt_path"] == str(tmp_path / "reference.wav")
    assert 0.5 <= kwargs["exaggeration"] <= 1.0
    assert "language_id" not in kwargs
    waveform, sample_rate = sf.read(result.data["audio_filepath"])
    assert sample_rate == 24000
    assert 20 * np.log10(np.sqrt(np.mean(waveform**2))) == pytest.approx(-20, abs=0.01)
    cached = stage.process_batch([job(tmp_path)])[0]
    assert stage._adapter.model.generate.call_count == 1
    assert cached.data["audio_filepath"] == result.data["audio_filepath"]
    sf.write(tmp_path / "reference.wav", np.ones(16000 * 5) * 0.01, 16000)
    changed = stage.process_batch([job(tmp_path)])[0]
    assert stage._adapter.model.generate.call_count == 2
    assert changed.data["audio_filepath"] != result.data["audio_filepath"]


def test_each_utterance_gets_its_own_stable_exaggeration(stage: TextToSpeechStage, tmp_path: Path):
    stage.process_batch([job(tmp_path, "first"), job(tmp_path, "second")])
    draws = [call.kwargs["exaggeration"] for call in stage._adapter.model.generate.call_args_list]
    assert draws[0] != draws[1]
    assert draws == [stage._get_exaggeration("first"), stage._get_exaggeration("second")]


def test_failed_generation_cannot_return_original_audio_or_silence(stage: TextToSpeechStage, tmp_path: Path):
    stage._adapter.model.generate.side_effect = RuntimeError("synthesis failed")
    task = job(tmp_path)
    with pytest.raises(RuntimeError, match="TTS failed"):
        stage.process_batch([task])
    assert "audio_filepath" not in task.data
    assert not list((tmp_path / "tts").glob("*.wav"))


def test_manifest_drop_keeps_batch_positions_and_only_emits_synthesized_audio(
    stage: TextToSpeechStage, tmp_path: Path
):
    stage.drop_unsynthesized = True
    valid, missing_prompt, failed = (job(tmp_path, name) for name in ("valid", "missing", "failed"))
    missing_prompt.data.pop("reference_audio")
    stage._adapter.model.generate.side_effect = [
        stage._adapter.model.generate.return_value,
        RuntimeError("synthesis failed"),
    ]

    assert stage.process_batch([missing_prompt, valid, failed]) == [None, valid, None]
    assert Path(valid.data["audio_filepath"]).is_file()
    assert "audio_filepath" not in failed.data
    assert len(list((tmp_path / "tts").glob("*.wav"))) == 1


def test_short_reference_is_rejected_before_generation(stage: TextToSpeechStage, tmp_path: Path):
    task = job(tmp_path)
    sf.write(tmp_path / "reference.wav", np.zeros(16000 * 4), 16000)
    with pytest.raises(ValueError, match="shorter than"):
        stage.process_batch([task])
    stage._adapter.model.generate.assert_not_called()


def test_empty_synthesis_is_not_published(stage: TextToSpeechStage, tmp_path: Path):
    stage._adapter.model.generate.return_value = torch.empty(1, 0)
    with pytest.raises(RuntimeError, match="TTS failed"):
        stage.process_batch([job(tmp_path)])
    assert not list((tmp_path / "tts").glob("*.wav"))


def test_manifest_keys_can_be_remapped_through_synthesis(stage: TextToSpeechStage, tmp_path: Path):
    prompt = Path(job(tmp_path).data["reference_audio"])
    remapped = TextToSpeechStage(
        output_audio_dir=stage.output_audio_dir,
        reference_audio_key="prompt",
        utterance_id_key="clip_id",
        speaker_key="narrator",
        text_key="script",
        utterance_key="spoken",
        audio_filepath_key="wav",
        duration_key="seconds",
        reference_voice_key="voice_id",
        waveform_key="samples",
        sample_rate_key="rate",
        adapter_kwargs={"device": "cpu"},
    )
    remapped._adapter = stage._adapter
    assert remapped.inputs() == ([], ["clip_id", "narrator", "script", "prompt"])
    assert remapped.outputs() == ([], ["wav", "seconds", "voice_id", "spoken"])
    contract = remapped.describe()
    assert contract.reads.data_keys == remapped.inputs()[1]
    assert contract.reads_one_of == []
    assert contract.writes.data_keys == remapped.outputs()[1]
    assert contract.removes_keys == ["samples", "rate"]
    assert contract.error_policy == "fail"
    data = {
        "clip_id": "sample_01",
        "narrator": "voice_01",
        "script": "New transcript",
        "prompt": prompt.name,
        "samples": [0],
        "rate": 16000,
        "audio_filepath": "original.wav",
        "duration": 8,
    }
    result = remapped.process_batch([AudioTask(data=data)])[0].data
    kwargs = remapped._adapter.model.generate.call_args.kwargs
    assert kwargs["audio_prompt_path"] == str(prompt)
    assert result["spoken"] == result["script"] == "New transcript"
    assert result["voice_id"] == result["narrator"] == "voice_01"
    assert Path(result["wav"]).is_file()
    assert result["seconds"] == 1
    assert result["audio_filepath"] == "original.wav"
    assert result["duration"] == 8
    assert "samples" not in result
    assert "rate" not in result
    sidecar = json.loads(Path(result["wav"]).with_suffix(".json").read_text())
    assert sidecar["conversation_id"] == "sample_01"
    assert sidecar["text"] == "New transcript"

    invalid = AudioTask(data={key: value for key, value in data.items() if key != "clip_id"})
    with pytest.raises(ValueError, match="clip_id"):
        remapped.process_batch([invalid])
