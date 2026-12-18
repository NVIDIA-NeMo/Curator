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

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf
import torch
from transformers import BatchFeature

from nemo_curator.models.audio.vad.nemotron_diarization import NemotronDiarizationVAD


def test_sustained_speech_and_masked_padding():
    detector = NemotronDiarizationVAD()
    scores = np.array([0.1, 0.9, 0.9, 0.8, 0.1, 0.9, 1.0, 1.0])
    mask = np.array([True] * 6 + [False, False])
    result = detector._segments(scores, mask, 1.5)
    assert [(s.start, s.end) for s in result.segments] == [(0.25, 1.0), (1.25, 1.5)]


@pytest.mark.parametrize("scores", [np.array([np.nan]), np.array([])])
def test_unusable_posteriors_raise(scores: np.ndarray):
    with pytest.raises(ValueError, match="valid finite frame"):
        NemotronDiarizationVAD()._segments(scores, np.ones(scores.shape, dtype=bool), 1.0)


def test_detect_batch_replays_pinned_mixed_length_outputs():
    # Captured with the recipe's pinned Nemotron revision on the first 1.5 s and 4 s
    # of Curator's audio_1_5s fixture. Logits retain all eight speaker channels.
    fixtures = Path(__file__).resolve().parents[3] / "fixtures" / "audio"
    waveform, rate = sf.read(fixtures / "qwen_omni" / "audio_1_5s_16khz_mono.wav", dtype="float32")
    waves = [waveform[:24000], waveform[:64000]]
    with np.load(fixtures / "nemotron_diarization" / "mixed_length_batch.npz", allow_pickle=False) as saved:
        mask = torch.from_numpy(saved["attention_mask"])
        logits = torch.from_numpy(saved["logits"])
    assert mask.sum(dim=1).tolist() == [150, 400]
    inputs = BatchFeature({"attention_mask": mask})
    adapter = NemotronDiarizationVAD()
    adapter._processor = Mock(return_value=inputs)
    adapter._model = Mock(device="cpu", dtype=torch.float32, return_value=SimpleNamespace(logits=logits))

    results = adapter.detect_batch([{"waveform": wave, "sample_rate": rate} for wave in waves])

    batch, kwargs = adapter._processor.call_args
    assert [len(wave) for wave in batch[0]] == [24000, 64000]
    assert kwargs == {"sampling_rate": 16000, "return_tensors": "pt", "padding": True}
    expected = [[(0.2, 1.5)], [(0.2, 2.39), (2.71, 4.0)]]
    for result, intervals in zip(results, expected, strict=True):
        np.testing.assert_allclose([(segment.start, segment.end) for segment in result.segments], intervals)


def test_diarization_lifecycle_uses_pinned_processor_and_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    revision = "b" * 40
    adapter = NemotronDiarizationVAD(model_id="example/diarization", revision=revision)
    download = Mock()
    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    adapter.download_weights_on_node()
    assert download.call_args.args == ("example/diarization",)
    assert download.call_args.kwargs["revision"] == revision
    NemotronDiarizationVAD(model_id=str(tmp_path)).download_weights_on_node()
    assert download.call_count == 1

    processor, factory = Mock(), Mock()
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoProcessor=processor, AutoModelForAudioFrameClassification=factory),
    )
    with pytest.raises(ValueError, match="at most one GPU"):
        adapter.load_model(num_gpus=2)
    processor.from_pretrained.assert_not_called()
    adapter.load_model(num_gpus=0)
    processor.from_pretrained.assert_called_once_with("example/diarization", revision=revision)
    factory.from_pretrained.assert_called_once_with("example/diarization", revision=revision, dtype=torch.float32)
    model = factory.from_pretrained.return_value
    model.to.assert_called_once_with("cpu")
    model.to.return_value.eval.assert_called_once_with()
    assert adapter.detect_batch([]) == []
    adapter.unload_model()
    with pytest.raises(RuntimeError, match="not loaded"):
        adapter.detect_batch([])


def test_padded_logits_with_unmappable_mask_fail_closed():
    mask = np.array([True, True, True, False])
    with pytest.raises(ValueError, match="Cannot map padded"):
        NemotronDiarizationVAD()._segments(np.ones(2), mask, 1.5)
