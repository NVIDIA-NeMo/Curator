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
from typing import Literal
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import torch

from nemo_curator.models.asr.transcription_request import TranscriptionRequestASR


@pytest.mark.parametrize("family", ["fourier", "cohere"])
def test_transcript_batch_preserves_empty_and_speech(family: Literal["fourier", "cohere"]):
    adapter = TranscriptionRequestASR("test-model", family)
    chunks = [(0, None), (1, None)]
    inputs = MagicMock()
    inputs.to.return_value = inputs
    inputs.keys.return_value = []
    inputs.input_ids = torch.tensor([[0, 1], [0, 1]])
    inputs.__getitem__.side_effect = {"audio_chunk_index": chunks, "decoder_input_ids": inputs.input_ids}.__getitem__
    adapter._processor = Mock()
    adapter._processor.apply_transcription_request.return_value = inputs
    adapter._processor.decode.return_value = ["", "spoken words"]
    adapter._model = Mock()
    adapter._model.generation_config.eos_token_id = [2, 4]
    ids = torch.tensor([[0, 1, 2, 0], [0, 1, 3, 4]])
    adapter._model.generate.return_value = ids
    item = {"waveform": np.zeros(8000, dtype=np.float32), "sample_rate": 16000}
    assert [r.text for r in adapter.transcribe_batch([item, item])] == ["", "spoken words"]
    decoded, kwargs = adapter._processor.decode.call_args
    if family == "fourier":
        assert torch.equal(decoded[0], ids[:, 2:])
        assert kwargs == {"return_format": "transcription_only"}
    else:
        assert torch.equal(decoded[0], ids)
        assert kwargs["audio_chunk_index"] == chunks
    adapter._processor.decode.return_value = [""]
    with pytest.raises(ValueError, match="one string per input"):
        adapter.transcribe_batch([item, item])


@pytest.mark.parametrize("family", ["fourier", "cohere"])
def test_unfinished_generation_is_skipped(family: Literal["fourier", "cohere"]):
    adapter = TranscriptionRequestASR("test-model", family, max_new_tokens=1)
    adapter._model = Mock()
    adapter._model.generation_config.eos_token_id = 2
    adapter._processor = Mock()
    inputs = MagicMock()
    inputs.to.return_value = inputs
    inputs.keys.return_value = []
    # EOS in the prompt must not count. One incomplete chunk vetoes its entire input.
    owners = [(0, 0), (0, 1), (1, None)] if family == "cohere" else [(0, None), (1, None)]
    inputs.input_ids = torch.tensor([[2]] * len(owners))
    inputs.__getitem__.side_effect = {"audio_chunk_index": owners, "decoder_input_ids": inputs.input_ids}.__getitem__
    adapter._processor.apply_transcription_request.return_value = inputs
    adapter._processor.decode.return_value = [".", ""]
    ids = [[2, 1], [2, 2], [2, 2]] if family == "cohere" else [[2, 1], [2, 2]]
    adapter._model.generate.return_value = torch.tensor(ids)
    item = {"waveform": np.zeros(8000, dtype=np.float32), "sample_rate": 16000}
    incomplete, quiet = adapter.transcribe_batch([item, item])
    assert incomplete.skipped
    assert incomplete.skip_reason == "unfinished_generation"
    assert not quiet.skipped
    assert quiet.text == ""


@pytest.mark.parametrize(("family", "gpus"), [("fourier", 1), ("cohere", 0)])
def test_pinned_model_lifecycle(
    family: Literal["fourier", "cohere"], gpus: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    revision = "a" * 40
    adapter = TranscriptionRequestASR("example/model", family, revision=revision)
    download = Mock()
    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    adapter.download_weights_on_node()
    assert download.call_args.args == ("example/model",)
    assert download.call_args.kwargs["revision"] == revision
    TranscriptionRequestASR(str(tmp_path), family).download_weights_on_node()
    assert download.call_count == 1

    processor, multimodal, seq2seq = Mock(), Mock(), Mock()
    provider = SimpleNamespace(
        AutoProcessor=processor, AutoModelForMultimodalLM=multimodal, AutoModelForSpeechSeq2Seq=seq2seq
    )
    monkeypatch.setitem(sys.modules, "transformers", provider)
    adapter.load_model(num_gpus=gpus)
    processor.from_pretrained.assert_called_once_with("example/model", revision=revision)
    factory, unused = (multimodal, seq2seq) if family == "fourier" else (seq2seq, multimodal)
    factory.from_pretrained.assert_called_once_with(
        "example/model", revision=revision, dtype=torch.bfloat16 if gpus else torch.float32
    )
    model = factory.from_pretrained.return_value
    model.to.assert_called_once_with("cuda" if gpus else "cpu")
    model.to.return_value.eval.assert_called_once_with()
    unused.from_pretrained.assert_not_called()
    assert adapter.transcribe_batch([]) == []
    adapter.unload_model()
    with pytest.raises(RuntimeError, match="not been loaded"):
        adapter.transcribe_batch([])


@pytest.mark.parametrize(("rate", "wave"), [(8000, [0.0]), (16000, []), (16000, [np.nan]), (16000, [[0.0]])])
def test_invalid_transcription_audio_never_reaches_processor(rate: int, wave: list):
    adapter = TranscriptionRequestASR("example/model", "cohere")
    adapter._model = Mock()
    adapter._processor = Mock()
    with pytest.raises(ValueError, match="finite nonempty mono 16 kHz"):
        adapter.transcribe_batch([{"sample_rate": rate, "waveform": wave}])
    adapter._processor.apply_transcription_request.assert_not_called()
