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

from nemo_curator.models.asr.transcription_request import TransformersASRAdapter


@pytest.mark.parametrize(
    ("architecture", "chunked"), [("multimodal_lm", False), ("speech_seq2seq", False), ("speech_seq2seq", True)]
)
def test_transcript_batch_preserves_empty_and_speech(
    architecture: Literal["multimodal_lm", "speech_seq2seq"], chunked: bool
):
    adapter = TransformersASRAdapter("test-model", architecture)
    chunks = [(0, None), (1, None)]
    inputs = MagicMock()
    inputs.to.return_value = inputs
    inputs.keys.return_value = []
    inputs.input_ids = torch.tensor([[0, 1], [0, 1]])
    inputs.get.return_value = chunks if chunked else None
    inputs.__getitem__.side_effect = {
        "input_ids": inputs.input_ids,
        "audio_chunk_index": chunks,
        "decoder_input_ids": inputs.input_ids,
    }.__getitem__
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
    if not chunked:
        assert torch.equal(decoded[0], ids[:, 2:])
        assert kwargs == {"skip_special_tokens": True}
    else:
        assert torch.equal(decoded[0], ids)
        assert kwargs["audio_chunk_index"] == chunks
    adapter._processor.decode.return_value = [""]
    with pytest.raises(ValueError, match="one string per input"):
        adapter.transcribe_batch([item, item])


@pytest.mark.parametrize("architecture", ["multimodal_lm", "speech_seq2seq"])
def test_unfinished_generation_is_skipped(architecture: Literal["multimodal_lm", "speech_seq2seq"]):
    adapter = TransformersASRAdapter("test-model", architecture, max_new_tokens=1)
    adapter._model = Mock()
    adapter._model.generation_config.eos_token_id = 2
    adapter._processor = Mock()
    inputs = MagicMock()
    inputs.to.return_value = inputs
    inputs.keys.return_value = []
    # EOS in the prompt must not count. One incomplete chunk vetoes its entire input.
    owners = [(0, 0), (0, 1), (1, None)] if architecture == "speech_seq2seq" else [(0, None), (1, None)]
    inputs.input_ids = torch.tensor([[2]] * len(owners))
    inputs.get.return_value = owners if architecture == "speech_seq2seq" else None
    inputs.__getitem__.side_effect = {
        "input_ids": inputs.input_ids,
        "audio_chunk_index": owners,
        "decoder_input_ids": inputs.input_ids,
    }.__getitem__
    adapter._processor.apply_transcription_request.return_value = inputs
    adapter._processor.decode.return_value = [".", ""]
    ids = [[2, 1], [2, 2], [2, 2]] if architecture == "speech_seq2seq" else [[2, 1], [2, 2]]
    adapter._model.generate.return_value = torch.tensor(ids)
    item = {"waveform": np.zeros(8000, dtype=np.float32), "sample_rate": 16000}
    incomplete, quiet = adapter.transcribe_batch([item, item])
    assert incomplete.skipped
    assert incomplete.skip_reason == "unfinished_generation"
    assert not quiet.skipped
    assert quiet.text == ""


@pytest.mark.parametrize(("architecture", "gpus"), [("multimodal_lm", 1), ("speech_seq2seq", 0)])
def test_pinned_model_lifecycle(
    architecture: Literal["multimodal_lm", "speech_seq2seq"],
    gpus: int,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    revision = "a" * 40
    adapter = TransformersASRAdapter("example/model", architecture, revision=revision)
    download = Mock()
    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    adapter.download_weights_on_node()
    assert download.call_args.args == ("example/model",)
    assert download.call_args.kwargs["revision"] == revision
    TransformersASRAdapter(str(tmp_path), architecture).download_weights_on_node()
    assert download.call_count == 1

    processor, multimodal, seq2seq = Mock(), Mock(), Mock()
    provider = SimpleNamespace(
        AutoProcessor=processor, AutoModelForMultimodalLM=multimodal, AutoModelForSpeechSeq2Seq=seq2seq
    )
    monkeypatch.setitem(sys.modules, "transformers", provider)
    adapter.load_model(num_gpus=gpus)
    processor.from_pretrained.assert_called_once_with("example/model", revision=revision)
    factory, unused = (multimodal, seq2seq) if architecture == "multimodal_lm" else (seq2seq, multimodal)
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
    adapter = TransformersASRAdapter("example/model", "speech_seq2seq")
    adapter._model = Mock()
    adapter._processor = Mock()
    with pytest.raises(ValueError, match="finite nonempty mono 16 kHz"):
        adapter.transcribe_batch([{"sample_rate": rate, "waveform": wave}])
    adapter._processor.apply_transcription_request.assert_not_called()


def test_frame_completion_is_per_input():
    adapter = TransformersASRAdapter("example/model", "tdt")
    adapter._model = Mock()
    adapter._processor = Mock()
    inputs = MagicMock()
    inputs.to.return_value = inputs
    inputs.keys.return_value = []
    inputs.__getitem__.return_value = torch.tensor([[1, 0], [1, 1]])
    adapter._processor.return_value = inputs
    adapter._model.encoder._get_subsampling_output_length.side_effect = lambda lengths: lengths
    output = SimpleNamespace(sequences=torch.zeros(2, 2, dtype=torch.long), durations=torch.tensor([[0, 1], [0, 1]]))
    adapter._model.generate.return_value = output
    adapter._processor.decode.return_value = ["", ""]
    item = {"waveform": np.zeros(8000, dtype=np.float32), "sample_rate": 16000}
    quiet, incomplete = adapter.transcribe_batch([item, item])
    assert quiet.text == ""
    assert not quiet.skipped
    assert incomplete.skipped
    assert adapter._model.generate.call_args.kwargs == {"return_dict_in_generate": True}
    output.durations = torch.tensor([[0, -1], [0, 1]])
    with pytest.raises(ValueError, match="frame advance"):
        adapter.transcribe_batch([item, item])
