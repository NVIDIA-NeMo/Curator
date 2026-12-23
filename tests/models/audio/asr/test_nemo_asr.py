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

"""Tests for the NeMo implementation of the shared ASR adapter."""

from __future__ import annotations

import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from nemo_curator.models.audio.asr import nemo_asr
from nemo_curator.models.audio.asr.base import ASRAdapter
from nemo_curator.models.audio.asr.nemo_asr import NeMoASRAdapter
from nemo_curator.stages.audio.inference.asr.stage import ASRStage
from nemo_curator.tasks import AudioTask

_MODEL_ID = "nvidia/stt_en_fastconformer_ctc_large"
_SAMPLE_RATE = 16_000
_FIXTURE_PATH = Path(__file__).parents[3] / "fixtures/audio/qwen_omni/audio_1_5s_16khz_mono.wav"


def _item(samples: int = _SAMPLE_RATE, *, sample_rate: int = _SAMPLE_RATE) -> dict[str, object]:
    return {
        "waveform": np.zeros(samples, dtype=np.float32),
        "sample_rate": sample_rate,
        "audio_seconds": float(samples) / float(sample_rate),
    }


def _mock_model(outputs: object) -> MagicMock:
    model = MagicMock()
    model.preprocessor._sample_rate = _SAMPLE_RATE
    model.transcribe.return_value = outputs
    return model


def _load_fixture() -> np.ndarray:
    with wave.open(str(_FIXTURE_PATH), "rb") as wav_file:
        assert wav_file.getframerate() == _SAMPLE_RATE
        assert wav_file.getnchannels() == 1
        assert wav_file.getsampwidth() == 2
        pcm = np.frombuffer(wav_file.readframes(wav_file.getnframes()), dtype="<i2")
    return np.ascontiguousarray(pcm.astype(np.float32) / 32768.0)


def test_nemo_adapter_conforms_to_asr_protocol() -> None:
    assert isinstance(NeMoASRAdapter(), ASRAdapter)


def test_download_weights_uses_adapter_model_id() -> None:
    nemo_asr = MagicMock()
    adapter = NeMoASRAdapter(model_id="nvidia/stt_en_fastconformer_ctc_large")
    with patch("nemo_curator.models.audio.asr.nemo_asr._nemo_asr_module", return_value=nemo_asr):
        adapter.download_weights_on_node()

    nemo_asr.models.ASRModel.from_pretrained.assert_called_once_with(
        model_name="nvidia/stt_en_fastconformer_ctc_large",
        return_model_file=True,
    )


def test_local_nemo_checkpoint_is_validated_without_download(tmp_path: Path) -> None:
    checkpoint = tmp_path / "parakeet.nemo"
    checkpoint.touch()
    nemo_module = MagicMock()
    adapter = NeMoASRAdapter(model_id=str(checkpoint))

    with patch("nemo_curator.models.audio.asr.nemo_asr._nemo_asr_module", return_value=nemo_module):
        adapter.download_weights_on_node()

    nemo_module.models.ASRModel.from_pretrained.assert_not_called()


def test_missing_local_nemo_checkpoint_fails_before_model_import(tmp_path: Path) -> None:
    checkpoint = tmp_path / "missing.nemo"
    adapter = NeMoASRAdapter(model_id=str(checkpoint))

    with pytest.raises(FileNotFoundError, match="Local NeMo checkpoint not found"):
        adapter.download_weights_on_node()


def test_load_local_nemo_checkpoint_uses_restore_from(tmp_path: Path) -> None:
    checkpoint = tmp_path / "parakeet.nemo"
    checkpoint.touch()
    nemo_module = MagicMock()
    restored = MagicMock()
    nemo_module.models.ASRModel.restore_from.return_value = restored
    adapter = NeMoASRAdapter(model_id=str(checkpoint), strict=False)

    with patch("nemo_curator.models.audio.asr.nemo_asr._nemo_asr_module", return_value=nemo_module):
        model = adapter._load_checkpoint(torch.device("cpu"))

    assert model is restored
    nemo_module.models.ASRModel.restore_from.assert_called_once_with(
        restore_path=str(checkpoint),
        map_location=torch.device("cpu"),
        strict=False,
    )


def test_load_model_uses_stage_owned_gpu_count_and_is_idempotent() -> None:
    adapter = NeMoASRAdapter()
    model = _mock_model([])

    with patch.object(adapter, "_load_checkpoint", return_value=model) as load:
        adapter.load_model(num_gpus=0)
        adapter.load_model(num_gpus=0)

    assert adapter._model is model
    assert load.call_count == 1
    assert load.call_args.args[0].type == "cpu"


@pytest.mark.parametrize("num_gpus", [-1, 1.5, 2, True])
def test_load_model_rejects_invalid_worker_gpu_counts(num_gpus: object) -> None:
    adapter = NeMoASRAdapter()

    with pytest.raises(ValueError, match="requires num_gpus to be 0 or 1"):
        adapter.load_model(num_gpus=num_gpus)  # type: ignore[arg-type]


def test_load_model_configures_local_attention_when_enabled() -> None:
    adapter = NeMoASRAdapter(enable_local_attention=True, local_attention_context_size=(64, 96))
    model = _mock_model([])

    with patch.object(adapter, "_load_checkpoint", return_value=model):
        adapter.load_model(num_gpus=0)

    model.change_attention_model.assert_called_once_with(
        self_attention_model="rel_pos_local_attn",
        att_context_size=[64, 96],
    )
    model.change_subsampling_conv_chunking_factor.assert_called_once_with(1)


@pytest.mark.parametrize("enabled", [False, True])
def test_load_model_configures_rnnt_cuda_graph_decoder_when_requested(enabled: bool) -> None:
    adapter = NeMoASRAdapter(use_cuda_graph_decoder=enabled)
    model = _mock_model([])
    model.cfg = OmegaConf.create({"decoding": {"strategy": "greedy_batch", "greedy": {}}})

    with patch.object(adapter, "_load_checkpoint", return_value=model):
        adapter.load_model(num_gpus=0)

    decoding_cfg = model.change_decoding_strategy.call_args.kwargs["decoding_cfg"]
    assert decoding_cfg.strategy == "greedy_batch"
    assert decoding_cfg.greedy.use_cuda_graph_decoder is enabled
    assert decoding_cfg.greedy.allow_cuda_graphs is enabled
    model.eval.assert_called_once_with()


@pytest.mark.parametrize(("decoder_type", "use_cuda_graph_decoder"), [("ctc", None), ("rnnt", False)])
def test_load_model_applies_alignment_decoding(decoder_type: str, use_cuda_graph_decoder: bool | None) -> None:
    adapter = NeMoASRAdapter(
        decoder_type=decoder_type,
        timestamps=True,
        timestamp_type="char",
        use_cuda_graph_decoder=use_cuda_graph_decoder,
    )
    model = _mock_model([])

    with patch.object(adapter, "_load_checkpoint", return_value=model):
        adapter.load_model(num_gpus=0)

    cfg = model.change_decoding_strategy.call_args.kwargs["decoding_cfg"]
    assert cfg.compute_timestamps is True
    assert cfg.preserve_alignments is True
    assert cfg.confidence_cfg.preserve_word_confidence is True
    if decoder_type == "ctc":
        assert cfg.strategy == "greedy_batch"
        assert cfg.greedy.allow_cuda_graphs is True
    else:
        assert cfg.rnnt_timestamp_type == "char"
        assert cfg.greedy.use_cuda_graph_decoder is False


@pytest.mark.parametrize("decoder_type", ["ctc", "rnnt"])
@pytest.mark.parametrize("hybrid", [True, False], ids=["hybrid", "single_head"])
def test_decoder_type_selects_the_head_of_a_hybrid_checkpoint(decoder_type: str, hybrid: bool) -> None:
    adapter = NeMoASRAdapter(decoder_type=decoder_type)
    model = _mock_model([])
    if not hybrid:
        # Single-head CTC/RNNT models have no ctc_decoder and no decoder_type argument.
        del model.ctc_decoder

    with patch.object(adapter, "_load_checkpoint", return_value=model):
        adapter.load_model(num_gpus=0)

    kwargs = model.change_decoding_strategy.call_args.kwargs
    if hybrid:
        assert kwargs["decoder_type"] == decoder_type
    else:
        assert "decoder_type" not in kwargs


def test_timestamps_require_a_decoder_type() -> None:
    with pytest.raises(ValueError, match="decoder_type"):
        NeMoASRAdapter(timestamps=True)


@pytest.mark.parametrize(
    ("decoder_type", "subsampling", "expected"), [("rnnt", 8, (0.0, 0.32)), ("ctc", 4, (0.04, 0.2))]
)
def test_timestamps_convert_frame_offsets_to_seconds(decoder_type: str, subsampling: int, expected: tuple) -> None:
    adapter = NeMoASRAdapter(decoder_type=decoder_type, timestamps=True)
    model = _mock_model(
        [
            SimpleNamespace(
                timestamp={"word": [{"word": "hi", "start_offset": 1, "end_offset": 5}]},
                word_confidence=[torch.tensor(0.123456)],
            )
        ]
    )
    model.cfg = OmegaConf.create(
        {"encoder": {"subsampling_factor": subsampling}, "preprocessor": {"window_stride": 0.01}}
    )
    adapter._model = model

    result = adapter.transcribe_batch([_item()])[0]

    assert result.text == "hi"
    assert result.extras["words"] == [{"word": "hi", "start": expected[0], "end": expected[1], "confidence": 0.1235}]
    assert model.transcribe.call_args.kwargs["timestamps"] is True
    assert model.transcribe.call_args.kwargs["return_hypotheses"] is True


def test_timestamped_text_drops_unknown_tokens_and_unwraps_a_tuple_result() -> None:
    adapter = NeMoASRAdapter(decoder_type="ctc", timestamps=True, timestamp_type="char", word_confidence=False)
    hypothesis = SimpleNamespace(
        timestamp={
            "char": [
                {"char": "a", "start_offset": 0, "end_offset": 1},
                {"char": "⁇", "start_offset": 1, "end_offset": 2},
            ]
        },
        word_confidence=[torch.tensor(0.9), torch.tensor(0.8)],
    )
    model = _mock_model(([hypothesis], [[hypothesis]]))
    model.cfg = OmegaConf.create({"encoder": {"subsampling_factor": 4}, "preprocessor": {"window_stride": 0.01}})
    adapter._model = model

    result = adapter.transcribe_batch([_item()])[0]

    assert result.text == "a "
    assert [word["confidence"] for word in result.extras["words"]] == [None, None]


def test_transcribe_batch_uses_one_exact_nemo_batch() -> None:
    model = _mock_model([SimpleNamespace(text="alpha"), SimpleNamespace(text="beta")])
    adapter = NeMoASRAdapter(num_workers=2)
    adapter._model = model

    results = adapter.transcribe_batch([_item(), _item(samples=2 * _SAMPLE_RATE)])

    assert [result.text for result in results] == ["alpha", "beta"]
    assert all(not result.skipped for result in results)
    kwargs = model.transcribe.call_args.kwargs
    assert kwargs["batch_size"] == 2
    assert kwargs["num_workers"] == 2
    assert len(kwargs["audio"]) == 2


def test_asr_stage_drives_nemo_adapter_with_exact_local_batches() -> None:
    model = _mock_model([])
    model.transcribe.side_effect = [
        ["short-a", "short-b"],
        ["long"],
    ]
    adapter = NeMoASRAdapter()
    adapter._model = model
    stage = ASRStage(
        adapter_target="nemo_curator.models.audio.asr.nemo_asr.NeMoASRAdapter",
        model_id=_MODEL_ID,
        max_audio_sec_per_actor=4.0,
        max_inference_duration_s=4.0,
        local_bucketing=True,
        waveform_key="waveform",
        input_residency="waveform",
        sample_rate_key="sampling_rate",
        keep_waveform=True,
    )
    stage._adapter = adapter
    tasks = [
        AudioTask(data={"waveform": np.zeros(_SAMPLE_RATE, dtype=np.float32), "sampling_rate": _SAMPLE_RATE}),
        AudioTask(data={"waveform": np.zeros(4 * _SAMPLE_RATE, dtype=np.float32), "sampling_rate": _SAMPLE_RATE}),
        AudioTask(
            data={"waveform": np.zeros(int(1.5 * _SAMPLE_RATE), dtype=np.float32), "sampling_rate": _SAMPLE_RATE}
        ),
    ]

    results = stage.process_batch(tasks)

    assert [call.kwargs["batch_size"] for call in model.transcribe.call_args_list] == [2, 1]
    assert [len(call.kwargs["audio"]) for call in model.transcribe.call_args_list] == [2, 1]
    assert [task.data["pred_text"] for task in results] == ["short-a", "long", "short-b"]


def test_empty_audio_can_be_a_blank_non_skipped_result() -> None:
    adapter = NeMoASRAdapter(empty_audio_marks_skip=False)
    adapter._model = _mock_model([])

    result = adapter.transcribe_batch([_item(samples=0)])[0]

    assert result.text == ""
    assert result.skipped is False
    assert result.skip_reason is None


def test_transcribe_batch_preserves_empty_positions() -> None:
    model = _mock_model(["valid"])
    adapter = NeMoASRAdapter()
    adapter._model = model

    results = adapter.transcribe_batch([_item(samples=0), _item()])

    assert [result.text for result in results] == ["", "valid"]
    assert [result.skipped for result in results] == [True, False]
    assert results[0].skip_reason == "empty_audio"


def test_transcribe_batch_requires_upstream_resampling() -> None:
    adapter = NeMoASRAdapter()
    adapter._model = _mock_model([])

    with pytest.raises(ValueError, match="ASRStage must provide 16000 Hz"):
        adapter.transcribe_batch([_item(sample_rate=8_000)])


def test_transcribe_batch_requires_upstream_mono_conversion() -> None:
    adapter = NeMoASRAdapter()
    adapter._model = _mock_model([])
    item = _item()
    item["waveform"] = np.zeros((1, _SAMPLE_RATE), dtype=np.float32)

    with pytest.raises(ValueError, match="mono 1-D waveform"):
        adapter.transcribe_batch([item])


@pytest.mark.parametrize(
    ("outputs", "expected"),
    [
        (([SimpleNamespace(text="tuple")], None), ["tuple"]),
        ([[SimpleNamespace(text="nested")]], ["nested"]),
        (["plain"], ["plain"]),
    ],
)
def test_extract_transcription_texts_matches_nemo_output_shapes(outputs: object, expected: list[str]) -> None:
    assert nemo_asr._extract_nemo_transcription_texts(outputs) == expected


@pytest.mark.gpu
@pytest.mark.parametrize("word_timestamps", [False, True])
def test_nemo_fastconformer_real_one_gpu_smoke(word_timestamps: bool) -> None:
    """Load the default model and transcribe one existing five-second WAV, with and without word timestamps."""
    if torch.cuda.device_count() < 1:
        pytest.fail("NeMo FastConformer smoke test requires one visible GPU")

    options = {"decoder_type": "ctc", "timestamps": True} if word_timestamps else {}
    adapter = NeMoASRAdapter(model_id=_MODEL_ID, **options)
    adapter.load_model(num_gpus=1)
    try:
        results = adapter.transcribe_batch(
            [
                {
                    "waveform": _load_fixture(),
                    "sample_rate": _SAMPLE_RATE,
                    "language": "English",
                    "language_code": "en",
                    "task_id": "nemo-fastconformer-gpu-smoke",
                }
            ]
        )
    finally:
        adapter.unload_model()

    assert len(results) == 1
    assert results[0].text.strip()
    assert results[0].skipped is False
    if word_timestamps:
        words = results[0].extras["words"]
        assert len(words) > 10
        assert results[0].text == " ".join(word["word"] for word in words)
        assert all(0 <= word["start"] <= word["end"] <= 5.0 for word in words)
