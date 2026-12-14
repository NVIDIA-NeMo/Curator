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
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from nemo_curator.models.asr.accelerated import FastGpuASR, VLLMSpeechASR


def _item(length: int = 8000) -> dict:
    return {"sample_rate": 16000, "waveform": np.zeros(length, np.float32)}


def test_transducer_capacity_and_missing_results():
    adapter = FastGpuASR("org/model", "rev", "model.nemo", batch_capacity=2)
    adapter._engine = Mock(side_effect=[(["", "spoken"], []), (["last"], [])])
    assert [r.text for r in adapter.transcribe_batch([_item()] * 3)] == ["", "spoken", "last"]
    assert [len(call.args[0]) for call in adapter._engine.call_args_list] == [2, 1]
    adapter._engine.side_effect = [([], [])]
    with pytest.raises(ValueError, match="one transcript"):
        adapter.transcribe_batch([_item()])
    with pytest.raises(ValueError, match="duration profile"):
        adapter.transcribe_batch([_item(10)])


@pytest.mark.parametrize("parser", [lambda raw: raw.strip(), lambda raw, _config: raw.strip()])
def test_vllm_uses_native_prompt_and_completion(monkeypatch: pytest.MonkeyPatch, parser: Callable):
    monkeypatch.setitem(sys.modules, "vllm.config.speech_to_text", SimpleNamespace(SpeechToTextParams=SimpleNamespace))
    adapter = VLLMSpeechASR("org/model", "rev", language="de")
    adapter._model_cls = Mock()
    adapter._model_cls.get_generation_prompt.side_effect = lambda p: (p.language, len(p.audio))
    adapter._model_cls.post_process_output = parser
    adapter._engine = Mock()
    adapter._config = object()
    adapter._stt = SimpleNamespace(max_audio_clip_s=30)
    adapter._sampling = object()
    raw = [("stop", " "), ("length", ""), ("stop", " speech ")]
    adapter._engine.generate.return_value = [
        SimpleNamespace(finished=True, outputs=[SimpleNamespace(finish_reason=reason, text=text)])
        for reason, text in raw
    ]
    clean, truncated, speech = adapter.transcribe_batch([_item(), _item(12000), _item(16000)])
    assert [x.text for x in (clean, truncated, speech)] == ["", "", "speech"]
    assert [x.skipped for x in (clean, truncated, speech)] == [False, True, False]
    adapter._engine.generate.assert_called_once_with(
        [("de", 8000), ("de", 12000), ("de", 16000)], sampling_params=adapter._sampling, use_tqdm=False
    )
    with pytest.raises(ValueError, match="audio limit"):
        adapter.transcribe_batch([_item(500000)])
    with pytest.raises(ValueError, match="Missing vLLM output"):
        adapter.transcribe_batch([_item()])


def test_vllm_loads_filtered_snapshot(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from nemo_curator.models.asr import accelerated

    for filename in ("config.json", "model.safetensors", "scales.safetensors"):
        (tmp_path / filename).touch()
    engine = Mock()
    factory = Mock(return_value=engine)
    snapshot = Mock(return_value=str(tmp_path))
    model = Mock()
    model.get_speech_to_text_config.return_value.sample_rate = 16000
    monkeypatch.setattr(accelerated, "snapshot_download", snapshot)
    monkeypatch.setattr(accelerated.metadata, "version", lambda _: "1.2.3")
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=Mock()))
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.model_loader", SimpleNamespace(get_model_cls=lambda _: model)
    )
    monkeypatch.setattr("nemo_curator.utils.vllm_utils.create_vllm_llm", factory)
    adapter = VLLMSpeechASR(
        "org/model", "rev", exclude_files=("scales.safetensors",), runtime_versions={"vllm": "1.2.3"}
    )
    adapter.download_weights_on_node()
    adapter.load_model(num_gpus=1)
    view = Path(factory.call_args.args[0])
    assert (view / "model.safetensors").resolve() == tmp_path / "model.safetensors"
    assert not (view / "scales.safetensors").exists()
    assert factory.call_args.kwargs["revision"] == "rev"
    adapter.unload_model()
    assert not view.exists()
    adapter.runtime_versions["vllm"] = "0.0"
    with pytest.raises(ValueError, match="found 1"):
        adapter.load_model(num_gpus=1)


def test_fastgpu_caches_a_complete_export(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from nemo_curator.models.asr import accelerated

    cupy = Mock()
    cupy.cuda.runtime.getDeviceProperties.return_value = {"name": b"GPU"}
    cupy.cuda.runtime.runtimeGetVersion.return_value = 13000
    cupy.cuda.Device.return_value.compute_capability = "80"
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setitem(sys.modules, "cupy", cupy)
    monkeypatch.setitem(sys.modules, "tensorrt", SimpleNamespace(__version__="11.0"))
    engine = Mock()
    monkeypatch.setitem(sys.modules, "fast_gpu_asr", SimpleNamespace(ASR=engine))
    monkeypatch.setattr(accelerated.metadata, "version", lambda _: "0.2")
    download = Mock(return_value="/cache/test.nemo")
    monkeypatch.setattr(accelerated, "hf_hub_download", download)

    def export(args: list[str], *, check: bool) -> None:
        assert check
        assert args[args.index("--model-path") + 1] == "/cache/test.nemo"
        Path(args[args.index("--output-dir") + 1]).mkdir()

    run = Mock(side_effect=export)
    monkeypatch.setattr(accelerated.subprocess, "run", run)
    adapter = FastGpuASR("org/asr", "rev", "test.nemo")
    adapter.download_weights_on_node()
    download.assert_called_once_with("org/asr", "test.nemo", revision="rev")
    adapter.load_model(num_gpus=1)
    adapter.unload_model()
    adapter.load_model(num_gpus=1)
    run.assert_called_once()
    assert engine.call_count == 2
    assert engine.call_args_list[0] == engine.call_args_list[1]
    with pytest.raises(ValueError, match="one GPU"):
        adapter.load_model(num_gpus=0)


def test_compiled_ctc_preserves_real_lengths(monkeypatch: pytest.MonkeyPatch):
    import torch

    from nemo_curator.models.asr import accelerated

    adapter = accelerated.CompiledCTCASR("org/model", "rev", frame_bucket=4)
    snapshot = Mock(return_value="/cache/snapshot")
    auto_model, auto_processor = Mock(), Mock()
    model = auto_model.from_pretrained.return_value.eval.return_value.to.return_value
    model.encoder.layers = [Mock(), Mock()]
    processor = auto_processor.from_pretrained.return_value
    processor.hop_length = 2
    processor.stack_factor = 3
    lengths = torch.tensor([7, 22])
    processor.prepare_audio.return_value = torch.zeros(2, 22), lengths
    processor.return_value = {"input_features": torch.zeros(2, 4, 3)}
    mask = torch.tensor([[False, False, True, True], [False, False, False, False]])
    processor._build_mask.return_value = mask
    processor.batch_decode.return_value = ["", "speech"]
    monkeypatch.setattr(accelerated, "snapshot_download", snapshot)
    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(AutoModel=auto_model, AutoProcessor=auto_processor)
    )
    adapter.download_weights_on_node()
    adapter.load_model(num_gpus=1)
    auto_processor.from_pretrained.assert_called_once_with("/cache/snapshot", trust_remote_code=True)
    for layer in model.encoder.layers:
        layer.compile.assert_called_once_with(mode="default", dynamic=False)
    assert not adapter.transcribe_batch([])
    assert [r.text for r in adapter.transcribe_batch([_item(7), _item(22)])] == ["", "speech"]
    assert processor.call_args.args[0].shape == (2, 24)
    processor._build_mask.assert_called_once_with(lengths, 4, torch.device("cpu"))
    assert model.transcribe.call_args.kwargs["attention_mask"] is mask
    assert model.transcribe.call_args.kwargs["input_features"].dtype == torch.bfloat16
    adapter.unload_model()
    assert adapter._model is None
    with pytest.raises(ValueError, match="one GPU"):
        adapter.load_model(num_gpus=0)


def test_compiled_ensemble_checks_routed_decoder_completion(monkeypatch: pytest.MonkeyPatch):
    import torch

    from nemo_curator.models.asr import accelerated

    layer = Mock()
    primary = SimpleNamespace(generate=lambda **kw: kw["input_ids"].clone())
    durations = SimpleNamespace(
        generate=lambda **kw: SimpleNamespace(durations=kw["attention_mask"]),
        encoder=SimpleNamespace(_get_subsampling_output_length=lambda size: size),
    )

    def transcribe(waves: list, batch_size: int) -> list[str]:
        assert len(waves) == batch_size
        prompt = torch.ones((len(waves), 1), dtype=torch.long)
        # The inner decoder hits its token limit for the second waveform.
        primary.generate(input_ids=prompt, eos_token_id=2, waves=waves)
        durations.generate(attention_mask=prompt)
        return [""] * len(waves)

    def generate(
        *, input_ids: torch.Tensor, eos_token_id: int, waves: list, forced_eos_token_id: None
    ) -> torch.Tensor:
        assert forced_eos_token_id is None
        tail = torch.tensor([[eos_token_id if len(w) == 8000 else 1] for w in waves])
        return torch.cat([input_ids, tail], dim=1)

    primary.generate = generate
    model = Mock()
    model.eval.return_value.to.return_value = model
    model.modules.return_value = [layer]
    model.named_children.return_value = [("primary", primary), ("duration", durations)]
    model.transcribe = transcribe
    loader = Mock(return_value=model)
    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(AutoModelForSpeechSeq2Seq=SimpleNamespace(from_pretrained=loader))
    )
    adapter = accelerated.CompiledEnsembleASR("org/model", "rev", ("Mock",), "primary", "duration")
    snapshot = Mock(return_value="snapshot")
    monkeypatch.setattr(accelerated, "snapshot_download", snapshot)
    adapter.download_weights_on_node()
    adapter.load_model(num_gpus=1)
    layer.compile.assert_called_once_with(dynamic=True)
    assert adapter.transcribe_batch([]) == []
    a, b = adapter.transcribe_batch([_item(), _item(16000)])
    assert a.text == ""
    assert not a.skipped
    assert b.skipped
    assert b.skip_reason == "unfinished_generation"
    assert primary.generate is generate
    adapter.unload_model()
    with pytest.raises(ValueError, match="one GPU"):
        adapter.load_model(num_gpus=0)
    adapter.layer_types = ("unknown",)
    with pytest.raises(ValueError, match="No matching"):
        adapter.load_model(num_gpus=1)


@pytest.mark.gpu
def test_pinned_ctc_mixed_batch_matches_singletons() -> None:
    from importlib.metadata import version

    import soundfile as sf
    from omegaconf import OmegaConf

    from nemo_curator.models.asr.accelerated import CompiledCTCASR

    root = Path(__file__).resolve().parents[3]
    preset = OmegaConf.load(root / "tutorials/audio/verified_nonspeech/asr/granite_ctc.yaml")
    for package, required in preset.adapter_kwargs.runtime_versions.items():
        if version(package) != required:
            pytest.skip(f"Run in the Granite CTC worker environment with {package}=={required}")

    audio, rate = sf.read(root / "tests/fixtures/audio/qwen_omni/audio_1_5s_16khz_mono.wav", dtype="float32")
    assert rate == 16000
    speech = {"waveform": audio[: 4 * rate], "sample_rate": rate}
    # A short trailing chunk that produces a genuine CTC blank with the pinned model.
    tail = _item(512)
    model = CompiledCTCASR(preset.model_id, **preset.adapter_kwargs)
    model.load_model(num_gpus=1)
    try:
        (spoken,) = model.transcribe_batch([speech])
        (empty,) = model.transcribe_batch([tail])
        assert spoken.text == "in this video you will learn about gin roos for personal"
        assert empty.text == ""
        assert not empty.skipped
        assert model.transcribe_batch([speech, tail]) == [spoken, empty]
    finally:
        model.unload_model()
