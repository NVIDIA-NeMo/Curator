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

"""Offline GPU speech recognition using native batched inference engines."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from huggingface_hub import hf_hub_download, snapshot_download

from nemo_curator.models.asr.base import ASRResult

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch

_SAMPLE_RATE = 16_000


def _waveforms(items: list[dict]) -> list[np.ndarray]:
    waves = []
    for item in items:
        wave = np.asarray(item["waveform"], dtype=np.float32)
        if item["sample_rate"] != _SAMPLE_RATE or wave.ndim != 1 or not wave.size or not np.isfinite(wave).all():
            msg = "Expected a finite, nonempty mono waveform at 16 kHz"
            raise ValueError(msg)
        waves.append(np.ascontiguousarray(wave))
    return waves


def _results(texts: list, count: int) -> list[ASRResult]:
    if not isinstance(texts, (list, tuple)) or len(texts) != count or any(not isinstance(t, str) for t in texts):
        msg = "Expected one transcript string per waveform"
        raise ValueError(msg)
    return [ASRResult(text=t) for t in texts]


def _check_versions(versions: dict[str, str]) -> None:
    """Check the resolved policy in the actual worker environment."""
    for package, expected in versions.items():
        installed = metadata.version(package)
        if installed != expected:
            msg = f"Expected {package}=={expected} for verification, found {installed}"
            raise ValueError(msg)


@dataclass
class VLLMSpeechASR:
    """Use the model's registered vLLM transcription prompt and output parser."""

    model_id: str
    revision: str
    language: str | None = "en"
    max_tokens: int = 128
    exclude_files: tuple[str, ...] = ()
    engine_kwargs: dict[str, Any] = field(default_factory=dict)
    runtime_versions: dict[str, str] = field(default_factory=dict)
    _engine: Any = field(default=None, init=False, repr=False)

    def _snapshot(self) -> Path:
        return Path(
            snapshot_download(
                self.model_id, revision=self.revision, ignore_patterns=["*.nemo", "*.gguf", *self.exclude_files]
            )
        )

    def download_weights_on_node(self) -> None:
        self._snapshot()

    def load_model(self, *, num_gpus: int) -> None:
        from vllm import SamplingParams
        from vllm.model_executor.model_loader import get_model_cls

        from nemo_curator.utils.vllm_utils import create_vllm_llm

        _check_versions(self.runtime_versions)
        if num_gpus < 1 or self.max_tokens < 1:
            msg = "vLLM ASR needs at least one GPU and a positive token limit"
            raise ValueError(msg)
        model_path = self.model_id
        if self.exclude_files:
            # An existing Hub snapshot may already contain auxiliary safetensors.
            # vLLM globs local files even when its downloader ignored those names.
            snapshot = self._snapshot()
            self._view = tempfile.TemporaryDirectory(prefix="curator-asr-")
            for src in snapshot.iterdir():
                if src.name not in self.exclude_files:
                    (Path(self._view.name) / src.name).symlink_to(src)
            model_path = self._view.name
        self._engine = create_vllm_llm(
            model_path,
            revision=self.revision,
            tensor_parallel_size=num_gpus,
            limit_mm_per_prompt={"audio": 1},
            trust_remote_code=False,
            **self.engine_kwargs,
        )
        self._config = self._engine.llm_engine.model_config
        self._model_cls = get_model_cls(self._config)
        self._stt = self._model_cls.get_speech_to_text_config(self._config, "transcribe")
        if self._stt.sample_rate != _SAMPLE_RATE:
            msg = "The configured vLLM checkpoint requires a different sample rate"
            raise ValueError(msg)
        self._sampling = SamplingParams(temperature=0, max_tokens=self.max_tokens)

    def unload_model(self) -> None:
        self._engine = None
        if getattr(self, "_view", None) is not None:
            self._view.cleanup()
            self._view = None

    def transcribe_batch(self, items: list[dict]) -> list[ASRResult]:
        from vllm.config.speech_to_text import SpeechToTextParams

        waves = _waveforms(items)
        if not waves:
            return []
        prompts = []
        for wave in waves:
            if self._stt.max_audio_clip_s and len(wave) > self._stt.max_audio_clip_s * _SAMPLE_RATE:
                msg = "Verification window exceeds the model audio limit; shorten the verification windows"
                raise ValueError(msg)
            params = SpeechToTextParams(
                audio=wave, model_config=self._config, stt_config=self._stt, language=self.language
            )
            prompts.append(self._model_cls.get_generation_prompt(params))
        outputs = self._engine.generate(prompts, sampling_params=self._sampling, use_tqdm=False)
        if len(outputs) != len(waves):
            msg = "Missing vLLM output for a waveform"
            raise ValueError(msg)
        # Older transcription plugins parse text alone. Newer vLLM models also accept the model config.
        parse = self._model_cls.post_process_output
        try:
            inspect.signature(parse).bind("", self._config)
        except TypeError:
            parser_args = ()
        else:
            parser_args = (self._config,)
        results = []
        for output in outputs:
            (choice,) = output.outputs
            if not output.finished or choice.finish_reason != "stop":
                results.append(ASRResult(text="", skipped=True, skip_reason="unfinished_generation"))
                continue
            if not isinstance(choice.text, str):
                msg = "Missing vLLM transcript"
                raise TypeError(msg)
            text = parse(choice.text, *parser_args)
            results.extend(_results([text], 1))
        return results


@dataclass
class FastGpuASR:
    """Build a pinned transducer checkpoint into a node-local TensorRT engine."""

    model_id: str
    revision: str
    checkpoint_filename: str
    batch_capacity: int = 32
    max_seconds: int = 40
    runtime_versions: dict[str, str] = field(default_factory=dict)
    _engine: Any = field(default=None, init=False, repr=False)

    def _checkpoint(self) -> str:
        return hf_hub_download(self.model_id, self.checkpoint_filename, revision=self.revision)

    def download_weights_on_node(self) -> None:
        self._checkpoint()

    def load_model(self, *, num_gpus: int) -> None:
        import fcntl

        import cupy
        import tensorrt
        from fast_gpu_asr import ASR

        _check_versions(self.runtime_versions)
        if num_gpus != 1 or self.batch_capacity < 1 or self.max_seconds < 1:
            msg = "Fast GPU ASR needs one GPU and positive engine capacities"
            raise ValueError(msg)
        checkpoint = self._checkpoint()
        identity = [
            self.model_id,
            self.revision,
            self.checkpoint_filename,
            self.batch_capacity,
            self.max_seconds,
            cupy.cuda.runtime.getDeviceProperties(0)["name"].decode(),
            metadata.version("fast-gpu-asr"),
            sorted(self.runtime_versions.items()),
            cupy.cuda.runtime.runtimeGetVersion(),
        ]
        identity.extend([tensorrt.__version__, cupy.cuda.Device(0).compute_capability])
        key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
        root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "nemo_curator" / "fast_gpu_asr"
        root.mkdir(parents=True, exist_ok=True)
        engine_dir = root / key
        with (root / f"{key}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not engine_dir.is_dir():
                with tempfile.TemporaryDirectory(dir=root) as tmp:
                    output = Path(tmp) / "engine"
                    subprocess.run(  # noqa: S603
                        [
                            sys.executable,
                            "-m",
                            "fast_gpu_asr.export.export_parakeet",
                            "--model-path",
                            checkpoint,
                            "--output-dir",
                            str(output),
                            "--batch-size",
                            str(self.batch_capacity),
                            "--min-audio-seconds",
                            "0.1",
                            "--opt-audio-seconds",
                            str(min(8, self.max_seconds)),
                            "--max-audio-seconds",
                            str(self.max_seconds),
                            "--decoder-type",
                            "transducer_modified_beam_search",
                            "--beam",
                            "6",
                            "--encoder-precision",
                            "fp16",
                            "--decoder-precision",
                            "fp16",
                        ],
                        check=True,
                    )
                    output.rename(engine_dir)
        self._engine = ASR(str(engine_dir), device_id=0)

    def unload_model(self) -> None:
        self._engine = None

    def transcribe_batch(self, items: list[dict]) -> list[ASRResult]:
        waves = _waveforms(items)
        if any(not 0.1 * _SAMPLE_RATE <= len(w) <= self.max_seconds * _SAMPLE_RATE for w in waves):
            msg = "Waveform is outside the TensorRT engine duration profile"
            raise ValueError(msg)
        results = []
        for i in range(0, len(waves), self.batch_capacity):
            batch = waves[i : i + self.batch_capacity]
            texts, _ = self._engine(batch)
            results.extend(_results(texts, len(batch)))
        return results


@dataclass
class CompiledCTCASR:
    """Compile recurrent Conformer blocks and bucket acoustic frames for batched CTC."""

    model_id: str
    revision: str
    frame_bucket: int = 32
    runtime_versions: dict[str, str] = field(default_factory=dict)
    _model: Any = field(default=None, init=False, repr=False)
    _processor: Any = field(default=None, init=False, repr=False)

    def download_weights_on_node(self) -> None:
        snapshot_download(self.model_id, revision=self.revision)

    def load_model(self, *, num_gpus: int) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor

        _check_versions(self.runtime_versions)
        if num_gpus != 1 or self.frame_bucket < 1:
            msg = "Compiled CTC needs one GPU and a positive frame bucket"
            raise ValueError(msg)
        checkpoint = snapshot_download(self.model_id, revision=self.revision)
        self._processor = AutoProcessor.from_pretrained(checkpoint, trust_remote_code=True)
        self._model = AutoModel.from_pretrained(checkpoint, trust_remote_code=True).eval().to("cuda", torch.bfloat16)
        for layer in self._model.encoder.layers:
            layer.compile(mode="default", dynamic=False)

    def unload_model(self) -> None:
        self._processor = self._model = None

    def transcribe_batch(self, items: list[dict]) -> list[ASRResult]:
        import torch

        waves = _waveforms(items)
        if not waves:
            return []
        with torch.inference_mode():
            processor = self._processor
            audio, lengths = processor.prepare_audio(waves, device="cuda", return_lengths=True)
            unit = processor.hop_length * processor.stack_factor * self.frame_bucket
            audio = torch.nn.functional.pad(audio, (0, -audio.shape[1] % unit))
            features = processor(audio)["input_features"]
            mask = processor._build_mask(lengths, features.shape[1], features.device)
            output = self._model.transcribe(input_features=features.to(torch.bfloat16), attention_mask=mask)
            return _results(processor.batch_decode(output.preds), len(waves))


@dataclass
class CompiledEnsembleASR:
    """Compile repeated GPU layers and check the decoders actually selected by a routed ensemble."""

    model_id: str
    revision: str
    layer_types: tuple[str, ...]
    primary_decoder: str
    duration_decoder: str
    runtime_versions: dict[str, str] = field(default_factory=dict)

    def _snapshot(self) -> str:
        return snapshot_download(self.model_id, revision=self.revision)

    def download_weights_on_node(self) -> None:
        self._snapshot()

    def load_model(self, *, num_gpus: int) -> None:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq

        _check_versions(self.runtime_versions)
        if num_gpus != 1:
            msg = "The compiled ensemble needs one GPU per worker"
            raise ValueError(msg)
        self._model = (
            AutoModelForSpeechSeq2Seq.from_pretrained(self._snapshot(), trust_remote_code=True, dtype=torch.bfloat16)
            .eval()
            .to("cuda")
        )
        layers = [m for m in self._model.modules() if type(m).__name__ in self.layer_types]
        if not layers:
            msg = "No matching layers for regional compilation"
            raise ValueError(msg)
        for layer in layers:
            layer.compile(dynamic=True)
        self._decoders = {name: m for name, m in self._model.named_children() if hasattr(m, "generate")}
        if not {self.primary_decoder, self.duration_decoder} <= self._decoders.keys():
            msg = "Missing a declared ensemble decoder"
            raise ValueError(msg)

    def unload_model(self) -> None:
        self._decoders = {}
        self._model = None

    def _score(self, waves: list[np.ndarray]) -> list[ASRResult]:
        import torch

        primary_rows = 0
        complete = True

        def checked(name: str, module: torch.nn.Module, generate: Callable) -> Callable:
            def run(*args: object, **kwargs: Any) -> object:  # noqa: ANN401 - checkpoint-specific generation arguments
                nonlocal primary_rows, complete
                if name != self.duration_decoder:
                    kwargs["forced_eos_token_id"] = None
                result = generate(*args, **kwargs)
                if name == self.duration_decoder:
                    frames = module.encoder._get_subsampling_output_length(kwargs["attention_mask"].sum(-1))
                    done = result.durations.sum(-1) >= frames
                else:
                    prompt = kwargs.get("decoder_input_ids", kwargs.get("input_ids"))
                    tokens = getattr(result, "sequences", result)[:, prompt.shape[-1] :]
                    eos = torch.as_tensor(kwargs["eos_token_id"], device=tokens.device)
                    done = torch.isin(tokens, eos).any(dim=1)
                complete &= bool(done.all())
                if name == self.primary_decoder:
                    primary_rows += done.numel()
                return result

            return run

        # The ensemble dynamically routes subsets of each batch to different decoders.
        # Its outer generate() synthesizes EOS even for unfinished inner generations.
        with ExitStack() as stack, torch.inference_mode():
            for name, module in self._decoders.items():
                previous = vars(module).get("generate")
                wrapper = checked(name, module, module.generate)
                module.generate = wrapper
                if previous is None:
                    stack.callback(delattr, module, "generate")
                else:
                    stack.callback(setattr, module, "generate", previous)
            results = _results(self._model.transcribe(waves, batch_size=len(waves)), len(waves))
        if complete and primary_rows >= len(waves):
            return results
        if len(waves) == 1:
            return [ASRResult(text="", skipped=True, skip_reason="unfinished_generation")]
        # The native router hides its item indices. Retry separately to isolate incomplete rows.
        return [self._score([wave])[0] for wave in waves]

    def transcribe_batch(self, items: list[dict]) -> list[ASRResult]:
        waves = _waveforms(items)
        return self._score(waves) if waves else []
