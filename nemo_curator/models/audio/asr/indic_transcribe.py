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

"""Adapter for an Indic Transcribe model exported as a TensorRT-LLM engine.

The Indic Transcribe model (bodhan-ai/indic-transcribe-core on Hugging Face)
supports 25 Indian languages with native-script transcription and built-in
language identification. See https://huggingface.co/bodhan-ai/indic-transcribe-core
for model details and download instructions.
"""

from __future__ import annotations

import gc
import math
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from nemo_curator.models.audio.asr.base import ASRResult

_TARGET_SAMPLE_RATE = 16_000
_DEFAULT_MAX_DURATION_SEC = 40.0
_DEFAULT_MIN_DURATION_SEC = 0.5
_MIN_DURATION_SAMPLES = 400
_REQUIRED_ENGINE_FILES = (
    "encoder/encoder.plan",
    "encoder/config.json",
    "decoder/config.json",
    "decoder/rank0.engine",
    "decoder/vocab.json",
    "preprocessor/config.json",
    "preprocessor/mel_basis.pt",
)


class IndicTranscribeTRTLLMASR:
    """Run static-batch Indic Transcribe inference from a prebuilt engine directory.

    ``model_id`` is the engine directory.
    """

    def __init__(  # noqa: PLR0913
        self,
        model_id: str,
        *,
        num_beams: int = 4,
        max_new_tokens: int = 374,
        pnc: bool = False,
        max_duration_sec: float = _DEFAULT_MAX_DURATION_SEC,
        min_duration_sec: float = _DEFAULT_MIN_DURATION_SEC,
        kv_cache_free_gpu_memory_fraction: float = 0.2,
        cross_kv_cache_fraction: float = 0.2,
    ) -> None:
        if not model_id:
            msg = "IndicTranscribeTRTLLMASR.model_id must point at a prebuilt engine directory"
            raise ValueError(msg)
        if num_beams < 1 or max_new_tokens < 1:
            msg = "num_beams and max_new_tokens must both be at least 1"
            raise ValueError(msg)
        try:
            max_duration_sec = float(max_duration_sec)
            min_duration_sec = float(min_duration_sec)
        except (TypeError, ValueError) as exc:
            msg = "max_duration_sec and min_duration_sec must both be finite positive numbers"
            raise ValueError(msg) from exc
        if (
            not math.isfinite(max_duration_sec)
            or not math.isfinite(min_duration_sec)
            or max_duration_sec <= 0
            or min_duration_sec <= 0
        ):
            msg = "max_duration_sec and min_duration_sec must both be finite and positive"
            raise ValueError(msg)
        if max_duration_sec > _DEFAULT_MAX_DURATION_SEC:
            msg = f"max_duration_sec cannot exceed the {_DEFAULT_MAX_DURATION_SEC:.0f}-second TensorRT encoder window"
            raise ValueError(msg)
        if not 0 < kv_cache_free_gpu_memory_fraction < 1:
            msg = "kv_cache_free_gpu_memory_fraction must be between 0 and 1"
            raise ValueError(msg)
        if not 0 < cross_kv_cache_fraction < 1:
            msg = "cross_kv_cache_fraction must be between 0 and 1"
            raise ValueError(msg)

        self.model_id = model_id
        self.num_beams = int(num_beams)
        self.max_new_tokens = int(max_new_tokens)
        self.pnc = bool(pnc)
        self.max_duration_sec = max_duration_sec
        self.min_duration_sec = min(min_duration_sec, self.max_duration_sec)
        self.max_samples = int(self.max_duration_sec * _TARGET_SAMPLE_RATE)
        self.min_samples = int(self.min_duration_sec * _TARGET_SAMPLE_RATE)
        self.kv_cache_free_gpu_memory_fraction = float(kv_cache_free_gpu_memory_fraction)
        self.cross_kv_cache_fraction = float(cross_kv_cache_fraction)
        self._model: Any = None

    def download_weights_on_node(self) -> None:
        """Validate local engine artifacts without allocating GPU state."""
        root = Path(self.model_id)
        missing = [
            str(root / relative_path)
            for relative_path in _REQUIRED_ENGINE_FILES
            if not (root / relative_path).is_file()
        ]
        if missing:
            msg = f"engine directory {self.model_id!r} is missing required file(s): {missing}"
            raise FileNotFoundError(msg)

    def load_model(self, *, num_gpus: int) -> None:
        """Load the TensorRT-LLM runtime on its one required GPU."""
        if self._model is not None:
            return
        if isinstance(num_gpus, bool) or not isinstance(num_gpus, Integral) or num_gpus != 1:
            msg = f"IndicTranscribeTRTLLMASR requires exactly one GPU, got {num_gpus!r}"
            raise ValueError(msg)
        self.download_weights_on_node()
        from nemo_curator.models.audio.asr.indic_transcribe_trtllm_runtime import IndicTranscribeTRTLLM

        logger.info("Loading Indic Transcribe TensorRT-LLM engine from {}", self.model_id)
        self._model = IndicTranscribeTRTLLM(
            self.model_id,
            device="cuda:0",
            kv_cache_free_gpu_memory_fraction=self.kv_cache_free_gpu_memory_fraction,
            cross_kv_cache_fraction=self.cross_kv_cache_fraction,
        )

    def unload_model(self) -> None:
        """Release the engine and its CUDA allocations."""
        self._model = None
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001, S110
            pass

    def _normalize_language(self, language: str) -> str | None:
        tokenizer = self._model.tokenizer
        candidates = [language]
        if "-" in language:
            candidates.append(language.split("-", maxsplit=1)[0])
        supported_languages = set(getattr(tokenizer, "langs", ()))
        supports_prompt_language = getattr(tokenizer, "supports_prompt_language", None)
        for candidate in candidates:
            if (
                callable(supports_prompt_language) and supports_prompt_language(candidate)
            ) or candidate in supported_languages:
                return candidate
        return None

    def _prompt_config(self, language: str) -> dict[str, object]:
        return {
            "task": "transcribe",
            "pnc": self.pnc,
            "source_language": language,
            "target_language": language,
            "itn": False,
            "romanized": False,
            "timestamp": False,
            "diarize": False,
        }

    def _transcribe_prepared(
        self,
        padded: list[Any],
        durations: list[int],
        prompts: list[dict[str, object]],
    ) -> list[str]:
        """Run engine-sized sub-batches without exposing a second batch control."""
        runtime_batch_size = getattr(self._model, "max_batch_size", len(padded))
        if (
            isinstance(runtime_batch_size, bool)
            or not isinstance(runtime_batch_size, Integral)
            or runtime_batch_size < 1
        ):
            msg = f"Indic Transcribe runtime reported an invalid max_batch_size: {runtime_batch_size!r}"
            raise RuntimeError(msg)

        predictions: list[str] = []
        for start in range(0, len(padded), runtime_batch_size):
            stop = start + runtime_batch_size
            batch_predictions = self._model.process_batch(
                padded[start:stop],
                durations[start:stop],
                prompts[start:stop],
                num_beams=self.num_beams,
                max_new_tokens=self.max_new_tokens,
            )
            expected_count = len(padded[start:stop])
            if len(batch_predictions) != expected_count:
                msg = f"Indic Transcribe returned {len(batch_predictions)} transcriptions for {expected_count} inputs"
                raise RuntimeError(msg)
            predictions.extend(batch_predictions)
        return predictions

    def transcribe_batch(self, items: list[dict[str, Any]]) -> list[ASRResult]:
        """Transcribe supported rows and preserve their original positions."""
        if not items:
            return []
        if self._model is None:
            msg = "IndicTranscribeTRTLLMASR is not initialized; call load_model() first"
            raise RuntimeError(msg)

        import torch

        from nemo_curator.models.audio.asr.indic_transcribe_trtllm_runtime import pad_or_trim

        results = [ASRResult(text="") for _ in items]
        prepared: list[Any] = []
        durations: list[int] = []
        normalized_languages: list[str] = []
        valid_indices: list[int] = []
        truncated: list[bool] = []
        audio_durations: list[float] = []

        for index, item in enumerate(items):
            language = str(item.get("language_code") or "").strip().lower()
            normalized_language = self._normalize_language(language)
            if normalized_language is None:
                results[index] = ASRResult(
                    text="",
                    skipped=True,
                    skip_reason="language_not_supported",
                    unsupported_language=language or None,
                    extras={"language_code": language, "language_unsupported": True},
                )
                continue

            waveform = np.asarray(item.get("waveform"), dtype=np.float32)
            if waveform.ndim != 1:
                msg = f"ASRStage must provide a mono 1-D waveform, got shape {waveform.shape}"
                raise ValueError(msg)
            sample_rate = int(item.get("sample_rate") or 0)
            if sample_rate != _TARGET_SAMPLE_RATE:
                msg = f"ASRStage must provide {_TARGET_SAMPLE_RATE} Hz audio; received {sample_rate} Hz"
                raise ValueError(msg)
            clipped = waveform[: self.max_samples]
            prepared.append(torch.from_numpy(np.ascontiguousarray(clipped)))
            durations.append(min(max(int(clipped.size), _MIN_DURATION_SAMPLES), self.max_samples))
            normalized_languages.append(normalized_language)
            valid_indices.append(index)
            truncated.append(waveform.size > self.max_samples)
            audio_durations.append(float(waveform.size) / _TARGET_SAMPLE_RATE)

        if not prepared:
            return results

        pad_length = max([self.min_samples, *[int(waveform.shape[0]) for waveform in prepared]])
        padded = [pad_or_trim(waveform, pad_length) for waveform in prepared]
        bounded_durations = [min(duration, pad_length) for duration in durations]
        prompts = [self._prompt_config(language) for language in normalized_languages]
        predictions = self._transcribe_prepared(padded, bounded_durations, prompts)
        for valid_position, prediction in enumerate(predictions):
            item_index = valid_indices[valid_position]
            results[item_index] = ASRResult(
                text=str(prediction),
                extras={
                    "language_code": normalized_languages[valid_position],
                    "truncated": truncated[valid_position],
                    "audio_duration_sec": audio_durations[valid_position],
                    "max_duration_sec": self.max_duration_sec,
                },
            )

        return results


__all__ = ["IndicTranscribeTRTLLMASR"]
