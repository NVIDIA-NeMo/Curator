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

"""Faster-Whisper implementation of the shared ASR adapter."""

from __future__ import annotations

import ctypes
import gc
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from nemo_curator.models.audio.asr.base import ASRResult

_TARGET_SAMPLE_RATE = 16_000
_LANGUAGE_ALIASES = {
    "fil": "tl",
    "in": "id",
    "iw": "he",
    "ji": "yi",
    "jv": "jw",
    "nb": "no",
    "tl": "tl",
}


def _faster_whisper_stack() -> tuple[type, Any]:
    try:
        from faster_whisper import WhisperModel
        from faster_whisper.utils import download_model
    except ImportError as error:
        msg = "Faster-Whisper ASR requires the 'faster-whisper' package"
        raise ImportError(msg) from error
    return WhisperModel, download_model


def _whisper_model_class() -> type:
    return _faster_whisper_stack()[0]


def _download_whisper_model(model_id: str, revision: str | None) -> None:
    _faster_whisper_stack()[1](model_id, revision=revision)


def _load_cuda12_cublas() -> None:
    if sys.platform != "linux":
        return
    try:
        from nvidia.cublas import __path__ as cublas_path
    except ImportError:
        return

    # CTranslate2 dlopens CUDA 12 SONAMEs outside the pip library search path.
    lib_dir = Path(next(iter(cublas_path))) / "lib"
    for name in ("libcublasLt.so.12", "libcublas.so.12"):
        ctypes.CDLL(str(lib_dir / name), mode=ctypes.RTLD_LOCAL)


@dataclass
class FasterWhisperASR:
    """Run Faster-Whisper on mono 16 kHz waveforms prepared by ``ASRStage``."""

    model_id: str = "large-v3"
    revision: str | None = None
    compute_type: str = "float16"
    beam_size: int = 5
    vad_filter: bool = True
    # Faster-Whisper decodes 30 s windows. Without timestamp tokens it moves a fixed 30 s ahead after
    # each window, dropping words not yet written before the boundary, so longer audio is decoded with
    # timestamps unless without_timestamps is True. Audio with at most timestamps_min_duration_s of speech
    # (after vad_filter removes silence) is always decoded without them: in one window, timestamps can
    # finish a sentence cut off at the clip's end with words that were never spoken.
    without_timestamps: bool = False
    timestamps_min_duration_s: float = 30.0
    cpu_compute_type: str = "int8"
    _model: Any | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.model_id:
            msg = "FasterWhisperASR.model_id must be non-empty"
            raise ValueError(msg)

    def download_weights_on_node(self) -> None:
        """Populate Faster-Whisper's node-local cache without allocating a GPU."""
        _download_whisper_model(self.model_id, self.revision)

    def load_model(self, *, num_gpus: int) -> None:
        if not isinstance(num_gpus, int) or isinstance(num_gpus, bool) or num_gpus not in (0, 1):
            msg = f"num_gpus must be non-negative; FasterWhisperASR accepts only the integer 0 or 1, got {num_gpus!r}"
            raise ValueError(msg)
        if self._model is not None:
            return

        if num_gpus:
            _load_cuda12_cublas()

        device = "cuda" if num_gpus else "cpu"
        compute_type = self.compute_type if num_gpus else self.cpu_compute_type
        self._model = _whisper_model_class()(
            self.model_id,
            device=device,
            compute_type=compute_type,
            revision=self.revision,
        )

    def unload_model(self) -> None:
        self._model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:  # noqa: BLE001
            logger.debug("CUDA cache clear skipped: {}", exc)

    def transcribe_batch(self, items: list[dict[str, Any]]) -> list[ASRResult]:
        if self._model is None:
            msg = "FasterWhisperASR is not initialized; call load_model() first"
            raise RuntimeError(msg)

        results: list[ASRResult] = []
        for item in items:
            waveform = np.asarray(item.get("waveform"), dtype=np.float32)
            raw_language = str(item.get("language_code") or "").strip().lower()
            language = _LANGUAGE_ALIASES.get(raw_language, raw_language) or None
            if waveform.size == 0:
                results.append(ASRResult(text="", extras={"language_code": language}))
                continue
            if waveform.ndim != 1:
                msg = f"ASRStage must provide a mono 1-D waveform, got shape {waveform.shape}"
                raise ValueError(msg)
            sample_rate = int(item.get("sample_rate") or 0)
            if sample_rate != _TARGET_SAMPLE_RATE:
                msg = f"ASRStage must provide {_TARGET_SAMPLE_RATE} Hz audio; received {sample_rate} Hz"
                raise ValueError(msg)

            audio = np.ascontiguousarray(waveform)
            options = {"language": language, "beam_size": self.beam_size, "vad_filter": self.vad_filter}
            use_timestamps = (
                not self.without_timestamps and waveform.size > self.timestamps_min_duration_s * _TARGET_SAMPLE_RATE
            )
            segments, info = self._model.transcribe(audio, without_timestamps=not use_timestamps, **options)
            if use_timestamps and info.duration_after_vad <= self.timestamps_min_duration_s:
                # VAD left at most one window of speech. Segments are decoded lazily, so the first call
                # cost only VAD and feature extraction.
                segments, _ = self._model.transcribe(audio, without_timestamps=True, **options)
            # Segment texts carry their own leading space (none in CJK), as in Whisper's full-text decode.
            text = "".join(segment.text for segment in segments).strip()
            results.append(ASRResult(text=text, extras={"language_code": language}))
        return results
