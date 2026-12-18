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

"""Use Nemotron diarization speaker activity as a channel-local VAD adapter."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from nemo_curator.models.audio.vad.base import VADResult, VADSegment

_RATE = 16000


@dataclass
class NemotronDiarizationVAD:
    """Report sustained maximum-speaker posterior activity in source-relative seconds."""

    model_id: str = "nvidia/Nemotron-3-Diarization"
    revision: str | None = None
    threshold: float = 0.8
    min_active_seconds: float = 0.5
    short_window_seconds: float = 2
    short_min_active_seconds: float = 0.25
    _model: Any = field(default=None, init=False, repr=False)
    _processor: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not (
            0 < self.threshold <= 1
            and all(
                0 < v < math.inf
                for v in (self.min_active_seconds, self.short_window_seconds, self.short_min_active_seconds)
            )
        ):
            msg = "Invalid diarization posterior threshold or sustained activity duration"
            raise ValueError(msg)

    def download_weights_on_node(self) -> None:
        from huggingface_hub import snapshot_download

        if not Path(self.model_id).is_dir():
            snapshot_download(self.model_id, revision=self.revision, allow_patterns=["*.json", "*.safetensors"])

    def load_model(self, *, num_gpus: int) -> None:
        import torch
        from transformers import AutoModelForAudioFrameClassification, AutoProcessor

        if num_gpus not in (0, 1):
            msg = "NemotronDiarizationVAD supports at most one GPU per worker"
            raise ValueError(msg)
        self._processor = AutoProcessor.from_pretrained(self.model_id, revision=self.revision)
        self._model = (
            AutoModelForAudioFrameClassification.from_pretrained(
                self.model_id, revision=self.revision, dtype=torch.bfloat16 if num_gpus else torch.float32
            )
            .to("cuda" if num_gpus else "cpu")
            .eval()
        )

    def unload_model(self) -> None:
        self._model = self._processor = None

    def _segments(self, peak: np.ndarray, mask: np.ndarray, duration: float) -> VADResult:
        if peak.shape == mask.shape:
            peak = peak[mask]
        elif not mask.all():
            msg = "Cannot map padded diarization outputs to valid frames"
            raise ValueError(msg)
        if peak.ndim != 1 or not peak.size or not np.isfinite(peak).all():
            msg = "Diarization returned no valid finite frame posteriors"
            raise ValueError(msg)
        edges = np.diff(np.pad((peak >= self.threshold).astype(np.int8), (1, 1)))
        minimum = self.short_min_active_seconds if duration <= self.short_window_seconds else self.min_active_seconds
        intervals = [
            VADSegment(float(a / len(peak) * duration), float(b / len(peak) * duration))
            for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)
            if (b - a) / len(peak) * duration >= minimum
        ]
        return VADResult(segments=intervals)

    def detect_batch(self, items: list[dict[str, Any]]) -> list[VADResult]:
        import torch
        from scipy.signal import resample_poly

        if self._model is None:
            msg = "Diarization adapter is not loaded"
            raise RuntimeError(msg)
        if not items:
            return []
        waves = []
        seconds = []
        for item in items:
            wave = np.asarray(item["waveform"])
            rate = item["sample_rate"]
            if wave.ndim != 1 or not wave.size or not np.isfinite(wave).all() or type(rate) is not int or rate <= 0:
                msg = "Diarization requires finite nonempty mono audio and a positive sample rate"
                raise ValueError(msg)
            seconds.append(wave.size / rate)
            gcd = math.gcd(rate, _RATE)
            waves.append(resample_poly(wave, _RATE // gcd, rate // gcd) if rate != _RATE else wave)
        with torch.inference_mode():
            inputs = self._processor(waves, sampling_rate=_RATE, return_tensors="pt", padding=True).to(
                self._model.device, self._model.dtype
            )
            logits = self._model(**inputs).logits.float()
            if not logits.isfinite().all():
                msg = "Diarization returned nonfinite logits"
                raise ValueError(msg)
            peaks = logits.sigmoid().amax(-1).cpu().numpy()
            masks = inputs.attention_mask.bool().cpu().numpy()
        return [self._segments(p, m, d) for p, m, d in zip(peaks, masks, seconds, strict=True)]
