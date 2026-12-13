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

"""Batched Fourier and Cohere inference with Transformers transcription requests."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from nemo_curator.models.asr.base import ASRResult

_SAMPLE_RATE = 16000


@dataclass
class TranscriptionRequestASR:
    """Fourier decodes generated IDs after the prompt; Cohere reassembles audio chunks.

    A successful empty transcript remains a valid ASRResult. Malformed model
    output and inference failures raise before results reach downstream filters.
    """

    model_id: str
    family: Literal["fourier", "cohere"]
    revision: str | None = None
    language: str = "en"
    max_new_tokens: int = 96
    _model: Any = field(default=None, init=False, repr=False)
    _processor: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.family not in ("cohere", "fourier") or self.max_new_tokens < 1:
            msg = "Expected a supported transcription-request family and positive token limit"
            raise ValueError(msg)

    def download_weights_on_node(self) -> None:
        from huggingface_hub import snapshot_download

        if not Path(self.model_id).is_dir():
            snapshot_download(
                self.model_id,
                revision=self.revision,
                allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken", "*.jinja"],
            )

    def load_model(self, *, num_gpus: int) -> None:
        import torch
        import transformers

        if num_gpus not in (0, 1):
            msg = "TranscriptionRequestASR supports at most one GPU per worker"
            raise ValueError(msg)
        self._processor = transformers.AutoProcessor.from_pretrained(self.model_id, revision=self.revision)
        factory = (
            transformers.AutoModelForSpeechSeq2Seq
            if self.family == "cohere"
            else transformers.AutoModelForMultimodalLM
        )
        self._model = (
            factory.from_pretrained(
                self.model_id, revision=self.revision, dtype=torch.bfloat16 if num_gpus else torch.float32
            )
            .to("cuda" if num_gpus else "cpu")
            .eval()
        )

    def unload_model(self) -> None:
        self._model = self._processor = None

    def transcribe_batch(self, items: list[dict[str, Any]]) -> list[ASRResult]:
        import numpy as np
        import torch

        if self._model is None:
            msg = "ASR adapter has not been loaded"
            raise RuntimeError(msg)
        if not items:
            return []
        waves = [np.asarray(item["waveform"]) for item in items]
        if any(
            item["sample_rate"] != _SAMPLE_RATE or w.ndim != 1 or not w.size or not np.isfinite(w).all()
            for item, w in zip(items, waves, strict=True)
        ):
            msg = "Transcription request requires finite nonempty mono 16 kHz input"
            raise ValueError(msg)
        with torch.inference_mode():
            inputs = self._processor.apply_transcription_request(audio=waves, language=self.language).to(
                self._model.device, self._model.dtype
            )
            # A forced EOS at the token limit would make an unfinished sequence look complete.
            ids = self._model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=False, forced_eos_token_id=None
            )
            if self.family == "cohere":
                chunks = inputs["audio_chunk_index"]
                owners = [sample for sample, _ in chunks]
                prompt_length = inputs["decoder_input_ids"].shape[1]
                texts = self._processor.decode(ids, skip_special_tokens=True, audio_chunk_index=chunks)
            else:
                owners = list(range(len(items)))
                prompt_length = inputs.input_ids.shape[1]
                texts = self._processor.decode(ids[:, prompt_length:], return_format="transcription_only")
            eos = self._model.generation_config.eos_token_id
            rows, _ = ids.shape
            if eos is None or rows != len(owners) or set(owners) != set(range(len(items))):
                msg = "Cannot verify generation completion for every transcription request"
                raise ValueError(msg)
            eos_ids = torch.as_tensor(eos, device=ids.device)
            completed = torch.isin(ids[:, prompt_length:], eos_ids).any(dim=1).tolist()
            unfinished = {owner for owner, done in zip(owners, completed, strict=True) if not done}
        if isinstance(texts, str):
            texts = [texts]
        if len(texts) != len(items) or any(not isinstance(t, str) for t in texts):
            msg = "ASR processor did not return one string per input"
            raise ValueError(msg)
        return [
            ASRResult(text="", skipped=True, skip_reason="unfinished_generation")
            if i in unfinished
            else ASRResult(text=t)
            for i, t in enumerate(texts)
        ]
