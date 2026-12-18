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

"""Batched ASR with Transformers acoustic transducers and prompted generation models."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from nemo_curator.models.asr.base import ASRResult

if TYPE_CHECKING:
    import numpy as np

_SAMPLE_RATE = 16000


@dataclass
class TransformersASRAdapter:
    """Select the Transformers auto class by its decoding interface.

    A successful empty transcript remains a valid ASRResult. Malformed model
    output and inference failures raise before results reach downstream filters.
    """

    model_id: str
    architecture: Literal["multimodal_lm", "speech_seq2seq", "tdt"]
    revision: str | None = None
    request_kwargs: dict[str, Any] = field(default_factory=dict)
    decode_kwargs: dict[str, Any] = field(default_factory=lambda: {"skip_special_tokens": True})
    max_new_tokens: int = 96
    _model: Any = field(default=None, init=False, repr=False)
    _processor: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.architecture not in ("speech_seq2seq", "multimodal_lm", "tdt") or self.max_new_tokens < 1:
            msg = "Expected a supported ASR architecture and positive token limit"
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
            msg = "TransformersASRAdapter supports at most one GPU per worker"
            raise ValueError(msg)
        self._processor = transformers.AutoProcessor.from_pretrained(self.model_id, revision=self.revision)
        factory_name = {
            "multimodal_lm": "AutoModelForMultimodalLM",
            "speech_seq2seq": "AutoModelForSpeechSeq2Seq",
            "tdt": "AutoModelForTDT",
        }[self.architecture]
        factory = getattr(transformers, factory_name)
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
            if self.architecture == "tdt":
                texts, unfinished = self._transcribe_frames(waves)
            else:
                texts, unfinished = self._transcribe_prompt(waves)
        if isinstance(texts, str):
            texts = [texts]
        if (
            not isinstance(texts, (list, tuple))
            or len(texts) != len(items)
            or any(not isinstance(t, str) for t in texts)
        ):
            msg = "ASR processor did not return one string per input"
            raise ValueError(msg)
        return [
            ASRResult(text="", skipped=True, skip_reason="unfinished_generation")
            if i in unfinished
            else ASRResult(text=t)
            for i, t in enumerate(texts)
        ]

    def _transcribe_frames(self, waves: list[np.ndarray]) -> tuple[list[str], set[int]]:
        # Transducers consume encoder frames and have no generated EOS or text prompt.
        inputs = self._processor(
            audio=waves,
            sampling_rate=_SAMPLE_RATE,
            return_tensors="pt",
            return_attention_mask=True,
            **self.request_kwargs,
        ).to(self._model.device, self._model.dtype)
        output = self._model.generate(**inputs, return_dict_in_generate=True)
        sequences = output.sequences
        if sequences.ndim != 2 or sequences.shape[0] != len(waves):  # noqa: PLR2004
            msg = "Expected one transducer sequence per input"
            raise ValueError(msg)
        if output.durations.shape != sequences.shape or (output.durations < 0).any():
            msg = "Expected one nonnegative frame advance per transducer token"
            raise ValueError(msg)
        required = self._model.encoder._get_subsampling_output_length(inputs["attention_mask"].sum(-1))
        unfinished = (output.durations.sum(-1) < required).nonzero().flatten().tolist()
        return self._processor.decode(sequences, **self.decode_kwargs), set(unfinished)

    def _transcribe_prompt(self, waves: list[np.ndarray]) -> tuple[list[str], set[int]]:
        import torch

        inputs = self._processor.apply_transcription_request(audio=waves, **self.request_kwargs).to(
            self._model.device, self._model.dtype
        )
        # Forced EOS at the token limit would make unfinished generations look complete.
        ids = self._model.generate(
            **inputs, max_new_tokens=self.max_new_tokens, do_sample=False, forced_eos_token_id=None
        )
        prompt_key = "decoder_input_ids" if self.architecture == "speech_seq2seq" else "input_ids"
        generated = ids[:, inputs[prompt_key].shape[1] :]
        chunks = inputs.get("audio_chunk_index")
        owners = list(range(len(waves))) if chunks is None else [owner for owner, _ in chunks]
        eos = self._model.generation_config.eos_token_id
        if eos is None or ids.shape[0] != len(owners) or set(owners) != set(range(len(waves))):
            msg = "Cannot verify generation completion for every transcription request"
            raise ValueError(msg)
        completed = torch.isin(generated, torch.as_tensor(eos, device=ids.device)).any(dim=1).tolist()
        unfinished = {owner for owner, done in zip(owners, completed, strict=True) if not done}
        if chunks is None:
            texts = self._processor.decode(generated, **self.decode_kwargs)
        else:
            texts = self._processor.decode(ids, audio_chunk_index=chunks, **self.decode_kwargs)
        return texts, unfinished
