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

"""NeMo Framework ASR behind the shared :class:`ASRAdapter` contract."""

from __future__ import annotations

import gc
from copy import deepcopy
from dataclasses import dataclass, field
from numbers import Integral
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
import torch
from omegaconf import open_dict

from nemo_curator.models.audio.asr.base import ASRResult

# Languages nvidia/parakeet-tdt-0.6b-v3 transcribes; set them as ASRStage.supported_language_codes.
PARAKEET_TDT_0_6B_V3_LANGS: frozenset[str] = frozenset(
    [
        "bg",
        "cs",
        "da",
        "de",
        "el",
        "en",
        "es",
        "et",
        "fi",
        "fr",
        "hr",
        "hu",
        "it",
        "lt",
        "lv",
        "mt",
        "nl",
        "pl",
        "pt",
        "ro",
        "ru",
        "sk",
        "sl",
        "sv",
        "uk",
    ]
)


def _nemo_asr_module() -> Any:  # noqa: ANN401
    try:
        import nemo.collections.asr as nemo_asr
    except ImportError as exc:
        msg = "NeMoASRAdapter requires the audio_common extra: uv sync --extra audio_common"
        raise ImportError(msg) from exc
    return nemo_asr


def _extract_nemo_transcription_texts(outputs: object) -> list[str]:
    """Extract text from the output shapes used by supported NeMo ASR models."""
    if isinstance(outputs, tuple):
        outputs = outputs[0]
    if outputs is None:
        return []
    if not isinstance(outputs, list):
        msg = f"Unsupported NeMo transcription output type: {type(outputs).__name__}"
        raise TypeError(msg)

    texts: list[str] = []
    for output in outputs:
        primary = (output[0] if output else "") if isinstance(output, list) else output
        text = getattr(primary, "text", primary)
        if not isinstance(text, str):
            msg = f"Unsupported NeMo transcription item type: {type(primary).__name__}"
            raise TypeError(msg)
        texts.append(text)
    return texts


@dataclass
class NeMoASRAdapter:
    """Run a pretrained NeMo checkpoint using waveforms prepared by ``ASRStage``.

    Args:
        model_id: Pretrained NeMo ASR checkpoint name.
        num_workers: Data-loader workers used by NeMo's transcription call.
        verbose: Forward NeMo transcription progress output.
        enable_local_attention: Convert a compatible FastConformer checkpoint
            from global to local attention after loading.
        local_attention_context_size: Left and right local-attention context.
        use_cuda_graph_decoder: Override NeMo's RNNT CUDA-graph decoder. Leave
            as ``None`` to preserve the checkpoint default, or, when
            ``decoder_type`` is set, to enable CUDA graphs. Set to ``False``
            on GPU/driver combinations that do not support NeMo's label-loop
            CUDA graph implementation.
        refresh_cache: Forward NeMo's checkpoint cache refresh flag.
        strict: Forward NeMo's strict checkpoint loading flag.
        decoder_type: Apply Curator's greedy decoding config for ``"ctc"`` or
            ``"rnnt"`` after loading (needed for timestamps). ``None`` keeps the
            checkpoint's decoding config. On a hybrid TDT/CTC checkpoint it also
            selects which head decodes.
        timestamps: Return per-word (or per-char) timestamps in
            ``ASRResult.extras["words"]`` as ``{"word", "start", "end",
            "confidence"}`` dicts in seconds; the text is then the joined words.
        timestamp_type: ``"word"`` or ``"char"`` timestamps.
        word_confidence: Include per-word confidence when ``timestamps`` is on.
    """

    _DEFAULT_FASTCONFORMER_CTC_MODEL: ClassVar[str] = "nvidia/stt_en_fastconformer_ctc_large"
    _DEFAULT_SAMPLE_RATE: ClassVar[int] = 16_000
    _ATTENTION_CONTEXT_DIRECTIONS: ClassVar[int] = 2

    model_id: str = _DEFAULT_FASTCONFORMER_CTC_MODEL
    num_workers: int = 0
    empty_audio_marks_skip: bool = True
    verbose: bool = False
    enable_local_attention: bool = False
    local_attention_context_size: tuple[int, int] = (128, 128)
    use_cuda_graph_decoder: bool | None = None
    refresh_cache: bool = False
    strict: bool = True
    decoder_type: Literal["ctc", "rnnt"] | None = None
    timestamps: bool = False
    timestamp_type: Literal["word", "char"] = "word"
    word_confidence: bool = True
    _model: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.num_workers < 0:
            msg = "NeMoASRAdapter.num_workers must be non-negative"
            raise ValueError(msg)
        try:
            context_size = tuple(self.local_attention_context_size)
        except TypeError as exc:
            msg = "NeMoASRAdapter.local_attention_context_size must contain two positive integers"
            raise ValueError(msg) from exc
        if len(context_size) != self._ATTENTION_CONTEXT_DIRECTIONS or any(
            isinstance(value, bool) or not isinstance(value, Integral) or value <= 0 for value in context_size
        ):
            msg = "NeMoASRAdapter.local_attention_context_size must contain two positive integers"
            raise ValueError(msg)
        self.local_attention_context_size = (int(context_size[0]), int(context_size[1]))
        if self.decoder_type not in {None, "ctc", "rnnt"}:
            msg = f"NeMoASRAdapter.decoder_type must be 'ctc', 'rnnt' or None, got {self.decoder_type!r}"
            raise ValueError(msg)
        if self.timestamp_type not in {"word", "char"}:
            msg = f"NeMoASRAdapter.timestamp_type must be 'word' or 'char', got {self.timestamp_type!r}"
            raise ValueError(msg)
        if self.timestamps and self.decoder_type is None:
            msg = "NeMoASRAdapter.timestamps requires decoder_type ('ctc' or 'rnnt')"
            raise ValueError(msg)

    def download_weights_on_node(self) -> None:
        """Download a pretrained checkpoint without allocating a GPU model."""
        if self.model_id.endswith(".nemo"):
            if not Path(self.model_id).is_file():
                msg = f"Local NeMo checkpoint not found: {self.model_id}"
                raise FileNotFoundError(msg)
            return
        _nemo_asr_module().models.ASRModel.from_pretrained(model_name=self.model_id, return_model_file=True)

    def _load_checkpoint(self, device: Any) -> Any:  # noqa: ANN401
        if self.model_id.endswith(".nemo"):
            if not Path(self.model_id).is_file():
                msg = f"Local NeMo checkpoint not found: {self.model_id}"
                raise FileNotFoundError(msg)
            return _nemo_asr_module().models.ASRModel.restore_from(
                restore_path=self.model_id,
                map_location=device,
                strict=self.strict,
            )
        return _nemo_asr_module().models.ASRModel.from_pretrained(
            model_name=self.model_id,
            map_location=device,
            refresh_cache=self.refresh_cache,
            strict=self.strict,
        )

    def load_model(self, *, num_gpus: int) -> None:
        """Load one worker-local model on the device requested by ``ASRStage``."""
        if self._model is not None:
            return
        if isinstance(num_gpus, bool) or not isinstance(num_gpus, Integral) or num_gpus not in {0, 1}:
            msg = f"NeMoASRAdapter requires num_gpus to be 0 or 1, got {num_gpus!r}"
            raise ValueError(msg)

        device = torch.device("cuda" if num_gpus else "cpu")
        model = self._load_checkpoint(device)
        if self.enable_local_attention:
            self._configure_local_attention(model)
        if self.decoder_type is not None:
            self._configure_decoding(model)
        elif self.use_cuda_graph_decoder is not None:
            self._configure_rnnt_cuda_graph_decoder(model)
        eval_model = getattr(model, "eval", None)
        if callable(eval_model):
            eval_model()
        self._model = model

    def _configure_local_attention(self, model: Any) -> None:  # noqa: ANN401
        change_attention_model = getattr(model, "change_attention_model", None)
        change_subsampling_chunking = getattr(model, "change_subsampling_conv_chunking_factor", None)
        encoder = getattr(model, "encoder", None)
        encoder_change_attention = getattr(encoder, "change_attention_model", None)
        encoder_change_subsampling = getattr(encoder, "change_subsampling_conv_chunking_factor", None)
        if (
            not callable(change_attention_model)
            or not callable(change_subsampling_chunking)
            or not callable(encoder_change_attention)
            or not callable(encoder_change_subsampling)
        ):
            msg = f"NeMo checkpoint {self.model_id!r} does not support FastConformer local-attention conversion"
            raise TypeError(msg)
        change_attention_model(
            self_attention_model="rel_pos_local_attn",
            att_context_size=list(self.local_attention_context_size),
        )
        change_subsampling_chunking(1)

    def _configure_rnnt_cuda_graph_decoder(self, model: Any) -> None:  # noqa: ANN401
        """Override the CUDA-graph setting on a compatible NeMo RNNT decoder."""
        change_decoding_strategy = getattr(model, "change_decoding_strategy", None)
        model_cfg = getattr(model, "cfg", None)
        decoding_cfg = getattr(model_cfg, "decoding", None)
        greedy_cfg = getattr(decoding_cfg, "greedy", None)
        if not callable(change_decoding_strategy) or decoding_cfg is None or greedy_cfg is None:
            msg = f"NeMo checkpoint {self.model_id!r} does not expose a configurable RNNT decoder"
            raise TypeError(msg)

        decoding_cfg = deepcopy(decoding_cfg)
        with open_dict(decoding_cfg.greedy):
            decoding_cfg.greedy.use_cuda_graph_decoder = self.use_cuda_graph_decoder
            decoding_cfg.greedy.allow_cuda_graphs = self.use_cuda_graph_decoder
        change_decoding_strategy(decoding_cfg=decoding_cfg)

    def _configure_decoding(self, model: Any) -> None:  # noqa: ANN401
        """Apply greedy CTC/RNNT decoding with optional timestamps and word confidence."""
        from nemo.collections.asr.parts.submodules.ctc_decoding import CTCDecodingConfig
        from nemo.collections.asr.parts.submodules.rnnt_decoding import RNNTDecodingConfig

        use_cuda_graphs = self.use_cuda_graph_decoder is not False
        if self.decoder_type == "ctc":
            decoding_cfg = CTCDecodingConfig()
            decoding_cfg.strategy = "greedy_batch"
            decoding_cfg.greedy.allow_cuda_graphs = use_cuda_graphs
        else:
            decoding_cfg = RNNTDecodingConfig()
            decoding_cfg.rnnt_timestamp_type = self.timestamp_type
            decoding_cfg.greedy.use_cuda_graph_decoder = use_cuda_graphs
        decoding_cfg.preserve_alignments = self.timestamps
        decoding_cfg.compute_timestamps = self.timestamps
        decoding_cfg.greedy.compute_timestamps = self.timestamps
        decoding_cfg.confidence_cfg.preserve_word_confidence = self.word_confidence
        # A hybrid TDT/CTC checkpoint decodes with its RNNT head unless told which head to use.
        if hasattr(model, "ctc_decoder"):
            model.change_decoding_strategy(decoding_cfg=decoding_cfg, decoder_type=self.decoder_type)
        else:
            model.change_decoding_strategy(decoding_cfg=decoding_cfg)

    def _words(self, hypothesis: Any) -> list[dict[str, Any]]:  # noqa: ANN401
        """Convert one NeMo hypothesis' frame-offset timestamps to seconds."""
        model_cfg = self._model.cfg
        subsampling_factor = int(model_cfg.encoder.get("subsampling_factor", 4))
        time_stride = subsampling_factor * model_cfg.preprocessor.window_stride
        # NeMo RNNT offsets lead the audio by one 80 ms frame; CTC offsets do not.
        shift = 0.08 if self.decoder_type == "rnnt" else 0.0
        confidences = hypothesis.word_confidence if self.word_confidence else None
        words = []
        for index, stamp in enumerate(hypothesis.timestamp[self.timestamp_type]):
            confidence = None
            if confidences is not None and index < len(confidences):
                value = confidences[index]
                confidence = round(float(value), 4)
            words.append(
                {
                    "word": stamp.get("word", stamp.get("char", "")),
                    "start": round(max(0.0, stamp["start_offset"] * time_stride - shift), 3),
                    "end": round(max(0.0, stamp["end_offset"] * time_stride - shift), 3),
                    "confidence": confidence,
                }
            )
        return words

    def unload_model(self) -> None:
        """Release worker-local model and CUDA cache state."""
        self._model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _transcribe_waveforms(self, waveforms: list[np.ndarray]) -> list[str]:
        """Run one NeMo call for the batch already bounded by ``ASRStage``."""
        outputs = self._model.transcribe(
            audio=waveforms,
            batch_size=len(waveforms),
            return_hypotheses=False,
            num_workers=self.num_workers,
            verbose=self.verbose,
        )
        texts = _extract_nemo_transcription_texts(outputs)
        if len(texts) != len(waveforms):
            msg = f"NeMo returned {len(texts)} transcriptions for {len(waveforms)} inputs"
            raise RuntimeError(msg)
        return texts

    def _transcribe_with_timestamps(self, waveforms: list[np.ndarray]) -> list[ASRResult]:
        """Run one NeMo call returning hypotheses; text is the joined timestamped words."""
        hypotheses = self._model.transcribe(
            audio=waveforms,
            batch_size=len(waveforms),
            return_hypotheses=True,
            timestamps=True,
            num_workers=self.num_workers,
            verbose=self.verbose,
        )
        if isinstance(hypotheses, tuple):
            hypotheses = hypotheses[0]
        if len(hypotheses) != len(waveforms):
            msg = f"NeMo returned {len(hypotheses)} transcriptions for {len(waveforms)} inputs"
            raise RuntimeError(msg)
        results = []
        for hypothesis in hypotheses:
            words = self._words(hypothesis)
            text = " ".join(word["word"] for word in words).replace("⁇", "")
            results.append(ASRResult(text=text, extras={"words": words}))
        return results

    def transcribe_batch(self, items: list[dict[str, Any]]) -> list[ASRResult]:
        """Transcribe one adapter call while preserving input order."""
        if not items:
            return []
        if self._model is None:
            msg = "NeMoASRAdapter is not initialized; call load_model() first"
            raise RuntimeError(msg)

        valid_indices: list[int] = []
        waveforms: list[np.ndarray] = []
        for index, item in enumerate(items):
            waveform = np.asarray(item.get("waveform"), dtype=np.float32)
            if waveform.size == 0:
                continue
            if waveform.ndim != 1:
                msg = f"ASRStage must provide a mono 1-D waveform, got shape {waveform.shape}"
                raise ValueError(msg)
            sample_rate = int(item.get("sample_rate") or 0)
            if sample_rate != self._DEFAULT_SAMPLE_RATE:
                msg = (
                    f"ASRStage must provide {self._DEFAULT_SAMPLE_RATE} Hz audio for {self.model_id!r}; "
                    f"received {sample_rate} Hz"
                )
                raise ValueError(msg)
            waveforms.append(np.ascontiguousarray(waveform))
            valid_indices.append(index)

        results = [
            ASRResult(
                text="",
                skipped=self.empty_audio_marks_skip,
                skip_reason="empty_audio" if self.empty_audio_marks_skip else None,
            )
            for _ in items
        ]
        if not waveforms:
            return results

        if self.timestamps:
            transcribed = self._transcribe_with_timestamps(waveforms)
        else:
            transcribed = [ASRResult(text=text) for text in self._transcribe_waveforms(waveforms)]
        for index, result in zip(valid_indices, transcribed, strict=True):
            results[index] = result
        return results
