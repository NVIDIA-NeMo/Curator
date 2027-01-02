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

"""Generic audio ASR Curator stage with a pluggable adapter.

Curator-side glue validates I/O, resolves per-task language, and writes
predictions. The concrete adapter is resolved at runtime from
``adapter_target`` via ``hydra.utils.get_class``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Real
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

import numpy as np
import torch
import torchaudio
from loguru import logger

from nemo_curator.models.audio.asr.base import ASRAdapter, ASRResult
from nemo_curator.stages.audio._agent._agent_ready import (
    AgentReady,
    ConditionalWrite,
    Gates,
    IOSpec,
    StageContract,
    StaticHints,
)
from nemo_curator.stages.audio._agent._residency import (
    InputResidency,  # runtime import: the agent catalog resolves it
    scoped_audio_io_specs,
)
from nemo_curator.stages.audio.common import add_stage_metrics, read_in_threads, record_call_metrics
from nemo_curator.stages.audio.inference.base import (
    _CANONICAL_AUDIO_FILEPATH_KEY,
    _CHANNEL_FIRST_DIMENSIONS,
    AdapterInferenceStage,
    _inference_audio_read_specs,
)
from nemo_curator.stages.audio.model_input_segmentation import (
    AudioSegment,
    plan_audio_segments,
    resolve_max_model_input_duration,
)
from nemo_curator.stages.audio.utils import set_note
from nemo_curator.stages.resources import Resources

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from nemo_curator.tasks import AudioTask

_MONO_DIMENSIONS = 1


# ISO code -> human-readable name; the adapter receives the resolved name.
_LANG_CODE_TO_NAME: dict[str, str] = {
    "ar": "Arabic",
    "bg": "Bulgarian",
    "bn": "Bengali",
    "cs": "Czech",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "et": "Estonian",
    "fa": "Persian",
    "fi": "Finnish",
    "fil": "Filipino",
    "fr": "French",
    "gu": "Gujarati",
    "he": "Hebrew",
    "hi": "Hindi",
    "hr": "Croatian",
    "hu": "Hungarian",
    "id": "Indonesian",
    "it": "Italian",
    "ja": "Japanese",
    "kn": "Kannada",
    "ko": "Korean",
    "lt": "Lithuanian",
    "lv": "Latvian",
    "mk": "Macedonian",
    "ml": "Malayalam",
    "mr": "Marathi",
    "ms": "Malay",
    "mt": "Maltese",
    "nl": "Dutch",
    "no": "Norwegian",
    "pa": "Punjabi",
    "pl": "Polish",
    "pt": "Portuguese",
    "ro": "Romanian",
    "ru": "Russian",
    "sk": "Slovak",
    "sl": "Slovenian",
    "sr": "Serbian",
    "sv": "Swedish",
    "ta": "Tamil",
    "te": "Telugu",
    "th": "Thai",
    "tl": "Filipino",  # Qwen3-ASR registers Tagalog as Filipino; Whisper reads the code, not this name
    "tr": "Turkish",
    "uk": "Ukrainian",
    "ur": "Urdu",
    "vi": "Vietnamese",
    "yue": "Cantonese",
    "zh": "Chinese",
}

_SKIP_ME_KEY = "_skipme"
_NOTES_KEY = "additional_notes"
_PADDED_SECONDS_REL_TOL = 1e-12
_PADDED_SECONDS_ABS_TOL = 1e-9


class _AudioPreparationError(RuntimeError):
    """A task's audio could not be prepared and ``fail_on_audio_error`` asks the run to fail."""


def _shift_words(words: list[dict[str, Any]], offset: float) -> list[dict[str, Any]]:
    """Return word timestamps moved by ``offset`` seconds."""
    if not offset:
        return list(words)
    return [
        {**word, "start": round(word["start"] + offset, 3), "end": round(word["end"] + offset, 3)} for word in words
    ]


def _header_seconds(audio_filepath: str) -> float | None:
    """Return the length the decoder's header probe reports, or None if it cannot tell."""
    # torchaudio.load decodes with torchcodec, so probe with it too; torchcodec is a Linux-only dependency.
    from torchcodec.decoders import AudioDecoder

    try:
        return AudioDecoder(audio_filepath).metadata.duration_seconds_from_header
    except Exception:  # noqa: BLE001 - run_inference reports files it cannot decode
        return None


@dataclass
class ASRStage(AgentReady, AdapterInferenceStage[ASRAdapter]):
    """Audio speech-recognition stage with a pluggable adapter.

    The stage writes ``pred_text_key``, a note under ``additional_notes`` for
    every row it sends to the adapter (the model, or why the row's language
    was skipped) and the optional control column ``_skipme``. When
    ``extras_key`` is configured, it also writes non-empty adapter metadata as
    one nested dictionary under that key.

    Audio longer than ``max_inference_duration_s`` is split into model-safe
    segments and stitched back to one result per parent row; ``None`` sends
    each input to the model whole, however long, in an adapter call of its own
    when it exceeds ``max_audio_sec_per_actor``. Every
    segment prepared by one backend-provided ``process_batch`` call is packed
    into adapter calls bounded by ``max_audio_sec_per_actor``. Enabling
    ``local_bucketing`` first orders those segments by duration to reduce GPU
    padding; disabling it preserves their input order.

    Word timestamps: when the adapter returns ``extras["words"]`` (for example
    ``NeMoASRAdapter(timestamps=True)``) and ``words_key`` is set, the stage
    writes those ``{"word", "start", "end", "confidence"}`` entries (seconds,
    relative to the transcribed audio) under ``words_key``.

    Nested items: with ``nested_key`` set, the stage transcribes each mapping
    in ``task.data[nested_key]`` instead of the task audio and writes
    ``pred_text_key`` (and ``words_key``) into that mapping. With
    ``nested_audio="file"`` each mapping supplies its own ``audio_filepath_key``
    (e.g. ``split_metadata`` from ``SplitLongAudioStage``), and the files are
    decoded and transcribed in groups of about ``max_audio_sec_per_actor``
    seconds (by the decoder's header duration; a file of unknown length is
    transcribed alone); with
    ``nested_audio="slice"`` each mapping's ``start``/``end`` seconds select a
    slice of the task audio, mappings shorter than ``min_nested_duration_s``
    are left untouched, and word times are shifted to the task timeline. The
    task file is ``audio_filepath_key``, or ``audio_filepath`` when the row has
    no such key; a row with no path is left untouched.
    Nested mode writes no ``_skipme``/notes control columns.
    ``nested_on_error`` decides what a failing transcription call does:
    ``"retry"`` (the default) transcribes that group's mappings one at a time
    and leaves a mapping that still fails with empty text and words;
    ``"raise"`` fails the batch with a ``ValueError`` naming the rows' audio.
    Audio that cannot be prepared (an unreadable file, or in-memory audio without
    a valid sample rate) follows ``fail_on_audio_error`` in both modes.

    ``audio_read_threads`` reads a batch's audio files on that many threads
    before inference; the default 1 reads each file in turn.

    ``keep_waveform`` keeps the in-memory waveform in the row after
    transcription; the default False drops it to free memory, in plain and
    nested slice mode.

    A row whose ``read_error_key`` is true has no audio (a reader's placeholder
    for an unreadable recording). It is not sent to the adapter: it gets an
    empty ``pred_text_key``, a note, and ``_skipme`` if that is not already set.

    Reference text: with ``reference_text_key`` set, a row's non-blank text
    under that key (an existing transcript of the audio, such as a human one)
    reaches the adapter as the item's ``reference_text``, for an adapter whose
    prompt uses it (``QwenOmniASRAdapter`` fills ``{transcript}``). The stage
    only reads the key. A row split into several segments is sent without
    it, because the text covers the whole row; nested mode does not read it,
    so the key cannot be combined with ``nested_key``.
    """

    # Adapter selection.
    adapter_target: str
    model_id: str
    max_audio_sec_per_actor: float
    name: str = "ASR_inference"

    # Task I/O keys.
    audio_filepath_key: str = "resampled_audio_filepath"
    waveform_key: str | None = None
    sample_rate_key: str = "sampling_rate"
    target_sample_rate: int = 16000
    keep_waveform: bool = False
    source_lang_key: str = "source_lang"
    default_language: str | None = None
    supported_language_codes: list[str] | None = None
    pred_text_key: str = "pred_text"
    language_key: str | None = None
    extras_key: str | None = None
    skip_me_key: str = _SKIP_ME_KEY
    notes_key: str = _NOTES_KEY
    unsupported_language_marks_skip: bool = True
    unsupported_language_skip_reason: str | None = None
    preserve_existing_skip: bool = False
    missing_language_is_unsupported: bool = False

    skip_if_output_exists: bool = False
    fail_on_audio_error: bool = False

    prefetch_fail_on_error: bool = True

    adapter_kwargs: dict[str, Any] = field(default_factory=dict, repr=False)  # may hold credentials such as hf_token

    resources: Resources = field(default_factory=lambda: Resources(gpus=1.0))
    batch_size: int = 32
    max_inference_duration_s: float | None = 2400.0
    local_bucketing: bool = False
    num_workers_override: int | None = None
    read_error_key: str = "read_error"
    words_key: str | None = field(default=None, kw_only=True)
    nested_key: str | None = field(default=None, kw_only=True)
    nested_audio: Literal["file", "slice"] = field(default="file", kw_only=True)
    min_nested_duration_s: float = field(default=0.0, kw_only=True)
    nested_on_error: Literal["retry", "raise"] = field(default="retry", kw_only=True)
    input_residency: InputResidency | None = field(default=None, kw_only=True)
    audio_read_threads: int = field(default=1, kw_only=True)
    reference_text_key: str | None = field(default=None, kw_only=True)

    BATCH_ONLY = True
    INTERNAL_KEY_FIELDS = frozenset(
        {"source_lang_key", "language_key", "extras_key", "skip_me_key", "notes_key", "nested_key", "read_error_key"}
    )
    AGENT_STATIC: ClassVar[StaticHints] = StaticHints(
        gates=Gates(requires_gpu=True, requires_internet_first_run=True, per_row_independent=True)
    )

    def __post_init__(self) -> None:  # noqa: C901, PLR0912, PLR0915
        super().__post_init__()
        for field_name, key in (("skip_me_key", self.skip_me_key), ("notes_key", self.notes_key)):
            if not isinstance(key, str) or not key.strip():
                msg = f"ASRStage.{field_name} must be a non-empty string"
                raise ValueError(msg)
        self.skip_me_key = self.skip_me_key.strip()
        self.notes_key = self.notes_key.strip()
        if self.skip_me_key == self.notes_key:
            msg = "ASRStage skip_me_key and notes_key must be different"
            raise ValueError(msg)
        if not self.pred_text_key:
            msg = "ASRStage.pred_text_key must be non-empty"
            raise ValueError(msg)
        if self.pred_text_key in {self.skip_me_key, self.notes_key}:
            msg = f"ASRStage.pred_text_key cannot use reserved control column {self.pred_text_key!r}"
            raise ValueError(msg)
        if self.language_key is not None:
            self.language_key = self.language_key.strip()
            if not self.language_key:
                msg = "ASRStage.language_key must be non-empty or None"
                raise ValueError(msg)
            if self.language_key in {self.pred_text_key, self.skip_me_key, self.notes_key}:
                msg = f"ASRStage.language_key cannot collide with another output column: {self.language_key!r}"
                raise ValueError(msg)
        if self.extras_key is not None:
            self.extras_key = self.extras_key.strip()
            if not self.extras_key:
                msg = "ASRStage.extras_key must be non-empty or None"
                raise ValueError(msg)
            if self.extras_key in {
                self.pred_text_key,
                self.language_key,
                self.skip_me_key,
                self.notes_key,
            }:
                msg = f"ASRStage.extras_key cannot collide with another output column: {self.extras_key!r}"
                raise ValueError(msg)
        if self.words_key is not None and self.words_key in {
            self.pred_text_key,
            self.language_key,
            self.extras_key,
            self.skip_me_key,
            self.notes_key,
        }:
            msg = f"ASRStage.words_key cannot collide with another output column: {self.words_key!r}"
            raise ValueError(msg)
        resident_key = self.waveform_key if self.input_residency != "file" else None
        input_keys = {
            self.audio_filepath_key,
            resident_key,
            self.sample_rate_key,
            self.source_lang_key,
            self.read_error_key,
            self.reference_text_key,
        } - {None, ""}
        output_keys = {
            self.pred_text_key,
            self.skip_me_key,
            self.notes_key,
            self.language_key,
            self.extras_key,
            self.words_key,
        } - {None}
        collisions = sorted(input_keys & output_keys)
        if collisions:
            msg = f"ASRStage output/control keys must not collide with input keys: {collisions}"
            raise ValueError(msg)
        if int(self.batch_size) <= 0:
            msg = f"ASRStage.batch_size must be > 0, got {self.batch_size}"
            raise ValueError(msg)
        if int(self.target_sample_rate) <= 0:
            msg = f"ASRStage.target_sample_rate must be > 0, got {self.target_sample_rate}"
            raise ValueError(msg)
        if self.max_inference_duration_s is not None:
            self.max_inference_duration_s = resolve_max_model_input_duration(
                max_duration_s=self.max_inference_duration_s,
                owner="ASRStage",
            )
        self.max_audio_sec_per_actor = self._validate_max_audio_sec_per_actor(self.max_audio_sec_per_actor)
        if self.max_inference_duration_s is not None and self.max_inference_duration_s > self.max_audio_sec_per_actor:
            msg = (
                "ASRStage.max_inference_duration_s must be <= max_audio_sec_per_actor; "
                f"got {self.max_inference_duration_s} > {self.max_audio_sec_per_actor}"
            )
            raise ValueError(msg)
        if not isinstance(self.local_bucketing, bool):
            msg = f"ASRStage.local_bucketing must be a bool, got {type(self.local_bucketing).__name__}"
            raise TypeError(msg)
        if self.num_workers_override is not None and int(self.num_workers_override) <= 0:
            msg = f"ASRStage.num_workers_override must be > 0 or None, got {self.num_workers_override}"
            raise ValueError(msg)
        self.batch_size = int(self.batch_size)
        self.target_sample_rate = int(self.target_sample_rate)
        if self.num_workers_override is not None:
            self.num_workers_override = int(self.num_workers_override)
        self._supported_language_codes = self._normalise_supported_language_codes(self.supported_language_codes)
        if self.nested_audio not in {"file", "slice"}:
            msg = f"ASRStage.nested_audio must be 'file' or 'slice', got {self.nested_audio!r}"
            raise ValueError(msg)
        if self.nested_on_error not in {"retry", "raise"}:
            msg = f"ASRStage.nested_on_error must be 'retry' or 'raise', got {self.nested_on_error!r}"
            raise ValueError(msg)
        if self.reference_text_key and self.nested_key is not None:
            msg = "ASRStage.reference_text_key is not read in nested mode; leave it unset when nested_key is set"
            raise ValueError(msg)

    @staticmethod
    def _validate_max_audio_sec_per_actor(value: object) -> float:
        if isinstance(value, bool) or not isinstance(value, Real):
            msg = f"ASRStage.max_audio_sec_per_actor must be numeric, got {type(value).__name__}"
            raise TypeError(msg)
        maximum = float(value)
        if not math.isfinite(maximum) or maximum <= 0:
            msg = f"ASRStage.max_audio_sec_per_actor must be finite and > 0, got {value}"
            raise ValueError(msg)
        return maximum

    @staticmethod
    def _normalise_supported_language_codes(value: object) -> set[str] | None:
        """Normalize an optional adapter-specific supported-language allowlist."""
        if value is None:
            return None
        raw_codes = value.split(",") if isinstance(value, str) else list(value)  # type: ignore[arg-type]
        codes = {str(code).strip().lower() for code in raw_codes if str(code).strip()}
        return codes or None

    def _create_adapter(self) -> ASRAdapter:
        """Construct the configured ASR adapter."""
        adapter_cls = self._adapter_class()
        return cast(
            "ASRAdapter",
            adapter_cls(
                model_id=self.model_id,
                **self.adapter_kwargs,
            ),
        )

    def inputs(self) -> tuple[list[str], list[str]]:
        if self.nested_key is not None and self.nested_audio == "file":
            return [], [self.nested_key]
        return super().inputs()

    def outputs(self) -> tuple[list[str], list[str]]:
        if self.nested_key is not None:
            return [], [self.nested_key]
        optional_outputs = [self.pred_text_key, self.skip_me_key, self.notes_key]
        if self.language_key is not None:
            optional_outputs.append(self.language_key)
        if self.extras_key is not None:
            optional_outputs.append(self.extras_key)
        if self.words_key is not None:
            optional_outputs.append(self.words_key)
        return [], optional_outputs

    def _describe_nested(self) -> StageContract:
        nested_writes = [self.pred_text_key] + ([self.words_key] if self.words_key else [])
        file_mode = self.nested_audio == "file"
        _, entry_reads, _, _ = scoped_audio_io_specs(
            "file",
            mode="segments",
            audio_filepath_key=self.audio_filepath_key,
            waveform_key=self.waveform_key,
            sample_rate_key=self.sample_rate_key,
            segments_key=self.nested_key,
            output_keys=[],
        )
        return StageContract(
            reads=IOSpec(data_keys=[self.nested_key]),
            reads_one_of=entry_reads
            if file_mode
            else _inference_audio_read_specs(
                self.input_residency,
                audio_filepath_key=self.audio_filepath_key,
                waveform_key=self.waveform_key,
                sample_rate_key=self.sample_rate_key,
                fallback_audio_filepath_keys=(_CANONICAL_AUDIO_FILEPATH_KEY,),
            ),
            writes=IOSpec(),
            conditional_writes=[
                ConditionalWrite(
                    writes=IOSpec(segment_data_keys=nested_writes),
                    condition=(
                        f"a '{self.nested_key}' mapping is transcribed"
                        + ("" if file_mode else f" (its slice is >= {self.min_nested_duration_s}s and non-empty)")
                    ),
                )
            ],
            removes_keys=[self.waveform_key] if self._drops_waveform() else [],
            cardinality="1:1 nested-list",
            iteration_key=self.nested_key,
            gates=Gates(
                requires_gpu=self.resources.requires_gpu,
                requires_internet_first_run=True,
                per_row_independent=True,
            ),
        )

    def describe(self) -> StageContract:
        if self.nested_key is not None:
            return self._describe_nested()
        reads = _inference_audio_read_specs(
            self.input_residency,
            audio_filepath_key=self.audio_filepath_key,
            waveform_key=self.waveform_key,
            sample_rate_key=self.sample_rate_key,
        )
        writes = [self.pred_text_key]
        conditional_writes = [
            ConditionalWrite(
                writes=IOSpec(data_keys=[self.skip_me_key]),
                condition="the configured policy marks an adapter skip or audio preparation failure",
            ),
        ]
        # Every transcribed row gets a note: the model, or why its language was skipped.
        if self.skip_if_output_exists:
            conditional_writes.append(
                ConditionalWrite(
                    writes=IOSpec(data_keys=[self.notes_key]),
                    condition="the row is transcribed; reused rows keep their existing notes",
                )
            )
        else:
            writes.append(self.notes_key)
        if self.language_key is not None:
            if self.skip_if_output_exists:
                conditional_writes.append(
                    ConditionalWrite(
                        writes=IOSpec(data_keys=[self.language_key]),
                        condition="the row is transcribed; reused rows retain their existing language key if present",
                    )
                )
            else:
                writes.append(self.language_key)
        if self.extras_key is not None:
            conditional_writes.append(
                ConditionalWrite(
                    writes=IOSpec(data_keys=[self.extras_key]),
                    condition="the adapter returns non-empty metadata for the item",
                )
            )
        if self.words_key is not None:
            writes.append(self.words_key)
        return StageContract(
            reads_one_of=reads,
            optional_reads=IOSpec(
                data_keys=[
                    key
                    for key in (
                        self.source_lang_key,
                        self.skip_me_key,
                        self.notes_key,
                        self.read_error_key,
                        self.reference_text_key,
                    )
                    if key
                ]
            ),
            writes=IOSpec(data_keys=writes),
            conditional_writes=conditional_writes,
            cardinality="1:1",
            removes_keys=[self.waveform_key] if self._drops_waveform() else [],
            invalidates_keys=([self.extras_key] if self.extras_key is not None else []),
            gates=Gates(
                requires_gpu=self.resources.requires_gpu,
                requires_internet_first_run=True,
                per_row_independent=True,
            ),
        )

    def num_workers(self) -> int | None:
        """Return an explicit backend worker count when configured."""
        return self.num_workers_override

    def _resolve_language(self, task: AudioTask) -> str | None:
        code = self._resolve_language_code(task)
        if code:
            return _LANG_CODE_TO_NAME.get(code, code)
        return None

    def _resolve_language_code(self, task: AudioTask) -> str | None:
        code = task.data.get(self.source_lang_key) if self.source_lang_key else None
        if code:
            return str(code).strip().lower()
        if self.default_language:
            return str(self.default_language).strip().lower()
        return None

    def _is_language_supported(self, item: dict[str, Any]) -> bool:
        if self._supported_language_codes is None:
            return True
        code = str(item.get("language_code", "") or "").strip().lower()
        return bool(code) and code in self._supported_language_codes

    def _build_items(self, tasks: list[AudioTask]) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for task in tasks:
            item = {
                "language": self._resolve_language(task),
                "language_code": self._resolve_language_code(task),
                "task_id": task.task_id,
            }
            if self._uses_resident(task):
                item["waveform"] = task.data[self.waveform_key]
                item["sample_rate"] = task.data.get(self.sample_rate_key)
            else:
                item["audio_filepath"] = task.data[self.audio_filepath_key]
            if self.reference_text_key:
                reference = str(task.data.get(self.reference_text_key) or "").strip()
                if reference:
                    item["reference_text"] = reference
            items.append(item)
        return items

    @staticmethod
    def _load_audio(audio_filepath: str) -> tuple[np.ndarray, int]:
        """Open one resampled file inside the ASR worker.

        ``torchaudio.load`` returns channel-first audio. Resampled pipeline
        inputs are normally mono, so squeezing removes that singleton channel;
        multichannel inputs remain channel-first for ``_prepare_waveform`` to
        downmix.
        """
        waveform, sample_rate = torchaudio.load(audio_filepath)
        return waveform.squeeze(0).numpy(), sample_rate

    def _prepare_waveform(self, waveform: object, sample_rate: object) -> np.ndarray:
        """Return contiguous mono float32 samples at ``target_sample_rate``."""
        source_sample_rate = int(sample_rate)
        if source_sample_rate <= 0:
            msg = f"sample rate must be > 0, got {source_sample_rate}"
            raise ValueError(msg)

        tensor = torch.as_tensor(waveform, dtype=torch.float32)
        if tensor.ndim not in {_MONO_DIMENSIONS, _CHANNEL_FIRST_DIMENSIONS}:
            msg = f"waveform must be 1-D mono or 2-D channel-first audio, got shape {tuple(tensor.shape)}"
            raise ValueError(msg)
        if tensor.numel() == 0:
            return np.empty(0, dtype=np.float32)
        if tensor.ndim == _CHANNEL_FIRST_DIMENSIONS:
            tensor = tensor.mean(dim=0)
        if source_sample_rate != self.target_sample_rate:
            tensor = torchaudio.functional.resample(
                tensor,
                source_sample_rate,
                self.target_sample_rate,
            )
        return np.ascontiguousarray(tensor.cpu().numpy(), dtype=np.float32)

    def process(self, task: AudioTask) -> AudioTask:
        msg = f"{type(self).__name__} only supports process_batch"
        raise NotImplementedError(msg)

    @record_call_metrics
    def process_batch(self, tasks: list[AudioTask]) -> list[AudioTask]:
        """Run one ASR batch."""
        if len(tasks) == 0:
            return []
        if self.nested_key is not None:
            self._process_nested(tasks)
            self._release_waveforms(tasks)
            return tasks
        tasks_to_process, output_exists_skipped = self._partition_inference_tasks(tasks)

        for task in tasks_to_process:
            if not self.validate_input(task):
                msg = f"Task {task.task_id} missing required columns for {type(self).__name__}: {self.inputs()}"
                raise ValueError(msg)
        if self._adapter is None:
            msg = "Adapter not initialized - setup() was not called"
            raise RuntimeError(msg)

        items = self._build_items(tasks_to_process)

        results = self.run_inference(items)
        if len(results) != len(items):
            msg = f"run_fn returned {len(results)} results for {len(items)} items (must match 1:1)"
            raise RuntimeError(msg)
        self.assemble(
            tasks_to_process,
            items,
            results,
        )
        self._release_waveforms(tasks)
        if output_exists_skipped:
            logger.info(
                "ASRStage ({}): reused existing {} for {}/{} tasks",
                self.adapter_target,
                self.pred_text_key,
                output_exists_skipped,
                len(tasks),
            )
        return tasks

    def _process_nested(self, tasks: list[AudioTask]) -> None:
        """Transcribe every mapping under ``nested_key`` and write results into it."""
        if self._adapter is None:
            msg = "Adapter not initialized - setup() was not called"
            raise RuntimeError(msg)
        file_reads = self._slice_file_reads(tasks) if self.nested_audio == "slice" else {}
        planned = [
            planned_item
            for index, task in enumerate(tasks)
            for planned_item in self._nested_items(task, file_reads.get(index))
        ]
        for group in self._nested_groups(planned):
            items = [item for item, _entry, _offset in group]
            if self.nested_on_error == "raise":
                results = self._nested_results_or_raise(tasks, items)
            else:
                results = self._nested_results(items)
            for (_item, entry, offset), result in zip(group, results, strict=True):
                entry[self.pred_text_key] = result.text
                if self.words_key is not None:
                    entry[self.words_key] = _shift_words(result.extras.get("words", []), offset)

    def _drops_waveform(self) -> bool:
        """Whether this stage read in-memory audio and should drop it afterwards."""
        reads_waveform = self.input_residency != "file" and (self.nested_key is None or self.nested_audio == "slice")
        return reads_waveform and not self.keep_waveform

    def _release_waveforms(self, tasks: list[AudioTask]) -> None:
        if self._drops_waveform():
            for task in tasks:
                task.data.pop(self.waveform_key, None)

    def _nested_results_or_raise(self, tasks: list[AudioTask], items: list[dict[str, Any]]) -> list[ASRResult]:
        """Transcribe a nested group; any transcription failure fails the batch."""
        try:
            return self.run_inference(items)
        except _AudioPreparationError:
            raise
        except Exception as exc:
            files = [self._row_audio_path(task) for task in tasks]
            msg = f"[{self.name}] Exception for audio list: {files}, error: {exc}"
            raise ValueError(msg) from exc

    def _nested_results(self, items: list[dict[str, Any]]) -> list[ASRResult]:
        """Transcribe a nested group; if the call fails, retry split by split and leave a failing split empty."""
        try:
            return self.run_inference(items)
        except Exception as exc:
            # Only the strict audio option fails the run; every other error, memory exhaustion included, is retried.
            if isinstance(exc, _AudioPreparationError):
                raise
            if len(items) == 1:
                source = items[0].get("audio_filepath") or items[0]["task_id"]
                logger.error("ASRStage ({}): transcription failed for {}: {}", self.adapter_target, source, exc)
                return [ASRResult(text="", skipped=True, skip_reason="transcription_error")]
            logger.warning(
                "ASRStage ({}): a group of {} nested splits failed ({}); transcribing one by one",
                self.adapter_target,
                len(items),
                exc,
            )
            return [result for item in items for result in self._nested_results([item])]

    def _nested_groups(
        self, planned: list[tuple[dict[str, Any], dict[str, Any], float]]
    ) -> Iterator[list[tuple[dict[str, Any], dict[str, Any], float]]]:
        """Yield nested files in groups of about ``max_audio_sec_per_actor`` seconds; each group is decoded at once."""
        if self.nested_audio != "file":
            if planned:
                yield planned  # slices view task audio that is already loaded
            return
        group: list[tuple[dict[str, Any], dict[str, Any], float]] = []
        seconds = 0.0
        for planned_item in planned:
            duration = _header_seconds(planned_item[0]["audio_filepath"])
            if duration is None:
                # Unknown length: decode it alone so it cannot push a group past the cap.
                if group:
                    yield group
                    group, seconds = [], 0.0
                yield [planned_item]
                continue
            group.append(planned_item)
            seconds += duration
            if seconds >= self.max_audio_sec_per_actor:
                yield group
                group, seconds = [], 0.0
        if group:
            yield group

    def _slice_file_reads(self, tasks: list[AudioTask]) -> dict[int, Callable[[], tuple[np.ndarray, int]]]:
        """One reader per file-backed task with nested mappings, run on ``audio_read_threads`` threads."""
        indices = [
            index
            for index, task in enumerate(tasks)
            if isinstance(task.data.get(self.nested_key), list)
            and not self._uses_resident(task)
            and self._row_audio_path(task)
        ]
        paths = [str(self._row_audio_path(tasks[index])) for index in indices]
        return dict(zip(indices, read_in_threads(self._load_audio, paths, self.audio_read_threads), strict=True))

    def _row_audio_path(self, task: AudioTask) -> Any:  # noqa: ANN401
        """Return the row's ``audio_filepath_key`` value, or its ``audio_filepath`` when that key is absent."""
        return task.data.get(self.audio_filepath_key, task.data.get(_CANONICAL_AUDIO_FILEPATH_KEY))

    def _nested_items(
        self, task: AudioTask, read_file: Callable[[], tuple[np.ndarray, int]] | None = None
    ) -> list[tuple[dict[str, Any], dict[str, Any], float]]:
        """Return ``(adapter item, target mapping, time offset)`` for one task's nested mappings.

        In slice mode the task audio is read once, on the first mapping long enough to transcribe,
        through ``read_file`` when the batch's files were handed to reader threads. Task audio that
        cannot be prepared fails the run with ``fail_on_audio_error``; otherwise that task's mappings
        get empty text and words, and the other tasks are still transcribed. A file-backed task with
        no audio path is left untouched.
        """
        entries = task.data.get(self.nested_key)
        if not isinstance(entries, list):
            return []
        base = {
            "language": self._resolve_language(task),
            "language_code": self._resolve_language_code(task),
            "task_id": task.task_id,
        }
        planned: list[tuple[dict[str, Any], dict[str, Any], float]] = []
        parent_audio = None
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            if self.nested_audio == "file":
                path = entry.get(self.audio_filepath_key)
                if not path:
                    msg = f"ASRStage: a {self.nested_key!r} entry has no {self.audio_filepath_key!r} path"
                    raise ValueError(msg)
                planned.append(({**base, "audio_filepath": path}, entry, 0.0))
                continue
            start, end = float(entry.get("start", 0)), float(entry.get("end", 0))
            if end - start < self.min_nested_duration_s:
                continue
            if parent_audio is None:
                parent_audio = self._slice_parent_audio(task, entries, read_file)
                if parent_audio is None:
                    return []
            waveform, sample_rate = parent_audio
            audio_slice = waveform[..., int(start * sample_rate) : int(end * sample_rate)]
            if audio_slice.shape[-1] > 0:
                planned.append(({**base, "waveform": audio_slice, "sample_rate": sample_rate}, entry, start))
        return planned

    def _slice_parent_audio(
        self, task: AudioTask, entries: list[Any], read_file: Callable[[], tuple[np.ndarray, int]] | None
    ) -> tuple[np.ndarray, int] | None:
        """Return the task audio to slice, or None when there is none.

        A file-backed task with no audio path is left untouched. Audio that cannot be prepared
        follows ``fail_on_audio_error``: the run fails, or the task's mappings get empty text and words.
        """
        if not self._uses_resident(task) and not self._row_audio_path(task):
            logger.warning(
                "ASRStage ({}): task {} has no audio path; left untouched", self.adapter_target, task.task_id
            )
            return None
        try:
            return self._task_audio(task) if read_file is None else read_file()
        except Exception as exc:
            if self.fail_on_audio_error:
                msg = f"ASRStage ({self.adapter_target}): failed to prepare audio for task {task.task_id}"
                raise _AudioPreparationError(msg) from exc
            logger.warning(
                "ASRStage ({}): failed to prepare audio for task {}: {}", self.adapter_target, task.task_id, exc
            )
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            if float(entry.get("end", 0)) - float(entry.get("start", 0)) >= self.min_nested_duration_s:
                entry[self.pred_text_key] = ""
                if self.words_key is not None:
                    entry[self.words_key] = []
        return None

    def _task_audio(self, task: AudioTask) -> tuple[np.ndarray, int]:
        """Return the task's in-memory audio for slicing; file-backed tasks get a reader from ``_slice_file_reads``."""
        sample_rate = int(self._resident_sample_rate(task))
        if sample_rate <= 0:  # would slice nothing, or the wrong samples
            msg = f"sample rate must be > 0, got {sample_rate}"
            raise ValueError(msg)
        waveform = task.data[self.waveform_key]
        if torch.is_tensor(waveform):  # NumPy cannot read a tensor on a GPU or one that tracks gradients
            waveform = waveform.detach().cpu()
        return np.asarray(waveform), sample_rate

    def _partition_inference_tasks(self, tasks: list[AudioTask]) -> tuple[list[AudioTask], int]:
        tasks_to_process: list[AudioTask] = []
        output_exists_skipped = 0
        for task in tasks:
            if self.read_error_key and task.data.get(self.read_error_key):
                self._write_read_error_row(task)
                continue
            if (
                self.skip_if_output_exists
                and task.data.get(self.pred_text_key)
                and (self.words_key is None or self.words_key in task.data)
            ):
                output_exists_skipped += 1
                continue
            tasks_to_process.append(task)
        return tasks_to_process, output_exists_skipped

    def _write_read_error_row(self, task: AudioTask) -> None:
        """Give an upstream placeholder for unreadable audio an empty transcript, without the adapter."""
        task.data[self.pred_text_key] = ""
        if self.language_key is not None:
            task.data.setdefault(self.language_key, "")
        if not task.data.get(self.skip_me_key):
            task.data[self.skip_me_key] = "read_error"
        set_note(task.data, self.name, "skipped (read error)", self.notes_key)

    def run_inference(self, items: list[dict[str, Any]]) -> list[ASRResult]:
        """Transcribe one stage batch via the adapter."""
        supported_indices = [index for index, item in enumerate(items) if self._is_language_supported(item)]
        by_index: dict[int, ASRResult] = {}
        adapter_parent_indices: list[int] = []
        adapter_offsets: list[float] = []
        adapter_items: list[dict[str, Any]] = []
        file_indices = [index for index in supported_indices if "waveform" not in items[index]]
        file_paths = [str(items[index]["audio_filepath"]) for index in file_indices]
        # Reads finish before the adapter runs; they do not overlap GPU work.
        reads = read_in_threads(self._load_audio, file_paths, self.audio_read_threads)
        loads = dict(zip(file_indices, reads, strict=True))
        for index in supported_indices:
            item = items[index]
            try:
                if "waveform" in item:
                    waveform = item["waveform"]
                    sample_rate = item["sample_rate"]
                    audio_source = self.waveform_key
                else:
                    audio_source = str(item["audio_filepath"])
                    waveform, sample_rate = loads[index]()
                waveform = self._prepare_waveform(waveform, sample_rate)
            except Exception as exc:
                if self.fail_on_audio_error:
                    msg = f"ASRStage ({self.adapter_target}): failed to prepare audio for task {item['task_id']} from {audio_source}"
                    raise _AudioPreparationError(msg) from exc
                logger.warning(
                    "ASRStage ({}): failed to prepare audio for task {} from {}: {}",
                    self.adapter_target,
                    item["task_id"],
                    audio_source,
                    exc,
                )
                by_index[index] = ASRResult(text="", skipped=True, skip_reason="audio_load_error")
                continue
            segments = self._plan_segments(int(waveform.shape[0]))
            # The reference covers the whole row, so no single segment of a split row may be paired with it.
            reference = (
                {"reference_text": item["reference_text"]} if len(segments) == 1 and "reference_text" in item else {}
            )
            for segment in segments:
                adapter_parent_indices.append(index)
                adapter_offsets.append(segment.start_sample / self.target_sample_rate)
                adapter_items.append(
                    {
                        "waveform": np.ascontiguousarray(
                            waveform[segment.start_sample : segment.stop_sample],
                            dtype=np.float32,
                        ),
                        "sample_rate": self.target_sample_rate,
                        "audio_seconds": segment.duration_s,
                        "language": item["language"],
                        "language_code": item["language_code"],
                        "task_id": item["task_id"],
                        **reference,
                    }
                )

        if adapter_items:
            adapter_results = self._run_adapter_batches(adapter_items)
            per_parent: dict[int, list[ASRResult]] = {}
            for parent_index, offset, result in zip(
                adapter_parent_indices, adapter_offsets, adapter_results, strict=True
            ):
                if offset and "words" in result.extras:
                    result.extras["words"] = _shift_words(result.extras["words"], offset)
                per_parent.setdefault(parent_index, []).append(result)
            for parent_index, chunk_results in per_parent.items():
                by_index[parent_index] = self._stitch_chunk_results(chunk_results)
        return [
            by_index.get(
                index,
                ASRResult(
                    text="",
                    skipped=self.unsupported_language_marks_skip,
                    skip_reason=(
                        "language_not_supported"
                        if str(item.get("language_code", "") or "").strip()
                        else "language_missing"
                    ),
                    unsupported_language=str(item.get("language_code", "") or "").strip().lower() or None,
                ),
            )
            for index, item in enumerate(items)
        ]

    @staticmethod
    def _stitch_chunk_results(results: list[ASRResult]) -> ASRResult:
        """Join ordered chunk outputs into one parent-row result."""
        if not results:
            return ASRResult(text="", skipped=True, skip_reason="empty_audio")
        if len(results) == 1:
            return results[0]

        texts = [text for result in results if (text := (result.text or "").strip())]
        any_skipped = any(result.skipped for result in results)
        skip_reason = next((result.skip_reason for result in results if result.skip_reason), None)
        unsupported_language = next(
            (result.unsupported_language for result in results if result.unsupported_language),
            None,
        )
        extras: dict[str, Any] = {}
        for result in results:
            extras.update(result.extras)
        if any("words" in result.extras for result in results):
            extras["words"] = [word for result in results for word in result.extras.get("words", [])]
        return ASRResult(
            text=" ".join(texts),
            skipped=any_skipped,
            skip_reason=skip_reason if any_skipped else None,
            unsupported_language=unsupported_language,
            extras=extras,
        )

    def _run_adapter_batches(self, items: list[dict[str, Any]]) -> list[ASRResult]:
        """Run capacity-bounded adapter calls and restore segment order."""
        if self._adapter is None:
            msg = "Adapter not initialized - setup() was not called"
            raise RuntimeError(msg)

        sub_batches = self._plan_adapter_batches(items)

        aligned: list[ASRResult | None] = [None] * len(items)
        for indices, sub_items in sub_batches:
            sub_results = self._adapter.transcribe_batch(sub_items)
            if len(sub_results) != len(sub_items):
                msg = (
                    f"Adapter returned {len(sub_results)} results for "
                    f"{len(sub_items)} supported items (must match 1:1)"
                )
                raise RuntimeError(msg)
            for index, result in zip(indices, sub_results, strict=True):
                aligned[index] = result

        if any(result is None for result in aligned):
            msg = "Local batch planning did not produce a result for every supported item"
            raise RuntimeError(msg)
        add_stage_metrics(self, {"audio_duration": sum(item["audio_seconds"] for item in items)})
        return [result for result in aligned if result is not None]

    def _plan_adapter_batches(
        self,
        items: list[dict[str, Any]],
    ) -> list[tuple[list[int], list[dict[str, Any]]]]:
        """Optimally pack one finite segment list under the padded-audio budget.

        The proxy cost of an adapter call is its longest audio duration times
        its item count. This models the padded tensor work more closely than a
        sum of unpadded durations. With local bucketing enabled, dynamic
        programming over the stable duration order first minimizes adapter-call
        count and then total padded seconds. The budget is enforced in both
        modes.
        """
        indexed_items = [(index, item, item["audio_seconds"]) for index, item in enumerate(items)]

        if not self.local_bucketing:
            return self._pack_in_order(indexed_items)

        indexed_items.sort(key=lambda indexed_item: indexed_item[2])
        return self._pack_duration_sorted(indexed_items)

    def _pack_duration_sorted(
        self,
        indexed_items: list[tuple[int, dict[str, Any], float]],
    ) -> list[tuple[list[int], list[dict[str, Any]]]]:
        """Find the exact lexicographic optimum over sorted contiguous spans."""
        item_count = len(indexed_items)
        if item_count == 0:
            return []

        # best_score[start] is the exact optimum for the suffix beginning at
        # start. A batch is always one contiguous span in stable duration
        # order, so the recurrence considers every possible next boundary.
        best_score: list[tuple[int, float] | None] = [None] * (item_count + 1)
        next_boundary = [item_count] * item_count
        best_score[item_count] = (0, 0.0)

        for start in range(item_count - 1, -1, -1):
            for stop in range(start + 1, item_count + 1):
                padded_seconds = indexed_items[stop - 1][2] * (stop - start)
                # One input always gets a call, even when it alone is over the budget.
                if stop - start > 1 and not self._fits_audio_budget(padded_seconds):
                    break

                suffix_score = best_score[stop]
                if suffix_score is None:  # pragma: no cover - every singleton is feasible
                    continue
                candidate_score = (suffix_score[0] + 1, suffix_score[1] + padded_seconds)
                current_score = best_score[start]
                if current_score is None or candidate_score < current_score:
                    best_score[start] = candidate_score
                    next_boundary[start] = stop

        planned: list[tuple[list[int], list[dict[str, Any]]]] = []
        start = 0
        while start < item_count:
            stop = next_boundary[start]
            batch = indexed_items[start:stop]
            planned.append(
                (
                    [index for index, _item, _audio_seconds in batch],
                    [item for _index, item, _audio_seconds in batch],
                ),
            )
            start = stop
        return planned

    def _pack_in_order(
        self,
        indexed_items: list[tuple[int, dict[str, Any], float]],
    ) -> list[tuple[list[int], list[dict[str, Any]]]]:
        """Greedily preserve input order while enforcing padded capacity."""
        planned: list[tuple[list[int], list[dict[str, Any]]]] = []
        current: list[tuple[int, dict[str, Any], float]] = []
        current_max_duration = 0.0

        for indexed_item in indexed_items:
            audio_seconds = indexed_item[2]
            candidate_max_duration = max(current_max_duration, audio_seconds)
            candidate_padded_seconds = candidate_max_duration * (len(current) + 1)
            if current and not self._fits_audio_budget(candidate_padded_seconds):
                planned.append(
                    (
                        [index for index, _item, _audio_seconds in current],
                        [item for _index, item, _audio_seconds in current],
                    ),
                )
                current = []
                current_max_duration = 0.0

            current.append(indexed_item)
            current_max_duration = max(current_max_duration, audio_seconds)

        if current:
            planned.append(
                (
                    [index for index, _item, _audio_seconds in current],
                    [item for _index, item, _audio_seconds in current],
                ),
            )
        return planned

    def _plan_segments(self, num_samples: int) -> tuple[AudioSegment, ...]:
        """Model inputs for one waveform: bounded segments, or the whole waveform when unbounded."""
        if self.max_inference_duration_s is None:
            return (
                AudioSegment(
                    start_sample=0, stop_sample=num_samples, duration_s=num_samples / self.target_sample_rate
                ),
            )
        return plan_audio_segments(
            num_samples=num_samples,
            sample_rate=self.target_sample_rate,
            max_duration_s=self.max_inference_duration_s,
            owner="ASRStage",
        )

    def _fits_audio_budget(self, padded_seconds: float) -> bool:
        """Treat representation-level equality as within the configured budget."""
        return padded_seconds <= self.max_audio_sec_per_actor or math.isclose(
            padded_seconds,
            self.max_audio_sec_per_actor,
            rel_tol=_PADDED_SECONDS_REL_TOL,
            abs_tol=_PADDED_SECONDS_ABS_TOL,
        )

    def assemble(
        self,
        tasks: list[AudioTask],
        items: list[dict[str, Any]],
        results: list[ASRResult],
    ) -> list[AudioTask]:
        """Write adapter results to tasks."""
        skipped_count = 0
        for task, item, result in zip(tasks, items, results, strict=True):
            task.data[self.pred_text_key] = result.text
            if self.words_key is not None:
                task.data[self.words_key] = list(result.extras.get("words", []))
            if self.language_key is not None:
                task.data.setdefault(self.language_key, "")
            if self.extras_key is not None:
                if result.extras:
                    task.data[self.extras_key] = dict(result.extras)
                else:
                    task.data.pop(self.extras_key, None)
            self._write_language_result(task, item, result)
            if result.skipped:
                skip_reason = self._resolve_skip_reason(result)
                if not self.preserve_existing_skip or not task.data.get(self.skip_me_key):
                    task.data[self.skip_me_key] = skip_reason
                skipped_count += 1
            self._write_adapter_notes(task, result)

        if skipped_count:
            logger.info(
                f"ASRStage ({self.adapter_target}): marked {skipped_count}/{len(tasks)} tasks with {self.skip_me_key}",
            )
        logger.debug(
            f"ASRStage ({self.adapter_target}): generated {len(results)} predictions",
        )
        return tasks

    def _write_language_result(
        self,
        task: AudioTask,
        item: dict[str, Any],
        result: ASRResult,
    ) -> None:
        """Write the configured language output or routing notes."""
        unsupported_language = result.unsupported_language
        missing_language = self._supported_language_codes is not None and not item["language_code"]
        if missing_language:
            if self.missing_language_is_unsupported:
                set_note(task.data, self.name, "skipped (unsupported language: )", self.notes_key)
                set_note(task.data, self.pred_text_key, "lang_not_supported:", self.notes_key)
            else:
                set_note(task.data, self.name, "skipped (missing language)", self.notes_key)
                set_note(task.data, self.pred_text_key, "language_missing", self.notes_key)
        elif unsupported_language:
            set_note(
                task.data,
                self.name,
                f"skipped (unsupported language: {unsupported_language})",
                self.notes_key,
            )
            set_note(
                task.data,
                self.pred_text_key,
                f"lang_not_supported:{unsupported_language}",
                self.notes_key,
            )
        else:
            set_note(task.data, self.name, self.model_id or self.adapter_target, self.notes_key)
            # Clear another group's lang_not_supported note; SelectBestPredictionStage reads it as unsupported.
            notes = task.data[self.notes_key]
            if str(notes.get(self.pred_text_key, "")).startswith("lang_not_supported"):
                del notes[self.pred_text_key]
            if self.language_key is not None:
                task.data[self.language_key] = str(result.extras.get("language_code") or item["language_code"] or "")

    def _write_adapter_notes(self, task: AudioTask, result: ASRResult) -> None:
        """Note an adapter's rejection of a row without a language code, and a truncated transcription."""
        if self._rejected_without_language(result):
            set_note(task.data, self.name, "skipped (unsupported language: )", self.notes_key)
            set_note(task.data, self.pred_text_key, "lang_not_supported:", self.notes_key)
        if result.extras.get("truncated"):
            duration = float(result.extras.get("audio_duration_sec") or 0.0)
            window = float(result.extras.get("max_duration_sec") or 0.0)
            set_note(
                task.data,
                self.name,
                f"audio {duration:.2f}s exceeds {window:.0f}s encoder window; "
                "transcription truncated (split with VAD before inference)",
                self.notes_key,
            )

    @staticmethod
    def _rejected_without_language(result: ASRResult) -> bool:
        """Whether the adapter rejected a row that carries no language code."""
        return result.skip_reason == "language_not_supported" and not result.unsupported_language

    def _resolve_skip_reason(self, result: ASRResult) -> str:
        """Return the configured machine-readable reason for a skipped result.

        ``unsupported_language_skip_reason`` applies to rows rejected for their
        language, including rows the adapter rejected without a language code.
        """
        rejected = bool(result.unsupported_language) or self._rejected_without_language(result)
        if rejected and self.unsupported_language_skip_reason is not None:
            return self.unsupported_language_skip_reason.format(
                stage_name=self.name,
                language=result.unsupported_language or "",
            )
        return result.skip_reason or "empty_audio"
