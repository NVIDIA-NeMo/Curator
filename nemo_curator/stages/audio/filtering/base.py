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

"""Shared mode/action handling and audio resolution for the audio quality filters.

``MOSFilterStage``, ``MOSDimensionsFilterStage`` and ``BandFilterStage`` score one
mono clip per item. This base owns everything around the score: validating the
mode/action/key configuration, choosing task or nested-segment scope, the
filter-vs-annotate survivor policy, resolving the clip's mono audio, and the
model lifecycle: the adapter named by ``adapter_target`` is built from
``adapter_kwargs``, downloads on the node, loads on the worker and unloads on
teardown. Subclasses declare those two fields and implement ``_process_single``.
"""

from __future__ import annotations

import math
from abc import abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar

import hydra.utils
import torch
from loguru import logger

from nemo_curator.stages.audio._agent._residency import (
    normalize_audio_waveform,
    resolve_audio,
    validate_audio_key_configuration,
    validate_input_residency,
)
from nemo_curator.stages.audio.common import (
    add_stage_metrics,
    read_in_threads,
    record_call_metrics,
    validate_read_threads,
)
from nemo_curator.stages.audio.inference.base import load_adapter
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.tasks import AudioTask

if TYPE_CHECKING:
    from nemo_curator.backends.base import NodeInfo, WorkerMetadata
    from nemo_curator.stages.audio._agent._residency import FileAudioHydration
    from nemo_curator.stages.audio.inference.base import InferenceAdapter

_VALID_MODES = {"task", "segments", "auto"}
_VALID_ACTIONS = {"filter", "annotate"}
MonoAudio = tuple[torch.Tensor, int]  # one item's mono (1, N) float waveform and sample rate


def _audio_seconds(audio: MonoAudio | None) -> float:
    return 0.0 if audio is None else audio[0].shape[-1] / audio[1]


class AudioQualityFilterStage(ProcessingStage[AudioTask, AudioTask]):
    """Base for dataclass filters that declare the mode, action, residency, audio keys and adapter fields."""

    adapter_target: str
    adapter_kwargs: dict[str, Any]

    FILE_AUDIO_HYDRATION: ClassVar[FileAudioHydration] = "auto_partial"
    INFER_SAMPLE_RATE_FROM_FILE: ClassVar[bool] = False
    # Errors that mark an item unscorable when its audio is read; any other error fails the task.
    AUDIO_READ_ERRORS: ClassVar[tuple[type[Exception], ...]] = (Exception,)
    WARN_WHEN_NO_AUDIO: ClassVar[bool] = True

    def _validate_quality_filter_config(self, output_keys: dict[str, str]) -> None:
        self.adapter_kwargs = dict(self.adapter_kwargs)
        if self.mode not in _VALID_MODES:
            msg = f"mode must be one of {_VALID_MODES!r}, got {self.mode!r}"
            raise ValueError(msg)
        if self.action not in _VALID_ACTIONS:
            msg = f"action must be one of {_VALID_ACTIONS!r}, got {self.action!r}"
            raise ValueError(msg)
        validate_input_residency(self.input_residency, stage_name=self.name)
        validate_read_threads(self.audio_read_threads, owner=self.name)
        validate_audio_key_configuration(
            self.name,
            input_keys={
                "audio_filepath_key": self.audio_filepath_key,
                "waveform_key": self.waveform_key,
                "sample_rate_key": self.sample_rate_key,
                "segments_key": self.segments_key,
            },
            output_keys=output_keys,
        )

    @record_call_metrics
    def process(self, task: AudioTask) -> AudioTask | list[AudioTask]:
        """Score ``task`` (or each nested segment) and filter or annotate it.

        Segment scope applies when ``mode="segments"``, or when ``mode="auto"``
        and ``task.data`` contains ``segments_key``. With ``action="filter"``
        only passing items survive; with ``action="annotate"`` every item is
        kept, including items that fail or cannot be scored.
        """
        use_segments = self.mode == "segments" or (self.mode == "auto" and self.segments_key in task.data)
        if not use_segments:
            audio = self._resolve_mono_audio(task)
            kept = self._process_single(task, audio) or (task if self.action == "annotate" else [])
            self._record_item_metrics(1, int(isinstance(kept, AudioTask)), _audio_seconds(audio))
            return kept
        segments = task.data.get(self.segments_key)
        if segments is None:
            segments = []
        elif not isinstance(segments, list):
            logger.error(f"Expected {self.segments_key!r} to be a list, got {type(segments).__name__}")
            return task if self.action == "annotate" else []
        temps = [AudioTask(data=seg) if isinstance(seg, dict) else None for seg in segments]
        readable = [temp for temp in temps if temp is not None]
        reads = iter(read_in_threads(self._resolve_mono_audio, readable, self.audio_read_threads))
        survivors = []
        audio_seconds = 0.0
        for seg, temp in zip(segments, temps, strict=True):
            if temp is None:
                logger.error(f"Expected each {self.segments_key!r} item to be a mapping")
                if self.action == "annotate":
                    survivors.append(seg)
                continue
            audio = next(reads)()
            audio_seconds += _audio_seconds(audio)
            if self._process_single(temp, audio) is not None or self.action == "annotate":
                survivors.append(temp.data)
        task.data[self.segments_key] = survivors
        self._record_item_metrics(len(segments), len(survivors), audio_seconds)
        return task if survivors or self.action == "annotate" else []

    def _record_item_metrics(self, items: int, kept: int, audio_seconds: float) -> None:
        """Record how many items (the row, or its segments) came in and stayed, and the audio read for them."""
        add_stage_metrics(
            self,
            {
                "input_count": items,
                "output_count": kept,
                "filtered_count": items - kept,
                "audio_duration": audio_seconds,
            },
        )

    def _create_adapter(self) -> InferenceAdapter:
        """Build this filter's unloaded model adapter from ``adapter_target`` and ``adapter_kwargs``."""
        return hydra.utils.get_class(self.adapter_target)(**self.adapter_kwargs)

    def setup_on_node(
        self, _node_info: NodeInfo | None = None, _worker_metadata: WorkerMetadata | None = None
    ) -> None:
        """Cache model weights once per node; a failure only warns, because setup() downloads again."""
        try:
            self._create_adapter().download_weights_on_node()
        except Exception:  # noqa: BLE001
            logger.opt(exception=True).warning(
                f"{self.name}: weight pre-download on the node failed; setup() will retry"
            )

    def setup(self, _: WorkerMetadata | None = None) -> None:
        if self._adapter is not None:
            return
        adapter = self._create_adapter()
        load_adapter(adapter, num_gpus=math.ceil(self.resources.gpus))
        self._adapter = adapter

    def teardown(self) -> None:
        if self._adapter is not None:
            self._adapter.unload_model()
            self._adapter = None

    @abstractmethod
    def _process_single(self, task: AudioTask, audio: MonoAudio | None) -> AudioTask | None:
        """Score one item from its resolved mono ``audio`` (``None`` when unreadable).

        Return the item when it passes, ``None`` when it fails or cannot be scored.
        """

    def _resolve_mono_audio(self, task: AudioTask) -> MonoAudio | None:
        """Return the item's mono ``(1, N)`` float waveform and sample rate, or ``None`` (logged)."""
        try:
            resolved = resolve_audio(
                task.data,
                residency=self.input_residency,
                audio_filepath_key=self.audio_filepath_key,
                waveform_key=self.waveform_key,
                sample_rate_key=self.sample_rate_key,
                mono=True,
                infer_sample_rate_from_file=self.INFER_SAMPLE_RATE_FROM_FILE,
                file_audio_hydration=self.FILE_AUDIO_HYDRATION,
            )
        except self.AUDIO_READ_ERRORS as e:
            self._log_unusable_audio(task, e, normalizing=False)
            return None
        if resolved is None:
            if self.WARN_WHEN_NO_AUDIO:
                wanted = f"{self.waveform_key}+{self.sample_rate_key}"
                if self.input_residency != "waveform":
                    wanted += f" or valid {self.audio_filepath_key}"
                logger.warning(f"[{task.task_id}] No {wanted} found")
            return None
        waveform, sample_rate = resolved
        try:
            if torch.is_tensor(waveform) and not waveform.is_floating_point():
                waveform = waveform.to(dtype=torch.float32)
            return normalize_audio_waveform(waveform, stage_name=self.name, mono=True), int(sample_rate)
        except (RuntimeError, TypeError, ValueError) as e:
            self._log_unusable_audio(task, e, normalizing=True)
            return None

    def _log_unusable_audio(self, task: AudioTask, error: Exception, *, normalizing: bool) -> None:
        """Log why ``task``'s audio could not be read, or (``normalizing``) converted to a mono float waveform."""
        action = "normalize resident audio" if normalizing else "load audio file"
        logger.error(f"[{task.task_id}] Failed to {action}: {error}")
