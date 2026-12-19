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

import functools
import os
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar

import soundfile
import torch
from loguru import logger

from nemo_curator.tasks import Task

_Item = TypeVar("_Item")
_Read = TypeVar("_Read")
_Call = TypeVar("_Call", bound=Callable[..., Any])


def validate_read_threads(threads: object, *, owner: str) -> None:
    """Reject an ``audio_read_threads`` value that is not a positive integer."""
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        msg = f"{owner}.audio_read_threads must be a positive integer, got {threads!r}"
        raise ValueError(msg)


def read_in_threads(read: Callable[[_Item], _Read], items: Iterable[_Item], threads: int) -> list[Callable[[], _Read]]:
    """Return one zero-argument reader per item, in input order (``audio_read_threads``).

    With ``threads == 1`` (the stage default) each call reads its item there and then,
    exactly like a plain loop. With more threads every read runs up front on ``threads``
    threads; each call then returns that item's value or re-raises its error, so callers
    keep their per-item error handling either way.
    """
    items = list(items)
    if threads == 1:
        return [functools.partial(read, item) for item in items]
    with ThreadPoolExecutor(threads) as pool:
        return [pool.submit(read, item).result for item in items]


def add_stage_metrics(stage: Any, metrics: dict[str, float]) -> None:  # noqa: ANN401
    """Add ``metrics`` to what ``stage`` has recorded since its metrics were last collected.

    ``ProcessingStage._log_metrics`` replaces a value, and a stage that sees several rows in
    one call reports their total.
    """
    recorded = getattr(stage, "_custom_metrics", None) or {}
    stage._log_metrics({name: recorded.get(name, 0.0) + value for name, value in metrics.items()})


def record_call_metrics(method: _Call) -> _Call:
    """Record ``process_time`` and ``entries_processed`` for each ``process`` or ``process_batch`` call.

    The backend collects a stage's metrics once per batch and attaches them to the tasks the
    batch returns, so a call that returns none keeps its metrics for the next call that does.
    On a per-row ``process`` that applies only while no earlier row of the batch has recorded
    metrics: after one has, the batch has a task to carry the totals of all its rows.
    """

    @functools.wraps(method)
    def wrapper(stage: Any, tasks: Any) -> Any:  # noqa: ANN401
        batch_has_metrics = bool(getattr(stage, "_custom_metrics", None))
        add_stage_metrics(stage, vars(stage).pop("_held_metrics", {}))
        started = time.perf_counter()
        result = method(stage, tasks)
        entries = 1 if isinstance(tasks, Task) else len(tasks)
        add_stage_metrics(stage, {"process_time": time.perf_counter() - started, "entries_processed": entries})
        returned = [result] if result is None or isinstance(result, Task) else result
        if not batch_has_metrics and all(task is None for task in returned):
            stage._held_metrics = stage._consume_custom_metrics()
        return result

    return wrapper  # type: ignore[return-value]


def load_audio_file(audio_path: str, mono: bool = True) -> tuple[torch.Tensor, int]:
    """Load audio file and return waveform tensor (channels, samples) and sample rate."""
    data, sample_rate = soundfile.read(audio_path, dtype="float32")
    waveform = torch.from_numpy(data)
    waveform = waveform.unsqueeze(0) if waveform.dim() == 1 else waveform.T
    if mono and waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    return waveform, sample_rate


def ensure_waveform_2d(waveform: Any) -> torch.Tensor:  # noqa: ANN401
    """Ensure waveform is a torch.Tensor in 2D (channels, samples) format."""
    if not torch.is_tensor(waveform):
        waveform = torch.as_tensor(waveform, dtype=torch.float32)
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)
    return waveform


def ensure_mono(waveform: torch.Tensor) -> torch.Tensor:
    """Convert multi-channel waveform to mono. Assumes 2D (channels, samples) input."""
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    return waveform


def resolve_waveform_from_item(
    item: dict[str, Any], task_id: str, mono: bool = True
) -> tuple[torch.Tensor, int] | None:
    """
    Resolve (waveform, sample_rate) from an item dict, loading from file if needed.

    Checks item['waveform'] + item['sample_rate'], falls back to loading from
    item['audio_filepath'], resolves missing sample_rate from file header.
    Updates item in-place when loading from file.
    Returns None if resolution fails.

    .. note::
       The canonical resolver is :func:`nemo_curator.stages.audio._agent._residency.resolve_audio`.
       This helper is retained for its unique behavior — reading ``sample_rate`` from the
       file header *without* reloading an already-present waveform, and writing the loaded
       waveform/sample_rate back into ``item`` — which ``resolve_audio`` does not replicate.
       Prefer ``resolve_audio`` in new code.
    """
    waveform = item.get("waveform")
    sample_rate = item.get("sample_rate")

    if waveform is None:
        audio_filepath = item.get("audio_filepath")
        if audio_filepath and os.path.exists(audio_filepath):
            try:
                waveform, sample_rate = load_audio_file(audio_filepath, mono=mono)
                item["waveform"] = waveform
                item["sample_rate"] = sample_rate
            except (OSError, RuntimeError, soundfile.SoundFileError) as e:
                logger.error(f"[{task_id}] Failed to load audio file: {e}")
                return None
        else:
            logger.warning(f"[{task_id}] No waveform or valid audio_filepath found")
            return None
    elif sample_rate is None:
        audio_filepath = item.get("audio_filepath")
        if audio_filepath and os.path.exists(audio_filepath):
            try:
                info = soundfile.info(audio_filepath)
                sample_rate = info.samplerate
                item["sample_rate"] = sample_rate
            except (OSError, RuntimeError, soundfile.SoundFileError) as e:
                logger.error(
                    f"[{task_id}] Waveform present but sample_rate missing "
                    f"and could not read from '{audio_filepath}': {e}"
                )
                return None
        else:
            logger.error(f"[{task_id}] Waveform present but 'sample_rate' missing and no audio_filepath available.")
            return None

    waveform = ensure_waveform_2d(waveform)
    if mono:
        waveform = ensure_mono(waveform)

    return waveform, sample_rate


def resolve_model_path(model_path: str, reference_file: str, module_subdir: str) -> str:
    """Resolve a relative model path using the reference file's directory and module subdirectory."""
    if os.path.isabs(model_path):
        return model_path
    current_dir = os.path.dirname(os.path.abspath(reference_file))
    module_dir = os.path.join(current_dir, module_subdir)
    for base in (module_dir, current_dir):
        resolved = os.path.join(base, model_path)
        if os.path.exists(resolved):
            return resolved
    return os.path.join(module_dir, model_path)
