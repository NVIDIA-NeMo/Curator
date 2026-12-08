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

"""Asynchronous GPU token batch clipping and prefetching for ModelStage."""

from __future__ import annotations

import os
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING, Literal

os.environ["RAPIDS_NO_INITIALIZE"] = "1"

import numpy as np
import pyarrow as pa
import torch
from loguru import logger

from .utils import ATTENTION_MASK_FIELD, INPUT_ID_FIELD

if TYPE_CHECKING:
    from collections.abc import Generator

    import pandas as pd

# Cap persistent pinned buffer retention per tensor slot (~32 MiB) so multi-actor nodes keep bounded host RAM.
_MAX_PINNED_SLOT_ELEMENTS = 4 * 1024 * 1024


def is_cuda_oom_error(exc: BaseException) -> bool:
    """Return True when exc represents a CUDA out-of-memory failure."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    if isinstance(exc, RuntimeError):
        lower_msg = str(exc).lower()
        return (
            "out of memory" in lower_msg or "out_of_memory" in lower_msg or "cublas_status_alloc_failed" in lower_msg
        )
    return False


def extract_clipped_token_arrays(
    input_ids_col: pd.Series,
    attention_mask_col: pd.Series,
    span: tuple[int, int],
    padding_side: Literal["left", "right"] = "right",
) -> tuple[np.ndarray, np.ndarray]:
    """Extract rows [start:stop] as contiguous 2D int64 NumPy arrays clipped on CPU.

    Matches clip_tokens bit-for-bit while avoiding full-width GPU tensor transfers
    across trailing or leading pad positions.
    """
    start, stop = span
    batch_size = stop - start
    if batch_size <= 0:
        empty = np.empty((0, 0), dtype=np.int64)
        return empty, empty

    ids_seq = input_ids_col.iloc[start:stop].tolist()
    mask_seq = attention_mask_col.iloc[start:stop].tolist()
    seq_len = len(mask_seq[0])
    if any(len(row) != seq_len for row in mask_seq) or any(len(row) != seq_len for row in ids_seq):
        msg = "All sequences within an inference batch must share the same padded length before clipping"
        raise ValueError(msg)

    all_lists = all(isinstance(row, list) for row in mask_seq) and all(isinstance(row, list) for row in ids_seq)
    clip_len = int(max(sum(row) for row in mask_seq) if all_lists else max(int(np.sum(row)) for row in mask_seq))
    if seq_len == 0 or (padding_side == "right" and clip_len == 0):
        empty = np.empty((batch_size, 0), dtype=np.int64)
        return empty, empty

    if padding_side == "right":
        target_len = min(clip_len, seq_len)
        ids_sub = [row[:target_len] for row in ids_seq] if target_len < seq_len else ids_seq
        mask_sub = [row[:target_len] for row in mask_seq] if target_len < seq_len else mask_seq
    elif 0 < clip_len < seq_len:
        target_len = clip_len
        offset = seq_len - clip_len
        ids_sub = [row[offset:] for row in ids_seq]
        mask_sub = [row[offset:] for row in mask_seq]
    else:
        target_len = seq_len
        ids_sub = ids_seq
        mask_sub = mask_seq

    if all_lists:
        fixed_list_type = pa.list_(pa.int64(), target_len)
        pa_ids = pa.array(ids_sub, type=fixed_list_type)
        pa_mask = pa.array(mask_sub, type=fixed_list_type)
        ids_2d = pa_ids.flatten().to_numpy(zero_copy_only=False).reshape(batch_size, target_len)
        mask_2d = pa_mask.flatten().to_numpy(zero_copy_only=False).reshape(batch_size, target_len)
        return ids_2d, mask_2d

    ids_2d = np.ascontiguousarray(np.stack(ids_sub, axis=0), dtype=np.int64)
    mask_2d = np.ascontiguousarray(np.stack(mask_sub, axis=0), dtype=np.int64)
    return ids_2d, mask_2d


class TokenBatchPrefetcher:
    """Reusable CUDA H2D batch prefetcher with contiguous 1D-sliced pinned staging slots.

    Uses a single background thread to clip token slices on CPU, copy them into
    contiguous page-locked host views, and enqueue non-blocking H2D transfers on a
    dedicated CUDA stream synchronized via CUDA events and record_stream.
    """

    def __init__(self, device: torch.device, prefetch_batches: int = 2) -> None:
        if device.type != "cuda":
            msg = f"TokenBatchPrefetcher requires a CUDA device, got {device}"
            raise ValueError(msg)
        if prefetch_batches < 1:
            msg = f"prefetch_batches must be >= 1, got {prefetch_batches}"
            raise ValueError(msg)

        device_index = device.index if device.index is not None else torch.cuda.current_device()
        self.device = torch.device("cuda", device_index)
        self.prefetch_batches = prefetch_batches
        self._num_slots = prefetch_batches + 1
        with torch.cuda.device(self.device):
            self._copy_stream = torch.cuda.Stream(device=self.device)
            self._slot_free_events = [torch.cuda.Event() for _ in range(self._num_slots)]
        self._pinned_ids: list[torch.Tensor | None] = [None] * self._num_slots
        self._pinned_masks: list[torch.Tensor | None] = [None] * self._num_slots

    def _acquire_pinned_views(self, slot: int, rows: int, cols: int) -> tuple[torch.Tensor, torch.Tensor]:
        needed = rows * cols
        if needed > _MAX_PINNED_SLOT_ELEMENTS:
            return (
                torch.empty((rows, cols), dtype=torch.int64, pin_memory=True),
                torch.empty((rows, cols), dtype=torch.int64, pin_memory=True),
            )
        cur_ids = self._pinned_ids[slot]
        cur_mask = self._pinned_masks[slot]
        if cur_ids is None or cur_mask is None or cur_ids.numel() < needed:
            cur_ids = torch.empty(needed, dtype=torch.int64, pin_memory=True)
            cur_mask = torch.empty(needed, dtype=torch.int64, pin_memory=True)
            self._pinned_ids[slot] = cur_ids
            self._pinned_masks[slot] = cur_mask
        return cur_ids[:needed].view(rows, cols), cur_mask[:needed].view(rows, cols)

    def _stage_batch(
        self,
        slot: int,
        columns: tuple[pd.Series, pd.Series],
        span: tuple[int, int],
        padding_side: Literal["left", "right"],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.cuda.Event | None]:
        input_ids_col, attention_mask_col = columns
        self._slot_free_events[slot].synchronize()
        ids_2d, mask_2d = extract_clipped_token_arrays(
            input_ids_col=input_ids_col,
            attention_mask_col=attention_mask_col,
            span=span,
            padding_side=padding_side,
        )
        rows, cols = ids_2d.shape
        with torch.cuda.device(self.device):
            if cols == 0:
                ready_event = torch.cuda.Event()
                with torch.cuda.stream(self._copy_stream):
                    gpu_ids = torch.empty((rows, 0), dtype=torch.int64, device=self.device)
                    gpu_mask = torch.empty((rows, 0), dtype=torch.int64, device=self.device)
                    ready_event.record(self._copy_stream)
                return gpu_ids, gpu_mask, ready_event

            pinned_ids, pinned_mask = self._acquire_pinned_views(slot, rows, cols)
            pinned_ids.numpy()[:] = ids_2d
            pinned_mask.numpy()[:] = mask_2d

            try:
                ready_event = torch.cuda.Event()
                with torch.cuda.stream(self._copy_stream):
                    gpu_ids = pinned_ids.to(self.device, non_blocking=True)
                    gpu_mask = pinned_mask.to(self.device, non_blocking=True)
                    ready_event.record(self._copy_stream)
                    self._slot_free_events[slot].record(self._copy_stream)
            except RuntimeError as exc:
                if not is_cuda_oom_error(exc):
                    raise
            else:
                return gpu_ids, gpu_mask, ready_event

        writable_ids = ids_2d if ids_2d.flags.writeable else ids_2d.copy()
        writable_mask = mask_2d if mask_2d.flags.writeable else mask_2d.copy()
        return torch.from_numpy(writable_ids), torch.from_numpy(writable_mask), None

    def iter_batches(
        self,
        df: pd.DataFrame,
        spans: list[tuple[int, int]],
        padding_side: Literal["left", "right"],
    ) -> Generator[dict[str, torch.Tensor], None, None]:
        """Yield clipped token batches asynchronously prefetched onto self.device."""
        if not spans:
            return

        columns = (df[INPUT_ID_FIELD], df[ATTENTION_MASK_FIELD])
        total_batches = len(spans)
        next_to_submit = 0
        inflight: deque[Future[tuple[torch.Tensor, torch.Tensor, torch.cuda.Event | None]]] = deque()

        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="curator-h2d-prefetch")
        try:
            initial_count = min(self.prefetch_batches, total_batches)
            while next_to_submit < initial_count:
                slot = next_to_submit % self._num_slots
                inflight.append(executor.submit(self._stage_batch, slot, columns, spans[next_to_submit], padding_side))
                next_to_submit += 1

            while inflight:
                batch_ids, batch_mask, ready_event = inflight.popleft().result()
                if next_to_submit < total_batches:
                    slot = next_to_submit % self._num_slots
                    inflight.append(
                        executor.submit(self._stage_batch, slot, columns, spans[next_to_submit], padding_side)
                    )
                    next_to_submit += 1

                if ready_event is not None:
                    compute_stream = torch.cuda.current_stream(self.device)
                    compute_stream.wait_event(ready_event)
                    batch_ids.record_stream(compute_stream)
                    batch_mask.record_stream(compute_stream)
                yield {
                    INPUT_ID_FIELD: batch_ids,
                    ATTENTION_MASK_FIELD: batch_mask,
                }
                del batch_ids, batch_mask
        finally:
            while inflight:
                fut = inflight.popleft()
                if not fut.cancel():
                    try:
                        pending_ids, pending_mask, pending_evt = fut.result()
                        if pending_evt is not None:
                            pending_evt.synchronize()
                        del pending_ids, pending_mask
                    except Exception as drain_exc:  # noqa: BLE001
                        logger.debug(f"Ignored exception while draining inflight prefetch batch: {drain_exc}")
            executor.shutdown(wait=True)

    def close(self) -> None:
        """Synchronize the copy stream and release cached pinned host buffers."""
        if torch.cuda.is_available():
            self._copy_stream.synchronize()
        for idx in range(self._num_slots):
            self._pinned_ids[idx] = None
            self._pinned_masks[idx] = None


def iter_sync_batches(
    df: pd.DataFrame,
    spans: list[tuple[int, int]],
    padding_side: Literal["left", "right"],
    device: torch.device,
) -> Generator[dict[str, torch.Tensor], None, None]:
    """Yield clipped token batches synchronously (used on CPU or when prefetch_batches == 0)."""
    if not spans:
        return

    input_ids_col = df[INPUT_ID_FIELD]
    attention_mask_col = df[ATTENTION_MASK_FIELD]
    for span in spans:
        ids_2d, mask_2d = extract_clipped_token_arrays(
            input_ids_col=input_ids_col,
            attention_mask_col=attention_mask_col,
            span=span,
            padding_side=padding_side,
        )
        writable_ids = ids_2d if ids_2d.flags.writeable else ids_2d.copy()
        writable_mask = mask_2d if mask_2d.flags.writeable else mask_2d.copy()
        yield {
            INPUT_ID_FIELD: torch.from_numpy(writable_ids).to(device),
            ATTENTION_MASK_FIELD: torch.from_numpy(writable_mask).to(device),
        }
