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

"""Native-frame interval arithmetic shared by nonspeech mining and verification."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator


def verification_windows(
    start: int, stop: int, *, window_frames: int, stride_frames: int, shift_frames: int = 0
) -> Iterator[tuple[int, int]]:
    """Cover the exact crop including both edges, optionally shifting interior starts."""
    if not (0 <= start < stop and 0 < stride_frames <= window_frames and 0 <= shift_frames < stride_frames):
        msg = "Invalid native interval, window, stride, or shift"
        raise ValueError(msg)
    yield start, min(stop, start + window_frames)
    if stop - start <= window_frames:
        return
    final = stop - window_frames
    for left in range(start + (shift_frames or stride_frames), final, stride_frames):
        yield left, left + window_frames
    yield final, stop


def native_gaps(frames: int, channels: int, evidence: Iterable[list], guard: int) -> Iterator[tuple[int, int]]:
    """Keep gaps in the guarded union of all detectors and all channels."""
    spans = []
    for per_channel in evidence:
        if not isinstance(per_channel, list) or len(per_channel) != channels:
            msg = "Incomplete channel coverage"
            raise ValueError(msg)
        for detections in per_channel:
            if not isinstance(detections, list):
                msg = "Expected a list of intervals for each native channel"
                raise TypeError(msg)
            for start, stop in detections:
                if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= frames:
                    msg = f"Invalid native-frame activity interval: {(start, stop)}"
                    raise ValueError(msg)
                spans.append((max(0, start - guard), min(frames, stop + guard)))
    cursor = 0
    for start, stop in sorted(spans):
        if cursor < start:
            yield cursor, start
        cursor = max(cursor, stop)
    if cursor < frames:
        yield cursor, frames


SOURCE_CONTEXT_PASS = 2


def crop_windows(  # noqa: PLR0913
    start: int, stop: int, rate: int, window: float, stride: float, *, recording_frames: int
) -> Iterator[tuple[int, int, int]]:
    """Yield exact, shifted, and overlapping original-recording contexts for a crop."""
    if not 0 <= start < stop <= recording_frames:
        msg = "Crop lies outside the original recording"
        raise ValueError(msg)
    step = round(stride * rate)
    width = round(window * rate)
    for pass_index, shift in enumerate((0, step // 2)):
        for left, right in verification_windows(
            start, stop, window_frames=width, stride_frames=step, shift_frames=shift
        ):
            yield pass_index, left, right
    final = max(0, recording_frames - width)
    # First regular window whose exclusive right edge lies after the crop start.
    first = max(0, (start - width) // step + 1) * step
    for left in range(first, min(final, stop), step):
        yield SOURCE_CONTEXT_PASS, left, left + width
    if final < stop and start < recording_frames:
        yield SOURCE_CONTEXT_PASS, final, recording_frames
