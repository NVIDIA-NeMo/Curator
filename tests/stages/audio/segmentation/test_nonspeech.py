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

import pytest

from nemo_curator.stages.audio.segmentation.nonspeech import native_gaps, verification_windows


def test_stereo_union_with_guard_and_outward_rounding() -> None:
    assert list(native_gaps(100, 2, [[[(35, 60)], [(0, 12), (59, 72)]]], 1)) == [(13, 34), (73, 100)]


def test_all_channels_quiet_is_distinct_from_missing_channel() -> None:
    assert list(native_gaps(48000, 2, [[[], []]], 0)) == [(0, 48000)]
    with pytest.raises(ValueError, match="channel"):
        list(native_gaps(48000, 2, [[[]]], 0))


@pytest.mark.parametrize("span", [(0, float("nan")), (-1, 1), (2, 1), (1, 1001)])
def test_invalid_detector_times_cannot_become_verified_gaps(span: tuple[float, float]) -> None:
    with pytest.raises(ValueError, match="interval"):
        list(native_gaps(100, 1, [[[span]]], 0))


def test_shifted_windows_cover_both_edges_and_do_not_extend_crop() -> None:
    kwargs = {"window_frames": 30, "stride_frames": 25}
    assert list(verification_windows(8, 69, **kwargs)) == [(8, 38), (33, 63), (39, 69)]
    assert list(verification_windows(8, 69, shift_frames=12, **kwargs)) == [(8, 38), (20, 50), (39, 69)]
    assert list(verification_windows(8, 9, shift_frames=12, **kwargs)) == [(8, 9)]


def test_malformed_empty_channel_is_not_silence() -> None:
    with pytest.raises(TypeError, match="list of intervals"):
        list(native_gaps(100, 1, [[{}]], 0))
