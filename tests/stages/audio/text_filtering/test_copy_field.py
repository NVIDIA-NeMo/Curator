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

from nemo_curator.stages.audio.text_filtering import CopyFieldStage
from nemo_curator.tasks import AudioTask


@pytest.mark.parametrize(
    ("row", "copied"),
    [
        ({"pnc_text": "नमस्ते।", "tn_raw": "old", "_skipme": "Wrong language"}, "नमस्ते।"),
        ({"tn_raw": "old"}, ""),
    ],
)
def test_copies_the_field_over_the_output_key_for_every_row(row: dict[str, str], copied: str) -> None:
    stage = CopyFieldStage()
    task = AudioTask(data=dict(row))

    assert stage.process(task).data == {**row, "tn_raw": copied}
    assert (stage.inputs(), stage.outputs()) == (([], ["pnc_text"]), ([], ["tn_raw"]))
