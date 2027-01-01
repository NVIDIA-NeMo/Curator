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


@pytest.mark.parametrize(
    ("row", "copied"),
    [
        ({"asr_extras": {"followup_text": "so we went", "language_code": "en"}}, "so we went"),
        ({"asr_extras": {"language_code": "en"}}, ""),
        ({"asr_extras": "not a mapping"}, ""),
        ({"source_lang": "en"}, ""),
    ],
)
def test_entry_copies_one_entry_of_a_mapping_that_a_row_need_not_have(row: dict[str, object], copied: str) -> None:
    stage = CopyFieldStage(text_key="asr_extras", output_text_key="second_text", entry="followup_text")

    # process_batch checks the required inputs, so a row without the mapping must not be rejected.
    assert stage.process_batch([AudioTask(data=dict(row))])[0].data == {**row, "second_text": copied}
    assert (stage.inputs(), stage.outputs()) == (([], []), ([], ["second_text"]))
