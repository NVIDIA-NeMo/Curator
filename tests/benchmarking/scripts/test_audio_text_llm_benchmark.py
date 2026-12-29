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

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "benchmarking" / "scripts"))

from audio_text_llm_benchmark import _validate_workload_inputs

from nemo_curator.stages.audio.text_filtering import AudioTextLLMStage, CopyFieldStage
from nemo_curator.tasks import AudioTask


def _llm(name: str, text_key: str, output_text_key: str) -> AudioTextLLMStage:
    return AudioTextLLMStage(
        endpoint="http://server.test/v1",
        model_name="test-model",
        prompt="Rewrite.",
        name=name,
        text_key=text_key,
        output_text_key=output_text_key,
    )


def test_a_key_written_by_a_stage_between_the_llm_stages_is_not_required_of_the_input() -> None:
    tasks = [AudioTask(data={"audio_item_id": "clip", "text": "hello"})]
    pnc = _llm("PnC", "text", "pnc_text")
    code_switching = _llm("CodeSwitching", "tn_raw", "code_switched_text")
    _validate_workload_inputs(tasks, [pnc, CopyFieldStage(), code_switching])
    with pytest.raises(TypeError, match="requires string field 'tn_raw' for CodeSwitching"):
        _validate_workload_inputs(tasks, [pnc, code_switching])
