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

from dataclasses import dataclass, field

from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import AudioTask


@dataclass
class CopyFieldStage(ProcessingStage[AudioTask, AudioTask]):
    """Copy ``text_key`` to ``output_text_key``, replacing what it held; a row without ``text_key`` gets empty text.

    A pipeline that leaves out an optional text step lists this stage in its place, so the later stages still read
    that step's output key.
    """

    text_key: str = "pnc_text"
    output_text_key: str = "tn_raw"
    name: str = "CopyField"
    resources: Resources = field(default_factory=lambda: Resources(cpus=1.0))

    def inputs(self) -> tuple[list[str], list[str]]:
        return [], [self.text_key]

    def outputs(self) -> tuple[list[str], list[str]]:
        return [], [self.output_text_key]

    def process(self, task: AudioTask) -> AudioTask:
        task.data[self.output_text_key] = task.data.get(self.text_key, "")
        return task
