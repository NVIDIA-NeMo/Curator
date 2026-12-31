# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

from __future__ import annotations

import sys
import types

import pytest


@pytest.fixture
def parse_blocks(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Blocks the decoder returns for every page.

    Stands in for the model's own package, which is installed from the model repository.
    """
    blocks: list[dict] = []
    decoder = types.ModuleType("nemotron_parse.postprocessing")
    decoder.extract_classes_bboxes = lambda _raw: tuple(
        [block[key] for block in blocks] for key in ("class", "bbox", "content")
    )
    decoder.postprocess_text = lambda text, _cls, **_kwargs: text
    monkeypatch.setitem(sys.modules, "nemotron_parse", types.ModuleType("nemotron_parse"))
    monkeypatch.setitem(sys.modules, "nemotron_parse.postprocessing", decoder)
    return blocks
