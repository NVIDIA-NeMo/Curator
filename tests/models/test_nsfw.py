# modality: image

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

import io
import pathlib
import zipfile
from unittest.mock import Mock, patch

import pytest

from nemo_curator.models.nsfw import NSFWModel, NSFWScorer


def test_model_dir_expands_user(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    home = tmp_path / "home"
    cwd = tmp_path / "cwd"
    home.mkdir()
    cwd.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(cwd)
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("clip_autokeras_binary_nsfw.pth", b"weights")
    with patch("nemo_curator.models.nsfw.requests.get", return_value=Mock(content=archive.getvalue())):
        NSFWScorer.download_weights_on_node("~/models")
    assert list((home / "models").rglob("clip_autokeras_binary_nsfw.pth"))
    scorer = NSFWScorer(model_dir="~/models")
    with patch("nemo_curator.models.nsfw.torch.load", return_value={}), patch.object(NSFWModel, "load_state_dict"):
        scorer.setup()
    assert scorer.weights_path.startswith(str(home / "models"))
    assert not (cwd / "~").exists()
