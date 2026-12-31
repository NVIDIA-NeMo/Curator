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

"""Unit tests for UTMOSAdapter."""

from __future__ import annotations

import errno
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest
import torch
from loguru import logger

from nemo_curator.models.audio.utmos import UTMOSAdapter, _load_predictor

if TYPE_CHECKING:
    from pathlib import Path


def test_unexpected_cache_lock_error_propagates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original_open = type(tmp_path).open
    error = OSError(errno.EIO, "Cache I/O error")

    def open_cache_file(path: Path, *args: object, **kwargs: object) -> object:
        if path.name == ".utmos.lock":
            raise error
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(type(tmp_path), "open", open_cache_file)
    with (
        patch("torch.hub.get_dir", return_value=str(tmp_path)),
        patch("torch.hub.load") as load_model,
        pytest.raises(OSError, match="Cache I/O error") as caught,
    ):
        _load_predictor()

    assert caught.value is error
    load_model.assert_not_called()


@pytest.mark.parametrize("read_only", [False, True])
def test_failed_github_load_uses_local_hub_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, read_only: bool
) -> None:
    cached_repo = tmp_path / "tarepan_SpeechMOS_v1.2.0"
    cached_repo.mkdir()
    (cached_repo / "hubconf.py").write_text(
        "import torch\n"
        "class Predictor(torch.nn.Module):\n"
        "    def forward(self, waveform, sample_rate):\n"
        "        return waveform.mean(dim=-1)\n"
        "def utmos22_strong():\n"
        "    return Predictor()\n"
    )
    load = torch.hub.load
    if read_only:
        original_open = type(tmp_path).open

        def open_cache_file(path: Path, *args: object, **kwargs: object) -> object:
            if path.name == ".utmos.lock":
                raise OSError(errno.EROFS, "Read-only file system")
            return original_open(path, *args, **kwargs)

        monkeypatch.setattr(type(tmp_path), "open", open_cache_file)

    def load_with_failed_github(repo: str, *args: object, **kwargs: object) -> object:
        if kwargs.get("source") != "local":
            msg = "original checkpoint load failure"
            raise RuntimeError(msg)
        return load(repo, *args, **kwargs)

    messages = []
    sink = logger.add(messages.append)
    try:
        with (
            patch("torch.hub.get_dir", return_value=str(tmp_path)),
            patch("torch.cuda.is_available", return_value=False),
            patch("torch.hub.load", side_effect=load_with_failed_github) as load_model,
        ):
            adapter = UTMOSAdapter()
            adapter.load_model(num_gpus=0)
            adapter.load_model(num_gpus=0)

        assert adapter._model is not None
        assert load_model.call_count == (1 if read_only else 2)
        assert load_model.call_args.args[0] == str(cached_repo)
        assert ("cache is not writable" if read_only else "original checkpoint load failure") in "".join(messages)
    finally:
        logger.remove(sink)


def test_score_resamples_to_model_rate_and_unload_releases_state() -> None:
    model = MagicMock(return_value=torch.tensor([3.25]))
    model.parameters = lambda: iter([torch.tensor([0.0])])
    adapter = UTMOSAdapter()
    adapter._model = model

    assert adapter.score(torch.zeros(1, 8000), 8000) == 3.25
    assert model.call_args.args[0].shape == (1, 16000)
    assert model.call_args.kwargs["sr"] == 16000

    adapter.unload_model()
    assert adapter._model is None
    assert adapter._resamplers == {}


@pytest.mark.parametrize("num_gpus", [0, 1])
@pytest.mark.parametrize(("cuda_available", "device"), [(True, torch.device("cuda:1")), (False, torch.device("cpu"))])
def test_load_model_uses_the_current_cuda_device_only_when_cuda_is_available(
    num_gpus: int, cuda_available: bool, device: torch.device
) -> None:
    predictor = MagicMock()
    predictor.to.return_value = predictor
    with (
        patch("nemo_curator.models.audio.utmos._load_predictor", return_value=predictor),
        patch("torch.cuda.is_available", return_value=cuda_available),
        patch("torch.cuda.current_device", return_value=1),
        patch("torch.randn", return_value=torch.zeros(1)) as warm_up_input,
    ):
        UTMOSAdapter().load_model(num_gpus=num_gpus)

    predictor.to.assert_called_once_with(device)
    assert warm_up_input.call_args.kwargs["device"] == device
