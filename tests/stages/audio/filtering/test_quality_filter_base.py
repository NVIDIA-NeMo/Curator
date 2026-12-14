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

"""Unit tests for the shared AudioQualityFilterStage base."""

from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import MagicMock, patch

import pytest
import torch

from nemo_curator.stages.audio.filtering.band import BandFilterStage
from nemo_curator.stages.audio.filtering.base import AudioQualityFilterStage
from nemo_curator.stages.audio.filtering.sigmos import MOSDimensionsFilterStage
from nemo_curator.stages.audio.filtering.utmos import MOSFilterStage
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import AudioTask

_BASE = "nemo_curator.stages.audio.filtering.base"
_FILTERS = [MOSFilterStage, MOSDimensionsFilterStage, BandFilterStage]
# UTMOS and SIGMOS catch any read error and warn on missing audio; Band does neither.
_READ_POLICY = [(MOSFilterStage, True), (MOSDimensionsFilterStage, True), (BandFilterStage, False)]


def test_a_filter_must_implement_its_scoring() -> None:
    @dataclass
    class IncompleteFilter(AudioQualityFilterStage):
        name: str = "IncompleteFilter"

    with pytest.raises(TypeError, match="_process_single"):
        IncompleteFilter()


@pytest.mark.parametrize(
    ("filter_cls", "adapter_kwargs"),
    [
        (MOSFilterStage, {"sample_rate": 22050}),
        (MOSDimensionsFilterStage, {"model_dir": "/models", "model_path": "/models/sigmos.onnx"}),
        (BandFilterStage, {"model_path": "/models/band.joblib", "cache_dir": "/cache"}),
    ],
)
def test_adapter_is_built_from_adapter_target_and_kwargs(
    filter_cls: type[AudioQualityFilterStage], adapter_kwargs: dict
) -> None:
    stage = filter_cls(adapter_target="unittest.mock.MagicMock", adapter_kwargs=adapter_kwargs)

    adapter = stage._create_adapter()

    assert isinstance(adapter, MagicMock)
    assert all(getattr(adapter, name) == value for name, value in adapter_kwargs.items())
    assert stage.adapter_kwargs == adapter_kwargs
    assert stage.adapter_kwargs is not adapter_kwargs


@pytest.mark.parametrize(
    ("filter_cls", "default_target"),
    [
        (MOSFilterStage, "nemo_curator.models.audio.utmos.UTMOSAdapter"),
        (MOSDimensionsFilterStage, "nemo_curator.models.audio.sigmos.SIGMOSAdapter"),
        (BandFilterStage, "nemo_curator.models.audio.band.predict.BandAdapter"),
    ],
)
def test_default_adapter_target(filter_cls: type[AudioQualityFilterStage], default_target: str) -> None:
    stage = filter_cls()

    assert stage.adapter_target == default_target
    assert type(stage._create_adapter()).__name__ == default_target.rsplit(".", 1)[1]


@pytest.mark.parametrize("filter_cls", _FILTERS)
def test_failed_model_load_is_unloaded_before_setup_raises(filter_cls: type[AudioQualityFilterStage]) -> None:
    adapter = MagicMock()
    adapter.load_model.side_effect = RuntimeError("load failed")
    stage = filter_cls(resources=Resources(cpus=1.0, gpus=0))

    with patch.object(filter_cls, "_create_adapter", return_value=adapter), pytest.raises(RuntimeError, match="load"):
        stage.setup()

    adapter.unload_model.assert_called_once_with()
    assert stage._adapter is None


@pytest.mark.parametrize("filter_cls", _FILTERS)
def test_node_setup_only_warns_when_the_download_fails(filter_cls: type[AudioQualityFilterStage]) -> None:
    adapter = MagicMock()
    adapter.download_weights_on_node.side_effect = OSError("offline")
    stage = filter_cls(resources=Resources(cpus=1.0, gpus=0))

    with patch.object(filter_cls, "_create_adapter", return_value=adapter):
        stage.setup_on_node()

    adapter.download_weights_on_node.assert_called_once_with()
    adapter.load_model.assert_not_called()


@pytest.mark.parametrize(("filter_cls", "catches_any_error"), _READ_POLICY)
def test_audio_read_error_handling_per_filter(
    filter_cls: type[AudioQualityFilterStage], catches_any_error: bool
) -> None:
    stage = filter_cls(resources=Resources(cpus=1.0, gpus=0))
    stage._adapter = MagicMock()
    task = AudioTask(data={"audio_filepath": "clip.wav"})

    with patch(f"{_BASE}.resolve_audio", side_effect=OSError("unreadable")):
        assert stage._resolve_mono_audio(task) is None
    with patch(f"{_BASE}.resolve_audio", side_effect=MemoryError()):
        if catches_any_error:
            assert stage._resolve_mono_audio(task) is None
        else:
            with pytest.raises(MemoryError):
                stage._resolve_mono_audio(task)


@pytest.mark.parametrize(("filter_cls", "warns"), _READ_POLICY)
def test_missing_audio_warning_per_filter(filter_cls: type[AudioQualityFilterStage], warns: bool) -> None:
    stage = filter_cls(resources=Resources(cpus=1.0, gpus=0))
    stage._adapter = MagicMock()

    with patch(f"{_BASE}.resolve_audio", return_value=None), patch(f"{_BASE}.logger") as log:
        assert stage._resolve_mono_audio(AudioTask(data={"audio_filepath": "clip.wav"})) is None

    assert log.warning.called is warns


@pytest.mark.parametrize("filter_cls", _FILTERS)
def test_setup_loads_once_and_teardown_unloads(filter_cls: type[AudioQualityFilterStage]) -> None:
    adapter = MagicMock()
    stage = filter_cls(resources=Resources(cpus=1.0, gpus=0.5))

    with patch.object(filter_cls, "_create_adapter", return_value=adapter) as create:
        stage.setup()
        stage.setup()

    create.assert_called_once_with()
    adapter.load_model.assert_called_once_with(num_gpus=1)
    assert stage._adapter is adapter
    stage.teardown()
    adapter.unload_model.assert_called_once_with()
    assert stage._adapter is None


@pytest.mark.parametrize("filter_cls", _FILTERS)
@pytest.mark.parametrize("residency", ["wavefrom", "", "FILE"])
def test_invalid_input_residency_is_rejected(filter_cls: type[AudioQualityFilterStage], residency: str) -> None:
    with pytest.raises(ValueError, match="input_residency"):
        filter_cls(input_residency=residency)


@pytest.mark.parametrize("filter_cls", _FILTERS)
@pytest.mark.parametrize(
    "params",
    [
        pytest.param({"segments_key": "audio_filepath"}, id="segments-aliases-filepath"),
        pytest.param({"waveform_key": "sample_rate"}, id="waveform-aliases-rate"),
    ],
)
def test_audio_input_role_collisions_are_rejected(
    filter_cls: type[AudioQualityFilterStage], params: dict[str, str]
) -> None:
    with pytest.raises(ValueError, match="Audio input keys must be distinct"):
        filter_cls(**params)


@pytest.mark.parametrize("filter_cls", _FILTERS)
@pytest.mark.parametrize("action", ["filter", "annotate"])
@pytest.mark.parametrize("segments", [None, "not-a-list", ["not-a-mapping"]])
def test_malformed_nested_carriers_follow_action_policy(
    filter_cls: type[AudioQualityFilterStage], action: str, segments: object
) -> None:
    stage = filter_cls(mode="auto", action=action)
    task = AudioTask(dataset_name="d", data={"segments": segments})

    result = stage.process(task)

    if action == "filter":
        assert result == []
    else:
        assert result is task
        if segments is None:
            assert task.data["segments"] == []


@pytest.mark.parametrize("threads", [1, 3])
def test_each_segment_is_scored_from_its_own_audio(threads: int) -> None:
    stage = MOSFilterStage(mode="segments", action="annotate", mos_threshold=None, audio_read_threads=threads)
    stage._adapter = MagicMock()
    stage._adapter.score.side_effect = lambda waveform, _sample_rate: float(waveform[0, 0])
    segments = [
        {"waveform": torch.full((1, 8), 1.0), "sample_rate": 16000},
        "not-a-mapping",
        {"waveform": torch.full((1, 8), 2.0), "sample_rate": 16000},
    ]
    task = AudioTask(data={"segments": segments})

    assert stage.process(task) is task

    first, bad, last = task.data["segments"]
    assert (first["utmos_mos"], bad, last["utmos_mos"]) == (1.0, "not-a-mapping", 2.0)


def test_a_filter_records_what_it_read_and_kept() -> None:
    stage = MOSFilterStage(mode="segments", mos_threshold=1.5)
    stage._adapter = MagicMock()
    stage._adapter.score.side_effect = lambda waveform, _sample_rate: float(waveform[0, 0])
    segments = [{"waveform": torch.full((1, 16000), value), "sample_rate": 16000} for value in (1.0, 2.0)]

    stage.process(AudioTask(data={"segments": segments}))

    metrics = stage._consume_custom_metrics()
    assert metrics.pop("process_time") >= 0
    assert metrics == {
        "entries_processed": 1.0,
        "input_count": 2.0,
        "output_count": 1.0,
        "filtered_count": 1.0,
        "audio_duration": 2.0,
    }


@pytest.mark.parametrize("filter_cls", _FILTERS)
@pytest.mark.parametrize("threads", [0, True, 1.5])
def test_invalid_audio_read_threads_is_rejected(filter_cls: type[AudioQualityFilterStage], threads: object) -> None:
    with pytest.raises(ValueError, match="audio_read_threads must be a positive integer"):
        filter_cls(audio_read_threads=threads)
