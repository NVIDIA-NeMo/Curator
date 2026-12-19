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

"""Unit tests for WhisperXVADAdapter (the WhisperX model is faked)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import soundfile as sf

from nemo_curator.models.audio.vad import whisperx as module
from nemo_curator.models.audio.vad.base import VADResult, VADSegment
from nemo_curator.models.audio.vad.whisperx import WhisperXVADAdapter
from nemo_curator.stages.audio._agent._conformance import assert_agent_ready
from nemo_curator.stages.audio.segmentation.vad_segmentation import VADSegmentationStage
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import AudioTask

if TYPE_CHECKING:
    from pathlib import Path


def test_detect_batch_maps_options_and_drops_short_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def fake_segments(_model: object, audio: np.ndarray, sample_rate: int, **kwargs: Any) -> list[dict[str, float]]:  # noqa: ANN401
        calls.append((audio.shape, sample_rate, kwargs))
        if sample_rate == 0:
            msg = "bad item"
            raise ValueError(msg)
        return [{"start": 0.0, "end": 0.5}, {"start": 1.0, "end": 3.0}]

    monkeypatch.setattr(module, "whisperx_vad_segments", fake_segments)
    adapter = WhisperXVADAdapter(threshold=0.6, min_duration_sec=1.0, max_duration_sec=30.0)
    adapter._model = object()

    results = adapter.detect_batch(
        [
            {"waveform": np.zeros(8, dtype=np.float32), "sample_rate": 16000},
            {"waveform": np.zeros(4), "sample_rate": 0},
        ]
    )

    assert calls[0] == ((1, 8), 16000, {"merge_max_length": 30.0, "vad_onset": 0.6})
    assert results[0] == VADResult(segments=[VADSegment(start=1.0, end=3.0)])
    assert results[1].segments == []
    assert "bad item" in results[1].error


def test_load_model_selects_device_and_unload_releases(monkeypatch: pytest.MonkeyPatch) -> None:
    loads = []
    monkeypatch.setattr(
        module, "load_whisperx_vad_model", lambda device, **kwargs: loads.append((device, kwargs)) or object()
    )
    adapter = WhisperXVADAdapter(threshold=0.4, vad_offset=0.3)

    adapter.download_weights_on_node()
    adapter.load_model(num_gpus=0)
    adapter.load_model(num_gpus=0)  # already loaded: no second load

    assert loads == [("cpu", {"vad_onset": 0.4, "vad_offset": 0.3, "hf_token": None})] * 2
    adapter.unload_model()
    with pytest.raises(RuntimeError, match="load_model"):
        adapter.detect_batch([])


def test_vad_segmentation_stage_runs_whisperx_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(module, "whisperx_vad_segments", lambda *_args, **_kwargs: [{"start": 0.1, "end": 0.4}])
    stage = VADSegmentationStage(
        adapter_target="nemo_curator.models.audio.vad.whisperx.WhisperXVADAdapter",
        min_duration_sec=0.0,
        nested=True,
        resources=Resources(cpus=1.0),
    )
    adapter = stage._create_adapter()
    adapter._model = object()
    stage._adapter = adapter
    task = AudioTask(data={"waveform": np.ones((1, 10), dtype=np.float32), "sample_rate": 10})

    (result,) = stage.process_batch([task])

    assert [(s["start_ms"], s["end_ms"]) for s in result.data["segments"]] == [(100, 400)]


def test_vad_segmentation_stage_fans_out_whisperx_segments(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        module,
        "whisperx_vad_segments",
        lambda *_args, **_kwargs: [{"start": 0.1, "end": 0.4}, {"start": 0.5, "end": 0.9}],
    )
    stage = VADSegmentationStage(
        adapter_target="nemo_curator.models.audio.vad.whisperx.WhisperXVADAdapter",
        min_duration_sec=0.0,
        resources=Resources(cpus=1.0),
    )
    adapter = stage._create_adapter()
    adapter._model = object()
    stage._adapter = adapter
    task = AudioTask(data={"waveform": np.ones((1, 10), dtype=np.float32), "sample_rate": 10})

    children = stage.process_batch([task])

    assert [(c.data["start_ms"], c.data["end_ms"], c.data["segment_num"]) for c in children] == [
        (100, 400, 0),
        (500, 900, 1),
    ]
    assert [c.data["waveform"].shape[-1] for c in children] == [3, 4]


def test_detect_batch_reports_the_merged_chunks_of_each_segment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        module,
        "whisperx_vad_segments",
        lambda *_args, **_kwargs: [{"start": 1.0, "end": 3.0, "segments": [(1.0, 2.0), (2.5, 3.0)]}],
    )
    adapter = WhisperXVADAdapter(min_duration_sec=0.0)
    adapter._model = object()

    (result,) = adapter.detect_batch([{"waveform": np.zeros(8, dtype=np.float32), "sample_rate": 16000}])

    assert result.segments == [VADSegment(start=1.0, end=3.0, spans=((1.0, 2.0), (2.5, 3.0)))]


# WhisperX settings that write {start, end, segments} items in seconds under vad_segments.
_WHISPERX = "nemo_curator.models.audio.vad.whisperx.WhisperXVADAdapter"
_SR = 16000
_CHUNKS = [
    {"start": 0.2, "end": 0.6, "segments": [(0.2, 0.4), (0.45, 0.6)]},
    {"start": 0.7, "end": 1.0, "segments": [(0.7, 1.0)]},
]


def _whisperx_stage(
    monkeypatch: pytest.MonkeyPatch,
    *,
    chunks: list[dict[str, Any]] | None = None,
    fail: bool = False,
    **overrides: Any,  # noqa: ANN401
) -> tuple[VADSegmentationStage, list[np.ndarray]]:
    seen: list[np.ndarray] = []

    def fake_segments(_model: object, audio: np.ndarray, _sample_rate: int, **_kwargs: Any) -> list[dict[str, Any]]:  # noqa: ANN401
        seen.append(audio.copy())
        if fail:
            msg = "vad exploded"
            raise ValueError(msg)
        return [dict(chunk) for chunk in (_CHUNKS if chunks is None else chunks)]

    monkeypatch.setattr(module, "whisperx_vad_segments", fake_segments)
    config: dict[str, Any] = {
        "adapter_target": _WHISPERX,
        "threshold": 0.5,
        "min_duration_sec": 0.0,
        "max_duration_sec": 40.0,
        "nested": True,
        "segments_key": "vad_segments",
        "audio_filepath_key": "resampled_audio_filepath",
        "input_residency": "file",
        "item_format": "span",
        "min_audio_duration_s": 0.5,
        "fail_on_audio_error": True,
        "fail_on_vad_error": True,
        "resources": Resources(cpus=1.0),
        **overrides,
    }
    stage = VADSegmentationStage(**config)
    adapter = stage._create_adapter()
    adapter._model = object()
    stage._adapter = adapter
    return stage, seen


def _wav(path: Path, seconds: float) -> tuple[str, np.ndarray]:
    audio = (np.arange(int(seconds * _SR), dtype=np.float32) % 100) / 100
    sf.write(path, audio, _SR, subtype="FLOAT")
    return str(path), audio


def test_whisperx_span_items_are_stored_unchanged_on_an_otherwise_untouched_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, _audio = _wav(tmp_path / "row.wav", 1.0)
    stage, seen = _whisperx_stage(monkeypatch)
    data = {"resampled_audio_filepath": path, "duration": 1.0, "pred_text": "hello"}
    task = AudioTask(data=dict(data))

    assert stage.process_batch([task]) == [task]

    assert task.data == {**data, "vad_segments": _CHUNKS}
    assert [len(audio[0]) for audio in seen] == [_SR]


@pytest.mark.parametrize(("manifest_duration", "seconds"), [(0.1, 1.0), (None, 0.25)])
def test_whisperx_recordings_shorter_than_half_a_second_get_an_empty_list_without_vad(
    manifest_duration: float | None, seconds: float, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The manifest duration decides when present, else the file header."""
    path, _audio = _wav(tmp_path / "row.wav", seconds)
    stage, seen = _whisperx_stage(monkeypatch)
    data = {"resampled_audio_filepath": path}
    if manifest_duration is not None:
        data["duration"] = manifest_duration
    task = AudioTask(data=dict(data))

    assert stage.process_batch([task]) == [task]

    assert task.data == {**data, "vad_segments": []}
    assert seen == []


def test_whisperx_resident_length_decides_which_recordings_are_short(monkeypatch: pytest.MonkeyPatch) -> None:
    stage, seen = _whisperx_stage(monkeypatch, input_residency="waveform")
    long = AudioTask(data={"waveform": np.ones((1, _SR), dtype=np.float32), "sample_rate": _SR, "duration": 0.1})
    short = AudioTask(data={"waveform": np.ones((1, 2), dtype=np.float32), "sample_rate": _SR, "duration": 99.0})

    stage.process_batch([long])
    stage.process_batch([short])

    assert long.data["vad_segments"] == _CHUNKS
    assert "waveform" in long.data
    assert short.data["vad_segments"] == []
    assert [len(audio[0]) for audio in seen] == [_SR]


def test_whisperx_vad_failure_raises_the_model_exception(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path, _audio = _wav(tmp_path / "row.wav", 1.0)
    stage, _seen = _whisperx_stage(monkeypatch, fail=True)

    with pytest.raises(ValueError, match=r"^vad exploded$"):
        stage.process_batch([AudioTask(data={"resampled_audio_filepath": path, "duration": 1.0})])


def test_whisperx_unreadable_file_fails_the_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not audio")
    stage, seen = _whisperx_stage(monkeypatch)

    with pytest.raises(RuntimeError, match="Failed to prepare VAD audio"):
        stage.process_batch([AudioTask(data={"resampled_audio_filepath": str(bad), "duration": 1.0})])
    assert seen == []


def test_whisperx_unreadable_file_without_duration_counts_as_short(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The header cannot give a length, so the row is skipped before the audio is read."""
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not audio")
    stage, seen = _whisperx_stage(monkeypatch)
    data = {"resampled_audio_filepath": str(bad)}
    task = AudioTask(data=dict(data))

    assert stage.process_batch([task]) == [task]

    assert task.data == {**data, "vad_segments": []}
    assert seen == []


def test_whisperx_fanout_children_copy_the_row_and_add_the_item(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, audio = _wav(tmp_path / "row.wav", 1.0)
    stage, _seen = _whisperx_stage(
        monkeypatch, nested=False, audio_filepath_key="audio_filepath", omit_parent_keys=["pred_text"]
    )
    task = AudioTask(
        dataset_name="set",
        data={"audio_filepath": path, "duration": 1.0, "pred_text": "hello", "speaker": "s0"},
        _metadata={"shard": "a"},
    )

    children = stage.process_batch([task])

    first = children[0].data
    assert list(first) == [
        "duration",
        "speaker",
        "waveform",
        "sample_rate",
        "start",
        "end",
        "start_ms",
        "end_ms",
        "segment_num",
        "original_file",
    ]
    assert (first["start"], first["end"], first["start_ms"], first["end_ms"]) == (0.2, 0.6, 200, 600)
    assert first["duration"] == 0.6 - 0.2
    assert (first["sample_rate"], first["segment_num"], first["original_file"]) == (_SR, 0, path)
    np.testing.assert_array_equal(first["waveform"], audio[None, 3200:9600])
    assert [child.data["segment_num"] for child in children] == [0, 1]
    assert children[1].data["end_ms"] == 1000
    assert {child.filepath_key for child in children} == {"audio_filepath"}
    assert all(child.dataset_name == "set" and child._metadata == {"shard": "a"} for child in children)


def test_whisperx_fanout_children_use_sample_aligned_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    stage, _seen = _whisperx_stage(monkeypatch, nested=False)
    waveform = np.arange(10, dtype=np.float32)[None, :]

    negative = stage._span_child_data({}, {"start": -0.2, "end": 0.4}, 0, waveform, 10, "source")
    overrun = stage._span_child_data({}, {"start": 0.8, "end": 1.5}, 1, waveform, 10, "source")

    assert (negative["start"], negative["end"], negative["duration"]) == (0.0, 0.4, 0.4)
    assert negative["waveform"].shape[-1] == 4
    assert (overrun["start"], overrun["end"]) == (0.8, 1.0)
    assert overrun["duration"] == pytest.approx(0.2)
    assert overrun["waveform"].shape[-1] == 2
    with pytest.raises(ValueError, match="end must be >= start"):
        stage._span_child_data({}, {"start": 0.8, "end": 0.2}, 2, waveform, 10, "source")


def test_whisperx_resident_pcm16_fanout_is_scaled_and_named_by_content(monkeypatch: pytest.MonkeyPatch) -> None:
    stage, seen = _whisperx_stage(
        monkeypatch,
        nested=False,
        input_residency="waveform",
        chunks=[{"start": 0.0, "end": 0.5, "segments": [(0.0, 0.5)]}],
    )
    pcm = np.full((1, _SR), 16384, dtype=np.int16)

    (child,) = stage.process_batch([AudioTask(data={"waveform": pcm, "sample_rate": _SR})])
    (named,) = stage.process_batch([AudioTask(data={"waveform": pcm, "sample_rate": _SR, "audio_item_id": "item-7"})])

    np.testing.assert_array_equal(seen[0], np.full((1, _SR), 0.5, dtype=np.float32))
    np.testing.assert_array_equal(child.data["waveform"], np.full((1, _SR // 2), 0.5, dtype=np.float32))
    assert child.data["original_file"].startswith("audio_")
    assert named.data["original_file"] == "item-7"


@pytest.mark.parametrize(("nested", "cardinality"), [(True, "1:1 nested-list"), (False, "1:N fan-out")])
def test_whisperx_span_contract_matches_the_output(
    nested: bool, cardinality: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, _audio = _wav(tmp_path / "row.wav", 1.0)
    stage, _seen = _whisperx_stage(monkeypatch, nested=nested, audio_filepath_key="audio_filepath")

    assert_agent_ready(
        stage,
        lambda: AudioTask(data={"audio_filepath": path, "duration": 1.0}),
        expected_cardinality=cardinality,
        available_keys={"audio_filepath", "duration"},
        segments_key="vad_segments" if nested else None,
    )
