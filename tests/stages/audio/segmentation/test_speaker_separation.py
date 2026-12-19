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

import json
import os
import pickle
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import soundfile as sf
import torch
from pydub import AudioSegment

from nemo_curator.models.audio.speaker_diarization.base import DiarizationResult
from nemo_curator.models.audio.speaker_diarization.sortformer import NeMoSortformerAdapter
from nemo_curator.stages.audio._agent._conformance import assert_agent_ready
from nemo_curator.stages.audio._agent._planning import validate_pipeline
from nemo_curator.stages.audio.common import ManifestWriterStage
from nemo_curator.stages.audio.segmentation.speaker_separation import SpeakerSeparationStage
from nemo_curator.stages.audio.segmentation.speaker_separation_module.speaker_sep import (
    SpeakerResult,
    SpeakerSeparator,
)
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import AudioTask


def _make_audio_segment(duration_ms: int = 5000, sample_rate: int = 48000) -> AudioSegment:
    return AudioSegment.silent(duration=duration_ms, frame_rate=sample_rate)


def _make_task(duration_sec: float = 10.0, sample_rate: int = 48000) -> AudioTask:
    num_samples = int(duration_sec * sample_rate)
    return AudioTask(
        data={"waveform": torch.randn(1, num_samples), "sample_rate": sample_rate},
        dataset_name="test",
    )


class TestSpeakerSeparationStage:
    def test_ray_stage_spec(self) -> None:
        stage = SpeakerSeparationStage()

        assert stage.ray_stage_spec()["is_fanout_stage"] is True

    def test_process_returns_per_speaker_tasks(self) -> None:
        stage = SpeakerSeparationStage(min_duration=0.5)

        separator = MagicMock()
        speaker_data = {
            "speaker_0": SpeakerResult(_make_audio_segment(3000), 3.0, [(0.0, 3.0)]),
            "speaker_1": SpeakerResult(_make_audio_segment(4000), 4.0, [(0.0, 4.0)]),
        }
        separator.get_speaker_audio_data.return_value = speaker_data
        stage._separator = separator

        result = stage.process(_make_task())

        assert isinstance(result, list)
        assert len(result) == 2
        for r in result:
            assert isinstance(r, AudioTask)
            assert "speaker_id" in r.data
            assert "num_speakers" in r.data
            assert r.data["num_speakers"] == 2
            assert "duration" in r.data
        metrics = stage._consume_custom_metrics()
        assert metrics.pop("process_time") >= 0
        assert metrics == {"entries_processed": 1.0, "audio_duration": 10.0, "speakers_detected": 2.0}

    def test_process_output_keys(self) -> None:
        stage = SpeakerSeparationStage(min_duration=0.5)

        separator = MagicMock()
        separator.get_speaker_audio_data.return_value = {
            "spk_0": SpeakerResult(_make_audio_segment(5000), 5.0, [(0.0, 5.0)]),
        }
        stage._separator = separator

        result = stage.process(_make_task())

        assert len(result) == 1
        item = result[0].data
        assert item["speaker_id"] == "spk_0"
        assert item["num_speakers"] == 1
        assert item["duration"] == 5.0
        assert "waveform" in item
        assert "sample_rate" in item

    # --- output residency (write-to-disk extension) ---

    def test_default_output_is_in_memory_only(self) -> None:
        """Regression: default config emits a tensor and sets no disk gate/path."""
        contract = SpeakerSeparationStage().describe()
        assert contract.writes.produces == ["tensor"]
        assert contract.gates.writes_to_disk is False
        assert "audio_filepath" not in contract.writes.data_keys

    def test_write_to_disk_persists_and_sets_path(self, tmp_path) -> None:  # noqa: ANN001
        stage = SpeakerSeparationStage(min_duration=0.5, write_to_disk=True, separated_audio_dir=str(tmp_path / "sep"))
        separator = MagicMock()
        separator.get_speaker_audio_data.return_value = {
            "spk_0": SpeakerResult(_make_audio_segment(3000), 3.0, [(0.0, 3.0)]),
        }
        stage._separator = separator
        item = stage.process(_make_task())[0].data
        # default keep_waveform_in_task=True -> waveform AND a written per-speaker file
        assert "waveform" in item
        assert "audio_filepath" in item
        assert os.path.exists(item["audio_filepath"])

    def test_write_to_disk_only_drops_waveform(self, tmp_path) -> None:  # noqa: ANN001
        stage = SpeakerSeparationStage(
            min_duration=0.5,
            write_to_disk=True,
            separated_audio_dir=str(tmp_path / "sep"),
            keep_waveform_in_task=False,
        )
        separator = MagicMock()
        separator.get_speaker_audio_data.return_value = {
            "spk_0": SpeakerResult(_make_audio_segment(3000), 3.0, [(0.0, 3.0)]),
        }
        stage._separator = separator
        item = stage.process(_make_task())[0].data
        assert "waveform" not in item
        assert os.path.exists(item["audio_filepath"])

    def test_requires_dir_when_write_to_disk(self) -> None:
        with pytest.raises(ValueError, match="separated_audio_dir"):
            SpeakerSeparationStage(write_to_disk=True)

    def test_requires_at_least_one_output_sink(self) -> None:
        with pytest.raises(ValueError, match="keep_waveform_in_task or write_to_disk"):
            SpeakerSeparationStage(keep_waveform_in_task=False)

    def test_min_duration_filters_short_speakers(self) -> None:
        stage = SpeakerSeparationStage(min_duration=2.0)

        separator = MagicMock()
        separator.get_speaker_audio_data.return_value = {
            "speaker_0": SpeakerResult(_make_audio_segment(5000), 5.0, [(0.0, 5.0)]),
            "speaker_1": SpeakerResult(_make_audio_segment(1000), 1.0, [(0.0, 1.0)]),
        }
        stage._separator = separator

        result = stage.process(_make_task())

        assert len(result) == 1
        assert result[0].data["speaker_id"] == "speaker_0"

    def test_no_speakers_returns_empty(self) -> None:
        stage = SpeakerSeparationStage()

        separator = MagicMock()
        separator.get_speaker_audio_data.return_value = {}
        stage._separator = separator

        result = stage.process(_make_task())

        assert isinstance(result, list)
        assert len(result) == 0

    def test_no_audio_no_filepath_skipped(self) -> None:
        stage = SpeakerSeparationStage()
        stage._separator = MagicMock()

        task = AudioTask(
            data={"some_key": "value"},
            dataset_name="test",
        )
        result = stage.process(task)

        assert isinstance(result, list)
        assert len(result) == 0

    def test_separator_not_available(self) -> None:
        stage = SpeakerSeparationStage()
        stage._separator = None

        try:
            result = stage.process(_make_task())
        except RuntimeError:
            result = "raised"

        assert result == "raised"

    def test_pickling(self) -> None:
        stage = SpeakerSeparationStage(min_duration=1.0, exclude_overlaps=False)
        pickled = pickle.dumps(stage)
        restored = pickle.loads(pickled)  # noqa: S301
        assert restored.min_duration == 1.0
        assert restored.exclude_overlaps is False
        assert restored._separator is None

    def test_separator_exception_skips_task(self) -> None:
        stage = SpeakerSeparationStage(min_duration=0.5)

        separator = MagicMock()
        separator.get_speaker_audio_data.side_effect = RuntimeError("Simulated crash")
        stage._separator = separator

        result = stage.process(_make_task())

        assert isinstance(result, list)
        assert len(result) == 0


def _make_separator() -> SpeakerSeparator:
    """Create a SpeakerSeparator around a fake diarization adapter."""
    return SpeakerSeparator(
        MagicMock(),
        config={"speaker_gap_threshold": 0.1, "speaker_min_duration": 0.5, "speaker_buffer_time": 0.5},
    )


def test_separator_diarizes_mono_temp_wav_through_adapter() -> None:
    adapter = MagicMock()
    seen: dict[str, Any] = {}

    def diarize_batch(items: list[dict[str, Any]]) -> list[DiarizationResult]:
        audio, rate = sf.read(items[0]["audio_filepath"], dtype="float32")
        seen.update(shape=audio.shape, rate=rate)
        return [
            DiarizationResult(
                segments=[
                    {"start": 0.0, "end": 1.0, "speaker": "speaker_0"},
                    {"start": 1.5, "end": 2.0, "speaker": "speaker_1"},
                    {"start": 2.0, "end": 3.0, "speaker": "speaker_0"},
                ]
            )
        ]

    adapter.diarize_batch.side_effect = diarize_batch
    separator = SpeakerSeparator(adapter)

    segments = separator.diarize_audio(torch.stack([torch.zeros(800), torch.ones(800)]), sample_rate=8000)

    assert seen == {"shape": (800,), "rate": 8000}
    assert separator.get_speaker_segments(segments) == {
        "speaker_0": [(0.0, 1.0), (2.0, 3.0)],
        "speaker_1": [(1.5, 2.0)],
    }


@pytest.mark.parametrize("with_turns", [True, False])
def test_separator_keeps_turns_an_adapter_marks_as_overlapped(with_turns: bool) -> None:
    # An adapter with its own overlap detection moves those turns out of
    # ``segments``; the separator still needs them to cut or drop the overlap.
    whole = [
        {"start": 0.0, "end": 3.0, "speaker": "speaker_0"},
        {"start": 2.0, "end": 5.0, "speaker": "speaker_1"},
    ]
    adapter = MagicMock()
    adapter.diarize_batch.return_value = [
        DiarizationResult(segments=[], overlap_segments=whole, turns=whole if with_turns else None)
    ]
    separator = SpeakerSeparator(adapter, config={"speaker_min_duration": 0.5, "speaker_buffer_time": 0.5})
    waveform = torch.zeros(1, 800)

    assert separator.diarize_audio(waveform, sample_rate=8000) == whole
    assert separator.process_audio(waveform, sample_rate=8000, exclude_overlaps=True) == {
        "speaker_0": [(0.0, 1.5)],
        "speaker_1": [(3.5, 5.0)],
    }


def test_stage_runs_offline_sortformer_through_adapter() -> None:
    stage = SpeakerSeparationStage(resources=Resources(gpus=0.0))
    adapter = stage._create_adapter()

    assert isinstance(adapter, NeMoSortformerAdapter)
    assert adapter.model_id == "nvidia/diar_sortformer_4spk-v1"
    assert adapter.strict is True
    assert adapter.bounded_stft is False
    assert adapter.max_positional_encoding_length is None
    assert {
        adapter.chunk_len,
        adapter.chunk_left_context,
        adapter.chunk_right_context,
        adapter.fifo_len,
        adapter.spkcache_update_period,
        adapter.spkcache_len,
    } == {None}

    with (
        patch.object(NeMoSortformerAdapter, "load_model") as load,
        patch.object(NeMoSortformerAdapter, "unload_model") as unload,
    ):
        stage.setup()
        load.assert_called_once_with(num_gpus=0)
        assert isinstance(stage._adapter, NeMoSortformerAdapter)
        assert stage._separator.adapter is stage._adapter
        stage.teardown()
    unload.assert_called_once()
    assert stage._adapter is None
    assert stage._separator is None


def test_stage_builds_the_configured_adapter() -> None:
    target = f"{__name__}._FakeDiarizationAdapter"
    stage = SpeakerSeparationStage(
        adapter_target=target, adapter_kwargs={"model_id": "/models/diar.nemo"}, resources=Resources(gpus=0.0)
    )

    stage.setup()
    adapter = stage._adapter
    assert isinstance(adapter, _FakeDiarizationAdapter)
    assert adapter.kwargs == {"model_id": "/models/diar.nemo"}
    assert adapter.loaded_with == 0
    stage.teardown()
    assert adapter.unloaded
    assert stage._adapter is None


def test_failed_adapter_load_releases_the_adapter() -> None:
    stage = SpeakerSeparationStage(
        adapter_target=f"{__name__}._FakeDiarizationAdapter",
        adapter_kwargs={"fail_load": True},
        resources=Resources(gpus=0.0),
    )

    with pytest.raises(RuntimeError, match="load failed"):
        stage.setup()
    assert stage._adapter is None
    assert stage._separator is None


class _FakeDiarizationAdapter:
    def __init__(self, *, fail_load: bool = False, **kwargs: Any) -> None:  # noqa: ANN401
        self.kwargs = kwargs
        self.fail_load = fail_load
        self.loaded_with: int | None = None
        self.unloaded = False

    def download_weights_on_node(self) -> None:
        return None

    def load_model(self, *, num_gpus: int) -> None:
        if self.fail_load:
            msg = "load failed"
            raise RuntimeError(msg)
        self.loaded_with = num_gpus

    def unload_model(self) -> None:
        self.unloaded = True

    def diarize_batch(self, items: list[dict[str, Any]]) -> list[DiarizationResult]:
        return [DiarizationResult(segments=[]) for _ in items]


class TestMergeAdjacentSegments:
    def test_empty_segments(self) -> None:
        sep = _make_separator()
        assert sep.merge_adjacent_segments([], gap_threshold=0.1) == []

    def test_single_segment(self) -> None:
        sep = _make_separator()
        result = sep.merge_adjacent_segments([(1.0, 3.0)], gap_threshold=0.1)
        assert result == [(1.0, 3.0)]

    def test_merge_close_segments(self) -> None:
        sep = _make_separator()
        segments = [(0.0, 1.0), (1.05, 2.0), (2.05, 3.0)]
        result = sep.merge_adjacent_segments(segments, gap_threshold=0.1)
        assert len(result) == 1
        assert result[0] == (0.0, 3.0)

    def test_no_merge_distant_segments(self) -> None:
        sep = _make_separator()
        segments = [(0.0, 1.0), (2.0, 3.0)]
        result = sep.merge_adjacent_segments(segments, gap_threshold=0.1)
        assert len(result) == 2

    def test_unsorted_input_gets_sorted(self) -> None:
        sep = _make_separator()
        segments = [(2.0, 3.0), (0.0, 1.0), (1.05, 2.0)]
        result = sep.merge_adjacent_segments(segments, gap_threshold=0.1)
        assert len(result) == 1
        assert result[0] == (0.0, 3.0)

    def test_gap_within_threshold_merges(self) -> None:
        sep = _make_separator()
        segments = [(0.0, 1.0), (1.08, 2.0)]
        result = sep.merge_adjacent_segments(segments, gap_threshold=0.1)
        assert len(result) == 1

    def test_gap_just_over_threshold(self) -> None:
        sep = _make_separator()
        segments = [(0.0, 1.0), (1.2, 2.0)]
        result = sep.merge_adjacent_segments(segments, gap_threshold=0.1)
        assert len(result) == 2


class TestFilterShortSegments:
    def test_all_pass(self) -> None:
        sep = _make_separator()
        segs = {"spk0": [(0.0, 5.0), (6.0, 10.0)]}
        result = sep.filter_short_segments(segs, min_duration=1.0)
        assert len(result["spk0"]) == 2

    def test_all_filtered(self) -> None:
        sep = _make_separator()
        segs = {"spk0": [(0.0, 0.3), (1.0, 1.4)]}
        result = sep.filter_short_segments(segs, min_duration=1.0)
        assert len(result["spk0"]) == 0

    def test_mixed_pass_and_filter(self) -> None:
        sep = _make_separator()
        segs = {"spk0": [(0.0, 0.3), (1.0, 5.0)], "spk1": [(0.0, 0.1)]}
        result = sep.filter_short_segments(segs, min_duration=1.0)
        assert len(result["spk0"]) == 1
        assert result["spk0"][0] == (1.0, 5.0)
        assert len(result["spk1"]) == 0

    def test_exact_min_duration_passes(self) -> None:
        sep = _make_separator()
        segs = {"spk0": [(0.0, 1.0)]}
        result = sep.filter_short_segments(segs, min_duration=1.0)
        assert len(result["spk0"]) == 1


class TestCleanCutOverlappingSegments:
    def test_no_overlap(self) -> None:
        sep = _make_separator()
        segs = {"spk0": [(0.0, 2.0)], "spk1": [(3.0, 5.0)]}
        result = sep.clean_cut_overlapping_segments(segs)
        assert result["spk0"] == [(0.0, 2.0)]
        assert result["spk1"] == [(3.0, 5.0)]

    def test_full_overlap_splits(self) -> None:
        sep = _make_separator()
        segs = {"spk0": [(0.0, 5.0)], "spk1": [(2.0, 4.0)]}
        result = sep.clean_cut_overlapping_segments(segs)
        total_spk0 = sum(e - s for s, e in result["spk0"])
        total_spk1 = sum(e - s for s, e in result["spk1"])
        assert total_spk0 + total_spk1 <= 5.0

    def test_empty_input(self) -> None:
        sep = _make_separator()
        result = sep.clean_cut_overlapping_segments({})
        assert result == {}

    def test_single_speaker_no_change(self) -> None:
        sep = _make_separator()
        segs = {"spk0": [(0.0, 2.0), (3.0, 5.0)]}
        result = sep.clean_cut_overlapping_segments(segs)
        assert result["spk0"] == [(0.0, 2.0), (3.0, 5.0)]

    def test_adjacent_segments_no_cut(self) -> None:
        sep = _make_separator()
        segs = {"spk0": [(0.0, 2.0)], "spk1": [(2.0, 4.0)]}
        result = sep.clean_cut_overlapping_segments(segs)
        assert result["spk0"] == [(0.0, 2.0)]
        assert result["spk1"] == [(2.0, 4.0)]


class TestExcludeOverlappingSegments:
    def test_no_overlap_keeps_all(self) -> None:
        sep = _make_separator()
        segs = {"spk0": [(0.0, 2.0)], "spk1": [(4.0, 6.0)]}
        result = sep.exclude_overlapping_segments(segs, buffer_time=0.0)
        assert result["spk0"] == [(0.0, 2.0)]
        assert result["spk1"] == [(4.0, 6.0)]

    def test_full_overlap_excludes_both(self) -> None:
        sep = _make_separator()
        segs = {"spk0": [(0.0, 5.0)], "spk1": [(0.0, 5.0)]}
        result = sep.exclude_overlapping_segments(segs, buffer_time=0.0)
        assert len(result["spk0"]) == 0
        assert len(result["spk1"]) == 0

    def test_partial_overlap_keeps_non_overlapping_parts(self) -> None:
        sep = _make_separator()
        segs = {"spk0": [(0.0, 3.0)], "spk1": [(2.0, 5.0)]}
        result = sep.exclude_overlapping_segments(segs, buffer_time=0.0)
        spk0_dur = sum(e - s for s, e in result["spk0"])
        spk1_dur = sum(e - s for s, e in result["spk1"])
        assert spk0_dur > 0
        assert spk1_dur > 0
        assert spk0_dur <= 2.0
        assert spk1_dur <= 3.0

    def test_buffer_time_shrinks_segments(self) -> None:
        sep = _make_separator()
        segs = {"spk0": [(0.0, 3.0)], "spk1": [(2.0, 5.0)]}
        result_no_buf = sep.exclude_overlapping_segments(segs, buffer_time=0.0)
        result_with_buf = sep.exclude_overlapping_segments(segs, buffer_time=0.5)
        dur_no_buf = sum(e - s for s, e in result_no_buf["spk0"]) + sum(e - s for s, e in result_no_buf["spk1"])
        dur_with_buf = sum(e - s for s, e in result_with_buf["spk0"]) + sum(e - s for s, e in result_with_buf["spk1"])
        assert dur_with_buf <= dur_no_buf

    def test_empty_input(self) -> None:
        sep = _make_separator()
        result = sep.exclude_overlapping_segments({}, buffer_time=0.0)
        assert result == {}


class _TinyAudioSegment:
    """A pydub-shaped stub: just enough for the separator to hand back audio."""

    sample_width = 2
    channels = 1
    frame_rate = 16000

    def get_array_of_samples(self) -> list[int]:
        return [0, 500, -500, 0] * 100


def test_agent_fanout_children_have_isolated_metadata() -> None:
    """Fan-out children must own independent _metadata / _stage_perf copies.

    Pins the de-aliasing fix behaviorally: mutating one child must not leak into a
    sibling or the parent (the shared-reference bug class).
    """

    def fake_speaker_audio_data(*_args: Any, **_kwargs: Any) -> dict[str, Any]:  # noqa: ANN401
        return {
            "spk0": SimpleNamespace(audio=_TinyAudioSegment(), duration=0.25, diar_segments=[(0.0, 0.25)]),
            "spk1": SimpleNamespace(audio=_TinyAudioSegment(), duration=0.30, diar_segments=[(0.25, 0.55)]),
        }

    stage = SpeakerSeparationStage(
        input_residency="waveform",
        waveform_key="agent_waveform",
        sample_rate_key="agent_sr",
        min_duration=0.1,
        resources=Resources(gpus=0.0),
    )
    stage._separator = SimpleNamespace(get_speaker_audio_data=fake_speaker_audio_data)

    parent = AudioTask(
        dataset_name="t",
        data={"agent_waveform": torch.randn(1, 9600), "agent_sr": 16000},
        _metadata={"trace": "kept"},
        _stage_perf=["fanout-input"],
    )
    children = stage.process(parent)
    assert len(children) == 2

    children[0]._metadata["mutated"] = True
    children[0]._stage_perf.append("child0-only")

    assert "mutated" not in children[1]._metadata
    assert "mutated" not in parent._metadata
    assert "child0-only" not in children[1]._stage_perf
    assert "child0-only" not in parent._stage_perf
    assert children[1]._metadata["trace"] == "kept"


def _stubbed_speaker_stage(**kwargs: object) -> SpeakerSeparationStage:
    stage = SpeakerSeparationStage(min_duration=0.1, resources=Resources(gpus=0.0), **kwargs)
    stage._separator = SimpleNamespace(
        get_speaker_audio_data=lambda *_args, **_kwargs: {
            "spk_0": SpeakerResult(_make_audio_segment(500, sample_rate=11025), 0.5, [(0.0, 0.5)])
        }
    )
    return stage


def test_leading_fields_keep_their_positional_order() -> None:
    resources = Resources(cpus=2.0, gpus=0.0)
    stage = SpeakerSeparationStage(False, 1.2, 0.2, 0.3, "custom-name", 4, resources)

    assert stage.exclude_overlaps is False
    assert stage.min_duration == 1.2
    assert stage.gap_threshold == 0.2
    assert stage.buffer_time == 0.3
    assert stage.name == "custom-name"
    assert stage.batch_size == 4
    assert stage.resources is resources
    assert stage.audio_filepath_key == "audio_filepath"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"input_residency": "typo"},
        {"speaker_id_key": ""},
        {"speaker_id_key": "duration"},
        {"speaker_id_key": "waveform"},
        {"original_file_key": "audio_filepath"},
    ],
)
def test_invalid_residency_and_destructive_key_collisions_are_rejected(kwargs: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="must"):
        SpeakerSeparationStage(**kwargs)


def test_default_children_retain_parent_path_and_falsey_provenance() -> None:
    stage = _stubbed_speaker_stage(input_residency="waveform")
    task = _make_task(duration_sec=0.1, sample_rate=16000)
    task.data.update({"audio_filepath": "/parent.wav", "original_file": ""})

    child = stage.process(task)[0].data

    assert child["audio_filepath"] == "/parent.wav"
    assert child["original_file"] == ""


def test_default_packaging_failure_skips_the_task() -> None:
    stage = SpeakerSeparationStage(min_duration=0.1, resources=Resources(gpus=0.0))
    stage._separator = SimpleNamespace(
        get_speaker_audio_data=lambda *_args, **_kwargs: {
            "spk_0": SimpleNamespace(audio=object(), duration=0.5, diar_segments=[(0.0, 0.5)])
        }
    )

    assert stage.process(_make_task(duration_sec=0.1, sample_rate=16000)) == []


def test_static_contract_reports_model_download() -> None:
    assert SpeakerSeparationStage.describe_static().gates.requires_internet_first_run is True


def test_contract_declares_residency_specific_audio_replacements(tmp_path) -> None:  # noqa: ANN001
    memory = SpeakerSeparationStage().describe()
    output_dir = str(tmp_path / "separated")
    both = SpeakerSeparationStage(write_to_disk=True, separated_audio_dir=output_dir).describe()
    disk = SpeakerSeparationStage(
        keep_waveform_in_task=False,
        write_to_disk=True,
        separated_audio_dir=output_dir,
    ).describe()

    assert "audio_filepath" in memory.invalidates_keys
    assert "waveform" not in memory.removes_keys
    assert memory.removes_keys == ["audio", "num_samples"]
    assert not {"audio_filepath", "waveform"} & set(both.removes_keys)
    assert "waveform" in disk.removes_keys
    assert "audio_filepath" not in disk.removes_keys
    assert "sample_rate" in disk.writes.data_keys


def test_resident_stereo_is_downmixed_before_inference() -> None:
    stage = _stubbed_speaker_stage(input_residency="waveform")
    separator = MagicMock()
    separator.get_speaker_audio_data.return_value = {}
    stage._separator = separator
    stereo = torch.stack([torch.zeros(3200), torch.ones(3200)])

    assert stage.process(AudioTask(dataset_name="t", data={"waveform": stereo, "sample_rate": 16000})) == []

    passed = separator.get_speaker_audio_data.call_args.args[0]
    assert passed.shape == (1, 3200)
    torch.testing.assert_close(passed, torch.full((1, 3200), 0.5))


def test_auto_missing_resident_sample_rate_reads_header_without_replacing_waveform(tmp_path) -> None:  # noqa: ANN001
    path = tmp_path / "source.wav"
    sf.write(path, torch.full((1600,), 0.25).numpy(), 16000)
    stage = _stubbed_speaker_stage(input_residency="auto")
    separator = MagicMock()
    separator.get_speaker_audio_data.return_value = {}
    stage._separator = separator
    resident = torch.stack([torch.ones(3200), torch.zeros(3200)])
    task = AudioTask(
        dataset_name="t",
        data={"waveform": resident, "audio_filepath": str(path)},
    )

    assert stage.process(task) == []

    passed = separator.get_speaker_audio_data.call_args.args[0]
    assert passed.shape == (1, 3200)
    assert separator.get_speaker_audio_data.call_args.kwargs["sample_rate"] == 16000
    torch.testing.assert_close(passed, torch.full((1, 3200), 0.5))


@pytest.mark.parametrize("residency", ["file", "waveform", "auto"])
def test_agent_ready_residency_modes_are_model_free(residency: str, tmp_path) -> None:  # noqa: ANN001
    path = tmp_path / f"{residency}.wav"
    sf.write(path, torch.zeros(1600).numpy(), 16000)
    stage = _stubbed_speaker_stage(input_residency=residency)

    def fixture() -> AudioTask:
        if residency == "file":
            data = {"audio_filepath": str(path), "label": "kept"}
        else:
            data = {"waveform": torch.zeros(2, 1600), "sample_rate": 16000, "label": "kept"}
            if residency == "auto":
                data["audio_filepath"] = str(path)
        return AudioTask(dataset_name="t", data=data)

    assert_agent_ready(
        stage,
        fixture,
        expected_cardinality="1:N fan-out",
        available_keys=set(fixture().data),
    )


def test_custom_provenance_and_disk_only_sample_rate_are_declared(tmp_path) -> None:  # noqa: ANN001
    output_dir = tmp_path / "separated"
    stage = _stubbed_speaker_stage(
        input_residency="waveform",
        waveform_key="samples",
        sample_rate_key="hz",
        audio_filepath_key="recording_path",
        original_file_key="source_path",
        keep_waveform_in_task=False,
        write_to_disk=True,
        separated_audio_dir=str(output_dir),
    )

    def fixture() -> AudioTask:
        return AudioTask(
            dataset_name="t",
            data={
                "samples": torch.zeros(1, 1600),
                "hz": 16000,
                "recording_path": "/inputs/parent.wav",
                "source_path": "/archive/original.flac",
                "label": "kept",
            },
        )

    contract = assert_agent_ready(
        stage,
        fixture,
        expected_cardinality="1:N fan-out",
        available_keys=set(fixture().data),
    )
    child = stage.process(fixture())[0].data

    assert contract.preserves_upstream_keys is True
    assert "hz" in contract.writes.data_keys
    assert child["source_path"] == "/archive/original.flac"
    assert child["label"] == "kept"
    assert "samples" not in child
    assert "recording_path" in child
    assert os.path.basename(child["recording_path"]).startswith("original_spk_0_")
    assert child["hz"] == sf.info(child["recording_path"]).samplerate == 11025

    report = validate_pipeline(
        [stage, ManifestWriterStage(output_path=str(tmp_path / "manifest.jsonl"))],
        initial_keys=set(fixture().data),
        initial_roles={"waveform", "sample_rate", "audio_filepath", "original_file", "label"},
    )
    assert report.ok, report.issues


def test_single_speaker_persistence_failure_propagates(tmp_path) -> None:  # noqa: ANN001
    stage = _stubbed_speaker_stage(write_to_disk=True, separated_audio_dir=str(tmp_path))
    stage._write_speaker_wav = MagicMock(side_effect=OSError("simulated disk full"))

    with pytest.raises(OSError, match="simulated disk full"):
        stage.process(_make_task(duration_sec=0.1, sample_rate=16000))


def test_disk_only_remapped_waveform_does_not_leak_into_provenance(tmp_path: Path) -> None:
    stage = _stubbed_speaker_stage(
        input_residency="waveform",
        waveform_key="audio_filepath",
        audio_filepath_key="source_path",
        keep_waveform_in_task=False,
        write_to_disk=True,
        separated_audio_dir=str(tmp_path / "speakers"),
    )
    parent = AudioTask(data={"audio_filepath": torch.zeros(1, 1600), "sample_rate": 16000})
    writer = ManifestWriterStage(output_path=str(tmp_path / "manifest.jsonl"))
    report = validate_pipeline(
        [stage, writer],
        initial_keys=set(parent.data),
        initial_roles={"waveform", "sample_rate"},
        initial_tensor_keys={"audio_filepath"},
    )

    child = stage.process(parent)[0]
    writer.setup()
    writer.process(child)

    assert report.ok, report.issues
    row = json.loads((tmp_path / "manifest.jsonl").read_text())
    assert row["original_file"] == "unknown"
    assert Path(row["source_path"]).is_file()
    assert "audio_filepath" not in row


@pytest.mark.parametrize("path_key", ["audio", "waveform", "sample_rate", "duration", "num_samples"])
def test_memory_children_preserve_source_path_when_it_reuses_a_dropped_key(path_key: str) -> None:
    stage = _stubbed_speaker_stage(
        input_residency="waveform",
        waveform_key="samples",
        sample_rate_key="rate",
        duration_key="seconds",
        audio_filepath_key=path_key,
    )
    parent = AudioTask(data={"samples": torch.zeros(1, 1600), "rate": 16000, path_key: "/parent.wav"})

    child = stage.process(parent)[0]

    assert child.data[path_key] == "/parent.wav"
    assert path_key not in stage.describe().removes_keys
    assert path_key in stage.describe().invalidates_keys


def test_long_source_stem_fits_filesystem_component_limit(tmp_path: Path) -> None:
    stage = SpeakerSeparationStage(
        write_to_disk=True,
        separated_audio_dir=str(tmp_path),
        resources=Resources(gpus=0.0),
    )

    output = stage._write_speaker_wav(
        torch.zeros(1, 16),
        16000,
        f"/{'a' * 240}.wav",
        "speaker_0",
    )

    assert Path(output).exists()
    assert len(Path(output).name.encode("utf-8")) <= 255
    assert "~" in Path(output).stem


@pytest.mark.parametrize(
    "kwargs",
    [
        {"waveform_key": "audio"},
        {"duration_key": "num_samples"},
        {"audio_filepath_key": "source_path", "waveform_key": "audio_filepath"},
        {"waveform_key": "samples", "sample_rate_key": "waveform"},
    ],
)
def test_replaced_parent_keys_remain_available_in_speaker_contract(kwargs: dict[str, str]) -> None:
    stage = _stubbed_speaker_stage(input_residency="waveform", **kwargs)
    task = AudioTask(dataset_name="t", data={stage.waveform_key: torch.zeros(1, 1600), stage.sample_rate_key: 16000})

    contract = assert_agent_ready(stage, lambda: task, available_keys=set(task.data))

    assert not (set(contract.writes.data_keys) & {*contract.removes_keys, *contract.invalidates_keys})


def test_speaker_persistence_rejects_damaged_existing_output_without_replacing_it(tmp_path: Path) -> None:
    stage = _stubbed_speaker_stage(write_to_disk=True, separated_audio_dir=str(tmp_path))
    child = stage.process(_make_task(duration_sec=0.1, sample_rate=16000))[0]
    output = Path(child.data[stage.audio_filepath_key])
    output.write_bytes(b"damaged existing output")

    with pytest.raises(FileExistsError, match="existing"):
        stage.process(_make_task(duration_sec=0.1, sample_rate=16000))

    assert output.read_bytes() == b"damaged existing output"
    assert not list(tmp_path.glob(".speaker-separation-*"))


def test_speaker_persistence_reuses_identical_existing_output(tmp_path: Path) -> None:
    stage = _stubbed_speaker_stage(write_to_disk=True, separated_audio_dir=str(tmp_path))
    first = stage.process(_make_task(duration_sec=0.1, sample_rate=16000))[0]
    output = Path(first.data[stage.audio_filepath_key])
    original_stat = output.stat()

    second = stage.process(_make_task(duration_sec=0.1, sample_rate=16000))[0]

    assert second.data[stage.audio_filepath_key] == str(output)
    assert output.stat().st_ino == original_stat.st_ino
    assert output.stat().st_mtime_ns == original_stat.st_mtime_ns


def test_multi_speaker_publish_failure_retains_immutable_outputs(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    output_dir = tmp_path / "separated"
    initial = _stubbed_speaker_stage(write_to_disk=True, separated_audio_dir=str(output_dir))
    preexisting_path = initial.process(_make_task(duration_sec=0.1, sample_rate=16000))[0].data["audio_filepath"]
    preexisting_bytes = Path(preexisting_path).read_bytes()

    stage = SpeakerSeparationStage(
        min_duration=0.1,
        resources=Resources(gpus=0.0),
        write_to_disk=True,
        separated_audio_dir=str(output_dir),
    )
    stage._separator = SimpleNamespace(
        get_speaker_audio_data=lambda *_args, **_kwargs: {
            "spk_0": SpeakerResult(_make_audio_segment(500, sample_rate=11025), 0.5, [(0.0, 0.5)]),
            "spk_1": SpeakerResult(_make_audio_segment(600, sample_rate=11025), 0.6, [(0.0, 0.6)]),
            "spk_2": SpeakerResult(_make_audio_segment(700, sample_rate=11025), 0.7, [(0.0, 0.7)]),
        }
    )
    real_link = os.link

    def fail_last_publish(source: str, destination: str) -> None:
        if "_spk_2_" in os.path.basename(destination):
            msg = "publish failed"
            raise OSError(msg)
        real_link(source, destination)

    monkeypatch.setattr(os, "link", fail_last_publish)
    with pytest.raises(OSError, match="publish failed"):
        stage.process(_make_task(duration_sec=0.1, sample_rate=16000))

    assert Path(preexisting_path).read_bytes() == preexisting_bytes
    published = sorted(str(path) for path in output_dir.glob("*.wav"))
    assert preexisting_path in published
    assert len(published) == 2


def test_concurrent_duplicate_publish_failure_never_deletes_successful_outputs(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    output_dir = tmp_path / "separated"

    def make_stage() -> SpeakerSeparationStage:
        stage = SpeakerSeparationStage(
            min_duration=0.1,
            resources=Resources(gpus=0.0),
            write_to_disk=True,
            separated_audio_dir=str(output_dir),
        )
        stage._separator = SimpleNamespace(
            get_speaker_audio_data=lambda *_args, **_kwargs: {
                "spk_0": SpeakerResult(_make_audio_segment(500, sample_rate=11025), 0.5, [(0.0, 0.5)]),
                "spk_1": SpeakerResult(_make_audio_segment(600, sample_rate=11025), 0.6, [(0.0, 0.6)]),
                "spk_2": SpeakerResult(_make_audio_segment(700, sample_rate=11025), 0.7, [(0.0, 0.7)]),
            }
        )
        return stage

    first_published = threading.Event()
    successful_task_done = threading.Event()
    real_link = os.link

    def interleaved_link(source: str, destination: str) -> None:
        if threading.current_thread().name == "task-a":
            if "_spk_0_" in os.path.basename(destination) and not first_published.is_set():
                real_link(source, destination)
                first_published.set()
                assert successful_task_done.wait(timeout=5)
                return
            if "_spk_2_" in os.path.basename(destination):
                msg = "task A publish failed"
                raise OSError(msg)
        real_link(source, destination)

    monkeypatch.setattr(os, "link", interleaved_link)
    results: dict[str, list[AudioTask]] = {}
    errors: dict[str, BaseException] = {}

    def run(label: str, stage: SpeakerSeparationStage) -> None:
        try:
            results[label] = stage.process(_make_task(duration_sec=0.1, sample_rate=16000))
        except BaseException as error:  # noqa: BLE001 - thread captures the exact stage failure
            errors[label] = error
        finally:
            if label == "b":
                successful_task_done.set()

    task_a = threading.Thread(target=run, args=("a", make_stage()), name="task-a")
    task_b = threading.Thread(target=run, args=("b", make_stage()), name="task-b")
    task_a.start()
    assert first_published.wait(timeout=5)
    task_b.start()
    task_a.join(timeout=5)
    task_b.join(timeout=5)

    assert not task_a.is_alive()
    assert not task_b.is_alive()
    assert isinstance(errors.get("a"), OSError)
    assert "b" not in errors
    assert len(results["b"]) == 3
    assert all(Path(child.data["audio_filepath"]).exists() for child in results["b"])
