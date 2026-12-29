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

from __future__ import annotations

import errno
import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import fsspec
import numpy as np
import pytest
import torch

from nemo_curator.models.audio.speaker_diarization.base import DiarizationInputError, DiarizationResult
from nemo_curator.stages.audio._agent._conformance import assert_agent_ready
from nemo_curator.stages.audio.inference.base import AdapterInferenceStage
from nemo_curator.stages.audio.inference.speaker_diarization.stage import (
    InferenceDiarizationStage,
    _write_rttm,
)
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import AudioTask


@dataclass
class _RecordingAdapter:
    results: list[DiarizationResult] | None = None
    items: list[dict] = field(default_factory=list)

    def diarize_batch(self, items: list[dict]) -> list[DiarizationResult]:
        self.items = items
        if self.results is not None:
            return self.results
        return [
            DiarizationResult(
                segments=[{"start": 0.0, "end": float(item["audio_seconds"]), "speaker": item["task_id"]}]
            )
            for item in items
        ]


def _waveform_task(task_id: str, samples: int, *, sample_rate: int = 16000) -> AudioTask:
    return AudioTask(
        task_id=task_id,
        data={"waveform": np.zeros(samples, dtype=np.float32), "sample_rate": sample_rate},
    )


def _rttm_task_dir(task_id: str) -> str:
    return hashlib.sha256(task_id.encode()).hexdigest()


def test_stage_uses_shared_adapter_lifecycle() -> None:
    assert issubclass(InferenceDiarizationStage, AdapterInferenceStage)


def test_process_batch_sorts_model_work_and_restores_task_order() -> None:
    stage = InferenceDiarizationStage(waveform_key="waveform", input_residency="waveform")
    adapter = _RecordingAdapter()
    stage._adapter = adapter
    tasks = [_waveform_task("long", 32000), _waveform_task("short", 8000)]

    result = stage.process_batch(tasks)

    assert result == tasks
    assert [item["task_id"] for item in adapter.items] == ["short", "long"]
    assert result[0].data["diar_segments"][0]["speaker"] == "long"
    assert result[1].data["diar_segments"][0]["speaker"] == "short"
    assert result[0].data["num_speakers"] == 1
    assert [task.task_id for task in result] == ["long", "short"]


def test_file_mode_delegates_path_without_eager_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    stage = InferenceDiarizationStage()
    adapter = _RecordingAdapter(results=[DiarizationResult(segments=[])])
    stage._adapter = adapter
    monkeypatch.setattr("soundfile.info", lambda _path: SimpleNamespace(frames=160, samplerate=16000))

    task = AudioTask(task_id="file", data={"audio_filepath": "/audio/file.wav"})
    result = stage.process_batch([task])

    assert result[0].data["diar_segments"] == []
    assert result[0].data["num_speakers"] == 0
    assert adapter.items[0]["audio_filepath"] == "/audio/file.wav"
    assert adapter.items[0]["audio_seconds"] == 0.01


def test_file_mode_leaves_unprobeable_path_for_provider_decoder(monkeypatch: pytest.MonkeyPatch) -> None:
    stage = InferenceDiarizationStage()
    adapter = _RecordingAdapter(results=[DiarizationResult(segments=[])])
    stage._adapter = adapter
    monkeypatch.setattr("soundfile.info", lambda _path: (_ for _ in ()).throw(RuntimeError("codec")))

    task = AudioTask(task_id="provider", data={"audio_filepath": "/provider/native.codec"})
    result = stage.process_batch([task])

    assert result == [task]
    assert adapter.items[0]["audio_filepath"] == "/provider/native.codec"
    assert adapter.items[0]["audio_seconds"] == float("inf")


def test_a_home_relative_audio_path_is_probed_for_its_length(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import soundfile as sf

    monkeypatch.setenv("HOME", str(tmp_path))
    sf.write(tmp_path / "a.wav", np.zeros(16000, dtype=np.float32), 16000, subtype="FLOAT")
    stage = InferenceDiarizationStage()
    adapter = _RecordingAdapter(results=[DiarizationResult(segments=[])])
    stage._adapter = adapter

    stage.process_batch([AudioTask(data={"audio_filepath": "~/a.wav"})])

    assert adapter.items[0]["audio_filepath"] == "~/a.wav"  # the adapter still gets the path as written
    assert adapter.items[0]["audio_seconds"] == 1.0


def test_fanout_reads_a_home_relative_audio_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import soundfile as sf

    monkeypatch.setenv("HOME", str(tmp_path))
    sf.write(tmp_path / "a.wav", np.zeros(16000, dtype=np.float32), 16000, subtype="FLOAT")
    stage = InferenceDiarizationStage(input_residency="file", fanout=True)
    stage._adapter = _RecordingAdapter(
        results=[DiarizationResult(segments=[{"start": 0.0, "end": 0.5, "speaker": "speaker_0"}])]
    )

    (child,) = stage.process_batch([AudioTask(data={"audio_filepath": "~/a.wav"})])

    assert child.data["waveform"].shape == (1, 8000)
    assert child.data["original_file"] == "~/a.wav"


def test_non_speaker_fill_ends_at_the_last_turn_for_an_unprobeable_file(monkeypatch: pytest.MonkeyPatch) -> None:
    stage = InferenceDiarizationStage(non_speaker_segment_max_length=1.0)
    stage._adapter = _RecordingAdapter(
        results=[DiarizationResult(segments=[{"start": 0.5, "end": 1.0, "speaker": "speaker_0"}])]
    )
    monkeypatch.setattr("soundfile.info", lambda _path: (_ for _ in ()).throw(RuntimeError("codec")))

    task = AudioTask(task_id="unprobed", data={"audio_filepath": "/provider/native.codec"})
    stage.process_batch([task])

    # The file length is unknown (inf), so the fill stops at the end of the last turn.
    assert [(s["speaker"], s["start"], s["end"]) for s in task.data["diar_segments"]] == [
        ("no-speaker", 0, 0.5),
        ("speaker_0", 0.5, 1.0),
    ]


def test_file_mode_isolates_a_bad_decode_without_losing_valid_peers(monkeypatch: pytest.MonkeyPatch) -> None:
    class _SelectiveAdapter:
        def diarize_batch(self, items: list[dict]) -> list[DiarizationResult]:
            if any(item["task_id"] == "bad" for item in items):
                message = "decode failed"
                raise DiarizationInputError(message)
            return [
                DiarizationResult(segments=[{"start": 0.0, "end": 1.0, "speaker": item["task_id"]}]) for item in items
            ]

    stage = InferenceDiarizationStage()
    stage._adapter = _SelectiveAdapter()
    monkeypatch.setattr("soundfile.info", lambda _path: SimpleNamespace(frames=16000, samplerate=16000))
    tasks = [
        AudioTask(task_id="good-first", data={"audio_filepath": "/audio/shared.wav"}),
        AudioTask(task_id="bad", data={"audio_filepath": "/broken/shared.wav"}),
        AudioTask(task_id="good-last", data={"audio_filepath": "/other/shared.wav"}),
    ]

    result = stage.process_batch(tasks)

    assert result == tasks
    assert result[0].data["diar_segments"][0]["speaker"] == "good-first"
    assert result[2].data["diar_segments"][0]["speaker"] == "good-last"
    assert result[1].data["diar_segments"] == []
    assert result[1].data["additional_notes"]["Sortformer_inference"] == "audio_load_error"


@pytest.mark.parametrize("task_count", [1, 2])
def test_file_mode_marks_every_corrupt_input_without_aborting(
    task_count: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _CorruptAdapter:
        def diarize_batch(self, _items: list[dict]) -> list[DiarizationResult]:
            message = "decode failed"
            raise DiarizationInputError(message)

    stage = InferenceDiarizationStage()
    stage._adapter = _CorruptAdapter()
    monkeypatch.setattr("soundfile.info", lambda _path: SimpleNamespace(frames=16000, samplerate=16000))
    tasks = [AudioTask(task_id=str(index), data={"audio_filepath": f"/{index}.wav"}) for index in range(task_count)]

    assert stage.process_batch(tasks) == tasks
    assert all(task.data["additional_notes"]["Sortformer_inference"] == "audio_load_error" for task in tasks)


def test_file_mode_propagates_disk_exhaustion_without_bisection(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    class _FullDiskAdapter:
        def diarize_batch(self, _items: list[dict]) -> list[DiarizationResult]:
            nonlocal calls
            calls += 1
            raise OSError(errno.ENOSPC, "No space left on device")

    stage = InferenceDiarizationStage()
    stage._adapter = _FullDiskAdapter()
    monkeypatch.setattr("soundfile.info", lambda _path: SimpleNamespace(frames=16000, samplerate=16000))
    tasks = [
        AudioTask(task_id="first", data={"audio_filepath": "/audio/first.wav"}),
        AudioTask(task_id="second", data={"audio_filepath": "/audio/second.wav"}),
    ]

    with pytest.raises(OSError, match="No space left"):
        stage.process_batch(tasks)
    assert calls == 1


def test_file_mode_fail_on_audio_error_propagates_decode_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    class _CorruptAdapter:
        def diarize_batch(self, _items: list[dict]) -> list[DiarizationResult]:
            message = "decode failed"
            raise DiarizationInputError(message)

    stage = InferenceDiarizationStage(fail_on_audio_error=True)
    stage._adapter = _CorruptAdapter()
    monkeypatch.setattr("soundfile.info", lambda _path: SimpleNamespace(frames=16000, samplerate=16000))

    with pytest.raises(DiarizationInputError, match="decode failed"):
        stage.process_batch([AudioTask(task_id="bad", data={"audio_filepath": "/bad.wav"})])


def test_file_mode_propagates_a_batch_wide_adapter_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    class _BrokenAdapter:
        def diarize_batch(self, _items: list[dict]) -> list[DiarizationResult]:
            message = "provider unavailable"
            raise RuntimeError(message)

    stage = InferenceDiarizationStage()
    stage._adapter = _BrokenAdapter()
    monkeypatch.setattr("soundfile.info", lambda _path: SimpleNamespace(frames=16000, samplerate=16000))
    tasks = [
        AudioTask(task_id="first", data={"audio_filepath": "/audio/first.wav"}),
        AudioTask(task_id="second", data={"audio_filepath": "/audio/second.wav"}),
    ]

    with pytest.raises(RuntimeError, match="provider unavailable"):
        stage.process_batch(tasks)


def test_resume_uses_key_presence_for_empty_result() -> None:
    stage = InferenceDiarizationStage(waveform_key="waveform", input_residency="waveform", skip_if_output_exists=True)
    adapter = _RecordingAdapter()
    stage._adapter = adapter
    task = _waveform_task("done", 160)
    task.data.update({"diar_segments": [], "num_speakers": 0})

    assert stage.process_batch([task]) == [task]
    assert adapter.items == []


def test_resume_requires_the_overlap_list_when_enabled() -> None:
    stage = InferenceDiarizationStage(
        waveform_key="waveform",
        input_residency="waveform",
        skip_if_output_exists=True,
        overlap_segments_key="overlap_segments",
    )
    adapter = _RecordingAdapter()
    stage._adapter = adapter
    task = _waveform_task("partial", 160)
    task.data.update({"diar_segments": [], "num_speakers": 0})

    stage.process_batch([task])
    assert [item["task_id"] for item in adapter.items] == ["partial"]
    assert task.data["overlap_segments"] == []
    adapter.items = []
    stage.process_batch([task])
    assert adapter.items == []  # an empty overlap list still counts as complete


def test_overlapped_turns_are_kept_without_an_overlap_field(tmp_path: Path) -> None:
    result = DiarizationResult(
        segments=[{"start": 0.0, "end": 0.5, "speaker": "A"}],
        overlap_segments=[{"start": 0.5, "end": 1.0, "speaker": "B"}],
    )
    stage = InferenceDiarizationStage(input_residency="waveform", rttm_out_dir=str(tmp_path))
    stage._adapter = _RecordingAdapter(results=[result])
    task = _waveform_task("mix", 16000)
    stage.process_batch([task])
    assert task.data["num_speakers"] == 2
    assert "overlap_segments" not in task.data
    metrics = stage._consume_custom_metrics()
    assert metrics.pop("process_time") >= 0
    assert metrics == {
        "entries_processed": 1.0,
        "segments_detected": 1.0,
        "overlap_segments_detected": 1.0,
        "speakers_detected": 2.0,
        "audio_duration": 1.0,
    }
    assert " B " in (tmp_path / task.data["rttm_filepath"]).read_text()

    fanout = InferenceDiarizationStage(input_residency="waveform", fanout=True)
    fanout._adapter = _RecordingAdapter(results=[result])
    children = fanout.process_batch([_waveform_task("mix", 16000)])
    assert [(child.data["start"], child.data["speaker"]) for child in children] == [(0.0, "A"), (0.5, "B")]


def _prepared_resident_input(waveform: object, **kwargs: object) -> tuple[list[dict], AudioTask]:
    stage = InferenceDiarizationStage(waveform_key="waveform", input_residency="waveform", **kwargs)
    adapter = _RecordingAdapter()
    stage._adapter = adapter
    task = AudioTask(task_id="mix", data={"waveform": waveform, "sample_rate": 16000})
    stage.process_batch([task])
    return adapter.items, task


def test_resident_waveform_is_cast_to_float32_without_scaling() -> None:
    pcm = np.array([0, 1000, -16384], dtype=np.int16)
    (item,), _task = _prepared_resident_input(pcm)
    np.testing.assert_array_equal(item["waveform"], np.array([0.0, 1000.0, -16384.0], dtype=np.float32))

    samples = torch.linspace(-0.5, 0.5, 1600, dtype=torch.bfloat16)
    (from_bf16,), _task = _prepared_resident_input(samples)
    (from_fp32,), _task = _prepared_resident_input(samples.float())
    np.testing.assert_array_equal(from_bf16["waveform"], from_fp32["waveform"])


def test_scale_pcm_waveform_scales_integer_pcm() -> None:
    pcm = np.array([0, 16384, -16384], dtype=np.int16)
    (item,), _task = _prepared_resident_input(pcm, scale_pcm_waveform=True)
    np.testing.assert_array_equal(item["waveform"], np.array([0.0, 0.5, -0.5], dtype=np.float32))


@pytest.mark.parametrize("kwargs", [{"scale_pcm_waveform": True}, {"fanout": True}])
def test_scaled_resident_input_rejects_bfloat16(kwargs: dict[str, bool]) -> None:
    samples = torch.linspace(-0.5, 0.5, 1600, dtype=torch.bfloat16)
    items, task = _prepared_resident_input(samples, **kwargs)
    assert items == []
    assert task.data["additional_notes"]["Sortformer_inference"] == "audio_load_error"
    with pytest.raises(RuntimeError, match="Failed to prepare diarization audio"):
        _prepared_resident_input(samples, fail_on_audio_error=True, **kwargs)


def test_unset_model_id_keeps_the_adapter_default() -> None:
    target = "nemo_curator.models.audio.speaker_diarization.pyannote.PyAnnoteDiarizationAdapter"
    assert InferenceDiarizationStage(adapter_target=target)._create_adapter().model_id == (
        "pyannote/speaker-diarization-3.1"
    )
    assert InferenceDiarizationStage(adapter_target=target, model_id="local/pipeline")._create_adapter().model_id == (
        "local/pipeline"
    )


@pytest.mark.parametrize(
    ("kwargs", "key"),
    [
        ({"skip_if_output_exists": True, "overlap_segments_key": "overlap_segments"}, "overlap_segments"),
        ({"non_speaker_segment_max_length": 40.0}, "duration"),
        ({"global_speaker_ids": True}, "session_name"),
        ({"rttm_next_to_audio": True}, "session_name"),
    ],
)
def test_describe_declares_every_optional_read(kwargs: dict[str, object], key: str) -> None:
    assert key in InferenceDiarizationStage(**kwargs).describe().optional_reads.data_keys


@pytest.mark.parametrize("max_length", [0.0, -1.0, float("nan"), float("inf")])
def test_rejects_non_speaker_lengths_that_never_end_a_gap(max_length: float) -> None:
    with pytest.raises(ValueError, match="non_speaker_segment_max_length"):
        InferenceDiarizationStage(non_speaker_segment_max_length=max_length)


def test_read_error_passes_through_without_adapter_call() -> None:
    stage = InferenceDiarizationStage(waveform_key="waveform", input_residency="waveform")
    adapter = _RecordingAdapter()
    stage._adapter = adapter
    task = AudioTask(task_id="bad", data={"read_error": True})

    assert stage.process_batch([task]) == [task]
    assert adapter.items == []


def test_audio_error_is_task_local_by_default() -> None:
    stage = InferenceDiarizationStage(waveform_key="waveform", input_residency="waveform")
    stage._adapter = _RecordingAdapter()
    task = AudioTask(task_id="bad", data={"waveform": np.array([np.nan]), "sample_rate": 16000})

    result = stage.process_batch([task])[0]

    assert result.data["diar_segments"] == []
    assert result.data["num_speakers"] == 0
    assert result.data["additional_notes"]["Sortformer_inference"] == "audio_load_error"


@pytest.mark.parametrize("error", [MemoryError("out of memory"), torch.cuda.OutOfMemoryError("out of memory")])
def test_audio_preparation_memory_failures_propagate(error: Exception, monkeypatch: pytest.MonkeyPatch) -> None:
    stage = InferenceDiarizationStage(waveform_key="waveform", input_residency="waveform")
    stage._adapter = _RecordingAdapter()
    monkeypatch.setattr(stage, "_prepare_waveform", lambda *_args: (_ for _ in ()).throw(error))

    with pytest.raises(type(error), match="out of memory"):
        stage.process_batch([_waveform_task("bad", 160)])


@pytest.mark.parametrize("error", [MemoryError("out of memory"), torch.cuda.OutOfMemoryError("out of memory")])
def test_adapter_memory_failures_propagate_without_isolation(
    error: Exception,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _RecordingAdapter()
    calls = 0

    def fail(_items: list[dict]) -> list[DiarizationResult]:
        nonlocal calls
        calls += 1
        raise error

    monkeypatch.setattr(adapter, "diarize_batch", fail)
    stage = InferenceDiarizationStage()
    stage._adapter = adapter
    monkeypatch.setattr("soundfile.info", lambda _path: SimpleNamespace(frames=16000, samplerate=16000))
    tasks = [
        AudioTask(task_id="first", data={"audio_filepath": "/audio/first.wav"}),
        AudioTask(task_id="second", data={"audio_filepath": "/audio/second.wav"}),
    ]

    with pytest.raises(type(error), match="out of memory"):
        stage.process_batch(tasks)
    assert calls == 1


def test_audio_error_is_retried_after_the_input_is_corrected() -> None:
    stage = InferenceDiarizationStage(waveform_key="waveform", input_residency="waveform", skip_if_output_exists=True)
    adapter = _RecordingAdapter()
    stage._adapter = adapter
    task = AudioTask(task_id="retry", data={"waveform": np.array([np.nan]), "sample_rate": 16000})

    stage.process_batch([task])
    task.data["waveform"] = np.zeros(160, dtype=np.float32)
    result = stage.process_batch([task])[0]

    assert [item["task_id"] for item in adapter.items] == ["retry"]
    assert result.data["num_speakers"] == 1
    assert "Sortformer_inference" not in result.data["additional_notes"]


def test_fail_on_audio_error_raises() -> None:
    stage = InferenceDiarizationStage(waveform_key="waveform", input_residency="waveform", fail_on_audio_error=True)
    stage._adapter = _RecordingAdapter()

    with pytest.raises(RuntimeError, match="Failed to prepare diarization audio"):
        stage.process_batch([AudioTask(task_id="bad", data={"waveform": np.array([np.nan]), "sample_rate": 16000})])


def test_adapter_result_count_must_match() -> None:
    stage = InferenceDiarizationStage(waveform_key="waveform", input_residency="waveform")
    stage._adapter = _RecordingAdapter(results=[])

    with pytest.raises(RuntimeError, match="must match 1:1"):
        stage.process_batch([_waveform_task("one", 160)])


def test_rttm_uses_safe_sharded_path_and_relative_manifest_path(tmp_path) -> None:  # noqa: ANN001
    stage = InferenceDiarizationStage(waveform_key="waveform", input_residency="waveform", rttm_out_dir=str(tmp_path))
    stage._adapter = _RecordingAdapter(
        results=[
            DiarizationResult(
                segments=[
                    {"start": 0.0, "end": 1.25, "speaker": "speaker_0"},
                    {"start": 2.0, "end": 2.0, "speaker": "speaker_1"},
                ]
            )
        ]
    )
    task = _waveform_task("catalog/locale/recording", 16000)
    task._metadata["_shard_key"] = "catalog/locale"

    result = stage.process_batch([task])[0]

    assert result.data["rttm_filepath"] == (
        f"catalog/locale/{_rttm_task_dir('catalog/locale/recording')}/catalog%2Flocale%2Frecording.rttm"
    )
    assert result.data["diar_segments"] == [{"start": 0.0, "end": 1.25, "speaker": "speaker_0"}]
    assert result.data["num_speakers"] == 1
    rttm = tmp_path / result.data["rttm_filepath"]
    assert rttm.read_text() == ("SPEAKER catalog/locale/recording 1 0.000 1.250 <NA> <NA> speaker_0 <NA> <NA>\n")


def test_rttm_next_to_audio_writes_whole_turns_beside_cloud_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("soundfile.info", lambda _path: SimpleNamespace(frames=48000, samplerate=16000))
    stage = InferenceDiarizationStage(rttm_next_to_audio=True)
    stage._adapter = _RecordingAdapter(
        results=[
            DiarizationResult(
                segments=[
                    {"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"},
                    {"start": 1.0, "end": 2.5, "speaker": "SPEAKER_00"},
                ],
                turns=[{"start": 0.0, "end": 2.5, "speaker": "SPEAKER_00"}],
            )
        ]
    )
    task = AudioTask(
        task_id="rec", data={"audio_filepath": "memory://rttm-next-to-audio/rec.wav", "session_name": "rec"}
    )
    memory = fsspec.filesystem("memory")

    try:
        result = stage.process_batch([task])[0]
        rttm = memory.cat("/rttm-next-to-audio/rec.wav.rttm").decode()
    finally:
        memory.rm("/rttm-next-to-audio", recursive=True)

    assert rttm == "SPEAKER rec 1 0.000 2.500 <NA> <NA> SPEAKER_00 <NA> <NA>\n"
    assert "rttm_filepath" not in result.data
    assert len(result.data["diar_segments"]) == 2


def test_rttm_next_to_audio_does_not_replace_stored_segments() -> None:
    with pytest.raises(ValueError, match="store_segments=False requires rttm_out_dir"):
        InferenceDiarizationStage(store_segments=False, rttm_next_to_audio=True)


def test_resume_reruns_a_row_until_its_rttm_exists_beside_the_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("soundfile.info", lambda _path: SimpleNamespace(frames=16000, samplerate=16000))
    stage = InferenceDiarizationStage(rttm_next_to_audio=True, skip_if_output_exists=True)
    stage._adapter = _RecordingAdapter(
        results=[DiarizationResult(segments=[{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"}])]
    )
    done = {"audio_filepath": "memory://rttm-resume/rec.wav", "diar_segments": [], "num_speakers": 0}
    memory = fsspec.filesystem("memory")

    try:
        stage.process_batch([AudioTask(task_id="first", data=dict(done))])
        written = memory.isfile("/rttm-resume/rec.wav.rttm")
        stage._adapter.items = []
        stage.process_batch([AudioTask(task_id="again", data=dict(done))])
    finally:
        memory.rm("/rttm-resume", recursive=True)

    assert written
    assert stage._adapter.items == []


def test_rttm_next_to_audio_keeps_one_file_per_audio_extension(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("soundfile.info", lambda _path: SimpleNamespace(frames=16000, samplerate=16000))
    stage = InferenceDiarizationStage(rttm_next_to_audio=True, skip_if_output_exists=True)
    stage._adapter = _RecordingAdapter()  # labels each recording's turn with its task ID
    done = {"diar_segments": [], "num_speakers": 0}

    def rows(**data: object) -> list[AudioTask]:
        return [
            AudioTask(task_id=suffix, data={"audio_filepath": f"memory://rttm-same-stem/meeting.{suffix}", **data})
            for suffix in ("wav", "flac")
        ]

    memory = fsspec.filesystem("memory")
    try:
        stage.process_batch(rows())
        speakers = {
            suffix: memory.cat(f"/rttm-same-stem/meeting.{suffix}.rttm").decode().split()[7]
            for suffix in ("wav", "flac")
        }
        memory.rm("/rttm-same-stem/meeting.flac.rttm")
        stage.process_batch(rows(**done))
        rerun = [item["task_id"] for item in stage._adapter.items]
    finally:
        memory.rm("/rttm-same-stem", recursive=True)

    assert speakers == {"wav": "wav", "flac": "flac"}
    assert rerun == ["flac"]  # the WAV's RTTM does not stand in for the FLAC's


def test_global_speaker_ids_differ_for_one_file_name_in_two_folders(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("soundfile.info", lambda _path: SimpleNamespace(frames=16000, samplerate=16000))
    stage = InferenceDiarizationStage(global_speaker_ids=True)
    turn = DiarizationResult(segments=[{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"}])
    stage._adapter = _RecordingAdapter(results=[turn, turn, turn])
    tasks = [
        AudioTask(task_id="a", data={"audio_filepath": "/data/a/meeting.wav"}),
        AudioTask(task_id="b", data={"audio_filepath": "/data/b/meeting.wav"}),
        AudioTask(task_id="c", data={"audio_filepath": "/data/c/meeting.wav", "audio_item_id": "call_7"}),
    ]

    first, second, explicit = (task.data["diar_segments"][0]["speaker"] for task in stage.process_batch(tasks))

    assert first != second
    assert re.fullmatch(r"meeting_[0-9a-f]{8}_SPEAKER_00", first)
    assert re.fullmatch(r"meeting_[0-9a-f]{8}_SPEAKER_00", second)
    assert explicit == "call_7_SPEAKER_00"


@pytest.mark.parametrize("rttm_naming", ["task_id", "source_hash"])
def test_rttm_next_to_audio_is_a_shared_unredirectable_output(rttm_naming: str) -> None:
    gates = InferenceDiarizationStage(rttm_next_to_audio=True, rttm_naming=rttm_naming).describe().gates

    assert gates.writes_to_disk is True
    assert gates.output_path_params == []
    assert gates.per_row_independent is False


def test_rttm_rows_write_session_names_and_labels_as_given(tmp_path: Path) -> None:
    segments = [{"start": 0.0, "end": 1.5, "speaker": "my call_speaker_0"}, {"start": 2.0, "end": 2.0, "speaker": "x"}]
    path = Path(_write_rttm(segments, "my call", str(tmp_path)))
    assert path.name == "my%20call.rttm"
    assert path.read_text(encoding="utf-8") == "SPEAKER my call 1 0.000 1.500 <NA> <NA> my call_speaker_0 <NA> <NA>\n"
    renamed = Path(_write_rttm(segments, "my call", str(tmp_path / "ids"), file_id="waveform"))
    assert renamed.name == "my%20call.rttm"
    assert renamed.read_text(encoding="utf-8") == (
        "SPEAKER waveform 1 0.000 1.500 <NA> <NA> my call_speaker_0 <NA> <NA>\n"
    )


def test_rttm_paths_do_not_collide_for_equal_session_names(tmp_path: Path) -> None:
    stage = InferenceDiarizationStage(
        waveform_key="waveform", input_residency="waveform", rttm_out_dir=str(tmp_path), skip_if_output_exists=True
    )
    adapter = _RecordingAdapter()
    stage._adapter = adapter
    tasks = [_waveform_task("first", 160), _waveform_task("second", 160)]
    for task in tasks:
        task.data["session_name"] = "shared"

    result = stage.process_batch(tasks)

    paths = [task.data["rttm_filepath"] for task in result]
    assert paths == [
        f"{_rttm_task_dir('first')}/shared.rttm",
        f"{_rttm_task_dir('second')}/shared.rttm",
    ]
    assert paths[0] != paths[1]
    assert all((tmp_path / path).is_file() for path in paths)
    assert " first " in (tmp_path / paths[0]).read_text()
    assert " second " in (tmp_path / paths[1]).read_text()
    adapter.items = []
    assert stage.process_batch(tasks) == tasks
    assert adapter.items == []


def test_rttm_output_requires_framework_task_identity(tmp_path: Path) -> None:
    stage = InferenceDiarizationStage(waveform_key="waveform", input_residency="waveform", rttm_out_dir=str(tmp_path))
    stage._adapter = _RecordingAdapter()

    with pytest.raises(ValueError, match="non-empty task_id"):
        stage.process_batch([_waveform_task("", 160)])


@pytest.mark.parametrize(
    "shard_key",
    ["/absolute", "../traversal", "catalog/../../traversal", r"C:\absolute", r"..\traversal"],
)
def test_write_rttm_rejects_absolute_and_traversal_shard_keys(tmp_path: Path, shard_key: str) -> None:
    with pytest.raises(ValueError, match="RTTM shard key"):
        _write_rttm([], "session", str(tmp_path), shard_key=shard_key)


def test_write_rttm_rejects_shard_symlink_escape(tmp_path: Path) -> None:
    root = tmp_path / "rttm"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (root / "escape").symlink_to(outside, target_is_directory=True)

    with pytest.raises(ValueError, match="escapes rttm_out_dir"):
        _write_rttm([], "session", str(root), shard_key="escape")


def test_resume_requires_referenced_rttm_file_to_exist(tmp_path: Path) -> None:
    stage = InferenceDiarizationStage(
        waveform_key="waveform",
        input_residency="waveform",
        rttm_out_dir=str(tmp_path),
        skip_if_output_exists=True,
    )
    adapter = _RecordingAdapter()
    stage._adapter = adapter
    task = _waveform_task("done", 160)
    task.data.update({"diar_segments": [], "num_speakers": 0, "rttm_filepath": "missing.rttm"})

    result = stage.process_batch([task])[0]

    assert [item["task_id"] for item in adapter.items] == ["done"]
    expected_path = f"{_rttm_task_dir('done')}/done.rttm"
    assert result.data["rttm_filepath"] == expected_path
    assert (tmp_path / expected_path).is_file()


@pytest.mark.parametrize("rttm_filepath", ["../outside.rttm", r"..\outside.rttm"])
def test_resume_rejects_traversal_rttm_path(tmp_path: Path, rttm_filepath: str) -> None:
    stage = InferenceDiarizationStage(
        waveform_key="waveform",
        input_residency="waveform",
        rttm_out_dir=str(tmp_path),
        skip_if_output_exists=True,
    )
    adapter = _RecordingAdapter()
    stage._adapter = adapter
    task = _waveform_task("done", 160)
    task.data.update({"diar_segments": [], "num_speakers": 0, "rttm_filepath": rttm_filepath})

    result = stage.process_batch([task])[0]

    assert [item["task_id"] for item in adapter.items] == ["done"]
    assert result.data["rttm_filepath"] == f"{_rttm_task_dir('done')}/done.rttm"


def test_resume_rejects_absolute_rttm_path(tmp_path: Path) -> None:
    stage = InferenceDiarizationStage(
        waveform_key="waveform",
        input_residency="waveform",
        rttm_out_dir=str(tmp_path),
        skip_if_output_exists=True,
    )
    adapter = _RecordingAdapter()
    stage._adapter = adapter
    task = _waveform_task("done", 160)
    task.data.update(
        {
            "diar_segments": [],
            "num_speakers": 0,
            "rttm_filepath": str(tmp_path.parent / "outside.rttm"),
        }
    )

    result = stage.process_batch([task])[0]

    assert [item["task_id"] for item in adapter.items] == ["done"]
    assert result.data["rttm_filepath"] == f"{_rttm_task_dir('done')}/done.rttm"


def test_resume_accepts_existing_rttm_file_below_root(tmp_path: Path) -> None:
    (tmp_path / "done.rttm").write_text("", encoding="utf-8")
    stage = InferenceDiarizationStage(
        waveform_key="waveform",
        input_residency="waveform",
        rttm_out_dir=str(tmp_path),
        skip_if_output_exists=True,
    )
    adapter = _RecordingAdapter()
    stage._adapter = adapter
    task = _waveform_task("done", 160)
    task.data.update({"diar_segments": [], "num_speakers": 0, "rttm_filepath": "done.rttm"})

    assert stage.process_batch([task]) == [task]
    assert adapter.items == []


def test_write_rttm_rejects_no_valid_segments_by_writing_empty_file(tmp_path) -> None:  # noqa: ANN001
    path = _write_rttm(
        [{"start": 1.0, "end": 1.0, "speaker": "speaker_0"}],
        "session",
        str(tmp_path),
    )
    assert Path(path).read_text() == ""


def test_write_rttm_keeps_distinct_session_names_distinct(tmp_path: Path) -> None:
    nested = _write_rttm([], "foo/bar", str(tmp_path))
    flat = _write_rttm([], "foo_bar", str(tmp_path))

    assert Path(nested).name == "foo%2Fbar.rttm"
    assert Path(flat).name == "foo_bar.rttm"
    assert nested != flat


def test_contract_and_validation(tmp_path: Path) -> None:
    stage = InferenceDiarizationStage(
        waveform_key="audio", input_residency="waveform", store_segments=False, rttm_out_dir=str(tmp_path)
    )
    assert stage.inputs() == ([], ["audio", "sample_rate"])
    assert stage.outputs() == ([], ["num_speakers", "additional_notes", "rttm_filepath"])
    stage._adapter = _RecordingAdapter()
    task = AudioTask(task_id="one", data={"audio": np.zeros(1, dtype=np.float32), "sample_rate": 16000})
    result = stage.process_batch([task])[0]
    assert result.data["num_speakers"] == 1
    assert result.task_id == "one"
    with pytest.raises(ValueError, match="rttm_out_dir"):
        InferenceDiarizationStage(store_segments=False)


def test_empty_batch_and_setup_requirement() -> None:
    stage = InferenceDiarizationStage(waveform_key="waveform", input_residency="waveform")
    assert stage.process_batch([]) == []
    with pytest.raises(RuntimeError, match="not initialized"):
        stage.process_batch([_waveform_task("one", 1)])


def test_stage_is_agent_ready_for_waveform_input() -> None:
    stage = InferenceDiarizationStage(
        waveform_key="waveform",
        input_residency="waveform",
        resources=Resources(cpus=1.0),
    )
    stage._adapter = _RecordingAdapter(
        results=[DiarizationResult(segments=[{"start": 0.0, "end": 0.01, "speaker": "speaker_0"}])]
    )

    contract = assert_agent_ready(
        stage,
        lambda: _waveform_task("agent", 160),
        expected_cardinality="1:1 nested-list",
        available_keys={"waveform", "sample_rate"},
    )

    assert contract.key_roles["diar_segments"] == "diar_segments"
    assert contract.key_roles["num_speakers"] == "num_speakers"
    assert contract.gates.lifecycle_side_effects is True
    assert contract.gates.per_row_independent is True
    assert contract.iteration_key == "diar_segments"
    conditional_keys = {key for write in contract.conditional_writes for key in write.writes.data_keys}
    assert {"diar_segments", "num_speakers", "additional_notes"} <= conditional_keys


def test_agent_contract_accepts_upstream_read_error_without_promising_outputs() -> None:
    stage = InferenceDiarizationStage(
        waveform_key="waveform",
        input_residency="waveform",
        read_error_key="failed",
        resources=Resources(cpus=1.0),
    )
    stage._adapter = _RecordingAdapter()

    contract = assert_agent_ready(
        stage,
        lambda: AudioTask(task_id="failed", data={"failed": True}),
        expected_cardinality="1:1 nested-list",
        available_keys={"failed"},
    )

    assert contract.writes.data_keys == []
    assert stage._adapter.items == []


def test_static_catalog_fails_closed_but_a_custom_adapter_does_not() -> None:
    static = InferenceDiarizationStage.describe_static()
    custom = InferenceDiarizationStage(
        adapter_target="example.CustomAdapter",
        waveform_key="waveform",
        input_residency="waveform",
        resources=Resources(cpus=1.0),
    ).describe()

    assert static.gates.requires_gpu is True
    assert static.gates.requires_internet_first_run is True
    assert static.gates.per_row_independent is False
    assert static.batch_only is True
    assert custom.gates.per_row_independent is True


def test_configurable_session_and_read_error_keys_are_used(tmp_path: Path) -> None:
    stage = InferenceDiarizationStage(
        waveform_key="waveform",
        input_residency="waveform",
        rttm_out_dir=str(tmp_path),
        session_name_key="recording_id",
        read_error_key="failed",
        start_key="begin",
        end_key="finish",
        speaker_key="who",
    )
    adapter = _RecordingAdapter(
        results=[DiarizationResult(segments=[{"start": 0.0, "end": 0.01, "speaker": "speaker_0"}])]
    )
    stage._adapter = adapter
    task = _waveform_task("fallback", 160)
    task.data["recording_id"] = "named/session"

    result = stage.process_batch([task])[0]

    assert result.data["rttm_filepath"] == f"{_rttm_task_dir('fallback')}/named%2Fsession.rttm"
    assert result.data["diar_segments"] == [{"begin": 0.0, "finish": 0.01, "who": "speaker_0"}]
    blocked = AudioTask(task_id="blocked", data={"failed": True})
    assert stage.process_batch([blocked]) == [blocked]
    assert len(adapter.items) == 1


@pytest.mark.parametrize("input_residency", ["waveform", "auto"])
@pytest.mark.parametrize(
    "adapter_target",
    [
        "nemo_curator.models.audio.speaker_diarization.sortformer.NeMoSortformerAdapter",
        "nemo_curator.models.audio.speaker_diarization.sortformer_tensorrt.TensorRTSortformerAdapter",
    ],
)
def test_fanout_preserves_source_audio_and_transcribes_each_turn(input_residency: str, adapter_target: str) -> None:
    from nemo_curator.backends.ray_data.adapter import RayDataStageAdapter
    from nemo_curator.models.audio.asr.base import ASRResult
    from nemo_curator.stages.audio.inference.asr.stage import ASRStage

    waveform = np.arange(80, dtype=np.float32).reshape(2, 40) / 80
    stage = InferenceDiarizationStage(
        input_residency=input_residency,
        fanout=True,
        target_sample_rate=20,
        adapter_target=adapter_target,
    )
    stage._adapter = _RecordingAdapter(
        results=[
            DiarizationResult(
                segments=[
                    {"start": -0.2, "end": 0.5, "speaker": "speaker_0"},
                    {"start": 0.5, "end": 3.0, "speaker": "speaker_1"},
                ]
            )
        ]
    )
    parent = AudioTask(
        task_id="parent",
        data={
            "waveform": waveform,
            "sample_rate": 10,
            "audio_filepath": "/stale/full.wav",
            "resampled_audio_filepath": "/stale/resampled.wav",
            "pred_text": "full recording",
            "num_speakers": 99,
            "original_file": "source.wav",
        },
    )
    children = RayDataStageAdapter(stage)._process_batch_internal({"item": [parent]})["item"]
    assert len(children) == 2
    assert stage._adapter.items[0]["sample_rate"] == 20
    assert stage._adapter.items[0]["waveform"].shape == (80,)
    for child, expected in zip(children, [waveform[:, :5], waveform[:, 5:30]], strict=True):
        np.testing.assert_array_equal(child.data["waveform"], expected)
        assert not np.shares_memory(child.data["waveform"], waveform)
        assert child.data["sample_rate"] == 10
        assert child.data["num_speakers"] == 2
        assert child.data["original_file"] == "source.wav"
        assert not {"pred_text", "diar_segments", "audio_filepath", "resampled_audio_filepath"} & child.data.keys()
    asr = ASRStage(
        adapter_target="package.Adapter",
        model_id="model",
        waveform_key="waveform",
        input_residency="waveform",
        sample_rate_key="sample_rate",
        target_sample_rate=10,
        max_audio_sec_per_actor=2400,
        skip_if_output_exists=True,
    )

    class Adapter:
        def transcribe_batch(self, items: list[dict]) -> list[ASRResult]:
            assert len(items) == 2
            return [ASRResult(text="first turn"), ASRResult(text="second turn")]

    asr._adapter = Adapter()
    assert [
        t.data["pred_text"] for t in RayDataStageAdapter(asr)._process_batch_internal({"item": children})["item"]
    ] == ["first turn", "second turn"]


def test_auto_batch_isolates_bad_file_without_dropping_resident_peer() -> None:
    stage = InferenceDiarizationStage(input_residency="auto", target_sample_rate=16000)

    class Adapter:
        def diarize_batch(self, items: list[dict]) -> list[DiarizationResult]:
            if any("audio_filepath" in item for item in items):
                msg = "bad file"
                raise DiarizationInputError(msg)
            return [DiarizationResult(segments=[]) for _ in items]

    stage._adapter = Adapter()
    resident = _waveform_task("resident", 160)
    bad = AudioTask(task_id="bad", data={"audio_filepath": "/missing.wav"})
    assert stage.process_batch([bad, resident]) == [bad, resident]
    assert bad.data["additional_notes"][stage.name] == "audio_load_error"
    assert "additional_notes" not in resident.data
    assert resident.data["num_speakers"] == 0


@pytest.mark.parametrize("resident", [False, True])
def test_source_hash_rttm_is_stable_across_metadata_resume_and_subset_retry(tmp_path: Path, resident: bool) -> None:
    import soundfile as sf

    stage = InferenceDiarizationStage(
        input_residency="waveform" if resident else "file",
        rttm_naming="source_hash",
        rttm_out_dir=str(tmp_path / "rttm"),
        target_sample_rate=16000,
    )
    stage._adapter = _RecordingAdapter(
        results=[
            DiarizationResult(
                segments=[
                    {"start": 0.0, "end": 0.01, "speaker": "speaker_0"},
                ]
            )
        ]
    )
    paths = []
    for index in range(2):
        folder = tmp_path / str(index)
        folder.mkdir()
        path = folder / "same.wav"
        sf.write(path, np.zeros(160, dtype=np.float32) + index / 10, 16000, subtype="FLOAT")
        paths.append(path)

    def task(index: int, task_id: str, shard: str, stale_path: str | None = None) -> AudioTask:
        data = {"audio_filepath": stale_path or str(paths[index]), "session_name": "same"}
        if resident:
            data.update(waveform=np.zeros(160, dtype=np.float32) + index / 10, sample_rate=16000)
        return AudioTask(task_id=task_id, data=data, _metadata={"_shard_key": shard})

    first = task(0, "first", "part-a")
    stage.process_batch([first])
    same = task(0, "reloaded", "part-b", "/stale/name.wav" if resident else None)
    stage.process_batch([same])
    assert same.data["rttm_filepath"] == first.data["rttm_filepath"]
    other = task(1, "other", "part-c")
    stage.process_batch([other])
    assert other.data["rttm_filepath"] != first.data["rttm_filepath"]
    assert len(list((tmp_path / "rttm").rglob("*.rttm"))) == 2
    assert not stage.describe().gates.requires_stable_task_id
    assert stage.describe().gates.per_row_independent
    assert stage.describe().metadata_reads == []


@pytest.mark.parametrize("key", [None, "recording_speakers"])
def test_optional_speaker_count_with_remapped_fanout_outputs(key: str | None) -> None:
    stage = InferenceDiarizationStage(
        input_residency="waveform",
        fanout=True,
        store_segments=False,
        waveform_key="samples",
        sample_rate_key="rate",
        num_speakers_key=key,
        start_key="begin",
        end_key="finish",
        speaker_key="who",
        pred_text_key="transcript",
    )
    stage._adapter = _RecordingAdapter(
        results=[
            DiarizationResult(
                segments=[
                    {"start": 0.0, "end": 0.01, "speaker": "speaker_0"},
                ]
            )
        ]
    )
    result = stage.process_batch(
        [
            AudioTask(
                data={
                    "samples": np.ones(160, dtype=np.float32),
                    "rate": 16000,
                    "transcript": "parent",
                }
            )
        ]
    )
    assert len(result) == 1
    assert result[0].data["who"] == "speaker_0"
    assert result[0].data["finish"] == 0.01
    assert "transcript" not in result[0].data
    assert None not in result[0].data
    if key is not None:
        assert result[0].data[key] == 1
    assert not stage.is_resumable


@pytest.mark.parametrize("segments", [[], [{"start": 5.0, "end": 6.0, "speaker": "speaker_0"}]])
def test_empty_fanout_does_not_emit_a_parent_recording(segments: list[dict]) -> None:
    stage = InferenceDiarizationStage(input_residency="waveform", fanout=True)
    stage._adapter = _RecordingAdapter(results=[DiarizationResult(segments=segments)])
    assert stage.process_batch([_waveform_task("empty", 160)]) == []
    assert not stage.is_resumable


def test_fanout_contract_matches_execution_and_rejects_file_only_asr() -> None:
    from nemo_curator.stages.audio._agent._planning import validate_pipeline
    from nemo_curator.stages.audio.inference.asr.stage import ASRStage

    stage = InferenceDiarizationStage(input_residency="waveform", fanout=True)
    stage._adapter = _RecordingAdapter(
        results=[
            DiarizationResult(
                segments=[
                    {"start": 0.0, "end": 0.01, "speaker": "speaker_0"},
                ]
            )
        ]
    )
    contract = assert_agent_ready(
        stage,
        lambda: _waveform_task("parent", 160),
        expected_cardinality="1:N fan-out",
        available_keys={"waveform", "sample_rate"},
    )
    assert "pred_text" in contract.removes_keys
    assert "diar_segments" in contract.removes_keys
    asr = ASRStage(adapter_target="package.Adapter", model_id="model", max_audio_sec_per_actor=2400)
    report = validate_pipeline(
        [stage, asr], initial_keys={"waveform", "sample_rate", "audio_filepath"}, initial_task_type="AudioTask"
    )
    assert not report.ok


def test_source_hash_does_not_alias_differently_scaled_resident_dtypes(tmp_path: Path) -> None:
    stage = InferenceDiarizationStage(
        input_residency="waveform",
        rttm_naming="source_hash",
        rttm_out_dir=str(tmp_path),
    )
    stage._adapter = _RecordingAdapter(
        results=[
            DiarizationResult(
                segments=[
                    {"start": 0.0, "end": 0.01, "speaker": "speaker_0"},
                ]
            )
        ]
    )
    pcm = np.full(160, 16384, dtype=np.int16)
    tasks = [
        AudioTask(data={"waveform": audio, "sample_rate": 16000, "session_name": "same"})
        for audio in (pcm, pcm.astype(np.float32) / 32768)
    ]
    observed = []
    for task in tasks:
        stage.process_batch([task])
        observed.append(stage._adapter.items[0]["waveform"].copy())
    assert not np.array_equal(observed[0], observed[1])
    assert tasks[0].data["rttm_filepath"] != tasks[1].data["rttm_filepath"]


@pytest.mark.parametrize("naming", ["task_id", "legacy", "source_hash"])
@pytest.mark.parametrize("label", ["日本語" * 10, "session_" * 60])
def test_rttm_exports_long_session_labels_without_collisions(tmp_path: Path, naming: str, label: str) -> None:
    stage = InferenceDiarizationStage(
        input_residency="waveform",
        rttm_out_dir=str(tmp_path),
        rttm_naming=naming,
    )
    stage._adapter = _RecordingAdapter(
        results=[
            DiarizationResult(
                segments=[
                    {"start": 0.0, "end": 0.01, "speaker": "speaker_0"},
                ]
            )
        ]
    )
    paths = []
    for session in (label, label + "different", label):
        task = _waveform_task("parent", 160)
        task.data["session_name"] = session
        stage.process_batch([task])
        path = tmp_path / task.data["rttm_filepath"]
        assert path.is_file()
        assert len(path.name.encode("utf-8")) <= 255
        assert path.read_text().startswith(f"SPEAKER {session} 1 ")
        paths.append(path)
    assert paths[0] == paths[2]
    assert paths[0] != paths[1]


@pytest.mark.parametrize("residency", ["waveform", "auto"])
@pytest.mark.parametrize("remap", [False, True])
def test_resident_fanout_preserves_explicit_source_identity(residency: str, remap: bool) -> None:
    keys = {"session_name_key": "session", "audio_item_id_key": "item", "original_file_key": "source"} if remap else {}
    stage = InferenceDiarizationStage(input_residency=residency, fanout=True, **keys)
    stage._adapter = _RecordingAdapter(
        results=[
            DiarizationResult(
                segments=[
                    {"start": 0.0, "end": 0.01, "speaker": "speaker_0"},
                ]
            )
        ]
    )

    def child_source(**metadata: str) -> str:
        task = _waveform_task("parent", 160)
        task.data.update(metadata)
        return stage.process_batch([task])[0].data[stage.original_file_key]

    for name in ("meeting_a", "meeting_b"):
        assert child_source(**{stage.session_name_key: name, stage.audio_item_id_key: "fallback"}) == name
    assert child_source(**{stage.audio_item_id_key: "item_a"}) == "item_a"
    assert (
        child_source(
            **{
                stage.original_file_key: "original",
                stage.session_name_key: "meeting",
                stage.audio_item_id_key: "item",
            }
        )
        == "original"
    )
    unnamed = child_source()
    assert unnamed.startswith("audio_")
    assert child_source() == unnamed
    assert {stage.session_name_key, stage.audio_item_id_key, stage.original_file_key} <= set(
        stage.describe().optional_reads.data_keys
    )


def test_file_fanout_keeps_selected_path_ahead_of_session_identity(tmp_path: Path) -> None:
    import soundfile as sf

    path = tmp_path / "source.wav"
    sf.write(path, np.zeros(160, dtype=np.float32), 16000, subtype="FLOAT")
    stage = InferenceDiarizationStage(input_residency="file", fanout=True)
    stage._adapter = _RecordingAdapter(
        results=[
            DiarizationResult(
                segments=[
                    {"start": 0.0, "end": 0.01, "speaker": "speaker_0"},
                ]
            )
        ]
    )
    parent = AudioTask(data={"audio_filepath": str(path), "session_name": "meeting", "audio_item_id": "item"})
    assert stage.process_batch([parent])[0].data["original_file"] == str(path)
