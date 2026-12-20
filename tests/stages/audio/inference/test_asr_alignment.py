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

"""ASRStage word timestamps and nested (split / segment) transcription."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import soundfile as sf
import torch

from nemo_curator.models.audio.asr.base import ASRResult
from nemo_curator.stages.audio._agent._conformance import assert_agent_ready
from nemo_curator.stages.audio._agent._planning import validate_pipeline
from nemo_curator.stages.audio.inference.asr.stage import ASRStage
from nemo_curator.stages.audio.tagging.merge_alignment_diarization import MergeAlignmentDiarizationStage
from nemo_curator.stages.audio.tagging.split import (
    JoinSplitAudioMetadataStage,
    SplitASRAlignJoinStage,
    SplitLongAudioStage,
)
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import AudioTask

if TYPE_CHECKING:
    from pathlib import Path

_SR = 16_000


class _WordAdapter:
    """Return one word spanning each input, plus the input's duration in the text."""

    def __init__(self) -> None:
        self.calls: list[list[dict[str, Any]]] = []

    def transcribe_batch(self, items: list[dict[str, Any]]) -> list[ASRResult]:
        self.calls.append(items)
        results = []
        for item in items:
            seconds = round(len(item["waveform"]) / item["sample_rate"], 3)
            word = {"word": "hello", "start": 0.0, "end": seconds, "confidence": 0.9}
            results.append(ASRResult(text=f"hello {seconds}", extras={"words": [word]}))
        return results


def _stage(**kwargs: Any) -> ASRStage:  # noqa: ANN401
    options = {"max_audio_sec_per_actor": 100.0, "max_inference_duration_s": 100.0, **kwargs}
    stage = ASRStage(
        adapter_target="nemo_curator.models.audio.asr.nemo_asr.NeMoASRAdapter",
        model_id="m",
        resources=Resources(cpus=1.0),
        **options,
    )
    stage._adapter = _WordAdapter()
    return stage


def _wav(path: Path, seconds: float) -> str:
    sf.write(path, np.zeros(int(seconds * _SR), dtype=np.float32), _SR)
    return str(path)


def test_words_are_written_and_long_audio_chunks_are_shifted() -> None:
    stage = _stage(
        input_residency="waveform", words_key="words", max_audio_sec_per_actor=4.0, max_inference_duration_s=2.0
    )
    task = AudioTask(data={"waveform": np.zeros(3 * _SR, dtype=np.float32), "sampling_rate": _SR})

    stage.process_batch([task])

    assert task.data["pred_text"] == "hello 2.0 hello 1.0"
    assert [(w["start"], w["end"]) for w in task.data["words"]] == [(0.0, 2.0), (2.0, 3.0)]


def test_nested_file_mode_transcribes_each_split_then_joins(tmp_path: Path) -> None:
    stage = _stage(pred_text_key="text", words_key="alignment", nested_key="split_metadata")
    joiner, merger = JoinSplitAudioMetadataStage(), MergeAlignmentDiarizationStage()
    report = validate_pipeline(
        [SplitLongAudioStage(), stage, joiner, merger],
        initial_keys={"duration", "segments", "resampled_audio_filepath"},
        initial_task_type="AudioTask",
    )
    assert report.ok
    task = AudioTask(
        data={
            "duration": 3.0,
            "segments": [{"speaker": "s1", "start": 0.0, "end": 3.0}],
            "split_filepaths": ["a", "b"],
            "split_metadata": [
                {"resampled_audio_filepath": _wav(tmp_path / "a.wav", 2.0)},
                {"resampled_audio_filepath": _wav(tmp_path / "b.wav", 1.0)},
            ],
            "split_offsets": [0.0, 2.0],
        }
    )

    for processing_stage in (stage, joiner, merger):
        result = (
            processing_stage.process_batch([task]) if processing_stage is stage else processing_stage.process(task)
        )
        assert result

    assert task.data["text"] == "hello 2.0 hello 1.0"
    assert [(w["start"], w["end"]) for w in task.data["alignment"]] == [(0.0, 2.0), (2.0, 3.0)]
    assert "pred_text" not in task.data
    assert "split_metadata" not in task.data


def test_nested_file_mode_decodes_splits_in_bounded_groups(tmp_path: Path) -> None:
    stage = _stage(nested_key="split_metadata", max_audio_sec_per_actor=2.0, max_inference_duration_s=2.0)
    events: list[str] = []
    transcribe = stage._adapter.transcribe_batch
    stage._load_audio = lambda path: events.append("load") or (sf.read(path, dtype="float32")[0], _SR)
    stage._adapter.transcribe_batch = lambda items: events.append("call") or transcribe(items)
    splits = [{"resampled_audio_filepath": _wav(tmp_path / f"{i}.wav", 1.0)} for i in range(4)]

    stage.process_batch(
        [AudioTask(data={"split_metadata": splits[:2]}), AudioTask(data={"split_metadata": splits[2:]})]
    )

    assert events == ["load", "load", "call", "load", "load", "call"]  # never all four splits in memory at once
    assert [split["pred_text"] for split in splits] == ["hello 1.0"] * 4


def test_unbounded_inference_sends_a_split_longer_than_the_budget_whole(tmp_path: Path) -> None:
    stage = _stage(
        nested_key="split_metadata", words_key="words", max_audio_sec_per_actor=2.0, max_inference_duration_s=None
    )
    splits = [
        {"resampled_audio_filepath": _wav(tmp_path / "short.wav", 1.0)},
        {"resampled_audio_filepath": _wav(tmp_path / "long.wav", 5.0)},
    ]

    stage.process_batch([AudioTask(data={"split_metadata": splits})])

    seconds_per_call = [
        [len(item["waveform"]) / item["sample_rate"] for item in call] for call in stage._adapter.calls
    ]
    assert seconds_per_call == [[1.0], [5.0]]  # the long split is one model input, in a call of its own
    assert [split["pred_text"] for split in splits] == ["hello 1.0", "hello 5.0"]
    assert splits[1]["words"] == [{"word": "hello", "start": 0.0, "end": 5.0, "confidence": 0.9}]


def test_nested_file_of_unknown_length_is_decoded_alone(tmp_path: Path) -> None:
    stage = _stage(nested_key="split_metadata", max_audio_sec_per_actor=3.0, max_inference_duration_s=3.0)
    unknown = tmp_path / "unknown.m4a"
    unknown.write_bytes(b"not audio")
    paths = [_wav(tmp_path / "a.wav", 1.0), _wav(tmp_path / "b.wav", 1.0), str(unknown), _wav(tmp_path / "c.wav", 1.0)]

    groups = stage._nested_groups([({"audio_filepath": path}, {}, 0.0) for path in paths])

    assert [[item["audio_filepath"] for item, _entry, _offset in group] for group in groups] == [
        paths[:2],
        [paths[2]],
        [paths[3]],
    ]


def test_nested_file_mode_retries_splits_one_by_one_after_a_model_error(tmp_path: Path) -> None:
    stage = _stage(nested_key="split_metadata", words_key="words")
    transcribe = stage._adapter.transcribe_batch

    def fail_on_short_split(items: list[dict[str, Any]]) -> list[ASRResult]:
        if any(len(item["waveform"]) < _SR for item in items):
            msg = "model error on the short split"
            raise RuntimeError(msg)
        return transcribe(items)

    stage._adapter.transcribe_batch = fail_on_short_split
    splits = [{"resampled_audio_filepath": _wav(tmp_path / f"{i}.wav", s)} for i, s in enumerate((1.0, 0.5, 1.0))]

    stage.process_batch([AudioTask(data={"split_metadata": splits})])

    assert [split["pred_text"] for split in splits] == ["hello 1.0", "", "hello 1.0"]
    assert splits[1]["words"] == []


def test_nested_file_mode_retries_splits_one_by_one_after_a_memory_error(tmp_path: Path) -> None:
    stage = _stage(nested_key="split_metadata", words_key="words")
    transcribe = stage._adapter.transcribe_batch

    def out_of_memory_for_groups(items: list[dict[str, Any]]) -> list[ASRResult]:
        if len(items) > 1:
            raise MemoryError
        return transcribe(items)

    stage._adapter.transcribe_batch = out_of_memory_for_groups
    splits = [{"resampled_audio_filepath": _wav(tmp_path / f"{i}.wav", 1.0)} for i in range(2)]

    stage.process_batch([AudioTask(data={"split_metadata": splits})])

    assert [split["pred_text"] for split in splits] == ["hello 1.0", "hello 1.0"]


def test_nested_on_error_raise_fails_the_batch_with_its_audio_list() -> None:
    stage = _stage(
        input_residency="file",
        nested_key="segments",
        nested_audio="slice",
        nested_on_error="raise",
    )

    def model_error(_items: list[dict[str, Any]]) -> list[ASRResult]:
        msg = "model error"
        raise RuntimeError(msg)

    stage._adapter.transcribe_batch = model_error
    stage._load_audio = lambda _path: (np.zeros(2 * _SR, dtype=np.float32), _SR)  # type: ignore[method-assign]
    task = AudioTask(data={"resampled_audio_filepath": "/data/row.wav", "segments": [{"start": 0.0, "end": 1.0}]})

    with pytest.raises(ValueError, match=r"Exception for audio list: \['/data/row.wav'\], error: model error"):
        stage.process_batch([task])
    assert "pred_text" not in task.data["segments"][0]


def test_nested_on_error_is_validated() -> None:
    with pytest.raises(ValueError, match="nested_on_error"):
        _stage(nested_key="segments", nested_on_error="skip")


def test_nested_file_mode_fails_strict_runs_on_unreadable_audio(tmp_path: Path) -> None:
    stage = _stage(nested_key="split_metadata", fail_on_audio_error=True)
    splits = [
        {"resampled_audio_filepath": _wav(tmp_path / "0.wav", 1.0)},
        {"resampled_audio_filepath": str(tmp_path / "missing.wav")},
    ]

    with pytest.raises(RuntimeError, match="failed to prepare audio"):
        stage.process_batch([AudioTask(data={"split_metadata": splits})])


def test_nested_file_mode_declares_and_requires_each_split_path() -> None:
    stage = _stage(nested_key="split_metadata")

    assert [spec.segment_data_keys for spec in stage.describe().reads_one_of] == [["resampled_audio_filepath"]]
    with pytest.raises(ValueError, match="'split_metadata' entry has no 'resampled_audio_filepath' path"):
        stage.process_batch([AudioTask(data={"split_metadata": [{"duration": 1.0}]})])


def test_nested_slice_mode_skips_short_segments_and_offsets_words() -> None:
    stage = _stage(
        input_residency="waveform",
        pred_text_key="text_2",
        words_key="words",
        nested_key="segments",
        nested_audio="slice",
        min_nested_duration_s=1.0,
    )
    segments = [{"start": 1.0, "end": 3.0}, {"start": 3.0, "end": 3.5}]
    task = AudioTask(
        data={"waveform": np.zeros(4 * _SR, dtype=np.float32), "sampling_rate": _SR, "segments": segments}
    )

    stage.process_batch([task])

    assert segments[0]["text_2"] == "hello 2.0"
    assert segments[0]["words"] == [{"word": "hello", "start": 1.0, "end": 3.0, "confidence": 0.9}]
    assert "text_2" not in segments[1]
    assert "text_2" not in task.data


@pytest.mark.parametrize("keep_waveform", [False, True])
def test_nested_slice_mode_follows_keep_waveform(keep_waveform: bool) -> None:
    stage = _stage(
        input_residency="waveform", nested_key="segments", nested_audio="slice", keep_waveform=keep_waveform
    )
    segments = [{"start": 0.0, "end": 2.0}]
    waveform = np.zeros(2 * _SR, dtype=np.float32)
    task = AudioTask(data={"waveform": waveform, "sampling_rate": _SR, "segments": segments})

    stage.process_batch([task])

    assert ("waveform" in task.data) is keep_waveform
    assert stage.describe().removes_keys == ([] if keep_waveform else ["waveform"])


def test_nested_contract_declares_iteration_and_segment_writes() -> None:
    contract = _stage(nested_key="segments", nested_audio="slice", pred_text_key="t", words_key="w").describe()

    assert contract.cardinality == "1:1 nested-list"
    assert contract.iteration_key == "segments"
    assert contract.reads.data_keys == ["segments"]
    assert [spec.data_keys for spec in contract.reads_one_of] == [["resampled_audio_filepath"], ["audio_filepath"]]
    assert contract.conditional_writes[0].writes.segment_data_keys == ["t", "w"]


def test_nested_slice_auto_accepts_waveform_or_file() -> None:
    contract = _stage(nested_key="segments", nested_audio="slice", input_residency="auto").describe()

    assert [spec.data_keys for spec in contract.reads_one_of] == [
        ["waveform", "sampling_rate"],
        ["resampled_audio_filepath"],
        ["audio_filepath"],
    ]


@pytest.mark.parametrize("nested_audio", ["file", "slice"])
def test_nested_modes_pass_the_agent_conformance_check(nested_audio: str, tmp_path: Path) -> None:
    wav = _wav(tmp_path / "a.wav", 2.0)
    row: dict[str, Any] = (
        {"segments": [{"resampled_audio_filepath": wav}]}
        if nested_audio == "file"
        else {"resampled_audio_filepath": wav, "segments": [{"start": 0.0, "end": 2.0}]}
    )

    assert_agent_ready(
        _stage(words_key="words", nested_key="segments", nested_audio=nested_audio),
        lambda: AudioTask(data={**row, "segments": [dict(entry) for entry in row["segments"]]}),
        expected_cardinality="1:1 nested-list",
        available_keys=set(row),
        available_segment_keys=set(row["segments"][0]),
        segments_key="segments",
    )


def test_split_asr_align_join_decomposes_to_adapter_asr() -> None:
    _split, asr, _join = SplitASRAlignJoinStage(alignment_key="align").decompose()

    assert isinstance(asr, ASRStage)
    assert asr.adapter_target == "nemo_curator.models.audio.asr.nemo_asr.NeMoASRAdapter"
    assert asr.nested_key == "split_metadata"
    assert asr.nested_on_error == "retry"
    assert asr.words_key == "align"
    assert asr.adapter_kwargs == {"enable_local_attention": True, "decoder_type": "rnnt", "timestamps": True}


def _run_composite(stage: SplitASRAlignJoinStage, task: AudioTask, adapter: object) -> AudioTask:
    splitter, asr, joiner = stage.decompose()
    asr._adapter = adapter
    splitter.process(task)
    asr.process_batch([task])
    return joiner.process(task)


def test_split_asr_align_join_writes_the_aligned_transcript_of_a_short_row(tmp_path: Path) -> None:
    path = _wav(tmp_path / "row.wav", 2.0)
    task = AudioTask(data={"resampled_audio_filepath": path, "duration": 2.0, "segments": []})

    _run_composite(SplitASRAlignJoinStage(), task, _WordAdapter())

    assert task.data["text"] == "hello 2.0"
    assert task.data["alignment"] == [{"word": "hello", "start": 0.0, "end": 2.0, "confidence": 0.9}]
    assert "split_filepaths" not in task.data
    assert "split_metadata" not in task.data


def test_split_asr_align_join_leaves_a_split_that_keeps_failing_empty(tmp_path: Path) -> None:
    """A failing batch is retried split by split; a split that still fails gets empty text and alignment."""
    long_path = tmp_path / "row.wav"
    sf.write(long_path, np.zeros(6 * _SR, dtype=np.float32), _SR)
    task = AudioTask(
        data={
            "resampled_audio_filepath": str(long_path),
            "duration": 6.0,
            # Splits at 2.0 s and 4.5 s: 2.0 s, 2.5 s and a short 1.5 s split.
            "segments": [{"start": 0.0, "end": 2.0}, {"start": 2.5, "end": 4.5}, {"start": 5.0, "end": 6.0}],
        }
    )
    adapter = _WordAdapter()
    transcribe = adapter.transcribe_batch

    def fail_on_the_short_split(items: list[dict[str, Any]]) -> list[ASRResult]:
        if any(len(item["waveform"]) < 2 * _SR for item in items):
            msg = "model error"
            raise RuntimeError(msg)
        return transcribe(items)

    adapter.transcribe_batch = fail_on_the_short_split  # type: ignore[method-assign]

    _run_composite(SplitASRAlignJoinStage(suggested_max_len=3.0, min_len=0.1), task, adapter)

    assert task.data["text"] == "hello 2.0 hello 2.5"
    assert [(w["start"], w["end"]) for w in task.data["alignment"]] == [(0.0, 2.0), (2.0, 4.5)]


def test_split_long_audio_always_gives_the_aligner_a_split_per_path(tmp_path: Path) -> None:
    """The composite's ASR step only sees a non-empty split list with one metadata entry per path."""
    path = _wav(tmp_path / "row.wav", 2.0)
    rows = [
        {"resampled_audio_filepath": path, "duration": 2.0, "segments": []},
        # Long enough to split, but no split point and every chunk below min_len: the full file is used.
        {"resampled_audio_filepath": path, "duration": 2.0, "segments": [{"start": 0.0, "end": 2.0}]},
    ]
    for data, splitter in zip(
        rows, [SplitLongAudioStage(), SplitLongAudioStage(suggested_max_len=1.0, min_len=5.0)], strict=True
    ):
        out = splitter.process(AudioTask(data=data)).data

        assert out["split_filepaths"]
        assert [entry["resampled_audio_filepath"] for entry in out["split_metadata"]] == out["split_filepaths"]


def test_split_asr_align_join_passes_adapter_target_and_kwargs() -> None:
    stage = SplitASRAlignJoinStage(
        model_id="custom/model",
        adapter_target="package.CustomASRAdapter",
        adapter_kwargs={"timestamps": True, "beam": 4},
    )

    _split, asr, _join = stage.decompose()

    assert (asr.adapter_target, asr.model_id, asr.adapter_kwargs) == (
        "package.CustomASRAdapter",
        "custom/model",
        {"timestamps": True, "beam": 4},
    )


def test_nested_slice_mode_reads_row_files_on_audio_read_threads(tmp_path: Path) -> None:
    stage = _stage(nested_key="segments", nested_audio="slice", audio_read_threads=3)
    barrier = threading.Barrier(3, timeout=5)
    load = stage._load_audio

    def load_together(path: str) -> tuple[np.ndarray, int]:
        barrier.wait()  # passes only when the three row files are read at the same time
        return load(path)

    stage._load_audio = load_together
    tasks = [
        AudioTask(
            data={
                "resampled_audio_filepath": _wav(tmp_path / f"{i}.wav", 2.0),
                "segments": [{"start": 0.0, "end": (i + 1) / 2}],
            }
        )
        for i in range(3)
    ]

    stage.process_batch(tasks)

    assert [task.data["segments"][0]["pred_text"] for task in tasks] == ["hello 0.5", "hello 1.0", "hello 1.5"]


@pytest.mark.parametrize("words_key", [None, "words"])
def test_nested_slice_mode_keeps_the_batch_when_one_row_file_is_unreadable(
    tmp_path: Path, words_key: str | None
) -> None:
    stage = _stage(words_key=words_key, nested_key="segments", nested_audio="slice", min_nested_duration_s=1.0)
    readable = AudioTask(
        data={"resampled_audio_filepath": _wav(tmp_path / "ok.wav", 2.0), "segments": [{"start": 0.0, "end": 2.0}]}
    )
    segments = [{"start": 0.0, "end": 2.0}, {"start": 2.0, "end": 2.5}, {"start": 3.0, "end": 5.0}]
    unreadable = AudioTask(data={"resampled_audio_filepath": str(tmp_path / "missing.wav"), "segments": segments})

    stage.process_batch([unreadable, readable])

    assert readable.data["segments"][0]["pred_text"] == "hello 2.0"
    failed = {"pred_text": "", **({"words": []} if words_key else {})}
    assert segments == [
        {"start": 0.0, "end": 2.0, **failed},
        {"start": 2.0, "end": 2.5},  # shorter than min_nested_duration_s: left untouched
        {"start": 3.0, "end": 5.0, **failed},
    ]


def test_nested_slice_mode_fails_strict_runs_on_an_unreadable_row_file(tmp_path: Path) -> None:
    stage = _stage(nested_key="segments", nested_audio="slice", fail_on_audio_error=True)
    tasks = [
        AudioTask(data={"resampled_audio_filepath": path, "segments": [{"start": 0.0, "end": 1.0}]})
        for path in (_wav(tmp_path / "ok.wav", 1.0), str(tmp_path / "missing.wav"))
    ]

    with pytest.raises(RuntimeError, match="failed to prepare audio"):
        stage.process_batch(tasks)


@pytest.mark.parametrize("sampling_rate", [None, 0])
def test_nested_slice_mode_follows_fail_on_audio_error_for_in_memory_audio(sampling_rate: int | None) -> None:
    options = {"input_residency": "waveform", "words_key": "words", "nested_key": "segments", "nested_audio": "slice"}

    def tasks() -> list[AudioTask]:
        waveform = np.zeros(2 * _SR, dtype=np.float32)
        return [
            AudioTask(data={"waveform": waveform, "sampling_rate": rate, "segments": [{"start": 0.0, "end": 2.0}]})
            for rate in (sampling_rate, _SR)
        ]

    bad, good = tasks()
    _stage(**options).process_batch([bad, good])

    assert good.data["segments"][0]["pred_text"] == "hello 2.0"
    assert bad.data["segments"] == [{"start": 0.0, "end": 2.0, "pred_text": "", "words": []}]
    with pytest.raises(RuntimeError, match="failed to prepare audio"):
        _stage(**options, fail_on_audio_error=True).process_batch(tasks())


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_nested_slice_mode_slices_an_in_memory_tensor_numpy_cannot_read(device: str) -> None:
    stage = _stage(input_residency="waveform", nested_key="segments", nested_audio="slice", fail_on_audio_error=True)
    # NumPy refuses a tensor on a GPU and, on any device, one that tracks gradients.
    waveform = torch.zeros(2 * _SR, device=device, requires_grad=True)
    segments = [{"start": 0.0, "end": 2.0}, {"start": 0.5, "end": 1.5}]
    task = AudioTask(data={"waveform": waveform, "sampling_rate": _SR, "segments": segments})

    stage.process_batch([task])

    assert [segment["pred_text"] for segment in segments] == ["hello 2.0", "hello 1.0"]


def test_nested_slice_mode_falls_back_to_audio_filepath_and_leaves_a_row_without_a_path(tmp_path: Path) -> None:
    stage = _stage(words_key="words", nested_key="segments", nested_audio="slice", fail_on_audio_error=True)
    assert validate_pipeline([stage], initial_keys={"audio_filepath", "segments"}, initial_task_type="AudioTask").ok
    wav = _wav(tmp_path / "row.wav", 2.0)

    def task(**paths: str) -> AudioTask:
        return AudioTask(data={**paths, "segments": [{"start": 0.0, "end": 2.0}]})

    canonical_only = task(audio_filepath=wav)
    untouched = [task(), task(resampled_audio_filepath="", audio_filepath=wav)]  # the fallback is for an absent key

    stage.process_batch([untouched[0], canonical_only, untouched[1]])

    assert canonical_only.data["segments"][0]["pred_text"] == "hello 2.0"
    assert [row.data["segments"] for row in untouched] == [[{"start": 0.0, "end": 2.0}]] * 2


def test_nested_slice_mode_reads_the_row_file_by_default(tmp_path: Path) -> None:
    stage = _stage(words_key="words", nested_key="segments", nested_audio="slice")
    segments = [{"start": 1.0, "end": 3.0}]
    task = AudioTask(data={"resampled_audio_filepath": _wav(tmp_path / "row.wav", 4.0), "segments": segments})

    stage.process_batch([task])

    assert segments[0]["pred_text"] == "hello 2.0"
    assert segments[0]["words"] == [{"word": "hello", "start": 1.0, "end": 3.0, "confidence": 0.9}]
