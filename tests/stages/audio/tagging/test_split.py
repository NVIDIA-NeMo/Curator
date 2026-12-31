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

import hashlib
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fsspec.core import url_to_fs

from nemo_curator.stages.audio._agent._agent_registry import build_contract, static_contract
from nemo_curator.stages.audio._agent._conformance import assert_agent_ready
from nemo_curator.stages.audio._agent._planning import validate_pipeline
from nemo_curator.stages.audio.common import PreserveByValueConditionsStage
from nemo_curator.stages.audio.tagging.merge_alignment_diarization import (
    MergeAlignmentDiarizationStage,
)
from nemo_curator.stages.audio.tagging.split import (
    JoinSplitAudioMetadataStage,
    SplitASRAlignJoinStage,
    SplitLongAudioStage,
)
from nemo_curator.tasks import AudioTask


def _patch_audio_io(monkeypatch: pytest.MonkeyPatch, saved_paths: list[str]) -> None:
    def fake_load(_path: str) -> tuple[np.ndarray, int]:
        return np.linspace(-0.5, 0.5, 80, dtype=np.float32)[None, :], 10

    def fake_save(path: str, waveform: np.ndarray, sample_rate: int) -> None:
        saved_paths.append(path)
        sf.write(path, waveform.T, sample_rate)

    monkeypatch.setattr("nemo_curator.stages.audio.tagging.split.torchaudio.load", fake_load)
    monkeypatch.setattr("nemo_curator.stages.audio.tagging.split.torchaudio.save", fake_save)


def test_leading_fields_keep_their_positional_order() -> None:
    splitter = SplitLongAudioStage(120.0, 2.0, "custom-split")
    joiner = JoinSplitAudioMetadataStage("transcript", "custom-join")
    composite = SplitASRAlignJoinStage(120.0, 2.0, "custom/model")

    assert splitter.name == "custom-split"
    assert splitter.duration_key == "duration"
    assert splitter.output_dir is None
    assert joiner.text_key == "transcript"
    assert joiner.name == "custom-join"
    assert joiner.split_filepaths_key == "split_filepaths"
    assert composite.model_id == "custom/model"
    assert composite.output_dir is None


class TestSplitLongAudioStageGetSplitPoints:
    """Tests for SplitLongAudioStage.get_split_points."""

    def test_no_splits_when_segments_short(self) -> None:
        """No split points when total duration under suggested_max_len."""
        stage = SplitLongAudioStage(suggested_max_len=3600.0)
        metadata = {
            "segments": [
                {"start": 0.0, "end": 100.0},
                {"start": 100.0, "end": 200.0},
            ]
        }
        splits = stage.get_split_points(metadata)
        assert splits == []

    def test_split_point_when_exceeds_max_len(self) -> None:
        """Split point added when segment span exceeds suggested_max_len."""
        stage = SplitLongAudioStage(suggested_max_len=40)
        metadata = {
            "segments": [
                {"start": 0.0, "end": 20.0},
                {"start": 20.0, "end": 40.0},
                {"start": 40.0, "end": 60.0},
                {"start": 60.0, "end": 90.0},
            ]
        }
        splits = stage.get_split_points(metadata)
        assert len(splits) == 2
        assert 40.0 in splits
        assert 60.0 in splits

    def test_empty_segments_returns_empty_splits(self) -> None:
        """Empty segments list returns no split points."""
        stage = SplitLongAudioStage(suggested_max_len=100.0)
        metadata = {"segments": []}
        splits = stage.get_split_points(metadata)
        assert splits == []


class TestSplitLongAudioStageProcessDatasetEntry:
    """Tests for SplitLongAudioStage.process."""

    def test_short_audio_passthrough(self, audio_task: Callable[..., AudioTask]) -> None:
        """When duration < suggested_max_len, entry returned with split_filepaths wrapping the filepath."""
        stage = SplitLongAudioStage(suggested_max_len=3600.0)
        task = audio_task(
            duration=100.0,
            audio_item_id="test_1",
            resampled_audio_filepath="test_1_resampled.wav",
        )
        result = stage.process(task)
        out = result.data
        assert out["split_filepaths"] == ["test_1_resampled.wav"]

    def test_long_audio_round_trip_with_torchaudio(
        self,
        tmp_path: Path,
        audio_task: Callable[..., AudioTask],
    ) -> None:
        sample_rate = 8000
        audio_path = tmp_path / "long.wav"
        sf.write(audio_path, np.zeros(sample_rate * 3, dtype=np.float32), sample_rate)
        stage = SplitLongAudioStage(suggested_max_len=1.5, min_len=0.5)
        task = audio_task(
            duration=3.0,
            segments=[
                {"start": 0.0, "end": 1.0},
                {"start": 1.0, "end": 2.0},
                {"start": 2.0, "end": 3.0},
            ],
            audio_item_id="long",
            resampled_audio_filepath=str(audio_path),
        )

        result = stage.process(task)

        assert len(result.data["split_filepaths"]) == 3
        assert result.data["split_offsets"] == [0.0, 1.0, 2.0]
        assert all(sf.info(path).frames == sample_rate for path in result.data["split_filepaths"])

    def test_default_output_paths_remain_source_adjacent(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        audio_task: Callable[..., AudioTask],
    ) -> None:
        """The default keeps the exact sibling path format used before output_dir existed."""
        saved_paths: list[str] = []
        _patch_audio_io(monkeypatch, saved_paths)
        source_path = tmp_path / "recording.flac"
        stage = SplitLongAudioStage(suggested_max_len=5.0, min_len=0.5)
        task = audio_task(
            duration=8.0,
            audio_item_id="sample",
            resampled_audio_filepath=str(source_path),
            segments=[{"start": 0.0, "end": 4.0}, {"start": 4.0, "end": 8.0}],
        )

        result = stage.process(task)

        expected_paths = [
            str(tmp_path / "recording.1_of_2.wav"),
            str(tmp_path / "recording.2_of_2.wav"),
        ]
        assert saved_paths == expected_paths
        assert result.data["split_filepaths"] == expected_paths
        assert [entry["resampled_audio_filepath"] for entry in result.data["split_metadata"]] == expected_paths

    def test_output_dir_redirects_written_and_returned_split_paths(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        audio_task: Callable[..., AudioTask],
    ) -> None:
        """An explicit output_dir contains every written and returned chunk."""
        saved_paths: list[str] = []
        _patch_audio_io(monkeypatch, saved_paths)
        source_dir = tmp_path / "input"
        source_dir.mkdir()
        source_path = source_dir / "recording.flac"
        output_dir = tmp_path / "smoke-chunks"
        stage = SplitLongAudioStage(
            suggested_max_len=5.0,
            min_len=0.5,
            output_dir=str(output_dir),
        )
        task = audio_task(
            duration=8.0,
            audio_item_id="sample",
            resampled_audio_filepath=str(source_path),
            segments=[{"start": 0.0, "end": 4.0}, {"start": 4.0, "end": 8.0}],
        )

        result = stage.process(task)

        stem = stage._shared_output_stem("recording", str(source_path), [4.0], 10, 80)
        expected_paths = [
            str(output_dir / f"{stem}.1_of_2.wav"),
            str(output_dir / f"{stem}.2_of_2.wav"),
        ]
        assert output_dir.is_dir()
        assert saved_paths == expected_paths
        assert result.data["split_filepaths"] == expected_paths
        assert [entry["resampled_audio_filepath"] for entry in result.data["split_metadata"]] == expected_paths
        assert not list(source_dir.glob("recording.*_of_2.wav"))

    def test_two_recordings_sharing_a_basename_do_not_overwrite_each_other(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        audio_task: Callable[..., AudioTask],
    ) -> None:
        saved_paths: list[str] = []
        _patch_audio_io(monkeypatch, saved_paths)
        output_dir = tmp_path / "chunks"

        for speaker in ("spk1", "spk2"):
            source_dir = tmp_path / speaker
            source_dir.mkdir()
            stage = SplitLongAudioStage(suggested_max_len=5.0, min_len=0.5, output_dir=str(output_dir))
            stage.process(
                audio_task(
                    duration=8.0,
                    audio_item_id="utt1",
                    resampled_audio_filepath=str(source_dir / "utt1.wav"),
                    segments=[{"start": 0.0, "end": 4.0}, {"start": 4.0, "end": 8.0}],
                )
            )

        assert len(saved_paths) == len(set(saved_paths)), f"one speaker overwrote the other: {saved_paths}"

    def test_same_source_with_different_split_plans_gets_distinct_files(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        audio_task: Callable[..., AudioTask],
    ) -> None:
        saved_paths: list[str] = []
        _patch_audio_io(monkeypatch, saved_paths)
        source_path = tmp_path / "same.wav"
        output_dir = tmp_path / "chunks"
        plans = [
            [{"start": 0.0, "end": 4.0}, {"start": 4.0, "end": 8.0}],
            [{"start": 0.0, "end": 3.0}, {"start": 3.0, "end": 8.0}],
        ]
        emitted: list[list[str]] = []

        for segments in plans:
            result = SplitLongAudioStage(
                suggested_max_len=5.0,
                min_len=0.5,
                output_dir=str(output_dir),
            ).process(
                audio_task(
                    duration=8.0,
                    audio_item_id="same",
                    resampled_audio_filepath=str(source_path),
                    segments=segments,
                )
            )
            emitted.append(result.data["split_filepaths"])

        assert set(emitted[0]).isdisjoint(emitted[1])
        assert len(saved_paths) == len(set(saved_paths)) == 4
        assert sorted(sf.info(path).frames for path in saved_paths) == [30, 40, 40, 50]

    def test_known_short_source_hash_collision_gets_distinct_shared_paths(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        audio_task: Callable[..., AudioTask],
    ) -> None:
        first = "/dataset/spk25433/utt.wav"
        second = "/dataset/spk158142/utt.wav"
        assert hashlib.sha256(first.encode()).hexdigest()[:8] == hashlib.sha256(second.encode()).hexdigest()[:8]
        saved_paths: list[str] = []
        _patch_audio_io(monkeypatch, saved_paths)

        for source in (first, second):
            SplitLongAudioStage(
                suggested_max_len=5.0,
                min_len=0.5,
                output_dir=str(tmp_path / "chunks"),
            ).process(
                audio_task(
                    duration=8.0,
                    audio_item_id="utt",
                    resampled_audio_filepath=source,
                    segments=[{"start": 0.0, "end": 4.0}, {"start": 4.0, "end": 8.0}],
                )
            )

        assert len(saved_paths) == len(set(saved_paths)) == 4

    def test_remote_output_paths_are_written_through_fsspec(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        audio_task: Callable[..., AudioTask],
    ) -> None:
        local_writes: list[str] = []
        _patch_audio_io(monkeypatch, local_writes)
        output_dir = f"memory://split-{tmp_path.name}"
        result = SplitLongAudioStage(
            suggested_max_len=5.0,
            min_len=0.5,
            output_dir=output_dir,
        ).process(
            audio_task(
                duration=8.0,
                audio_item_id="remote",
                resampled_audio_filepath=str(tmp_path / "source.wav"),
                segments=[{"start": 0.0, "end": 4.0}, {"start": 4.0, "end": 8.0}],
            )
        )

        assert all(path.startswith(f"{output_dir}/") for path in result.data["split_filepaths"])
        for advertised in result.data["split_filepaths"]:
            fs, path = url_to_fs(advertised)
            assert fs.exists(path)
        assert local_writes
        assert all(not Path(path).exists() for path in local_writes)

    def test_remote_output_cleans_local_temp_when_save_fails(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        audio_task: Callable[..., AudioTask],
    ) -> None:
        local_writes: list[str] = []
        _patch_audio_io(monkeypatch, local_writes)

        def fail_save(path: str, waveform: np.ndarray, sample_rate: int) -> None:
            local_writes.append(path)
            sf.write(path, waveform.T, sample_rate)
            message = "local encoding failed"
            raise OSError(message)

        monkeypatch.setattr("nemo_curator.stages.audio.tagging.split.torchaudio.save", fail_save)
        stage = SplitLongAudioStage(
            suggested_max_len=5.0,
            min_len=0.5,
            output_dir=f"memory://split-failure-{tmp_path.name}",
        )

        with pytest.raises(OSError, match="local encoding failed"):
            stage.process(
                audio_task(
                    duration=8.0,
                    audio_item_id="remote",
                    resampled_audio_filepath=str(tmp_path / "source.wav"),
                    segments=[{"start": 0.0, "end": 4.0}, {"start": 4.0, "end": 8.0}],
                )
            )

        assert len(local_writes) == 1
        assert not Path(local_writes[0]).exists()

    def test_remote_output_rolls_back_earlier_chunks_when_a_later_save_fails(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        audio_task: Callable[..., AudioTask],
    ) -> None:
        local_writes: list[str] = []
        _patch_audio_io(monkeypatch, local_writes)
        output_dir = f"memory://split-rollback-{tmp_path.name}"
        stage = SplitLongAudioStage(
            suggested_max_len=5.0,
            min_len=0.5,
            output_dir=output_dir,
        )
        real_save = stage._save_split
        calls = 0

        def fail_second(*args: object, **kwargs: object) -> None:
            nonlocal calls
            calls += 1
            if calls == 2:
                message = "second split failed"
                raise OSError(message)
            real_save(*args, **kwargs)

        monkeypatch.setattr(stage, "_save_split", fail_second)

        with pytest.raises(OSError, match="second split failed"):
            stage.process(
                audio_task(
                    duration=8.0,
                    audio_item_id="remote",
                    resampled_audio_filepath=str(tmp_path / "source.wav"),
                    segments=[{"start": 0.0, "end": 4.0}, {"start": 4.0, "end": 8.0}],
                )
            )

        fs, path = url_to_fs(output_dir)
        assert fs.find(path) == []

    def test_static_contract_exposes_conservative_split_gates(self, tmp_path: Path) -> None:
        static = static_contract(SplitLongAudioStage)
        configured_default = build_contract(SplitLongAudioStage())
        configured_shared = build_contract(SplitLongAudioStage(output_dir=str(tmp_path)))

        assert static.gates.writes_to_disk is True
        assert static.gates.output_path_params == ["output_dir"]
        assert static.gates.per_row_independent is False
        assert configured_default.gates.per_row_independent is False
        assert configured_shared.gates.per_row_independent is False

    def test_rejects_colliding_generated_split_keys(self) -> None:
        with pytest.raises(ValueError, match="Output keys must be distinct"):
            SplitLongAudioStage(split_filepaths_key="bundle", split_metadata_key="bundle")


def test_split_asr_align_join_forwards_output_dir(tmp_path: Path) -> None:
    """Composite construction forwards both a redirected and the default output directory."""
    output_dir = str(tmp_path / "smoke-chunks")
    redirected_splitter = SplitASRAlignJoinStage(output_dir=output_dir).decompose()[0]
    default_splitter = SplitASRAlignJoinStage().decompose()[0]

    assert isinstance(redirected_splitter, SplitLongAudioStage)
    assert redirected_splitter.output_dir == output_dir
    assert isinstance(default_splitter, SplitLongAudioStage)
    assert default_splitter.output_dir is None


def test_split_asr_align_join_passes_adapter_kwargs_as_given() -> None:
    kwargs = {"enable_local_attention": True, "decoder_type": "ctc", "timestamps": True}
    asr = SplitASRAlignJoinStage(adapter_kwargs=kwargs).decompose()[1]

    assert asr.adapter_kwargs == kwargs


@pytest.mark.parametrize("suggested_max_len", [3600.0, 1200.0, 7200.0])
def test_split_asr_align_join_transcribes_each_split_whole(suggested_max_len: float) -> None:
    splitter, asr, _ = SplitASRAlignJoinStage(suggested_max_len=suggested_max_len).decompose()

    assert splitter.suggested_max_len == suggested_max_len
    assert asr.max_inference_duration_s is None  # no cut inside a split, however long
    assert asr.max_audio_sec_per_actor == 3600.0


def test_split_asr_align_join_keeps_explicit_asr_bounds() -> None:
    asr = SplitASRAlignJoinStage(max_audio_sec_per_actor=900.0, max_inference_duration_s=300.0).decompose()[1]

    assert (asr.max_audio_sec_per_actor, asr.max_inference_duration_s) == (900.0, 300.0)
    # With no actor budget given, a chunk longer than the default budget raises the budget to fit.
    asr = SplitASRAlignJoinStage(max_inference_duration_s=7200.0).decompose()[1]
    assert asr.max_audio_sec_per_actor == 7200.0


class TestJoinSplitAudioMetadataStage:
    """Tests for JoinSplitAudioMetadataStage."""

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"split_filepaths_key": "text"},
            {"split_metadata_key": "alignment"},
            {"split_metadata_key": "split_filepaths"},
            {"split_offsets_key": "split_timestamps"},
        ],
    )
    def test_temporary_and_output_key_collisions_are_rejected(self, kwargs: dict[str, str]) -> None:
        with pytest.raises(ValueError, match="must be distinct"):
            JoinSplitAudioMetadataStage(**kwargs)

    def test_contract_declares_conditional_outputs_and_removes_only_the_sentinel(self) -> None:
        stage = JoinSplitAudioMetadataStage(
            text_key="transcript",
            alignment_key="word_alignment",
            split_filepaths_key="chunk_paths",
            split_metadata_key="chunks",
        )

        contract = build_contract(stage)

        # text/alignment are written ONLY on the populated-split branch, so they are declared
        # conditional -- not unconditional writes. Only the split_filepaths sentinel is removed
        # unconditionally; split_metadata is removed only on the populated branch.
        assert contract.writes.data_keys == []
        assert [cw.writes.data_keys for cw in contract.conditional_writes] == [["transcript", "word_alignment"]]
        assert contract.removes_keys == ["chunk_paths"]
        assert contract.invalidates_keys == ["chunks"]
        assert contract.optional_reads.segment_data_keys == ["transcript", "word_alignment"]

    def test_no_split_none_only_removes_the_sentinel(self, audio_task: Callable[..., AudioTask]) -> None:
        """split_filepaths=None with populated split_metadata: only strip the sentinel."""
        stage = JoinSplitAudioMetadataStage()
        original_alignment = [{"word": "hello", "start": 0.0, "end": 0.5}]
        original_metadata = [{"text": "must not replace the top-level value"}]
        task = audio_task(
            audio_item_id="x",
            split_filepaths=None,
            split_metadata=original_metadata,
            split_offsets=[1.25],
            split_timestamps=[2.5],
            text="hello",
            alignment=original_alignment,
        )

        result = stage.process(task)

        # Exact dict: the sentinel is gone; split_metadata is preserved (not deleted, not joined),
        # and no text/alignment is fabricated over the row's own values.
        assert result.data == {
            "audio_item_id": "x",
            "split_metadata": original_metadata,
            "split_offsets": [1.25],
            "split_timestamps": [2.5],
            "text": "hello",
            "alignment": original_alignment,
        }
        assert result.data["alignment"] is original_alignment
        assert result.data["split_metadata"] is original_metadata

    def test_empty_split_only_removes_the_sentinel(self, audio_task: Callable[..., AudioTask]) -> None:
        """Empty split_metadata: only strip the sentinel; write no outputs."""
        stage = JoinSplitAudioMetadataStage()
        task = audio_task(
            audio_item_id="empty",
            split_filepaths=[],
            split_metadata=[],
            split_offsets=[],
            split_timestamps=[],
        )

        result = stage.process(task)

        # Exact dict: sentinel gone, empty split_metadata kept, no text/alignment fabricated.
        assert result.data == {
            "audio_item_id": "empty",
            "split_metadata": [],
            "split_offsets": [],
            "split_timestamps": [],
        }

    def test_populated_split_joins_and_removes_both_split_keys(self, audio_task: Callable[..., AudioTask]) -> None:
        """Populated split_metadata: join text/alignment and remove both split keys (exact dict)."""
        stage = JoinSplitAudioMetadataStage()
        task = audio_task(
            audio_item_id="parent",
            split_filepaths=["/a.wav", "/b.wav"],
            split_metadata=[
                {"text": "first", "alignment": [{"word": "first", "start": 0.0, "end": 0.5}]},
                {"text": "second", "alignment": [{"word": "second", "start": 0.0, "end": 0.5}]},
            ],
            split_offsets=[0.0, 5.0],
            split_timestamps=[5.0],
        )

        result = stage.process(task)

        assert result.data == {
            "audio_item_id": "parent",
            "split_offsets": [0.0, 5.0],
            "split_timestamps": [5.0],
            "text": "first second",
            "alignment": [
                {"word": "first", "start": 0.0, "end": 0.5},
                {"word": "second", "start": 5.0, "end": 5.5},
            ],
        }

    def test_join_split_metadata_concatenates_text_and_alignments(self, audio_task: Callable[..., AudioTask]) -> None:
        """Meta-entry with split_metadata joins text and adjusts alignment timestamps."""
        stage = JoinSplitAudioMetadataStage()
        task = audio_task(
            audio_item_id="parent",
            split_filepaths=["/path/a.wav", "/path/b.wav"],
            split_metadata=[
                {
                    "text": "first part",
                    "alignment": [
                        {"word": "first", "start": 0.0, "end": 0.5},
                        {"word": "part", "start": 0.5, "end": 1.0},
                    ],
                },
                {
                    "text": "second part",
                    "alignment": [
                        {"word": "second", "start": 0.0, "end": 0.5},
                        {"word": "part", "start": 0.5, "end": 1.0},
                    ],
                },
            ],
            split_offsets=[0.0, 5.0],
            split_timestamps=[5.0],
        )

        assert_agent_ready(
            stage,
            lambda: task,
            available_keys={
                "split_filepaths",
                "split_metadata",
                "split_offsets",
                "split_timestamps",
            },
        )

        out = task.data
        assert out["text"] == "first part second part"
        assert "split_filepaths" not in out
        assert "split_metadata" not in out
        align = out["alignment"]
        assert len(align) == 4
        assert align[0]["word"] == "first"
        assert align[0]["start"] == 0.0
        assert align[0]["end"] == 0.5
        assert align[2]["word"] == "second"
        assert align[2]["start"] == 5.0
        assert align[2]["end"] == 5.5

    @pytest.mark.parametrize(
        ("removed_key", "consumer"),
        [
            (
                "split_filepaths",
                MergeAlignmentDiarizationStage(alignment_key="split_filepaths"),
            ),
            (
                "split_metadata",
                MergeAlignmentDiarizationStage(alignment_key="split_metadata"),
            ),
        ],
    )
    def test_planner_does_not_carry_removed_temporary_key(
        self,
        removed_key: str,
        consumer: MergeAlignmentDiarizationStage,
    ) -> None:
        report = validate_pipeline(
            [JoinSplitAudioMetadataStage(), consumer],
            initial_roles={"alignment", "segments", "text"},
            initial_keys={
                "alignment",
                "segments",
                "split_filepaths",
                "split_metadata",
                "split_offsets",
                "split_timestamps",
                "text",
            },
            initial_task_type="AudioTask",
        )

        assert report.ok
        assert not report.keys_ok
        assert removed_key not in report.produced_keys
        assert any(
            issue.stage_index == 1 and issue.code == "dangling_key" and removed_key in issue.message
            for issue in report.issues
        )


def test_composite_preserves_renamed_transcript_and_alignment() -> None:
    stage = SplitASRAlignJoinStage(text_key="transcript", alignment_key="word_alignment")
    splitter, aligner, joiner = stage.decompose()
    assert aligner.pred_text_key == joiner.text_key == "transcript"
    assert aligner.words_key == joiner.alignment_key == "word_alignment"
    assert not build_contract(stage).gates.per_row_independent
    assert not build_contract(splitter).gates.per_row_independent
    task = AudioTask(
        data={
            "split_filepaths": ["chunk.wav"],
            "split_metadata": [
                {"transcript": "hello", "word_alignment": [{"word": "hello", "start": 0.0, "end": 0.5}]}
            ],
            "split_offsets": [2.0],
            "split_timestamps": [],
        }
    )
    result = joiner.process_batch([task])[0]
    assert result.data["transcript"] == "hello"
    assert result.data["word_alignment"] == [{"word": "hello", "start": 2.0, "end": 2.5}]
    assert "split_metadata" not in result.data


@pytest.mark.parametrize("stem", ["a" * 220, "é" * 110])
def test_shared_split_long_names_fit_filesystem(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stem: str) -> None:
    saved: list[str] = []
    _patch_audio_io(monkeypatch, saved)
    stage = SplitLongAudioStage(
        suggested_max_len=4, min_len=0.1, output_dir=str(tmp_path), audio_filepath_key="audio_filepath"
    )
    stage.setup()
    stage.process(
        AudioTask(data={"audio_filepath": str(tmp_path / f"{stem}.wav"), "duration": 8}, dataset_name="test")
    )
    assert saved
    assert all(len(Path(path).name.encode("utf-8")) <= 255 and Path(path).is_file() for path in saved)


@pytest.mark.parametrize("route", ["short", "long", "fallback"])
@pytest.mark.parametrize("renamed", [False, True])
def test_split_nested_output_contract_matches_runtime(tmp_path: Path, route: str, renamed: bool) -> None:
    keys = (
        {
            "audio_filepath_key": "path",
            "duration_key": "seconds",
            "audio_item_id_key": "clip_id",
            "segments_key": "turns",
            "split_metadata_key": "chunks",
        }
        if renamed
        else {}
    )
    stage = SplitLongAudioStage(suggested_max_len=3, min_len=5 if route == "fallback" else 0.1, **keys)
    source = tmp_path / "source.wav"
    duration = 2.0 if route == "short" else 4.0
    sf.write(source, np.zeros(int(16000 * duration), dtype=np.float32), 16000)
    data = {
        stage.audio_filepath_key: str(source),
        stage.duration_key: duration,
        stage.audio_item_id_key: "clip",
        stage.segments_key: [{"start": 0, "end": 2}, {"start": 2, "end": 4}],
    }
    consumer = PreserveByValueConditionsStage(
        items_key=stage.split_metadata_key,
        conditions={
            stage.audio_filepath_key: {"operator": "ne", "target_value": ""},
            stage.duration_key: {"operator": "ge", "target_value": 0},
        },
    )
    report = validate_pipeline([stage, consumer], initial_keys=set(data), initial_task_type="AudioTask")
    assert report.ok
    assert report.keys_ok
    assert_agent_ready(stage, lambda: AudioTask(data=dict(data)), available_keys=set(data))
    output = stage.process(AudioTask(data=dict(data)))
    children = output.data[stage.split_metadata_key]
    assert len(children) == (2 if route == "long" else 1)
    assert all(
        {stage.audio_filepath_key, stage.duration_key, stage.audio_item_id_key} <= child.keys() for child in children
    )
    assert consumer.process_batch([output]) == [output]
