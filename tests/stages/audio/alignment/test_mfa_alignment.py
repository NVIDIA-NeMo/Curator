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

"""Tests for ForcedAlignmentStage."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest
import soundfile as sf
from praatio import textgrid

from nemo_curator.backends.ray_actor_pool.utils import calculate_optimal_actors_for_resources
from nemo_curator.backends.ray_data.adapter import RayDataStageAdapter
from nemo_curator.backends.xenna import XennaExecutor
from nemo_curator.stages.audio._agent._conformance import assert_agent_ready
from nemo_curator.stages.audio.alignment.mfa_alignment import (
    _MFA_CACHE_MARKER_NAME,
    ForcedAlignmentStage,
)
from nemo_curator.stages.audio.common import PreserveByValueStage
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import AudioTask

if TYPE_CHECKING:
    from collections.abc import Callable

MODULE = "nemo_curator.stages.audio.alignment.mfa_alignment"
_REAL_CHECK_RUNTIME = ForcedAlignmentStage._check_runtime


@pytest.fixture(autouse=True)
def _mfa_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests mock the mfa subprocess; test_setup_checks_mfa_runtime covers the real check."""
    monkeypatch.setattr(ForcedAlignmentStage, "_check_runtime", lambda _self: None)


def _populate_models(root: Path) -> None:
    for category, extension in (("acoustic", "zip"), ("dictionary", "dict"), ("g2p", "zip")):
        model = root / "pretrained_models" / category / f"english_us_arpa.{extension}"
        model.parent.mkdir(parents=True, exist_ok=True)
        model.write_bytes(b"model-data")


def _make_stage(tmp_path: Path, **overrides: object) -> ForcedAlignmentStage:
    defaults: dict[str, object] = {
        "output_dir": str(tmp_path / "output"),
        "mfa_root_dir": str(tmp_path / "mfa_root"),
        "copy_models_to_local": False,
    }
    defaults.update(overrides)
    return ForcedAlignmentStage(**defaults)  # type: ignore[arg-type]


def _make_wav(tmp_path: Path, name: str = "sample.wav") -> Path:
    wav = tmp_path / name
    wav.write_bytes(b"RIFF" + b"\x00" * 100)
    return wav


def _make_task(
    wav: Path,
    text: str = "hello world",
    *,
    text_key: str = "text",
    **extra: object,
) -> AudioTask:
    data: dict[str, object] = {
        "audio_filepath": str(wav),
        text_key: text,
        "speaker": "spk1",
        "duration": 1.0,
        **extra,
    }
    return AudioTask(data=data)


def _fake_textgrid_entry(start: float, end: float, label: str) -> SimpleNamespace:
    return SimpleNamespace(start=start, end=end, label=label)


def _fake_tier(entries: list[SimpleNamespace]) -> SimpleNamespace:
    return SimpleNamespace(entries=entries)


def _fake_textgrid(entries: list[SimpleNamespace], tier_name: str = "words") -> SimpleNamespace:
    tier = _fake_tier(entries)
    return SimpleNamespace(
        tierNames=[tier_name],
        getTier=lambda _name: tier,
    )


def _fake_textgrid_multi(tier_entries: dict[str, list[SimpleNamespace]]) -> SimpleNamespace:
    tiers = {name: _fake_tier(entries) for name, entries in tier_entries.items()}
    return SimpleNamespace(
        tierNames=list(tier_entries.keys()),
        getTier=lambda name: tiers[name],
    )


def _align_textgrid_output_dir(cmd: list[str]) -> Path:
    align_idx = cmd.index("align")
    return Path(cmd[align_idx + 4])


def _setup_stage(
    stage: ForcedAlignmentStage,
    *,
    textgrid: SimpleNamespace | None = None,
) -> MagicMock:
    """Run setup() and inject a mock TextGrid parser."""
    stage.setup()
    fake_tg_mod = MagicMock()
    if textgrid is not None:
        fake_tg_mod.openTextgrid.return_value = textgrid
    stage._textgrid_mod = fake_tg_mod
    return fake_tg_mod


def _mock_mfa_writes_textgrid(wav: Path) -> Callable[..., subprocess.CompletedProcess]:
    def _run(cmd: list[str], *_args: object, **_kwargs: object) -> subprocess.CompletedProcess:
        tg_dir = _align_textgrid_output_dir(cmd)
        (tg_dir / f"{wav.stem}.TextGrid").write_text("fake textgrid")
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    return _run


def _patch_mfa_subprocess(stage: ForcedAlignmentStage, **kwargs: object):  # noqa: ANN202
    """Patch the stage's MFA subprocess seam (replaces ``subprocess.run`` mocking).

    ``_run_mfa_subprocess`` -- not the module-level ``subprocess.run`` -- is
    the stage's process-invocation boundary, since MFA is now run via
    ``Popen`` (with its own process group) to support timeout + killpg.
    """
    return patch.object(stage, "_run_mfa_subprocess", **kwargs)


def test_ray_stage_spec_keeps_base_keys(tmp_path: Path) -> None:
    assert _make_stage(tmp_path).ray_stage_spec() == {"is_fanout_stage": False, "is_actor_stage": True}


def test_mfa_alignment_is_agent_ready(tmp_path: Path) -> None:
    stage = _make_stage(tmp_path)
    stage.setup()
    with _patch_mfa_subprocess(stage, return_value=subprocess.CompletedProcess([], 0, "", "")):
        assert_agent_ready(
            stage,
            lambda: _make_task(_make_wav(tmp_path)),
            expected_cardinality="1:1",
            available_keys={"audio_filepath", "text", "speaker", "duration"},
        )


def test_reuse_key_tracks_resolved_model_files(tmp_path: Path) -> None:
    from nemo_curator.stages.audio.audio_agent.artifacts import model_version

    root = tmp_path / "mfa_root"
    # Execution settings travel in recipe params but are not constructor arguments.
    params = {"output_dir": str(tmp_path / "output"), "mfa_root_dir": str(root), "num_workers": 2, "runtime_env": {}}

    def key() -> str:
        return model_version(params, stage_ref="ForcedAlignmentStage")

    assert key() != key()  # unresolved models never match a stored result
    _populate_models(root)
    first = key()
    assert first == key()
    (root / "pretrained_models/acoustic/english_us_arpa.zip").write_bytes(b"retrained")
    assert key() != first
    (root / "pretrained_models/g2p/english_us_arpa.zip").unlink()
    assert key() == key()  # running without G2P is a known input


def test_rejects_duplicate_enabled_output_keys(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must be distinct"):
        _make_stage(tmp_path, rttm_filepath_key="textgrid_filepath")
    _make_stage(tmp_path, rttm_filepath_key="textgrid_filepath", create_rttm=False)


def test_setup_checks_mfa_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ForcedAlignmentStage, "_check_runtime", _REAL_CHECK_RUNTIME)
    with pytest.raises(FileNotFoundError, match="MFA executable"):
        _make_stage(tmp_path, mfa_command=str(tmp_path / "no-mfa")).setup()
    with pytest.raises(FileNotFoundError, match="models are missing"):
        _make_stage(tmp_path, mfa_command=sys.executable).setup()
    _populate_models(tmp_path / "mfa_root")
    _make_stage(tmp_path, mfa_command=sys.executable).setup()


class TestForcedAlignmentStage:
    """Test suite for ForcedAlignmentStage."""

    @pytest.mark.parametrize("fallback", [False, True])
    def test_artifacts_remain_distinct_across_batches(self, tmp_path: Path, fallback: bool) -> None:
        stage = _make_stage(tmp_path)
        stage.setup()

        def align(cmd: list[str], _env: dict[str, str]) -> subprocess.CompletedProcess:
            if not fallback:
                corpus = Path(cmd[cmd.index("align") + 1])
                for transcript in corpus.glob("*.txt"):
                    grid = textgrid.Textgrid()
                    grid.addTier(textgrid.IntervalTier("words", [(0.0, 1.0, transcript.read_text())], 0.0, 1.0))
                    grid.save(
                        str(_align_textgrid_output_dir(cmd) / f"{transcript.stem}.TextGrid"),
                        format="long_textgrid",
                        includeBlankSpaces=True,
                    )
            return subprocess.CompletedProcess(cmd, 0, "", "")

        rows = []
        with _patch_mfa_subprocess(stage, side_effect=align):
            for word in ("first", "second"):
                source = tmp_path / word
                source.mkdir()
                rows.append(stage.process_batch([_make_task(_make_wav(source, "same.wav"), text=word)])[0])

        for key in ("rttm_filepath", "ctm_filepath"):
            assert rows[0].data[key] != rows[1].data[key]
        assert Path(rows[0].data["ctm_filepath"]).read_text().split()[-1] == "first"
        assert Path(rows[1].data["ctm_filepath"]).read_text().split()[-1] == "second"
        for row in rows:
            namespace = Path(row.data["ctm_filepath"]).parent.name
            assert namespace == Path(row.data["rttm_filepath"]).parent.name
            if not fallback:
                assert namespace == Path(row.data["textgrid_filepath"]).parent.name

    def test_backend_worker_policies_are_accepted(self, tmp_path: Path) -> None:
        stage = _make_stage(tmp_path)
        dataset = MagicMock()
        RayDataStageAdapter(stage).process_dataset(dataset)
        compute = dataset.map_batches.call_args.kwargs["compute"]
        assert compute.min_size == compute.max_size == 1

        with (
            patch("nemo_curator.backends.xenna.executor.pipelines_v1.run_pipeline", return_value=[]) as run,
            patch("nemo_curator.backends.xenna.executor.ray.init"),
            patch("nemo_curator.backends.xenna.executor.ray.shutdown"),
        ):
            XennaExecutor().execute([stage])
        spec = run.call_args.args[0].stages[0]
        assert spec.num_workers == 1
        assert spec.num_workers_per_node is None
        assert calculate_optimal_actors_for_resources(stage, 1024, (64, 0)) == 1

    def test_default_root_matches_mfa(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("MFA_ROOT_DIR", raising=False)
        stage = _make_stage(tmp_path, mfa_root_dir=None)
        assert stage._effective_mfa_root == str(Path.home() / "Documents" / "MFA")

    def test_explicit_root_takes_precedence_over_environment(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = str(tmp_path / "environment-root")
        monkeypatch.setenv("MFA_ROOT_DIR", root)
        assert _make_stage(tmp_path, mfa_root_dir=None)._effective_mfa_root == root
        assert _make_stage(tmp_path)._effective_mfa_root == str(tmp_path / "mfa_root")

    @pytest.mark.parametrize("duration_key", ["duration", "seconds"])
    @pytest.mark.parametrize("audio_state", ["valid", "missing", "unreadable"])
    def test_skipped_rows_supply_duration_for_downstream_filters(
        self, tmp_path: Path, duration_key: str, audio_state: str
    ) -> None:
        audio = tmp_path / "audio.wav"
        if audio_state == "valid":
            sf.write(audio, [0.0] * 16000, 16000)
        elif audio_state == "unreadable":
            audio.write_bytes(b"invalid audio")
        task = _make_task(audio, text=" ")
        task.data.pop("duration")
        stage = _make_stage(tmp_path, duration_key=duration_key)
        stage.setup()
        with _patch_mfa_subprocess(stage) as run:
            result = stage.process_batch([task])
        run.assert_not_called()
        assert task.data[duration_key] == (1.0 if audio_state == "valid" else -1.0)
        assert PreserveByValueStage(duration_key, -1.0, operator="ge").process_batch(result) == [task]

    @pytest.mark.parametrize("duration", [0.0, 2.5])
    def test_skipped_rows_preserve_provided_duration(self, tmp_path: Path, duration: float) -> None:
        stage = _make_stage(tmp_path)
        stage.setup()
        task = _make_task(tmp_path / "missing.wav", text=" ", duration=duration)
        stage.process_batch([task])
        assert task.data["duration"] == duration

    def test_non_wav_input_is_skipped_before_mfa(self, tmp_path: Path) -> None:
        stage = _make_stage(tmp_path)
        stage.setup()
        task = _make_task(_make_wav(tmp_path, "recording.flac"))
        with _patch_mfa_subprocess(stage) as run:
            assert stage.process_batch([task]) == [task]
        run.assert_not_called()
        assert task.data["mfa_skipped"] is True
        assert task.data["textgrid_filepath"] == ""

    def test_unvalidated_local_cache_does_not_delete_history(self, tmp_path: Path) -> None:
        stage = _make_stage(tmp_path, copy_models_to_local=True, local_mfa_base_dir=str(tmp_path / "cache"))
        root = stage._local_cache_dir()
        root.mkdir(parents=True)
        history = root / "command_history.yaml"
        history.write_text("history: []\n")
        stage._mfa_root = str(root)
        with _patch_mfa_subprocess(stage, return_value=subprocess.CompletedProcess([], 0, "", "")):
            stage._run_mfa_align(tmp_path, tmp_path / "textgrids")
        assert history.read_text() == "history: []\n"

    def test_outputs_reflect_create_flags(self, tmp_path: Path) -> None:
        _, data_no_rttm = _make_stage(tmp_path, create_rttm=False).outputs()
        assert "rttm_filepath" not in data_no_rttm
        assert "ctm_filepath" in data_no_rttm

        _, data_no_ctm = _make_stage(tmp_path, create_ctm=False).outputs()
        assert "rttm_filepath" in data_no_ctm
        assert "ctm_filepath" not in data_no_ctm

        _, data_tg_only = _make_stage(tmp_path, create_rttm=False, create_ctm=False).outputs()
        assert data_tg_only == ["textgrid_filepath", "mfa_skipped", "duration"]

    def test_outputs_declares_custom_duration_key(self, tmp_path: Path) -> None:
        """The configurable duration output must be declared under its custom name too."""
        stage = _make_stage(tmp_path, duration_key="seconds")
        _, data_keys = stage.outputs()
        assert "seconds" in data_keys
        assert "duration" not in data_keys

    def test_process_batch_empty(self, tmp_path: Path) -> None:
        stage = _make_stage(tmp_path)
        _setup_stage(stage)
        assert stage.process_batch([]) == []

    def test_process_batch_accepts_numpy_array_of_tasks(self, tmp_path: Path) -> None:
        """Ray Data's actual batch format is a numpy object array, not a list.

        ``if not tasks:`` raises ``ValueError`` ("truth value of an array
        with more than one element is ambiguous") for a multi-element numpy
        array, so ``process_batch`` must use ``len(tasks) == 0`` instead.
        This mirrors ``batch["item"]`` in
        ``RayDataStageAdapter._process_batch_internal``.
        """
        np = pytest.importorskip("numpy")
        wav = _make_wav(tmp_path)
        stage = _make_stage(tmp_path)
        entries = [
            _fake_textgrid_entry(0.0, 0.5, "hello"),
            _fake_textgrid_entry(0.5, 1.0, "world"),
        ]
        _setup_stage(stage, textgrid=_fake_textgrid(entries))
        tasks = np.array([_make_task(wav), _make_task(wav)], dtype=object)

        with _patch_mfa_subprocess(stage, side_effect=_mock_mfa_writes_textgrid(wav)):
            results = stage.process_batch(tasks)

        assert isinstance(results, list)
        assert len(results) == len(tasks)

    def test_process_batch_success(self, tmp_path: Path) -> None:
        wav = _make_wav(tmp_path)
        stage = _make_stage(tmp_path)
        entries = [
            _fake_textgrid_entry(0.0, 0.5, "hello"),
            _fake_textgrid_entry(0.5, 1.0, "world"),
        ]
        _setup_stage(stage, textgrid=_fake_textgrid(entries))
        task = _make_task(wav)

        with _patch_mfa_subprocess(stage, side_effect=_mock_mfa_writes_textgrid(wav)):
            results = stage.process_batch([task])

        assert len(results) == 1
        assert "textgrid_filepath" in results[0].data
        assert "rttm_filepath" in results[0].data
        assert "ctm_filepath" in results[0].data
        assert Path(results[0].data["rttm_filepath"]).exists()
        assert Path(results[0].data["ctm_filepath"]).exists()

    def test_process_batch_mfa_failure_raises(self, tmp_path: Path) -> None:
        wav = _make_wav(tmp_path)
        stage = _make_stage(tmp_path)
        _setup_stage(stage)
        task = _make_task(wav)

        failed = subprocess.CompletedProcess(["mfa"], returncode=1, stdout="error out", stderr="error err")
        with (
            _patch_mfa_subprocess(stage, return_value=failed),
            pytest.raises(RuntimeError, match="mfa align failed"),
        ):
            stage.process_batch([task])

    def test_process_batch_missing_textgrid_fallback(self, tmp_path: Path) -> None:
        wav = _make_wav(tmp_path)
        stage = _make_stage(tmp_path)
        _setup_stage(stage)
        task = _make_task(wav, duration=2.0)

        ok = subprocess.CompletedProcess(["mfa"], returncode=0, stdout="", stderr="")
        with _patch_mfa_subprocess(stage, return_value=ok):
            results = stage.process_batch([task])

        assert len(results) == 1
        assert results[0].data.get("mfa_skipped") is True
        assert results[0].data["textgrid_filepath"] == ""
        assert Path(results[0].data["rttm_filepath"]).exists()
        assert Path(results[0].data["ctm_filepath"]).exists()
        ctm_lines = Path(results[0].data["ctm_filepath"]).read_text().strip().split("\n")
        assert len(ctm_lines) == 2
        assert "hello" in ctm_lines[0]
        assert "world" in ctm_lines[1]

    def test_process_batch_skips_bad_task_and_continues(self, tmp_path: Path) -> None:
        """A single bad row is marked skipped without aborting the batch."""
        good_wav = _make_wav(tmp_path, name="good.wav")
        stage = _make_stage(tmp_path)
        _setup_stage(stage, textgrid=_fake_textgrid([_fake_textgrid_entry(0.0, 1.0, "hello")]))

        bad = _make_task(tmp_path / "does_not_exist.wav", text="hello")
        good = _make_task(good_wav, text="hello")

        with _patch_mfa_subprocess(stage, side_effect=_mock_mfa_writes_textgrid(good_wav)):
            results = stage.process_batch([bad, good])

        assert len(results) == 2
        assert results[0] is bad
        assert results[1] is good
        assert results[0].data["mfa_skipped"] is True
        assert results[0].data["textgrid_filepath"] == ""
        assert results[1].data["mfa_skipped"] is False
        assert results[1].data["textgrid_filepath"] != ""

    def test_process_batch_all_invalid_skips_without_running_mfa(self, tmp_path: Path) -> None:
        """When every task fails pre-flight, MFA is never invoked."""
        stage = _make_stage(tmp_path)
        _setup_stage(stage)

        missing_file = _make_task(tmp_path / "missing.wav", text="hello")
        empty_text = _make_task(_make_wav(tmp_path, name="ok.wav"), text="   ")

        with _patch_mfa_subprocess(stage) as run_mock:
            results = stage.process_batch([missing_file, empty_text])

        run_mock.assert_not_called()
        assert len(results) == 2
        for task in results:
            assert task.data["mfa_skipped"] is True
            assert task.data["textgrid_filepath"] == ""
            assert task.data["rttm_filepath"] == ""
            assert task.data["ctm_filepath"] == ""

    def test_process_batch_create_rttm_false(self, tmp_path: Path) -> None:
        wav = _make_wav(tmp_path)
        stage = _make_stage(tmp_path, create_rttm=False)
        _setup_stage(stage, textgrid=_fake_textgrid([_fake_textgrid_entry(0.0, 1.0, "hello")]))
        task = _make_task(wav, text="hello")

        with _patch_mfa_subprocess(stage, side_effect=_mock_mfa_writes_textgrid(wav)):
            results = stage.process_batch([task])

        assert "rttm_filepath" not in results[0].data
        assert "ctm_filepath" in results[0].data
        assert "textgrid_filepath" in results[0].data

    def test_process_batch_create_ctm_false(self, tmp_path: Path) -> None:
        wav = _make_wav(tmp_path)
        stage = _make_stage(tmp_path, create_ctm=False)
        _setup_stage(stage, textgrid=_fake_textgrid([_fake_textgrid_entry(0.0, 1.0, "hello")]))
        task = _make_task(wav, text="hello")

        with _patch_mfa_subprocess(stage, side_effect=_mock_mfa_writes_textgrid(wav)):
            results = stage.process_batch([task])

        assert "rttm_filepath" in results[0].data
        assert "ctm_filepath" not in results[0].data

    def test_process_batch_textgrid_only(self, tmp_path: Path) -> None:
        wav = _make_wav(tmp_path)
        stage = _make_stage(tmp_path, create_rttm=False, create_ctm=False)
        _setup_stage(stage)
        task = _make_task(wav, text="hello")

        with _patch_mfa_subprocess(stage, side_effect=_mock_mfa_writes_textgrid(wav)):
            results = stage.process_batch([task])

        assert "textgrid_filepath" in results[0].data
        assert "rttm_filepath" not in results[0].data
        assert "ctm_filepath" not in results[0].data

    def test_process_batch_prefers_words_tier_over_phones(self, tmp_path: Path) -> None:
        wav = _make_wav(tmp_path)
        stage = _make_stage(tmp_path)
        textgrid = _fake_textgrid_multi(
            {
                "phones": [_fake_textgrid_entry(0.0, 0.1, "AH")],
                "words": [_fake_textgrid_entry(0.1, 0.5, "hello")],
            }
        )
        _setup_stage(stage, textgrid=textgrid)
        task = _make_task(wav, text="hello")

        with _patch_mfa_subprocess(stage, side_effect=_mock_mfa_writes_textgrid(wav)):
            results = stage.process_batch([task])

        ctm_words = [
            line.split()[-1] for line in Path(results[0].data["ctm_filepath"]).read_text().strip().split("\n") if line
        ]
        assert ctm_words == ["hello"]

    def test_process_batch_raises_when_only_phone_tiers(self, tmp_path: Path) -> None:
        wav = _make_wav(tmp_path)
        stage = _make_stage(tmp_path)
        textgrid = _fake_textgrid_multi(
            {
                "phones": [_fake_textgrid_entry(0.0, 0.1, "AH")],
            }
        )
        _setup_stage(stage, textgrid=textgrid)
        task = _make_task(wav, text="hello")

        with (
            _patch_mfa_subprocess(stage, side_effect=_mock_mfa_writes_textgrid(wav)),
            pytest.raises(ValueError, match="Refusing to parse phone-level tiers"),
        ):
            stage.process_batch([task])

    def test_process_batch_filters_silence_markers(self, tmp_path: Path) -> None:
        wav = _make_wav(tmp_path)
        stage = _make_stage(tmp_path)
        entries = [
            _fake_textgrid_entry(0.0, 0.1, "sp"),
            _fake_textgrid_entry(0.1, 0.3, "hello"),
            _fake_textgrid_entry(0.3, 0.4, "sil"),
            _fake_textgrid_entry(0.4, 0.6, "world"),
            _fake_textgrid_entry(0.6, 0.7, "<eps>"),
        ]
        _setup_stage(stage, textgrid=_fake_textgrid(entries))
        task = _make_task(wav)

        with _patch_mfa_subprocess(stage, side_effect=_mock_mfa_writes_textgrid(wav)):
            results = stage.process_batch([task])

        ctm_words = [
            line.split()[-1] for line in Path(results[0].data["ctm_filepath"]).read_text().strip().split("\n") if line
        ]
        assert ctm_words == ["hello", "world"]

    def test_process_batch_custom_silence_markers(self, tmp_path: Path) -> None:
        wav = _make_wav(tmp_path)
        stage = _make_stage(tmp_path, silence_markers=("", "PAUSE"))
        entries = [
            _fake_textgrid_entry(0.0, 0.2, "PAUSE"),
            _fake_textgrid_entry(0.2, 0.5, "sp"),
            _fake_textgrid_entry(0.5, 0.8, "hello"),
        ]
        _setup_stage(stage, textgrid=_fake_textgrid(entries))
        task = _make_task(wav, text="hello")

        with _patch_mfa_subprocess(stage, side_effect=_mock_mfa_writes_textgrid(wav)):
            results = stage.process_batch([task])

        ctm_words = [
            line.split()[-1] for line in Path(results[0].data["ctm_filepath"]).read_text().strip().split("\n") if line
        ]
        assert "PAUSE" not in ctm_words
        assert "sp" in ctm_words
        assert "hello" in ctm_words

    def test_custom_text_key(self, tmp_path: Path) -> None:
        wav = _make_wav(tmp_path)
        stage = _make_stage(tmp_path, text_key="utterance")
        _setup_stage(stage, textgrid=_fake_textgrid([_fake_textgrid_entry(0.0, 1.0, "hello")]))
        task = _make_task(wav, text="hello", text_key="utterance")

        _, data_keys = stage.inputs()
        assert "utterance" in data_keys

        with _patch_mfa_subprocess(stage, side_effect=_mock_mfa_writes_textgrid(wav)):
            results = stage.process_batch([task])

        assert len(results) == 1
        assert "textgrid_filepath" in results[0].data

    def test_mfa_command_construction(self, tmp_path: Path) -> None:
        wav = _make_wav(tmp_path)
        stage = _make_stage(
            tmp_path,
            mfa_command="conda run -n mfa mfa",
            beam=200,
            retry_beam=800,
            single_speaker=False,
            clean=False,
            use_mp=False,
            output_format="short_textgrid",
        )
        _setup_stage(stage, textgrid=_fake_textgrid([_fake_textgrid_entry(0.0, 1.0, "test")]))
        captured_cmd: list[str] = []

        def capture_run(cmd: list[str], *_args: object, **_kwargs: object) -> subprocess.CompletedProcess:
            captured_cmd.extend(cmd)
            tg_dir = _align_textgrid_output_dir(cmd)
            (tg_dir / f"{wav.stem}.TextGrid").write_text("fake")
            return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

        task = _make_task(wav, text="test")
        with _patch_mfa_subprocess(stage, side_effect=capture_run):
            stage.process_batch([task])

        assert "align" in captured_cmd
        assert "--beam" in captured_cmd
        assert "200" in captured_cmd
        assert "--retry_beam" in captured_cmd
        assert "800" in captured_cmd
        assert "--output_format" in captured_cmd
        assert "short_textgrid" in captured_cmd
        assert "--single_speaker" not in captured_cmd
        assert "--clean" not in captured_cmd
        assert "--use_mp" not in captured_cmd

    def test_setup_on_node_copies_models(self, tmp_path: Path) -> None:
        shared_root = tmp_path / "shared_mfa"
        (shared_root / "pretrained_models").mkdir(parents=True)
        (shared_root / "pretrained_models" / "model.bin").write_bytes(b"data")
        (shared_root / "extracted_models").mkdir(parents=True)
        (shared_root / "extracted_models" / "ext.bin").write_bytes(b"data")

        stage = _make_stage(
            tmp_path,
            mfa_root_dir=str(shared_root),
            local_mfa_base_dir=str(tmp_path / "local"),
            copy_models_to_local=True,
        )
        _populate_models(shared_root)
        stage.setup_on_node()

        local_root = Path(stage._mfa_root)
        assert local_root.exists()
        assert (local_root / "pretrained_models" / "model.bin").exists()
        assert (local_root / "extracted_models" / "ext.bin").exists()

    def test_setup_on_node_reuses_existing_local_root(self, tmp_path: Path) -> None:
        local_base = tmp_path / "local"
        stage = _make_stage(
            tmp_path,
            local_mfa_base_dir=str(local_base),
            copy_models_to_local=True,
        )
        _populate_models(Path(stage._effective_mfa_root))
        stage.setup_on_node()
        cache_dir = stage._local_cache_dir()

        with patch(f"{MODULE}.shutil.copytree") as copytree_mock:
            stage.setup_on_node()

        copytree_mock.assert_not_called()
        assert stage._mfa_root == str(cache_dir)

    def test_setup_on_node_rebuilds_interrupted_copy(self, tmp_path: Path) -> None:
        """A cache dir left behind by an interrupted copy (no marker) must be rebuilt, not reused."""
        shared_root = tmp_path / "shared_mfa"
        (shared_root / "pretrained_models").mkdir(parents=True)
        (shared_root / "pretrained_models" / "model.bin").write_bytes(b"real-data")
        _populate_models(shared_root)

        stage = _make_stage(
            tmp_path,
            mfa_root_dir=str(shared_root),
            local_mfa_base_dir=str(tmp_path / "local"),
            copy_models_to_local=True,
        )
        cache_dir = stage._local_cache_dir()
        # Simulate a crash mid-copy: the directory exists (from a previous run)
        # but is empty -- no completeness marker was ever written.
        cache_dir.mkdir(parents=True)

        stage.setup_on_node()

        local_root = Path(stage._mfa_root)
        assert local_root == cache_dir
        assert (local_root / "pretrained_models" / "model.bin").read_bytes() == b"real-data"
        marker = json.loads((local_root / _MFA_CACHE_MARKER_NAME).read_text())
        assert marker["complete"] is True

    def test_setup_on_node_sequential_different_roots_do_not_collide(self, tmp_path: Path) -> None:
        """Two sources on the same host/local base must never share a cache namespace."""
        local_base = tmp_path / "local"

        source_a = tmp_path / "mfa_root_a"
        (source_a / "pretrained_models").mkdir(parents=True)
        (source_a / "pretrained_models" / "a.model").write_bytes(b"model-a")
        _populate_models(source_a)

        source_b = tmp_path / "mfa_root_b"
        (source_b / "pretrained_models").mkdir(parents=True)
        (source_b / "pretrained_models" / "b.model").write_bytes(b"model-b")
        _populate_models(source_b)

        stage_a = _make_stage(
            tmp_path,
            mfa_root_dir=str(source_a),
            local_mfa_base_dir=str(local_base),
            copy_models_to_local=True,
        )
        stage_a.setup_on_node()
        cache_a = Path(stage_a._mfa_root)
        assert (cache_a / "pretrained_models" / "a.model").exists()

        stage_b = _make_stage(
            tmp_path,
            mfa_root_dir=str(source_b),
            local_mfa_base_dir=str(local_base),
            copy_models_to_local=True,
        )
        stage_b.setup_on_node()
        cache_b = Path(stage_b._mfa_root)

        # Distinct caches: source B never lands in / corrupts source A's cache.
        assert cache_a != cache_b
        assert (cache_b / "pretrained_models" / "b.model").exists()
        assert not (cache_b / "pretrained_models" / "a.model").exists()
        assert (cache_a / "pretrained_models" / "a.model").read_bytes() == b"model-a"
        assert not (cache_a / "pretrained_models" / "b.model").exists()

    def test_cache_digest_differs_by_model_identity_not_just_source(self, tmp_path: Path) -> None:
        """Same source, different requested model -- must not share a cache namespace."""
        stage_arpa = _make_stage(tmp_path, acoustic_model="english_us_arpa", dictionary="english_us_arpa")
        stage_mfa = _make_stage(tmp_path, acoustic_model="english_mfa", dictionary="english_mfa")
        assert stage_arpa._local_cache_dir() != stage_mfa._local_cache_dir()

    def test_missing_models_never_publish_a_complete_cache(self, tmp_path: Path) -> None:
        stage = _make_stage(tmp_path, copy_models_to_local=True, local_mfa_base_dir=str(tmp_path / "local"))
        with pytest.raises(FileNotFoundError, match="model"):
            stage.setup_on_node()
        assert not list((tmp_path / "local").rglob(_MFA_CACHE_MARKER_NAME))
        _populate_models(Path(stage._effective_mfa_root))
        stage.setup_on_node()
        assert stage._cache_is_valid(Path(stage._mfa_root))

    def test_model_updates_get_a_fresh_cache(self, tmp_path: Path) -> None:
        stage = _make_stage(tmp_path, copy_models_to_local=True, local_mfa_base_dir=str(tmp_path / "local"))
        source = Path(stage._effective_mfa_root)
        _populate_models(source)
        stage.setup_on_node()
        old_cache = Path(stage._mfa_root)
        relative = Path("pretrained_models/acoustic/english_us_arpa.zip")
        (source / relative).write_bytes(b"updated-model-data")
        stage.setup_on_node()
        assert Path(stage._mfa_root) != old_cache
        assert (Path(stage._mfa_root) / relative).read_bytes() == b"updated-model-data"
        assert (old_cache / relative).read_bytes() == b"model-data"

    @pytest.mark.parametrize("relative", ["acoustic/english_us_arpa.zip", "g2p/english_us_arpa.zip"])
    def test_deleted_cached_model_is_rebuilt(self, tmp_path: Path, relative: str) -> None:
        stage = _make_stage(tmp_path, copy_models_to_local=True, local_mfa_base_dir=str(tmp_path / "local"))
        _populate_models(Path(stage._effective_mfa_root))
        stage.setup_on_node()
        model = Path(stage._mfa_root) / "pretrained_models" / relative
        model.unlink()
        stage.setup_on_node()
        assert model.read_bytes() == b"model-data"

    def test_optional_missing_g2p_does_not_block_model_copy(self, tmp_path: Path) -> None:
        stage = _make_stage(tmp_path, copy_models_to_local=True, local_mfa_base_dir=str(tmp_path / "local"))
        source = Path(stage._effective_mfa_root)
        _populate_models(source)
        (source / "pretrained_models/g2p/english_us_arpa.zip").unlink()
        stage.setup_on_node()
        assert stage._cache_is_valid(Path(stage._mfa_root))

    def test_source_change_during_copy_is_not_published(self, tmp_path: Path) -> None:
        stage = _make_stage(tmp_path, copy_models_to_local=True, local_mfa_base_dir=str(tmp_path / "local"))
        source = Path(stage._effective_mfa_root)
        _populate_models(source)
        copytree = shutil.copytree

        def copy_and_update(src: Path, dst: Path, *args: object, **kwargs: object) -> Path:
            result = copytree(src, dst, *args, **kwargs)
            (source / "pretrained_models/acoustic/english_us_arpa.zip").write_bytes(b"changed-source")
            return result

        with (
            patch(f"{MODULE}.shutil.copytree", side_effect=copy_and_update),
            pytest.raises(RuntimeError, match="source changed"),
        ):
            stage.setup_on_node()
        assert not list((tmp_path / "local").rglob(_MFA_CACHE_MARKER_NAME))
        stage.setup_on_node()
        assert stage._cache_is_valid(Path(stage._mfa_root))

    @pytest.mark.parametrize("copy_models_to_local", [False, True])
    def test_shared_mfa_root_does_not_delete_command_history(self, tmp_path: Path, copy_models_to_local: bool) -> None:
        shared_root = tmp_path / "shared_mfa"
        shared_root.mkdir()
        history = shared_root / "command_history.yaml"
        history.write_text("history: []\n")

        stage = _make_stage(
            tmp_path,
            mfa_root_dir=str(shared_root),
            copy_models_to_local=copy_models_to_local,
            local_mfa_base_dir=str(tmp_path / "local"),
        )
        stage.setup()
        assert stage._is_node_local_mfa_root() is False

        corpus = tmp_path / "corpus"
        corpus.mkdir()
        tg_out = tmp_path / "tg_out"
        tg_out.mkdir()

        with _patch_mfa_subprocess(
            stage,
            return_value=subprocess.CompletedProcess([], 0, "", ""),
        ):
            stage._run_mfa_align(corpus, tg_out)

        assert history.exists()
        assert history.read_text() == "history: []\n"

    @pytest.mark.parametrize("num_jobs", [0, -1, 1.5, True])
    def test_num_jobs_must_be_positive(self, tmp_path: Path, num_jobs: object) -> None:
        with pytest.raises(ValueError, match="num_jobs must be positive"):
            _make_stage(tmp_path, num_jobs=num_jobs)

    @pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
    def test_align_timeout_seconds_must_be_positive(self, tmp_path: Path, timeout: float) -> None:
        with pytest.raises(ValueError, match="align_timeout_seconds must be positive"):
            _make_stage(tmp_path, align_timeout_seconds=timeout)

    def test_resources_default_to_num_jobs_cpus(self, tmp_path: Path) -> None:
        """Ray/Xenna must reserve CPUs proportional to the -j jobs MFA forks."""
        stage = _make_stage(tmp_path, num_jobs=16)
        assert stage.resources.cpus == 16.0

        default_stage = _make_stage(tmp_path)
        assert default_stage.resources.cpus == 1.0

    def test_resources_explicit_override_is_preserved(self, tmp_path: Path) -> None:
        stage = _make_stage(tmp_path, num_jobs=16, resources=Resources(cpus=2.0))
        assert stage.resources.cpus == 2.0

    def test_run_mfa_subprocess_success(self, tmp_path: Path) -> None:
        stage = _make_stage(tmp_path)
        result = stage._run_mfa_subprocess(["echo", "hello"], {**os.environ})
        assert result.returncode == 0
        assert "hello" in result.stdout

    def test_run_mfa_subprocess_timeout_kills_process_group(self, tmp_path: Path) -> None:
        """On timeout, the whole process group is killed and a bounded TimeoutError raised."""
        stage = _make_stage(tmp_path, align_timeout_seconds=5)

        fake_process = MagicMock()
        fake_process.pid = 4321
        fake_process.communicate.side_effect = [
            subprocess.TimeoutExpired(cmd=["mfa"], timeout=5),
            ("stuck stdout", "stuck stderr"),
        ]

        with (
            patch(f"{MODULE}.subprocess.Popen", return_value=fake_process) as popen_mock,
            patch(f"{MODULE}.os.getpgid", return_value=4321) as getpgid_mock,
            patch(f"{MODULE}.os.killpg") as killpg_mock,
            pytest.raises(TimeoutError, match="timed out after 5s"),
        ):
            stage._run_mfa_subprocess(["mfa", "align"], {})

        assert popen_mock.call_args.kwargs["start_new_session"] is True
        getpgid_mock.assert_not_called()
        killpg_mock.assert_called_once_with(4321, signal.SIGKILL)

    def test_run_mfa_subprocess_timeout_diagnostic_is_bounded(self, tmp_path: Path) -> None:
        """The raised diagnostic must not balloon with unbounded subprocess output."""
        stage = _make_stage(tmp_path, align_timeout_seconds=5)

        fake_process = MagicMock()
        fake_process.pid = 1234
        fake_process.communicate.side_effect = [
            subprocess.TimeoutExpired(cmd=["mfa"], timeout=5),
            ("x" * 10_000, "y" * 10_000),
        ]

        with (
            patch(f"{MODULE}.subprocess.Popen", return_value=fake_process),
            patch(f"{MODULE}.os.getpgid", return_value=1234),
            patch(f"{MODULE}.os.killpg"),
            pytest.raises(TimeoutError) as exc_info,
        ):
            stage._run_mfa_subprocess(["mfa", "align"], {})

        assert len(str(exc_info.value)) < 5_000

    def test_timeout_after_parent_exit_kills_children_with_open_pipes(self, tmp_path: Path) -> None:
        stage = _make_stage(tmp_path, align_timeout_seconds=0.3)
        script = "import os, time\nif os.fork():\n    os._exit(0)\ntime.sleep(30)\n"
        start = time.monotonic()
        with pytest.raises(TimeoutError, match="timed out"):
            stage._run_mfa_subprocess([sys.executable, "-c", script], dict(os.environ))
        assert time.monotonic() - start < 3

    def test_timeout_final_output_drain_remains_bounded(self, tmp_path: Path) -> None:
        stage = _make_stage(tmp_path, align_timeout_seconds=0.1)
        process = MagicMock(pid=4321)
        process.communicate.side_effect = subprocess.TimeoutExpired(["mfa"], 0.1, output=b"partial stdout")
        with (
            patch(f"{MODULE}.subprocess.Popen", return_value=process),
            patch(f"{MODULE}.os.killpg"),
            pytest.raises(TimeoutError, match="partial stdout"),
        ):
            stage._run_mfa_subprocess(["mfa"], {})
        assert all(call.kwargs.get("timeout") is not None for call in process.communicate.call_args_list)
        process.stdout.close.assert_called_once()
        process.stderr.close.assert_called_once()
