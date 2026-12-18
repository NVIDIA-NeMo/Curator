# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import io
import json
import random
import struct
import tarfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from nemo_curator.stages.audio.segmentation.nonspeech import crop_windows
from tutorials.audio.verified_nonspeech.export import export
from tutorials.audio.verified_nonspeech.index_shards import index_shards


def evidence(
    a: int, b: int, *, source: str = "a", shard: str = "source.tar", member: dict | None = None
) -> list[dict]:
    ref = member or {
        "shard": shard,
        "member": "audio #1.wav",
        "start_byte": 512,
        "end_byte": 2048,
        "num_frames": 100,
        "sample_rate": 10,
        "channels": 2,
    }
    return [
        {
            "audio_member": ref,
            "verification_window": {
                "source": source * 64,
                "policy": "d" * 64,
                "crops": [[a, b, v]],
                "left": left,
                "right": right,
                "channel": ch,
            },
            "asr_first": "",
            "asr_second": "",
            "crop_vad": [[]],
            "crop_diar": [[]],
        }
        for v, left, right in crop_windows(a, b, ref["sample_rate"], 30, 25, recording_frames=ref["num_frames"])
        for ch in range(ref["channels"])
    ]


def write(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_global_balance_and_source_coordinates_roundtrip(tmp_path: Path) -> None:
    records = evidence(1, 11) + evidence(20, 60) + evidence(4, 14, source="b")
    manifest = write(tmp_path / "evidence.jsonl", records)
    result = export([manifest], tmp_path / "one", minimum=0.5, maximum=8, bins=2)
    assert result["cuts"] == 2
    assert result["count_per_bin"] == 1
    cuts = [json.loads(r) for r in (tmp_path / "one/cuts.jsonl").read_text().splitlines()]
    for cut in cuts:
        assert cut["start"] == cut["custom"]["native_start_frame"] / 10
        assert cut["supervisions"][0]["start"] == 0
        assert cut["supervisions"][0]["text"] == ""
        assert "audio%20%231.wav" in cut["recording"]["sources"][0]["source"]
    offsets = struct.unpack("<3Q", (tmp_path / "one/cuts.jsonl.idx").read_bytes())
    assert offsets[-1] == (tmp_path / "one/cuts.jsonl").stat().st_size
    random.Random(12).shuffle(records)  # noqa: S311
    again = export([write(manifest, records), manifest], tmp_path / "two", minimum=0.5, maximum=8, bins=2)
    assert again.pop("physical_window_rows_read") == 2 * result.pop("physical_window_rows_read")
    assert result == again


@pytest.mark.parametrize("fault", ["speech", "skip", "missing", "acoustic", "missing_acoustic", "bad_acoustic"])
def test_any_failed_or_missing_window_prevents_publication(tmp_path: Path, fault: str) -> None:
    rows = evidence(0, 10)
    if fault == "speech":
        rows[-1]["asr_second"] = "話"
    elif fault == "skip":
        rows[-1]["first_skip"] = "audio_load_error"
    elif fault == "missing":
        rows.pop()
    elif fault == "acoustic":
        rows[-1]["crop_diar"] = [[[0, 2]]]
    elif fault == "missing_acoustic":
        del rows[-1]["crop_vad"]
    else:
        rows[-1]["crop_vad"] = [None]
    with pytest.raises(ValueError, match="Insufficient balanced coverage"):
        export([write(tmp_path / "in", rows)], tmp_path / "release", minimum=0.5, maximum=8, bins=1)
    assert not (tmp_path / "release").exists()


def test_contradictory_overlapping_alias_vetoes_and_insufficient_hours(tmp_path: Path) -> None:
    rows = evidence(0, 20) + evidence(15, 50, shard="alias.tar")
    rows[-1]["asr_first"] = "2"
    with pytest.raises(ValueError, match="Insufficient balanced coverage"):
        export([write(tmp_path / "in", rows)], tmp_path / "release", minimum=0.5, maximum=8, bins=1)
    with pytest.raises(ValueError, match="Insufficient balanced coverage"):
        export(
            [write(tmp_path / "in", evidence(0, 20))],
            tmp_path / "release",
            minimum=0.5,
            maximum=8,
            bins=1,
            target_hours=100,
        )


def test_policy_mismatch_prevents_join(tmp_path: Path) -> None:
    rows = evidence(0, 20)
    rows[-1]["verification_window"]["policy"] = "e" * 64
    with pytest.raises(ValueError, match="different verification policies"):
        export([write(tmp_path / "in", rows)], tmp_path / "release", bins=1)


def test_verified_policy_requires_independent_pinned_models() -> None:
    from omegaconf import OmegaConf

    from tutorials.audio.verified_nonspeech.run import _check_checkpoints

    stages = [
        {"model_id": name, "pred_text_key": output, "skip_me_key": skip, "adapter_kwargs": {"revision": "a" * 40}}
        for name, output, skip in (("test/one", "asr_first", "first_skip"), ("test/two", "asr_second", "second_skip"))
    ]
    config = OmegaConf.create({"stages": stages})
    _check_checkpoints(config)
    config.stages[1].model_id = "test/one"
    with pytest.raises(ValueError, match="two distinct"):
        _check_checkpoints(config)
    config.stages[1].model_id = "test/two"
    config.stages[1].adapter_kwargs.revision = "main"
    with pytest.raises(ValueError, match="immutable"):
        _check_checkpoints(config)
    config.stages[1].adapter_kwargs.revision = "a" * 40
    config.stages[1].unsupported_language_marks_skip = False
    with pytest.raises(ValueError, match="skip field"):
        _check_checkpoints(config)
    config.stages[1].unsupported_language_marks_skip = True
    config.stages[1].skip_me_key = "first_skip"
    with pytest.raises(ValueError, match="skip field"):
        _check_checkpoints(config)


def test_lhotse_decodes_indexed_pax_member_at_native_offset(tmp_path: Path) -> None:
    pytest.importorskip("lhotse.shar.lazy_pointer", reason="requires the recipe's shar_ptr-capable Lhotse reader")
    from lhotse import CutSet

    sample_rate = 16000
    left = (np.arange(2 * sample_rate, dtype=np.int32) % 8192 - 4096).astype(np.int16)
    audio = io.BytesIO()
    sf.write(audio, np.column_stack([left, -left]), sample_rate, format="WAV", subtype="PCM_16")
    member = tarfile.TarInfo("folder/" * 20 + "stereo #1.wav")
    member.size = audio.tell()
    audio.seek(0)
    shard = tmp_path / "stereo.tar"
    with tarfile.open(shard, "w", format=tarfile.PAX_FORMAT) as tar:
        tar.addfile(tarfile.TarInfo("prefix.json"))
        tar.addfile(member, audio)
    index = tmp_path / "sources.jsonl"
    assert index_shards([str(shard)], index) == 1
    ref = json.loads(index.read_text())["audio_member"]
    with tarfile.open(shard) as tar:
        assert tar.getmember(member.name).offset_data - ref["start_byte"] > tarfile.BLOCKSIZE

    start, end = 4123, 21147
    release = tmp_path / "release"
    export([write(tmp_path / "windows.jsonl", evidence(start, end, member=ref))], release, bins=1)
    (cut,) = CutSet.from_file(release / "cuts.jsonl")
    np.testing.assert_array_equal(cut.load_audio(), left[None, start:end].astype(np.float32) / 32768)


@pytest.mark.parametrize(
    "preset",
    [
        "parakeet",
        "parakeet_v2",
        "nemotron_transcribe",
        "fourier",
        "cohere",
        "cohere_nano",
        "oruk",
        "musci",
        "sov",
        "ishiki",
        "granite_ctc",
    ],
)
def test_recipe_composes_independent_asr_presets(preset: str) -> None:
    from hydra import compose, initialize_config_dir
    from hydra.utils import get_class

    from tutorials.audio.verified_nonspeech import run

    with initialize_config_dir(config_dir=str(Path(run.__file__).parent), version_base=None):
        cfg = compose(config_name="pipeline", overrides=[f"asr@first_asr={preset}", "asr@second_asr=canary"])
        run._check_checkpoints(cfg)
        for stage, model in zip(cfg.stages[-3:-1], (cfg.first_asr, cfg.second_asr), strict=True):
            adapter = get_class(stage.adapter_target)(stage.model_id, **stage.adapter_kwargs)
            assert adapter.model_id == model.model_id
            assert stage.adapter_target == model.adapter_target
            assert adapter.revision == model.adapter_kwargs.revision


@pytest.mark.parametrize(("slot", "index", "other_index"), [("first_asr", 7, 8), ("second_asr", 8, 7)])
def test_transcribe_slot_can_fill_vllm_capacity(slot: str, index: int, other_index: int) -> None:
    from hydra import compose, initialize_config_dir

    from tutorials.audio.verified_nonspeech import run

    with initialize_config_dir(config_dir=str(Path(run.__file__).parent), version_base=None):
        cfg = compose(config_name="pipeline", overrides=[f"asr@{slot}=nemotron_transcribe"])
        stage = cfg.stages[index]
        assert stage.batch_size == stage.adapter_kwargs.engine_kwargs.max_num_seqs
        assert stage.max_audio_sec_per_actor >= stage.batch_size * stage.max_inference_duration_s
        other = cfg.stages[other_index]
        assert other.batch_size == 32
        assert other.max_audio_sec_per_actor == 480


def test_export_rejects_unpublished_complete_looking_rows(tmp_path: Path) -> None:
    staged = tmp_path / f"evidence.jsonl.audio-agent-{'0' * 32}-0.tmp"
    write(staged, evidence(0, 10))
    with pytest.raises(ValueError, match="not been published"):
        export([staged], tmp_path / "release", bins=1)
    assert not (tmp_path / "release").exists()
