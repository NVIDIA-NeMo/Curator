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

import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf
from datasets import Audio, Features

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarking" / "data_prep"))

from prepare_audio_granary_data import longest_rows, stage_dataset


def _parquet(path: Path, seconds: list[float]) -> str:
    clips = []
    for s in seconds:
        buffer = io.BytesIO()
        sf.write(buffer, np.zeros(int(s * 16000), dtype=np.int16), 16000, format="WAV")
        clips.append({"bytes": buffer.getvalue(), "path": None})
    # Written with pyarrow: Dataset.from_dict would load torchcodec, which needs the FFmpeg libraries.
    schema = Features({"audio": Audio(decode=False)}).arrow_schema
    pq.write_table(pa.Table.from_pydict({"audio": clips}, schema=schema), path)
    return str(path)


def test_longest_rows_take_the_longest_until_the_share_is_reached() -> None:
    assert longest_rows([3.0, 10.0, 5.0, 10.0], 12.0) == [1, 3]
    assert longest_rows([3.0, 10.0], 0.0) == []


def test_each_source_supplies_an_equal_share_of_its_longest_recordings(tmp_path: Path) -> None:
    sources = [_parquet(tmp_path / "a.parquet", [1.0, 3.0, 2.0]), _parquet(tmp_path / "b.parquet", [2.0, 0.5])]
    output = tmp_path / "staged"
    stage_dataset(output, 4 / 3600, sources, cache_dir=str(tmp_path / "cache"))
    rows = [json.loads(line) for line in (output / "manifest.jsonl").read_text().splitlines()]
    assert [(row["audio_item_id"][-8:], row["duration"]) for row in rows] == [("-0000001", 3.0), ("-0000000", 2.0)]
    assert [sf.info(row["audio_filepath"]).duration for row in rows] == [3.0, 2.0]
    assert all(row["audio_filepath"].endswith(".wav") for row in rows)
    with pytest.raises(RuntimeError, match="hours requested"):
        stage_dataset(output, 6 / 3600, sources, cache_dir=str(tmp_path / "cache"))
    with pytest.raises(RuntimeError, match="staged from"):
        stage_dataset(output, 3 / 3600, sources[:1], cache_dir=str(tmp_path / "cache"))
    stage_dataset(output, 4 / 3600, sources[::-1], cache_dir=str(tmp_path / "cache"))  # same sources: reused


def test_a_source_short_of_its_share_writes_no_manifest(tmp_path: Path) -> None:
    source = _parquet(tmp_path / "a.parquet", [1.0])
    with pytest.raises(RuntimeError, match="hours needed"):
        stage_dataset(tmp_path / "staged", 2 / 3600, [source], cache_dir=str(tmp_path / "cache"))
    assert not (tmp_path / "staged" / "manifest.jsonl").exists()


def test_sources_with_the_same_path_inside_their_repositories_are_rejected(tmp_path: Path) -> None:
    source = _parquet(tmp_path / "a.parquet", [1.0])
    with pytest.raises(ValueError, match="must differ"):
        stage_dataset(tmp_path / "staged", 1 / 3600, [source, source], cache_dir=str(tmp_path / "cache"))
    assert not (tmp_path / "staged" / "manifest.jsonl").exists()


def test_tar_gz_sources_are_unpacked_and_only_the_chosen_files_kept(tmp_path: Path) -> None:
    archive = tmp_path / "a.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name, seconds in (("x.wav", 1.0), ("y.wav", 3.0)):
            sf.write(tmp_path / name, np.zeros(int(seconds * 16000), dtype=np.int16), 16000)
            tar.add(tmp_path / name, arcname=f"audio/{name}")
    output = tmp_path / "staged"
    # A pattern without "*", as the README's "0000000[0-3].tar.gz" sources are.
    stage_dataset(output, 3 / 3600, [str(tmp_path / "[a].tar.gz")], cache_dir=str(tmp_path / "cache"))
    rows = [json.loads(line) for line in (output / "manifest.jsonl").read_text().splitlines()]
    assert [row["duration"] for row in rows] == [3.0]
    assert sf.info(rows[0]["audio_filepath"]).duration == 3.0
    assert sorted(path.name for path in output.iterdir()) == ["audio", "manifest.jsonl", "sources.json"]
