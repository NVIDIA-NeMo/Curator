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

import json
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable


import fsspec
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nemo_curator.utils.split_large_files import (
    _split_table,
    main,
    parse_args,
    split_jsonl_file_by_size,
    split_parquet_file_by_size,
)


@pytest.fixture
def parquet_file_factory(tmp_path: pathlib.Path):
    def _(num_row_groups: int = 1) -> pathlib.Path:
        # This generates an in-memory pyarrow.Table of 18.5 MB
        # I.e. `t.nbytes / 1e6 == 18.5`
        num_rows = 500_000
        rng = np.random.default_rng(seed=2)
        t = pa.Table.from_pydict(
            {
                "id": np.arange(num_rows),
                "value1": rng.random(num_rows),
                "value2": rng.integers(0, 1000, num_rows),
                "category": rng.choice(["A", "B", "C", "D"], num_rows),
                "timestamp": pd.to_datetime("2023-01-01") + pd.to_timedelta(np.arange(num_rows), unit="s"),
            }
        )
        file = tmp_path / "test.parquet"
        pq.write_table(t, file, row_group_size=t.num_rows // num_row_groups)
        assert pq.ParquetFile(file).num_row_groups == num_row_groups
        return file

    return _


def test_default_target_size(parquet_file_factory: Callable, tmp_path: pathlib.Path):
    parquet_file = parquet_file_factory()
    args = parse_args(["--input-path", str(parquet_file), "--output-path", str(tmp_path), "--file-type", "parquet"])
    assert args.target_size_mb == 128


@pytest.mark.parametrize("file_type", ["jsonl", "parquet"])
@pytest.mark.usefixtures("shared_ray_client")
def test_split_same_basename_in_different_directories(tmp_path: pathlib.Path, file_type: str):
    for i in range(2):
        source = tmp_path / f"source{i}" / "train" / f"part.01.{file_type}"
        source.parent.mkdir(parents=True)
        rows = [{"id": 2 * i + j, "text": "x" * 600_000} for j in range(2)]
        if file_type == "parquet":
            pq.write_table(pa.Table.from_pylist(rows), source)
        else:
            source.write_text("".join(json.dumps(row) + "\n" for row in rows))

    output = tmp_path / "out"
    inputs = tmp_path / "source*" / "train" / f"*.{file_type}"
    main(
        ["--input-path", str(inputs), "--output-path", str(output), "--file-type", file_type, "--target-size-mb", "1"]
    )

    shards = list(output.glob(f"part.01_*.{file_type}"))
    if file_type == "parquet":
        ids = [i for shard in shards for i in pq.read_table(shard, columns=["id"])["id"].to_pylist()]
    else:
        ids = [json.loads(line)["id"] for shard in shards for line in shard.read_text().splitlines()]
    assert sorted(ids) == [0, 1, 2, 3]
    assert len(shards) == 4


def test_split_jsonl_independent_calls_keep_stable_shard_names(tmp_path: pathlib.Path):
    fs = fsspec.filesystem("memory")
    root = f"memory://{tmp_path.name}"
    sources = [f"{root}/{folder}/data.jsonl" for folder in ("first", "second")]
    for i, path in enumerate(sources):
        fs.write_text(path, json.dumps({"id": i}) + "\n")

    def split(paths: list[str]) -> dict[str, int]:
        for path in paths:
            split_jsonl_file_by_size._function(path, f"{root}/out", 1)
        return {name: json.loads(fs.read_text(name))["id"] for name in fs.glob(f"{root}/out/*.jsonl")}

    first = split(sources)
    assert sorted(first.values()) == [0, 1]
    assert split(sources[::-1]) == first


def test_split_jsonl_long_names_and_local_file_uris(tmp_path: pathlib.Path):
    output = tmp_path / "out"
    output.mkdir()
    for i in range(2):
        source = tmp_path / f"{'数据' * 40}{i}.jsonl"
        source.write_text(json.dumps({"id": i}) + "\n")
        split_jsonl_file_by_size._function(str(source), str(output), 1)
        split_jsonl_file_by_size._function(f"file://{source}", str(output), 1)

    assert sorted(json.loads(f.read_text())["id"] for f in output.glob("*.jsonl")) == [0, 1]


@pytest.mark.parametrize("file_type", ["jsonl", "parquet"])
@pytest.mark.usefixtures("shared_ray_client")
def test_split_non_utf8_local_paths(tmp_path: pathlib.Path, file_type: str):
    for i, raw in enumerate((b"\xfe", b"\xff")):
        name = os.fsdecode(raw)
        for folder, stem, record_id in ((name, "train", i), ("data", name, i + 2)):
            source = tmp_path / "input" / folder / f"{stem}.{file_type}"
            source.parent.mkdir(parents=True, exist_ok=True)
            if file_type == "parquet":
                with source.open("wb") as stream:
                    pq.write_table(pa.table({"id": [record_id]}), stream)
            else:
                source.write_text(json.dumps({"id": record_id}) + "\n")

    output = tmp_path / "out"
    inputs = tmp_path / "input" / "*" / f"*.{file_type}"
    main(["--input-path", str(inputs), "--output-path", str(output), "--file-type", file_type])

    if file_type == "parquet":
        ids = pq.read_table(output)["id"].to_pylist()
    else:
        ids = [json.loads(shard.read_text())["id"] for shard in output.glob("*.jsonl")]
    assert sorted(ids) == [0, 1, 2, 3]


@pytest.mark.parametrize("num_row_groups", [1, 2, 5, 20])
def test_split_parquet_file_by_size(parquet_file_factory: Callable, tmp_path: pathlib.Path, num_row_groups: int):
    parquet_file = parquet_file_factory(num_row_groups=num_row_groups)
    size_original_mb = pq.read_table(parquet_file).nbytes / (1024 * 1024)
    target_size_mb = size_original_mb / 3
    output_path = tmp_path / "out"
    output_path.mkdir(exist_ok=True)
    split_parquet_file_by_size._function(
        input_file=str(parquet_file), output_path=str(output_path), target_size_mb=target_size_mb
    )

    expected = pd.read_parquet(parquet_file)
    result = pd.read_parquet(output_path)

    # Ensure the original and split data is the same
    pd.testing.assert_frame_equal(expected, result)

    # Check that split data files have expected sizes
    files = sorted(output_path.rglob("*"))
    sizes_mb = [pq.read_table(f).nbytes / (1024 * 1024) for f in files]
    # Below the target size
    assert all(s_mb < target_size_mb for s_mb in sizes_mb), (sizes_mb, files)
    # More than half the target (ignoring the last file, which can sometimes be small)
    assert all(s_mb > target_size_mb / 2 for s_mb in sizes_mb[:-1]), (sizes_mb, files)


def test_split_jsonl_file_by_size(tmp_path: pathlib.Path):
    jsonl_file = tmp_path / "data.jsonl"
    payload = b"".join((json.dumps({"id": i, "text": "x" * 64}) + "\n").encode("utf-8") for i in range(8000))
    jsonl_file.write_bytes(payload)

    size_original_mb = len(payload) / (1024 * 1024)
    target_size_mb = max(size_original_mb / 4, 1e-6)
    output_path = tmp_path / "out"
    output_path.mkdir(exist_ok=True)
    split_jsonl_file_by_size._function(
        input_file=str(jsonl_file), output_path=str(output_path), target_size_mb=target_size_mb
    )

    files = sorted(output_path.glob("data_*.jsonl"))
    assert len(files) >= 2
    roundtrip = b"".join(f.read_bytes() for f in files)
    assert roundtrip == payload

    sizes_mb = [f.stat().st_size / (1024 * 1024) for f in files]
    assert all(s_mb < target_size_mb for s_mb in sizes_mb), (sizes_mb, files)
    assert all(s_mb > target_size_mb / 2 for s_mb in sizes_mb[:-1]), (sizes_mb, files)


def test_split_table_single_row_larger_than_target():
    """A single row that exceeds the target size cannot be bisected any
    further and must be returned as its own chunk instead of recursing
    forever (RecursionError)."""
    big_text = "x" * (3 * 1024 * 1024)  # 3 MB single row
    t = pa.Table.from_pydict({"id": [1], "text": [big_text]})

    chunks = _split_table(t, target_size=1024 * 1024)

    assert [c.num_rows for c in chunks] == [1]


def test_split_parquet_file_by_size_with_row_larger_than_target(tmp_path: pathlib.Path):
    """Splitting a parquet file whose row group contains a row larger than
    the target size must not crash with a RecursionError; the oversized row
    is written as its own shard."""
    texts = ["small", "x" * (3 * 1024 * 1024), "small"]  # 3 MB middle row
    t = pa.Table.from_pydict({"id": np.arange(len(texts)), "text": texts})
    parquet_file = tmp_path / "big_row.parquet"
    pq.write_table(t, parquet_file)  # single row group containing all rows

    output_path = tmp_path / "out"
    output_path.mkdir(exist_ok=True)
    split_parquet_file_by_size._function(input_file=str(parquet_file), output_path=str(output_path), target_size_mb=1)

    expected = pd.read_parquet(parquet_file)
    result = pd.read_parquet(output_path)
    # Ensure the original and split data is the same
    pd.testing.assert_frame_equal(expected, result)
