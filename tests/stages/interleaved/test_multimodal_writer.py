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
import tarfile
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nemo_curator.stages.interleaved.io.reader import InterleavedParquetReader
from nemo_curator.stages.interleaved.io.readers import parquet as parquet_reader
from nemo_curator.stages.interleaved.io.readers.parquet import InterleavedParquetReaderStage
from nemo_curator.stages.interleaved.io.readers.webdataset import InterleavedWebdatasetReaderStage
from nemo_curator.stages.interleaved.io.writers import tabular
from nemo_curator.stages.interleaved.io.writers.tabular import InterleavedParquetWriterStage
from nemo_curator.stages.interleaved.io.writers.webdataset import (
    InterleavedWebdatasetWriterStage,
    _escape_key,
    _ext_from_content_type,
    _is_null,
)
from nemo_curator.stages.interleaved.stages import BaseInterleavedFilterStage
from nemo_curator.tasks import FileGroupTask, InterleavedBatch
from nemo_curator.tasks.interleaved import INTERLEAVED_SCHEMA, RESERVED_COLUMNS
from nemo_curator.utils.parquet_utils import open_parquet_file, read_parquet_with_pyarrow

from .conftest import file_reference_table, make_row


def _read_batch(input_task: FileGroupTask) -> InterleavedBatch:
    batch = InterleavedWebdatasetReaderStage().process(input_task)
    assert isinstance(batch, InterleavedBatch)
    return batch


def test_writer_marks_materialize_error_on_bad_source_path(tmp_path: Path, input_task: FileGroupTask) -> None:
    batch = _read_batch(input_task)
    df = batch.to_pandas().copy()
    image_mask = df["modality"] == "image"
    assert image_mask.any()
    first_image_idx = df[image_mask].index[0]
    df["source_ref"] = df["source_ref"].astype(object)
    df.loc[[first_image_idx], "source_ref"] = [InterleavedBatch.build_source_ref("/definitely/missing/path.tar")]
    df.loc[first_image_idx, "source_member"] = "abc123.tiff"
    bad_batch = InterleavedBatch(
        dataset_name=batch.dataset_name,
        data=df,
        _metadata=batch._metadata,
        _stage_perf=batch._stage_perf,
    )

    writer = InterleavedParquetWriterStage(
        path=str(tmp_path / "out_bad"),
        materialize_on_write=True,
        mode="overwrite",
        on_materialize_error="warn",
    )
    write_task = writer.process(bad_batch)
    written = pd.read_parquet(write_task.data[0])

    target = written.loc[first_image_idx]
    assert pd.isna(target["binary_content"])
    assert isinstance(target["materialize_error"], str)


def test_writer_materializes_uri_without_member(tmp_path: Path) -> None:
    image_bytes = b"raw-image-bytes"
    raw_path = tmp_path / "raw_image.jpg"
    raw_path.write_bytes(image_bytes)

    table = pa.Table.from_pylist(
        [
            {
                "sample_id": "s1",
                "position": 0,
                "modality": "image",
                "content_type": "image/jpeg",
                "text_content": None,
                "binary_content": None,
                "source_ref": InterleavedBatch.build_source_ref(str(raw_path)),
                "materialize_error": None,
            }
        ],
        schema=INTERLEAVED_SCHEMA,
    )
    task = InterleavedBatch(
        dataset_name="mint_test",
        data=table,
        _metadata={"source_files": [str(raw_path)]},
    )

    writer = InterleavedParquetWriterStage(
        path=str(tmp_path / "out_direct"), materialize_on_write=True, mode="overwrite"
    )
    write_task = writer.process(task)
    written = pd.read_parquet(write_task.data[0])
    assert written.loc[0, "binary_content"] == image_bytes
    assert pd.isna(written.loc[0, "materialize_error"])


def test_writer_does_not_persist_dataframe_index(tmp_path: Path) -> None:
    df = pd.DataFrame(
        [
            {
                "sample_id": "s1",
                "position": 0,
                "modality": "text",
                "content_type": "text/plain",
                "text_content": "hello",
                "binary_content": None,
                "source_ref": None,
                "materialize_error": None,
            }
        ]
    )
    df.index = pd.Index([99])
    task = InterleavedBatch(dataset_name="mint_test", data=df)
    writer = InterleavedParquetWriterStage(
        path=str(tmp_path / "out_idx"), materialize_on_write=False, mode="overwrite"
    )
    write_task = writer.process(task)
    written = pd.read_parquet(write_task.data[0])
    assert "__index_level_0__" not in written.columns


def test_parquet_writer_uses_configured_fsspec_filesystem() -> None:
    task = InterleavedBatch(dataset_name="test", data=pa.Table.from_pylist([make_row()], schema=INTERLEAVED_SCHEMA))
    writer = InterleavedParquetWriterStage(
        path="memory://interleaved-writer", materialize_on_write=False, mode="overwrite"
    )

    output = writer.process(task)

    with writer.fs.open(output.data[0], "rb") as fobj:
        assert pq.read_table(fobj).num_rows == 1


def test_interleaved_ordering_preserved_through_filter_and_write(tmp_path: Path) -> None:
    """End-to-end: interleaved text+image rows survive filtering and parquet roundtrip."""

    class _DropSecondImage(BaseInterleavedFilterStage):
        name: str = "drop_second_image"

        def content_keep_mask(self, task: InterleavedBatch, df: pd.DataFrame) -> pd.Series:
            keep = pd.Series(True, index=df.index, dtype=bool)
            image_indices = df.index[df["modality"] == "image"].tolist()
            if len(image_indices) > 1:
                keep.loc[image_indices[1]] = False
            return keep

    def _row(sample_id: str, position: int, modality: str, text: str | None = None) -> dict:
        return {
            "sample_id": sample_id,
            "position": position,
            "modality": modality,
            "content_type": "text/plain" if modality == "text" else "image/png",
            "text_content": text,
            "binary_content": None,
            "source_ref": None,
            "materialize_error": None,
        }

    rows = [
        {
            "sample_id": "s1",
            "position": -1,
            "modality": "metadata",
            "content_type": "application/json",
            "text_content": None,
            "binary_content": None,
            "source_ref": None,
            "materialize_error": None,
        },
        _row("s1", 0, "text", "intro"),
        _row("s1", 1, "image"),
        _row("s1", 2, "text", "middle"),
        _row("s1", 3, "image"),
        _row("s1", 4, "text", "end"),
    ]
    table = pa.Table.from_pylist(rows, schema=INTERLEAVED_SCHEMA)
    task = InterleavedBatch(dataset_name="d", data=table)

    filter_stage = _DropSecondImage(drop_invalid_rows=False)
    filtered_task = filter_stage.process(task)

    out_dir = str(tmp_path / "e2e_out")
    writer = InterleavedParquetWriterStage(path=out_dir, materialize_on_write=False, mode="overwrite")
    write_task = writer.process(filtered_task)
    written = pd.read_parquet(write_task.data[0])

    meta = written[written["modality"] == "metadata"]
    content = written[written["modality"] != "metadata"].sort_values("position")

    assert meta["position"].tolist() == [-1]
    assert content["position"].tolist() == [0, 1, 2, 3]
    assert content["modality"].tolist() == ["text", "image", "text", "text"]
    assert content["text_content"].tolist()[0] == "intro"
    assert content["text_content"].tolist()[2] == "middle"
    assert content["text_content"].tolist()[3] == "end"


def test_writer_write_kwargs_cannot_override_index_false(tmp_path: Path) -> None:
    """User-supplied write_kwargs must not be able to override index=False."""
    df = pd.DataFrame(
        [
            {
                "sample_id": "s1",
                "position": 0,
                "modality": "text",
                "content_type": "text/plain",
                "text_content": "hello",
                "binary_content": None,
                "source_ref": None,
                "materialize_error": None,
            }
        ]
    )
    df.index = pd.Index([42])
    task = InterleavedBatch(dataset_name="test", data=df)
    writer = InterleavedParquetWriterStage(
        path=str(tmp_path / "override_out"),
        materialize_on_write=False,
        mode="overwrite",
        write_kwargs={"index": True},
    )
    write_task = writer.process(task)
    schema = pq.read_schema(write_task.data[0])
    assert "__index_level_0__" not in schema.names, "index=True in write_kwargs must not leak index into parquet"


def _build_tar(tar_path: Path, sample_id: str, payload: dict, image_bytes: bytes = b"fake-img") -> str:
    with tarfile.open(tar_path, "w") as tf:
        json_blob = json.dumps(payload).encode("utf-8")
        json_info = tarfile.TarInfo(name=f"{sample_id}.json")
        json_info.size = len(json_blob)
        tf.addfile(json_info, BytesIO(json_blob))

        img_info = tarfile.TarInfo(name=f"{sample_id}.tiff")
        img_info.size = len(image_bytes)
        tf.addfile(img_info, BytesIO(image_bytes))
    return str(tar_path)


def test_heterogeneous_passthrough_fields_combine_as_nullable(tmp_path: Path) -> None:
    """Two shards with different extra fields produce parquet files that combine
    into a unified schema where missing passthrough columns are null."""
    shard_a = _build_tar(
        tmp_path / "shard_a.tar",
        sample_id="doc_a",
        payload={
            "pdf_name": "a.pdf",
            "url": "https://example.com/a",
            "texts": ["hello"],
            "images": [None],
            "score": 0.95,
        },
    )
    shard_b = _build_tar(
        tmp_path / "shard_b.tar",
        sample_id="doc_b",
        payload={
            "pdf_name": "b.pdf",
            "url": "https://example.com/b",
            "texts": ["world"],
            "images": [None],
            "language": "en",
        },
    )

    reader = InterleavedWebdatasetReaderStage()
    batch_a = reader.process(FileGroupTask(dataset_name="d", data=[shard_a]))
    batch_b = reader.process(FileGroupTask(dataset_name="d", data=[shard_b]))
    assert isinstance(batch_a, InterleavedBatch)
    assert isinstance(batch_b, InterleavedBatch)

    out_dir = tmp_path / "combined_out"
    writer = InterleavedParquetWriterStage(
        path=str(out_dir),
        materialize_on_write=False,
        mode="overwrite",
    )
    writer.process(batch_a)
    writer.process(batch_b)

    parquet_files = sorted(out_dir.glob("*.parquet"))
    assert len(parquet_files) == 2
    tables = [pq.read_table(f) for f in parquet_files]
    combined = pa.concat_tables(tables, promote_options="default").to_pandas()

    all_columns = set(combined.columns)
    assert "url" in all_columns
    assert "score" in all_columns
    assert "language" in all_columns
    assert all_columns >= set(RESERVED_COLUMNS) - {"binary_content"}

    rows_a = combined[combined["sample_id"] == "doc_a"]
    rows_b = combined[combined["sample_id"] == "doc_b"]
    assert not rows_a.empty
    assert not rows_b.empty

    meta_a = rows_a[rows_a["position"] == -1].iloc[0]
    meta_b = rows_b[rows_b["position"] == -1].iloc[0]

    assert meta_a["url"] == "https://example.com/a"
    assert meta_a["score"] == 0.95
    assert pd.isna(meta_a["language"])

    assert meta_b["url"] == "https://example.com/b"
    assert meta_b["language"] == "en"
    assert pd.isna(meta_b["score"])


# --- writer edge cases ---


def test_writer_uses_uuid_when_no_source_files(tmp_path: Path) -> None:
    """Writer falls back to UUID filename when task has no source_files metadata."""
    df = pd.DataFrame(
        [
            {
                "sample_id": "s1",
                "position": 0,
                "modality": "text",
                "content_type": "text/plain",
                "text_content": "hello",
                "binary_content": None,
                "source_ref": None,
                "materialize_error": None,
            }
        ]
    )
    task = InterleavedBatch(dataset_name="test", data=df, _metadata={})
    out_dir = tmp_path / "uuid_out"
    writer = InterleavedParquetWriterStage(
        path=str(out_dir),
        materialize_on_write=False,
        mode="overwrite",
    )
    write_task = writer.process(task)
    assert len(write_task.data) == 1
    assert Path(write_task.data[0]).exists()


def test_writer_no_materialize_preserves_null_binary(tmp_path: Path) -> None:
    """materialize_on_write=False leaves binary_content null even for image rows."""
    table = pa.Table.from_pylist(
        [
            {
                "sample_id": "s1",
                "position": 0,
                "modality": "image",
                "content_type": "image/jpeg",
                "text_content": None,
                "binary_content": None,
                "source_ref": InterleavedBatch.build_source_ref("/fake/img.jpg"),
                "materialize_error": None,
            }
        ],
        schema=INTERLEAVED_SCHEMA,
    )
    task = InterleavedBatch(
        dataset_name="test",
        data=table,
        _metadata={"source_files": ["/fake/img.jpg"]},
    )
    writer = InterleavedParquetWriterStage(
        path=str(tmp_path / "no_mat_out"),
        materialize_on_write=False,
        mode="overwrite",
    )
    write_task = writer.process(task)
    written = pd.read_parquet(write_task.data[0])
    assert pd.isna(written.loc[0, "binary_content"])


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])  # KeyboardInterrupt: how Ray cancels a task
def test_failed_write_leaves_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[BaseException]
) -> None:
    def cut_off(_table: pa.Table, sink: BytesIO, **_kwargs: object) -> None:
        sink.write(b"cut off")
        raise error

    monkeypatch.setattr(pq, "write_table", cut_off)
    row = {"sample_id": "s1", "position": 0, "modality": "text", "text_content": "caption"}
    task = InterleavedBatch(
        dataset_name="test",
        data=pa.Table.from_pylist([row], schema=INTERLEAVED_SCHEMA),
        _metadata={"source_files": ["shard.tar"]},
    )
    writer = InterleavedParquetWriterStage(path=str(tmp_path / "out"), materialize_on_write=False, mode="overwrite")
    with pytest.raises(error):
        writer.process(task)
    assert list((tmp_path / "out").iterdir()) == []


def test_parquet_file_logical_type_roundtrip(tmp_path: Path) -> None:
    """``file_logical_type=True`` adds the FILE mark, and the reader returns the rows with or without it."""
    # Null rows of a fixed-size list: PyArrow before 25 cannot write them as they are.
    vectors = pa.array([[1.0, 2.0], None, [3.0, 4.0], None], pa.list_(pa.float32(), 2))
    table = file_reference_table().append_column("vec", vectors)
    task = InterleavedBatch(dataset_name="test", data=table, _metadata={"source_files": ["shard.tar"]})
    sizes = {}
    for flag in (False, True):
        writer = InterleavedParquetWriterStage(
            path=str(tmp_path / str(flag)), materialize_on_write=False, mode="overwrite", file_logical_type=flag
        )
        written_task = FileGroupTask(dataset_name="test", data=writer.process(task).data)
        sizes[flag] = Path(written_task.data[0]).stat().st_size
        with Path(written_task.data[0]).open("rb") as fobj:
            footer = open_parquet_file(fobj).metadata
        assert (footer.num_row_groups, footer.row_group(0).column(0).compression) == (1, "SNAPPY")

        assert InterleavedParquetReaderStage().process(written_task).to_pyarrow().to_pylist() == table.to_pylist()
        projected = InterleavedParquetReaderStage(fields=()).process(written_task)
        assert projected.to_pyarrow().to_pylist() == table.select(INTERLEAVED_SCHEMA.names).to_pylist()
    assert sizes[True] == sizes[False] + 5  # the mark, in the footer


@pytest.mark.gpu
@pytest.mark.parametrize("write_backend", ["pyarrow", "cudf"])
@pytest.mark.parametrize("file_logical_type", [False, True])
def test_parquet_backends_read_each_others_files(tmp_path: Path, write_backend: str, file_logical_type: bool) -> None:
    """A file written by either backend, with or without the FILE mark, reads back the same through both."""
    # Writing the mark, and reading `inline` as FILE content, needs the first cuDF with Parquet FILE support.
    cudf = pytest.importorskip("cudf", minversion="27.02.00a0" if file_logical_type else None)
    table = file_reference_table().append_column("full", pa.array([[1.0, 2.0]] * 4, pa.list_(pa.float32(), 2)))
    # Null rows of a fixed-size list: cuDF writes them wrong (NVIDIA/cudf#25819), PyArrow before 25 not at all.
    vectors = pa.array([[1.0, 2.0], None, [3.0, 4.0], None], pa.list_(pa.float32(), 2))
    table = table.append_column("vec", vectors)
    task = InterleavedBatch(dataset_name="test", data=table, _metadata={"source_files": ["shard.tar"]})
    writer = InterleavedParquetWriterStage(
        path=str(tmp_path / "split=7"),  # a hive directory: both backends return it as a column
        materialize_on_write=False,
        mode="overwrite",
        file_logical_type=file_logical_type,
        backend=write_backend,
    )
    written_path = writer.process(task).data[0]

    if file_logical_type:
        # cuDF reads `inline` as bytes rather than text only inside a FILE group.
        written = cudf.read_parquet(BytesIO(Path(written_path).read_bytes()))
        assert written["source_ref"].dtype.fields["inline"] == cudf.ListDtype("uint8")

    with Path(written_path).open("rb") as fobj:  # cuDF holds bytes as strings and must not write them as text
        stored = open_parquet_file(fobj).schema_arrow.field("binary_content").type
    assert pa.types.is_binary(stored) or pa.types.is_large_binary(stored)

    written_task = FileGroupTask(dataset_name="test", data=[written_path])
    in_directory = table.append_column("split", pa.array([7] * 4, pa.int32()))
    for backend in ("pyarrow", "cudf"):
        read_back = InterleavedParquetReaderStage(backend=backend).process(written_task)
        assert read_back.to_pyarrow().to_pylist() == in_directory.to_pylist()

        projected = InterleavedParquetReaderStage(backend=backend, fields=()).process(written_task)
        assert projected.to_pyarrow().to_pylist() == table.select(INTERLEAVED_SCHEMA.names).to_pylist()

    empty = InterleavedBatch(dataset_name="test", data=table.slice(0, 0), _metadata={"source_files": ["empty.tar"]})
    empty_task = FileGroupTask(dataset_name="test", data=writer.process(empty).data)
    for backend in ("pyarrow", "cudf"):
        assert InterleavedParquetReaderStage(backend=backend).process(empty_task).to_pyarrow().num_rows == 0


def test_cudf_backend_asks_for_a_gpu_and_calls_cudf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Checked without a GPU: the cuDF helpers are swapped for PyArrow ones that record their arguments."""
    calls = []

    def write(table: pa.Table, fobj: BytesIO, **kwargs: object) -> None:
        calls.append(kwargs)
        pq.write_table(table, fobj)

    def read(*args: object) -> pa.Table:
        calls.append(args)
        return read_parquet_with_pyarrow(*args)

    monkeypatch.setattr(tabular, "write_parquet_with_cudf", write)
    monkeypatch.setattr(parquet_reader, "read_parquet_with_cudf", read)
    writer = InterleavedParquetWriterStage(
        path=str(tmp_path), materialize_on_write=False, mode="overwrite", backend="cudf", file_logical_type=True
    )
    reader = InterleavedParquetReader(file_paths=str(tmp_path), backend="cudf").decompose()[-1]
    assert (writer.resources.gpus, reader.resources.gpus, reader.backend) == (1, 1, "cudf")
    assert InterleavedParquetWriterStage(path=str(tmp_path)).resources.gpus == 0

    table = pa.Table.from_pylist([make_row("s1", 0, "text", text_content="caption")], schema=INTERLEAVED_SCHEMA)
    task = InterleavedBatch(dataset_name="test", data=table, _metadata={"source_files": ["shard.tar"]})
    written_task = FileGroupTask(dataset_name="test", data=writer.process(task).data)
    assert reader.process(written_task).to_pyarrow().to_pylist() == table.to_pylist()
    assert calls[0]["file_columns"] == {"source_ref"}
    assert len(calls) == 2

    with pytest.raises(ValueError, match="backend must be"):
        InterleavedParquetWriterStage(path=str(tmp_path), backend="gpu")
    with pytest.raises(ValueError, match="backend must be"):
        InterleavedParquetReaderStage(backend="gpu")


@pytest.mark.gpu
def test_cudf_reader_refuses_float16_columns(tmp_path: Path) -> None:
    """cuDF returns float16 values as two-byte strings, so the reader stops unless the column is left out."""
    pytest.importorskip("cudf")
    table = file_reference_table()
    halves = pa.FixedSizeListArray.from_arrays(pa.array(np.arange(8, dtype=np.float16)), 2)
    task = InterleavedBatch(
        dataset_name="test", data=table.append_column("emb", halves), _metadata={"source_files": ["shard.tar"]}
    )
    writer = InterleavedParquetWriterStage(path=str(tmp_path / "out"), materialize_on_write=False)
    written_task = FileGroupTask(dataset_name="test", data=writer.process(task).data)

    with pytest.raises(NotImplementedError, match=r"float16 columns \['emb'\]"):
        InterleavedParquetReaderStage(backend="cudf").process(written_task)
    kept = InterleavedParquetReaderStage(backend="cudf", fields=("url",)).process(written_task)
    assert kept.to_pyarrow().to_pylist() == table.to_pylist()


@pytest.mark.parametrize(
    "compression",
    [pytest.param("gzip", id="gzip"), pytest.param("snappy", id="snappy")],
)
def test_writer_custom_compression(tmp_path: Path, compression: str) -> None:
    """Custom compression in write_kwargs is used in the written parquet."""
    df = pd.DataFrame(
        [
            {
                "sample_id": "s1",
                "position": 0,
                "modality": "text",
                "content_type": "text/plain",
                "text_content": "hello",
                "binary_content": None,
                "source_ref": None,
                "materialize_error": None,
            }
        ]
    )
    task = InterleavedBatch(
        dataset_name="test",
        data=df,
        _metadata={"source_files": ["test.tar"]},
    )
    writer = InterleavedParquetWriterStage(
        path=str(tmp_path / f"{compression}_out"),
        materialize_on_write=False,
        mode="overwrite",
        write_kwargs={"compression": compression},
    )
    write_task = writer.process(task)
    meta = pq.read_metadata(write_task.data[0])
    actual = meta.row_group(0).column(0).compression.lower()
    assert actual == compression


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------


def _make_wds_batch(
    sample_id: str = "s1",
    text: str = "hello",
    image_bytes: bytes | None = b"fake-img",
    extra_cols: dict | None = None,
    source_files: list[str] | None = None,
) -> InterleavedBatch:
    """Build a minimal metadata+text+image InterleavedBatch for WDS writer tests."""
    rows: list[dict] = [
        {
            "sample_id": sample_id,
            "position": -1,
            "modality": "metadata",
            "content_type": "application/json",
            "text_content": None,
            "binary_content": None,
            "source_ref": None,
            "materialize_error": None,
            **(extra_cols or {}),
        },
        {
            "sample_id": sample_id,
            "position": 0,
            "modality": "text",
            "content_type": "text/plain",
            "text_content": text,
            "binary_content": None,
            "source_ref": None,
            "materialize_error": None,
            **(extra_cols or {}),
        },
    ]
    if image_bytes is not None:
        rows.append(
            {
                "sample_id": sample_id,
                "position": 1,
                "modality": "image",
                "content_type": "image/png",
                "text_content": None,
                "binary_content": image_bytes,
                "source_ref": None,
                "materialize_error": None,
                **(extra_cols or {}),
            }
        )
    return InterleavedBatch(
        dataset_name="test",
        data=pd.DataFrame(rows),
        _metadata={"source_files": source_files or ["test.tar"]},
    )


def _read_wds_tar(tar_path: str) -> tuple[dict, dict[str, bytes]]:
    """Read a WDS tar: returns (json_payload, {member_name: bytes})."""
    payload: dict = {}
    members: dict[str, bytes] = {}
    with tarfile.open(tar_path, "r") as tf:
        for m in tf.getmembers():
            f = tf.extractfile(m)
            if f is None:
                continue
            data = f.read()
            members[m.name] = data
            if m.name.endswith(".json"):
                payload = json.loads(data)
    return payload, members


# ---------------------------------------------------------------------------
# Unit tests for helper functions
# ---------------------------------------------------------------------------


def test_escape_key_encodes_special_chars() -> None:
    assert "/" not in _escape_key("a/b")
    assert ":" not in _escape_key("a:b")
    assert _escape_key("simple") == "simple"
    assert _escape_key("a/b:c") == "a%2Fb%3Ac"


def test_ext_from_content_type_known() -> None:
    assert _ext_from_content_type("image/jpeg") == "jpg"
    assert _ext_from_content_type("image/png") == "png"
    assert _ext_from_content_type("image/tiff") == "tiff"


def test_ext_from_content_type_fallback() -> None:
    assert _ext_from_content_type(None) == "bin"
    assert _ext_from_content_type(pd.NA) == "bin"
    assert _ext_from_content_type("application/octet-stream") == "bin"


# ---------------------------------------------------------------------------
# InterleavedWebdatasetWriterStage tests
# ---------------------------------------------------------------------------


def test_wds_writer_roundtrip(tmp_path: Path) -> None:
    """Write a WDS batch, read it back; text and image content are preserved."""
    batch = _make_wds_batch(sample_id="doc1", text="roundtrip text", image_bytes=b"img-data")
    writer = InterleavedWebdatasetWriterStage(
        path=str(tmp_path / "wds_out"),
        materialize_on_write=False,
        mode="overwrite",
    )
    write_task = writer.process(batch)
    tar_path = write_task.data[0]
    assert tar_path.endswith(".tar")

    read_task = FileGroupTask(dataset_name="test", data=[tar_path])
    result = InterleavedWebdatasetReaderStage(sample_id_field="sample_id").process(read_task)
    assert isinstance(result, InterleavedBatch)
    df = result.to_pandas()

    assert "doc1" in df["sample_id"].tolist()
    text_rows = df[df["modality"] == "text"]
    assert text_rows["text_content"].tolist() == ["roundtrip text"]
    image_rows = df[df["modality"] == "image"]
    assert len(image_rows) == 1


def test_wds_writer_text_only_sample(tmp_path: Path) -> None:
    """No image rows → tar has JSON with all-None images list."""
    batch = _make_wds_batch(sample_id="text_only", image_bytes=None)
    writer = InterleavedWebdatasetWriterStage(
        path=str(tmp_path / "text_only_out"),
        materialize_on_write=False,
        mode="overwrite",
    )
    write_task = writer.process(batch)
    payload, members = _read_wds_tar(write_task.data[0])

    assert all(v is None for v in payload["images"])
    assert not any(k.endswith((".png", ".jpg")) for k in members)


def test_wds_writer_unsupported_modality_raises(tmp_path: Path) -> None:
    """A modality='video' row raises ValueError naming the bad modality."""
    df = pd.DataFrame(
        [
            {
                "sample_id": "s1",
                "position": 0,
                "modality": "video",
                "content_type": "video/mp4",
                "text_content": None,
                "binary_content": None,
                "source_ref": None,
                "materialize_error": None,
            }
        ]
    )
    task = InterleavedBatch(dataset_name="t", data=df, _metadata={"source_files": ["x.tar"]})
    writer = InterleavedWebdatasetWriterStage(
        path=str(tmp_path / "vid_out"), materialize_on_write=False, mode="overwrite"
    )
    with pytest.raises(ValueError, match="video"):
        writer.process(task)


def test_wds_writer_key_escaping(tmp_path: Path) -> None:
    """sample_id with special chars → tar members have safe names; roundtrip recovers original id."""
    sample_id = "a/b:c.d"
    batch = _make_wds_batch(sample_id=sample_id, image_bytes=None)
    writer = InterleavedWebdatasetWriterStage(
        path=str(tmp_path / "escape_out"), materialize_on_write=False, mode="overwrite"
    )
    write_task = writer.process(batch)
    _, members = _read_wds_tar(write_task.data[0])

    for name in members:
        assert "/" not in name.split(".json")[0], f"unescaped slash in member name: {name}"
        assert ":" not in name.split(".json")[0], f"unescaped colon in member name: {name}"

    read_task = FileGroupTask(dataset_name="test", data=[write_task.data[0]])
    result = InterleavedWebdatasetReaderStage(sample_id_field="sample_id").process(read_task)
    assert isinstance(result, InterleavedBatch)
    assert sample_id in result.to_pandas()["sample_id"].tolist()


def test_wds_writer_passthrough_columns_in_json(tmp_path: Path) -> None:
    """Extra 'url' col in metadata row appears in the written JSON payload."""
    rows = [
        {
            "sample_id": "s1",
            "position": -1,
            "modality": "metadata",
            "content_type": "application/json",
            "text_content": None,
            "binary_content": None,
            "source_ref": None,
            "materialize_error": None,
            "url": "https://example.com",
        },
        {
            "sample_id": "s1",
            "position": 0,
            "modality": "text",
            "content_type": "text/plain",
            "text_content": "hi",
            "binary_content": None,
            "source_ref": None,
            "materialize_error": None,
            "url": None,
        },
    ]
    task = InterleavedBatch(dataset_name="t", data=pd.DataFrame(rows), _metadata={"source_files": ["x.tar"]})
    writer = InterleavedWebdatasetWriterStage(
        path=str(tmp_path / "pt_out"), materialize_on_write=False, mode="overwrite"
    )
    write_task = writer.process(task)
    payload, _ = _read_wds_tar(write_task.data[0])
    assert payload.get("url") == "https://example.com"


def test_wds_writer_null_binary_skips_member(tmp_path: Path) -> None:
    """null binary_content with materialize_on_write=False → no image member written."""
    table = pa.Table.from_pylist(
        [
            {
                "sample_id": "s1",
                "position": -1,
                "modality": "metadata",
                "content_type": "application/json",
                "text_content": None,
                "binary_content": None,
                "source_ref": None,
                "materialize_error": None,
            },
            {
                "sample_id": "s1",
                "position": 0,
                "modality": "image",
                "content_type": "image/png",
                "text_content": None,
                "binary_content": None,
                "source_ref": InterleavedBatch.build_source_ref("/fake/img.png"),
                "materialize_error": None,
            },
        ],
        schema=INTERLEAVED_SCHEMA,
    )
    task = InterleavedBatch(dataset_name="t", data=table, _metadata={"source_files": ["/fake/img.png"]})
    writer = InterleavedWebdatasetWriterStage(
        path=str(tmp_path / "null_bin_out"), materialize_on_write=False, mode="overwrite"
    )
    write_task = writer.process(task)
    payload, members = _read_wds_tar(write_task.data[0])

    assert any(k.endswith(".json") for k in members)
    assert not any(k.endswith(".png") for k in members)
    assert any(v is not None for v in payload.get("images", []))


def test_wds_writer_deterministic_filename(tmp_path: Path) -> None:
    """Same source_files + task_id → same output filename across two writer instances."""
    source = ["shard-00000.tar"]

    batch = InterleavedBatch(
        dataset_name="test",
        data=_make_wds_batch(sample_id="s1", source_files=source).to_pandas(),
        _metadata={"source_files": source},
    )

    out1 = tmp_path / "det_out1"
    out2 = tmp_path / "det_out2"
    t1 = InterleavedWebdatasetWriterStage(path=str(out1), materialize_on_write=False, mode="overwrite").process(batch)
    t2 = InterleavedWebdatasetWriterStage(path=str(out2), materialize_on_write=False, mode="overwrite").process(batch)
    assert Path(t1.data[0]).name == Path(t2.data[0]).name


def test_wds_writer_per_image_fields_roundtrip(tmp_path: Path) -> None:
    """per_image_fields are written as a list in JSON and survive a write→read round-trip."""
    fake_png = b"\x89PNG\r\n"
    rows = [
        # image_alt_text is null on the metadata row — it's a per-image field, not sample-level
        make_row("s1", -1, "metadata", url="http://example.com", image_alt_text=None),
        make_row("s1", 0, "text", text_content="intro text", url=None, image_alt_text=None),
        make_row(
            "s1",
            1,
            "image",
            content_type="image/png",
            binary_content=fake_png,
            url=None,
            image_alt_text="a cat on a chair",
        ),
        make_row("s1", 2, "image", content_type="image/png", binary_content=fake_png, url=None, image_alt_text=None),
        make_row(
            "s1",
            3,
            "image",
            content_type="image/png",
            binary_content=fake_png,
            url=None,
            image_alt_text="a dog in a park",
        ),
    ]
    task = InterleavedBatch(dataset_name="t", data=pd.DataFrame(rows), _metadata={"source_files": ["x.tar"]})
    writer = InterleavedWebdatasetWriterStage(
        path=str(tmp_path / "per_img_out"), materialize_on_write=False, mode="overwrite"
    )
    write_task = writer.process(task)

    payload, _ = _read_wds_tar(write_task.data[0])
    assert "image_alt_text" in payload, "image_alt_text missing from JSON payload"
    assert payload["image_alt_text"] == ["a cat on a chair", None, "a dog in a park"]
    # sample-level passthrough still present
    assert payload["url"] == "http://example.com"

    reader = InterleavedWebdatasetReaderStage(
        sample_id_field="sample_id",
        per_image_fields=("image_alt_text",),
    )
    result = reader.process(FileGroupTask(dataset_name="t", data=write_task.data))
    assert isinstance(result, InterleavedBatch)
    df = result.to_pandas()

    image_rows = df[df["modality"] == "image"].sort_values("position")
    alt_texts = [None if pd.isna(v) else v for v in image_rows["image_alt_text"]]
    assert alt_texts == ["a cat on a chair", None, "a dog in a park"]


def test_wds_writer_per_text_fields_roundtrip(tmp_path: Path) -> None:
    """per_text_fields are written as a list in JSON and survive a write→read round-trip."""
    rows = [
        make_row("s1", -1, "metadata", text_confidence=None),
        make_row("s1", 0, "text", text_content="first paragraph", text_confidence=0.95),
        make_row("s1", 1, "text", text_content="second paragraph", text_confidence=None),  # gap
        make_row("s1", 2, "text", text_content="third paragraph", text_confidence=0.72),
    ]
    task = InterleavedBatch(dataset_name="t", data=pd.DataFrame(rows), _metadata={"source_files": ["x.tar"]})
    writer = InterleavedWebdatasetWriterStage(
        path=str(tmp_path / "per_txt_out"), materialize_on_write=False, mode="overwrite"
    )
    write_task = writer.process(task)

    payload, _ = _read_wds_tar(write_task.data[0])
    assert "text_confidence" in payload, "text_confidence missing from JSON payload"
    assert payload["text_confidence"] == [0.95, None, 0.72]

    reader = InterleavedWebdatasetReaderStage(
        sample_id_field="sample_id",
        per_text_fields=("text_confidence",),
    )
    result = reader.process(FileGroupTask(dataset_name="t", data=write_task.data))
    assert isinstance(result, InterleavedBatch)
    df = result.to_pandas()

    text_rows = df[df["modality"] == "text"].sort_values("position")
    confidences = [None if pd.isna(v) else v for v in text_rows["text_confidence"]]
    assert confidences == [0.95, None, 0.72]


def test_wds_writer_non_ascii_per_image_field_roundtrip(tmp_path: Path) -> None:
    """Non-ASCII per_image_fields are written as raw UTF-8, not \\uXXXX escapes."""
    alt_texts = ["北极熊", None, "الدب القطبي"]  # Chinese, gap, Arabic
    fake_png = b"\x89PNG"
    rows = [
        make_row("s1", -1, "metadata", image_alt_text=None),
        make_row("s1", 0, "image", content_type="image/png", binary_content=fake_png, image_alt_text=alt_texts[0]),
        make_row("s1", 1, "image", content_type="image/png", binary_content=fake_png, image_alt_text=alt_texts[1]),
        make_row("s1", 2, "image", content_type="image/png", binary_content=fake_png, image_alt_text=alt_texts[2]),
    ]
    task = InterleavedBatch(dataset_name="t", data=pd.DataFrame(rows), _metadata={"source_files": ["x.tar"]})
    writer = InterleavedWebdatasetWriterStage(
        path=str(tmp_path / "non_ascii_out"), materialize_on_write=False, mode="overwrite"
    )
    write_task = writer.process(task)

    _, members = _read_wds_tar(write_task.data[0])
    raw_bytes = next(v for k, v in members.items() if k.endswith(".json"))
    assert "\\u" not in raw_bytes.decode("utf-8"), "Non-ASCII chars should not be \\u-escaped"
    assert "北极熊".encode() in raw_bytes
    assert "الدب القطبي".encode() in raw_bytes

    reader = InterleavedWebdatasetReaderStage(
        sample_id_field="sample_id",
        per_image_fields=("image_alt_text",),
    )
    result = reader.process(FileGroupTask(dataset_name="t", data=write_task.data))
    assert isinstance(result, InterleavedBatch)
    df = result.to_pandas()
    image_rows = df[df["modality"] == "image"].sort_values("position")
    recovered = [None if pd.isna(v) else v for v in image_rows["image_alt_text"]]
    assert recovered == alt_texts


def test_wds_writer_mixed_modality_field_written_as_position_aligned_list(tmp_path: Path) -> None:
    """A column with non-null values in BOTH image and text rows is written as a
    position-aligned list (one entry per content row).  When read back without
    per_image_fields / per_text_fields, the entire list lands on the metadata row
    as a passthrough JSON string."""
    fake_png = b"\x89PNG"
    rows = [
        make_row("s1", -1, "metadata", confidence=None),
        make_row("s1", 0, "text", text_content="intro", confidence="text_conf_A"),
        make_row("s1", 1, "image", content_type="image/png", binary_content=fake_png, confidence="img_conf_B"),
        make_row("s1", 2, "text", text_content="outro", confidence=None),
    ]
    task = InterleavedBatch(dataset_name="t", data=pd.DataFrame(rows), _metadata={"source_files": ["x.tar"]})
    write_task = InterleavedWebdatasetWriterStage(
        path=str(tmp_path / "mixed_out"), materialize_on_write=False, mode="overwrite"
    ).process(task)

    payload, _ = _read_wds_tar(write_task.data[0])
    assert payload["confidence"] == ["text_conf_A", "img_conf_B", None]

    # Without per_image/per_text declaration, reader treats it as a sample-level passthrough
    reader = InterleavedWebdatasetReaderStage(sample_id_field="sample_id")
    result = reader.process(FileGroupTask(dataset_name="t", data=write_task.data))
    assert isinstance(result, InterleavedBatch)
    df = result.to_pandas()
    meta_row = df[df["modality"] == "metadata"].iloc[0]
    assert json.loads(meta_row["confidence"]) == ["text_conf_A", "img_conf_B", None]


def test_is_null_null_variants() -> None:
    assert _is_null(None) is True
    assert _is_null(float("nan")) is True
    assert _is_null(pd.NA) is True


def test_is_null_non_null_and_uncomparable() -> None:
    class _Uncomparable:
        __hash__ = None  # type: ignore[assignment]

        def __eq__(self, other: object) -> bool:
            msg = "cannot compare"
            raise TypeError(msg)

    for v in ("hello", 42, 0, b"bytes", _Uncomparable()):
        assert _is_null(v) is False
