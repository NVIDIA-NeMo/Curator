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

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nemo_curator.stages.interleaved.image_urls import DEFAULT_DEDUP_BATCH_ROWS, InterleavedRemoteImageUrlStage
from nemo_curator.stages.interleaved.io.readers.parquet import InterleavedParquetReaderStage
from nemo_curator.tasks import DocumentBatch, FileGroupTask, InterleavedBatch
from nemo_curator.tasks.interleaved import INTERLEAVED_SCHEMA

from .conftest import make_metadata_row, make_row, make_text_row

# Reserved columns plus the user columns a crawled page carries.
PAGE_SCHEMA = pa.schema(
    [
        *INTERLEAVED_SCHEMA,
        pa.field("url", pa.string()),
        pa.field("score", pa.float32()),
        pa.field("linked_url", pa.string()),
    ]
)

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _image_row(
    sample_id: str, position: int, path: str | None, member: str | None = None, **overrides: object
) -> dict:
    """Build an image row whose ``source_ref`` points at *path*.

    ``path=None`` gives the ``source_ref`` the WebDataset reader writes for an image it has no file for.
    """
    source_ref = InterleavedBatch.build_source_ref(path=path, member=member)
    return make_row(sample_id, position, "image", source_ref=source_ref, **overrides)


def _page_rows() -> list[dict]:
    """Two pages. Page ``a`` links one image twice and holds one stored image; page ``b`` links one image."""
    return [
        make_metadata_row("a") | {"url": "http://p/a", "score": 0.5},
        _image_row("a", 0, "http://i/1"),
        make_text_row("a", position=1, text_content="words"),
        _image_row("a", 2, "http://i/1"),
        _image_row("a", 3, "s3://store/batch.tar", member="x.jpg"),
        make_metadata_row("b") | {"url": "http://p/b", "score": None},
        _image_row("b", 0, "https://i/2"),
    ]


def _page_batch(rows: list[dict], schema: pa.Schema = PAGE_SCHEMA) -> InterleavedBatch:
    return InterleavedBatch(
        dataset_name="pages",
        data=pa.Table.from_pylist(rows, schema=schema),
        _metadata={"source_files": ["pages.parquet"]},
    )


def _links(batch: DocumentBatch) -> list[dict]:
    """Output rows ordered by sample and URL; the stage does not promise an order."""
    return sorted(batch.to_pyarrow().to_pylist(), key=lambda row: (row["sample_id"], row["image_url"]))


# ---------------------------------------------------------------------------
# InterleavedRemoteImageUrlStage
# ---------------------------------------------------------------------------


def test_remote_image_urls_inputs_outputs() -> None:
    """The stage declares the columns it reads and the columns it writes."""
    stage = InterleavedRemoteImageUrlStage(sample_fields=("url", "score"), url_field="linked_url")
    assert stage.inputs() == (["data"], ["sample_id", "modality", "source_ref", "url", "score", "linked_url"])
    assert stage.outputs() == (["data"], ["sample_id", "image_url", "url", "score"])

    default = InterleavedRemoteImageUrlStage()
    assert default.inputs() == (["data"], ["sample_id", "modality", "source_ref"])
    assert default.outputs() == (["data"], ["sample_id", "image_url"])


def test_remote_image_urls_missing_input_column_fails_validation() -> None:
    """A batch without a requested column is rejected before it is processed."""
    batch = _page_batch(_page_rows())
    assert InterleavedRemoteImageUrlStage(sample_fields=("url",)).validate_input(batch)
    assert not InterleavedRemoteImageUrlStage(sample_fields=("title",)).validate_input(batch)


def test_remote_image_urls_lists_each_image_once_per_sample() -> None:
    """A remote image linked twice by a sample gives one row; stored images and text rows give none."""
    result = InterleavedRemoteImageUrlStage().process(_page_batch(_page_rows()))

    assert isinstance(result, DocumentBatch)
    assert result.get_columns() == ["sample_id", "image_url"]
    assert _links(result) == [
        {"sample_id": "a", "image_url": "http://i/1"},
        {"sample_id": "b", "image_url": "https://i/2"},
    ]


def test_remote_image_urls_keeps_task_metadata() -> None:
    """The output batch keeps the dataset name and metadata of the batch it came from."""
    batch = _page_batch(_page_rows())
    result = InterleavedRemoteImageUrlStage().process(batch)

    assert result.dataset_name == "pages"
    assert result._metadata == {"source_files": ["pages.parquet"]}
    assert result._stage_perf is batch._stage_perf


def test_remote_image_urls_same_image_on_two_samples_is_listed_for_both() -> None:
    """Links are distinct per sample, not across samples."""
    rows = [
        make_metadata_row("a"),
        _image_row("a", 0, "http://i/1"),
        make_metadata_row("b"),
        _image_row("b", 0, "http://i/1"),
    ]
    result = InterleavedRemoteImageUrlStage().process(_page_batch(rows))

    assert _links(result) == [
        {"sample_id": "a", "image_url": "http://i/1"},
        {"sample_id": "b", "image_url": "http://i/1"},
    ]


def test_remote_image_urls_copies_sample_fields_from_metadata_row() -> None:
    """sample_fields come from each sample's metadata row; a null value stays null."""
    stage = InterleavedRemoteImageUrlStage(sample_fields=("url", "score"))
    result = stage.process(_page_batch(_page_rows()))

    assert result.get_columns() == ["sample_id", "image_url", "url", "score"]
    assert _links(result) == [
        {"sample_id": "a", "image_url": "http://i/1", "url": "http://p/a", "score": 0.5},
        {"sample_id": "b", "image_url": "https://i/2", "url": "http://p/b", "score": None},
    ]


def test_remote_image_urls_null_typed_sample_field_stays_null() -> None:
    """A field no file had is a null-typed column after the read; it is carried as nulls."""
    schema = PAGE_SCHEMA.append(pa.field("title", pa.null()))
    result = InterleavedRemoteImageUrlStage(sample_fields=("title",)).process(_page_batch(_page_rows(), schema))

    titles = result.to_pyarrow()["title"]
    assert len(titles) == 2
    assert titles.null_count == 2


@pytest.mark.parametrize(
    ("path", "listed"),
    [
        ("http://i/1.jpg", True),
        ("https://i/1.jpg", True),
        ("HTTP://I/1.JPG", True),  # schemes are case-insensitive
        ("s3://store/batch.tar", False),
        ("/data/batch.tar", False),
        ("ftp://i/1.jpg", False),
        ("httpfoo://i/1.jpg", False),
    ],
)
def test_remote_image_urls_only_http_paths_are_remote(path: str, listed: bool) -> None:
    """Only an http(s) ``source_ref`` path counts as an image that still has to be fetched."""
    rows = [make_metadata_row("a"), _image_row("a", 0, path)]
    result = InterleavedRemoteImageUrlStage().process(_page_batch(rows))

    assert [row["image_url"] for row in _links(result)] == ([path] if listed else [])


@pytest.mark.parametrize("source_ref", [None, InterleavedBatch.build_source_ref(path=None, member=None)])
def test_remote_image_urls_url_field_used_when_source_ref_has_no_path(source_ref: str | None) -> None:
    """An image with an empty ``source_ref``, or one with a null path, is listed by its url_field."""
    rows = [
        make_metadata_row("a"),
        make_row("a", 0, "image", source_ref=source_ref, linked_url="http://i/3"),
        make_row("a", 1, "image", source_ref=source_ref, linked_url=None),  # no URL anywhere: not listed
    ]
    batch = _page_batch(rows)

    assert _links(InterleavedRemoteImageUrlStage(url_field="linked_url").process(batch)) == [
        {"sample_id": "a", "image_url": "http://i/3"}
    ]
    assert _links(InterleavedRemoteImageUrlStage().process(batch)) == []


def test_remote_image_urls_stored_image_ignores_url_field() -> None:
    """A stored image is not listed even when its url_field still holds the URL it came from."""
    rows = [
        make_metadata_row("a"),
        _image_row("a", 0, "s3://store/batch.tar", member="x.jpg", linked_url="http://i/1"),
    ]
    result = InterleavedRemoteImageUrlStage(url_field="linked_url").process(_page_batch(rows))

    assert _links(result) == []


def test_remote_image_urls_no_remote_images_gives_empty_batch() -> None:
    """A batch without remote images gives zero rows with the declared columns."""
    rows = [make_metadata_row("a") | {"url": "http://p/a"}, make_text_row("a", position=0, text_content="words")]
    result = InterleavedRemoteImageUrlStage(sample_fields=("url",)).process(_page_batch(rows))

    assert result.num_items == 0
    assert result.get_columns() == ["sample_id", "image_url", "url"]


@pytest.mark.parametrize("dedup_batch_rows", [1, 2, DEFAULT_DEDUP_BATCH_ROWS])
def test_remote_image_urls_dedup_batch_rows_does_not_change_the_links(dedup_batch_rows: int) -> None:
    """Links are deduplicated in slices of whole samples, so the slice size never changes the result."""
    stage = InterleavedRemoteImageUrlStage(sample_fields=("url",), dedup_batch_rows=dedup_batch_rows)
    result = stage.process(_page_batch(_page_rows()))

    assert _links(result) == [
        {"sample_id": "a", "image_url": "http://i/1", "url": "http://p/a"},
        {"sample_id": "b", "image_url": "https://i/2", "url": "http://p/b"},
    ]


def test_remote_image_urls_dedup_batch_rows_must_be_positive() -> None:
    """dedup_batch_rows is the row limit of each deduplicated slice, so zero is rejected."""
    stage = InterleavedRemoteImageUrlStage(dedup_batch_rows=0)
    with pytest.raises(ValueError, match="max_batch_rows must be > 0"):
        stage.process(_page_batch(_page_rows()))


def test_remote_image_urls_after_projected_parquet_read(tmp_path: Path) -> None:
    """The stage needs only ``source_ref`` and the sample fields, so the reader can skip every other column."""
    pq_path = str(tmp_path / "pages.parquet")
    pq.write_table(pa.Table.from_pylist(_page_rows(), schema=PAGE_SCHEMA), pq_path)

    reader = InterleavedParquetReaderStage(fields=("url", "score"), reserved_columns=("source_ref",))
    batch = reader.process(FileGroupTask(dataset_name="pages", data=[pq_path]))
    assert isinstance(batch, InterleavedBatch)
    result = InterleavedRemoteImageUrlStage(sample_fields=("url", "score")).process(batch)

    assert _links(result) == [
        {"sample_id": "a", "image_url": "http://i/1", "url": "http://p/a", "score": 0.5},
        {"sample_id": "b", "image_url": "https://i/2", "url": "http://p/b", "score": None},
    ]
