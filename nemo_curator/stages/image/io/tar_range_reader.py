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

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import fsspec
from loguru import logger

from nemo_curator.backends.utils import RayStageSpecKeys
from nemo_curator.stages.base import CompositeStage, ProcessingStage
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import DocumentBatch, ImageBatch, ImageObject

if TYPE_CHECKING:
    import pandas as pd


def _unfetchable(df: pd.DataFrame, tar: str, offset: str, size: str, max_request_bytes: int) -> pd.Series:
    """Rows without a valid locator, or larger than one request, are not fetched.

    They pass through with ``image_bytes=None``, so one bad catalog row cannot fail or exhaust a task.
    """
    skip = df[[tar, offset, size]].isna().any(axis=1)
    skip |= (df[offset] < 0) | (df[size] <= 0) | (df[size] > max_request_bytes)
    return skip.fillna(value=True).astype(bool)


@dataclass
class _SplitByTarStage(ProcessingStage[DocumentBatch, DocumentBatch]):
    """Split image locator rows into small offset-sorted groups that share one TAR."""

    tar_column: str
    offset_column: str
    size_column: str
    images_per_batch: int
    max_request_bytes: int
    max_gap_bytes: int
    name: str = "split_by_tar"

    def process(self, task: DocumentBatch) -> list[DocumentBatch]:
        df = task.to_pandas()
        skip = _unfetchable(df, self.tar_column, self.offset_column, self.size_column, self.max_request_bytes)
        unlocated, df = df[skip], df[~skip].sort_values([self.tar_column, self.offset_column], kind="stable")
        tars, starts = df[self.tar_column].tolist(), df[self.offset_column].tolist()
        ends = (df[self.offset_column] + df[self.size_column]).tolist()
        groups, first = [], 0
        for i in range(1, len(df) + 1):
            if (
                i == len(df)
                or tars[i] != tars[first]
                or i - first == self.images_per_batch
                or ends[i] - starts[first] > self.max_request_bytes
                or starts[i] - ends[i - 1] > self.max_gap_bytes
            ):
                groups.append(df.iloc[first:i])
                first = i
        groups += [
            unlocated.iloc[i : i + self.images_per_batch] for i in range(0, len(unlocated), self.images_per_batch)
        ]
        return [
            DocumentBatch(
                dataset_name=task.dataset_name,
                data=group,
                _metadata=dict(task._metadata),
                _stage_perf=list(task._stage_perf),
            )
            for group in groups
        ]


@dataclass
class _FetchTarRangeStage(ProcessingStage[DocumentBatch, ImageBatch]):
    """Read every payload of a single-TAR group with one ranged GET."""

    tar_column: str
    offset_column: str
    size_column: str
    id_column: str
    max_request_bytes: int
    storage_options: dict
    name: str = "fetch_tar_range"
    # Network-bound: a fractional CPU lets many fetches overlap with CPU decoding.
    resources = Resources(cpus=0.25)

    def ray_stage_spec(self) -> dict[str, Any]:
        # Ray Data stops task workers that idle under backpressure and starts new ones later; actors stay up.
        return {RayStageSpecKeys.IS_ACTOR_STAGE: True}

    def process(self, task: DocumentBatch) -> ImageBatch:
        df = task.to_pandas()
        rows = df.to_dict("records")
        tar, off, size = self.tar_column, self.offset_column, self.size_column
        uri, start, blob = rows[0][tar], rows[0][off], None
        # A group holds either one TAR's fetchable rows or only unfetchable rows.
        if not _unfetchable(df.iloc[:1], tar, off, size, self.max_request_bytes).iloc[0]:
            # Nulls elsewhere in the input can turn integer columns into floats.
            for row in rows:
                row[off], row[size] = int(row[off]), int(row[size])
            start = rows[0][off]
            end = max(row[off] + row[size] for row in rows)
            try:
                fs, path = fsspec.core.url_to_fs(uri, **self.storage_options)
                blob = fs.cat_file(path, start=start, end=end)
            except FileNotFoundError:
                logger.warning(f"TAR not found, keeping {len(rows)} rows without bytes: {uri}")
            if blob is not None and len(blob) != end - start:
                msg = f"Short read from {uri}: expected {end - start} bytes, got {len(blob)}"
                raise OSError(msg)
        images = [
            ImageObject(
                image_id=str(row[self.id_column]),
                metadata=row,
                image_bytes=None if blob is None else blob[row[off] - start : row[off] - start + row[size]],
            )
            for row in rows
        ]
        return ImageBatch(
            dataset_name=task.dataset_name,
            data=images,
            _metadata=task._metadata,
            _stage_perf=task._stage_perf,
        )


@dataclass
class ImageTarRangeReader(CompositeStage[DocumentBatch, ImageBatch]):
    """Fetch encoded images located by ``(tar, byte offset, byte size)`` rows.

    Use this when a table (for example a Parquet catalog) records where each image
    lives inside WebDataset-style TARs on S3 or any other fsspec filesystem. Rows are
    sorted by TAR and offset and cut into groups of at most ``images_per_batch``
    images spanning at most ``max_request_bytes``; each group is read with a single
    ranged GET instead of one request per image. A group also ends where the next
    image starts more than ``max_gap_bytes`` after the previous one, so a sparse
    selection does not download everything in between. A larger gap means fewer
    requests and more unused bytes; a smaller gap means the reverse. Encoded bytes go to
    ``ImageObject.image_bytes`` and every input column to ``ImageObject.metadata``.
    Object stores often cap per-connection throughput, so set ``fetch_workers`` to run
    many concurrent fetches (each a long-lived worker that reserves a quarter CPU); ``None``
    lets Ray decide.

    Rows whose TAR does not exist, with a null or negative locator, or larger than
    ``max_request_bytes`` on their own are kept with ``image_bytes=None``. Short reads and
    other I/O errors are raised so the executor can retry the task.
    """

    tar_column: str = "tar_path"
    offset_column: str = "byte_offset"
    size_column: str = "byte_size"
    id_column: str = "image_id"
    images_per_batch: int = 128
    max_request_bytes: int = 256 * 1024**2
    max_gap_bytes: int = 4 * 1024**2
    storage_options: dict = field(default_factory=dict)
    fetch_workers: int | None = None
    name: str = "image_tar_range_reader"

    def __post_init__(self) -> None:
        super().__init__()
        if self.images_per_batch <= 0 or self.max_request_bytes <= 0 or self.max_gap_bytes < 0:
            msg = "images_per_batch and max_request_bytes must be positive, max_gap_bytes non-negative"
            raise ValueError(msg)

    def decompose(self) -> list[ProcessingStage]:
        columns = {"tar_column": self.tar_column, "offset_column": self.offset_column, "size_column": self.size_column}
        return [
            _SplitByTarStage(
                **columns,
                images_per_batch=self.images_per_batch,
                max_request_bytes=self.max_request_bytes,
                max_gap_bytes=self.max_gap_bytes,
            ),
            _FetchTarRangeStage(
                **columns,
                id_column=self.id_column,
                max_request_bytes=self.max_request_bytes,
                storage_options=self.storage_options,
            ).with_(num_workers=self.fetch_workers),
        ]
