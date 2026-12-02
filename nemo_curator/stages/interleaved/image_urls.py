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

"""List the web images that interleaved pages link but do not hold, so they can be fetched."""

from dataclasses import dataclass

import pyarrow as pa
import pyarrow.compute as pc

from nemo_curator.core.utils import split_table_by_group
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.tasks import DocumentBatch, InterleavedBatch

# Arrow's group-by aborts the process on several GiB of string keys, so links are deduplicated in slices.
DEFAULT_DEDUP_BATCH_ROWS = 4_000_000
_REMOTE_SCHEMES = ("http://", "https://")


def _remote_url(source_ref: str | None, linked_url: str | None) -> str | None:
    """Return the URL an image row still has to be fetched from, or ``None`` if it is stored or has no URL.

    A stored image has a file or object path in its ``source_ref``. The WebDataset reader writes a
    ``source_ref`` with a null path for an image it has no file for, so *linked_url* is used then.
    """
    path = InterleavedBatch.parse_source_ref(source_ref)["path"] or linked_url
    return path if path and path[:8].lower().startswith(_REMOTE_SCHEMES) else None


@dataclass
class InterleavedRemoteImageUrlStage(ProcessingStage[InterleavedBatch, DocumentBatch]):
    """
    Lists the images that interleaved samples link but do not hold, one row per (sample, image URL).

    An image row is remote when nothing has stored its bytes: its ``source_ref`` path is still an
    http(s) URL, or its ``source_ref`` has no path and ``url_field`` holds the URL it was linked by.
    An image repeated within a sample is listed once.

    The output is a ``DocumentBatch`` with ``sample_id``, ``image_url`` and each of ``sample_fields``,
    so it can go straight to ``ParquetWriter`` as a list of images to fetch with their pages.

    Args:
        sample_fields (tuple[str, ...]): User columns to copy from each sample's metadata row,
            for example the page URL or a page score. Defaults to ().
        url_field (str | None): User column that holds an image's URL when its ``source_ref`` has no path.
            Defaults to None: only images whose ``source_ref`` path is a URL are listed.
        dedup_batch_rows (int): Number of links deduplicated in one pass; a sample is never split.
            Defaults to 4,000,000.
    """

    sample_fields: tuple[str, ...] = ()
    url_field: str | None = None
    dedup_batch_rows: int = DEFAULT_DEDUP_BATCH_ROWS
    name: str = "interleaved_remote_image_urls"

    def inputs(self) -> tuple[list[str], list[str]]:
        """Define stage input requirements."""
        url_fields = [self.url_field] if self.url_field else []
        return ["data"], ["sample_id", "modality", "source_ref", *self.sample_fields, *url_fields]

    def outputs(self) -> tuple[list[str], list[str]]:
        """Define stage output specification."""
        return ["data"], ["sample_id", "image_url", *self.sample_fields]

    def _remote_image_links(self, table: pa.Table) -> pa.Table:
        """Return the distinct (``sample_id``, ``image_url``) pairs of the remote image rows of *table*."""
        # Select before filtering: a filter copies every column it is given, image bytes included.
        columns = ["sample_id", "source_ref", *([self.url_field] if self.url_field else [])]
        images = table.select(columns).filter(pc.equal(table["modality"], "image"))
        source_refs = images["source_ref"].to_pylist()
        linked_urls = images[self.url_field].to_pylist() if self.url_field else [None] * len(source_refs)
        urls = pa.array(
            [_remote_url(ref, url) for ref, url in zip(source_refs, linked_urls, strict=True)], pa.large_string()
        )
        links = pa.table({"sample_id": images["sample_id"], "image_url": urls}).filter(pc.is_valid(urls))
        # Slices hold whole samples (a sample's rows are consecutive), so the result is the same as one group-by.
        slices = split_table_by_group(links, "sample_id", max_batch_rows=self.dedup_batch_rows)
        return pa.concat_tables([part.group_by(["sample_id", "image_url"]).aggregate([]) for part in slices])

    def process(self, task: InterleavedBatch) -> DocumentBatch:
        """
        Lists each sample's remote image URLs together with the sample's metadata fields.

        Args:
            task (InterleavedBatch): Interleaved rows, with the rows of a sample next to each other.

        Returns:
            DocumentBatch: One row per (sample, remote image URL).
        """
        table = task.to_pyarrow()
        links = self._remote_image_links(table)
        # A lookup rather than a join: a field the file lacks is null-typed, which Arrow joins reject.
        samples = table.select(list({"sample_id", *self.sample_fields})).filter(
            pc.equal(table["modality"], "metadata")
        )
        sample_rows = pc.index_in(links["sample_id"], value_set=samples["sample_id"])
        for field in self.sample_fields:
            links = links.append_column(field, samples[field].take(sample_rows))
        return DocumentBatch(
            dataset_name=task.dataset_name,
            data=links,
            _metadata=task._metadata,
            _stage_perf=task._stage_perf,
        )
