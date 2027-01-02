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
import mimetypes
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import TYPE_CHECKING
from urllib.parse import urljoin, urlsplit

import pandas as pd
import pyarrow as pa
from markdown_it import MarkdownIt

from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.interleaved.utils import materialize_task_binary_content, validate_and_project_source_fields
from nemo_curator.stages.interleaved.utils.constants import DEFAULT_WEBDATASET_EXTENSIONS
from nemo_curator.stages.interleaved.utils.schema import align_interleaved_table
from nemo_curator.tasks import DocumentBatch, InterleavedBatch
from nemo_curator.tasks.interleaved import INTERLEAVED_SCHEMA, RESERVED_COLUMNS

if TYPE_CHECKING:
    from collections.abc import Iterator

try:
    from PIL import Image
except ImportError:
    Image = None


_MARKDOWN = MarkdownIt("commonmark")
_BLOCK_TAGS = {"blockquote", "div", "h1", "h2", "h3", "h4", "h5", "h6", "li", "ol", "p", "pre", "table", "tr", "ul"}
_ESCAPED_TABLE = re.compile(r"\\<table\b.*?\\</table\s*>", re.IGNORECASE | re.DOTALL)
_ESCAPED_IMAGE = re.compile(r"!\[\]\(\[([a-z][a-z0-9+.-]*://[^)\s]+)\)", re.IGNORECASE)


class _HTMLContentParser(HTMLParser):
    def __init__(self) -> None:
        """Initialize a parser that collects text and image parts."""
        super().__init__()
        self.parts: list[tuple[str, str]] = []
        self._literal_depth = 0

    def _append(self, modality: str, content: str) -> None:
        if modality == "text" and self.parts and self.parts[-1][0] == "text":
            self.parts[-1] = ("text", self.parts[-1][1] + content)
        else:
            self.parts.append((modality, content))

    def _append_text(self, data: str) -> None:
        start = 0
        for match in _ESCAPED_IMAGE.finditer(data):
            if text := data[start : match.start()]:
                self._append("text", text)
            self._append("image", match.group(1))
            start = match.end()
        if text := data[start:]:
            self._append("text", text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"code", "pre"}:
            self._literal_depth += 1
        elif tag == "img" and (source := dict(attrs).get("src")):
            self._append("image", source)
        elif tag == "br":
            self._append("text", "\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"code", "pre"} and self._literal_depth:
            self._literal_depth -= 1
        if tag in {"td", "th"}:
            self._append("text", "\n")
        elif tag in _BLOCK_TAGS:
            self._append("text", "\n\n")

    def handle_data(self, data: str) -> None:
        if self._literal_depth:
            self._append("text", data)
        else:
            self._append_text(data)


@dataclass
class MarkdownToInterleavedStage(ProcessingStage[DocumentBatch, InterleavedBatch]):
    """Convert markdown documents into text and lazily referenced image rows.

    Relative image references are resolved against ``image_source_uri``. A tar source
    is the row's ``source_ref`` and the reference its ``source_member``.

    Example:
        ``Text ![chart](chart.png)`` becomes a text row followed by an image row.
    """

    markdown_field: str = "md"
    sample_id_field: str = "id"
    image_source_uri: str | None = None
    name: str = "markdown_to_interleaved"

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], [self.sample_id_field, self.markdown_field]

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], ["sample_id", "position", "modality"]

    @staticmethod
    def _content(markdown: str) -> Iterator[tuple[str, str]]:
        markdown = _ESCAPED_TABLE.sub(lambda match: match.group().replace(r"\<", "<"), markdown)
        parser = _HTMLContentParser()
        parser.feed(_MARKDOWN.render(markdown))
        for modality, content in parser.parts:
            if content := content.strip():
                yield modality, content

    def _image_locator(self, source: str) -> dict[str, object]:
        """Return the locator columns of one image reference."""
        if not self.image_source_uri or urlsplit(source).scheme:
            return {"source_ref": InterleavedBatch.build_source_ref(source)}

        base = self.image_source_uri
        base_parts = urlsplit(base)
        if base_parts.path.lower().endswith(DEFAULT_WEBDATASET_EXTENSIONS) and not source.startswith("/"):
            return {"source_ref": InterleavedBatch.build_source_ref(base), "source_member": source}
        if base_parts.scheme in {"http", "https"}:
            source = urljoin(f"{base.rstrip('/')}/", source)
        elif not source.startswith("/"):
            source = f"{base.rstrip('/')}/{source}"
        return {"source_ref": InterleavedBatch.build_source_ref(source)}

    def process(self, task: DocumentBatch) -> InterleavedBatch:
        rows: list[dict[str, object]] = []
        empty_row = dict.fromkeys(INTERLEAVED_SCHEMA.names)
        excluded = RESERVED_COLUMNS | {self.sample_id_field, self.markdown_field}

        for document in task.to_pyarrow().to_pylist():
            sample_id = document.get(self.sample_id_field)
            markdown = document.get(self.markdown_field)
            if sample_id is None:
                msg = f"{self.sample_id_field!r} cannot be null"
                raise ValueError(msg)
            if not isinstance(markdown, str):
                msg = f"{self.markdown_field!r} must contain strings, got {type(markdown).__name__}"
                raise TypeError(msg)

            passthrough = validate_and_project_source_fields(document, fields=None, excluded_fields=excluded)
            rows.append(
                {
                    **empty_row,
                    "sample_id": sample_id,
                    "position": -1,
                    "modality": "metadata",
                    "content_type": "application/json",
                    **passthrough,
                }
            )
            for position, (modality, content) in enumerate(self._content(markdown)):
                row = {**empty_row, "sample_id": sample_id, "position": position, "modality": modality}
                if modality == "text":
                    row.update(content_type="text/plain", text_content=content)
                else:
                    content_type = mimetypes.guess_type(urlsplit(content).path)[0]
                    row.update(content_type=content_type or "application/octet-stream", **self._image_locator(content))
                rows.append(row)

        table = (
            align_interleaved_table(pa.Table.from_pylist(rows))
            if rows
            else pa.Table.from_pylist([], INTERLEAVED_SCHEMA)
        )
        return InterleavedBatch(
            dataset_name=task.dataset_name,
            data=table,
            _metadata=task._metadata,
            _stage_perf=task._stage_perf,
        )


@dataclass
class BaseInterleavedAnnotatorStage(ProcessingStage[InterleavedBatch, InterleavedBatch], ABC):
    """Base stage for row-wise interleaved annotation/filter transforms."""

    name: str = "base_interleaved_annotator"

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    @abstractmethod
    def annotate(self, task: InterleavedBatch, df: pd.DataFrame) -> pd.DataFrame:
        """Apply annotation/filter logic and return transformed dataframe."""

    def process(self, task: InterleavedBatch) -> InterleavedBatch:
        df = task.to_pandas().copy()
        if df.empty:
            return task
        out_df = self.annotate(task, df)
        return InterleavedBatch(
            dataset_name=task.dataset_name,
            data=out_df.reset_index(drop=True),
            _metadata=task._metadata,
            _stage_perf=task._stage_perf,
        )


@dataclass
class BaseInterleavedFilterStage(BaseInterleavedAnnotatorStage, ABC):
    """Base stage for interleaved filtering based on a keep-mask."""

    drop_invalid_rows: bool = True
    name: str = "base_interleaved_filter"

    @abstractmethod
    def content_keep_mask(self, task: InterleavedBatch, df: pd.DataFrame) -> pd.Series:
        """Return content-specific boolean keep-mask aligned to dataframe index."""

    @staticmethod
    def _basic_row_validity_mask(df: pd.DataFrame) -> pd.Series:
        keep_mask = pd.Series(True, index=df.index, dtype=bool)
        allowed = {"text", "image", "metadata"}
        keep_mask &= df["modality"].isin(allowed)
        metadata_pos = (df["modality"] == "metadata") & (df["position"] == -1)
        content_pos = (df["modality"] != "metadata") & (df["position"] >= 0)
        keep_mask &= metadata_pos | content_pos
        return keep_mask

    def keep_mask(self, task: InterleavedBatch, df: pd.DataFrame) -> pd.Series:
        keep_mask = pd.Series(True, index=df.index, dtype=bool)
        if self.drop_invalid_rows:
            keep_mask &= self._basic_row_validity_mask(df)
        keep_mask &= self.content_keep_mask(task, df)
        return keep_mask

    def iter_materialized_bytes(
        self, task: InterleavedBatch, df: pd.DataFrame, row_mask: pd.Series
    ) -> Iterator[tuple[int, bytes | None]]:
        """Yield ``(row_index, bytes)`` for masked rows after materialization.

        Only the masked subset is materialized, avoiding redundant I/O for
        the full task.
        """
        masked_indices = df[row_mask].index.tolist()
        if not masked_indices:
            return
        temp_task = InterleavedBatch(
            dataset_name=task.dataset_name,
            data=df.loc[masked_indices],
            _metadata=task._metadata,
            _stage_perf=task._stage_perf,
        )
        materialized_df = materialize_task_binary_content(temp_task).to_pandas().reset_index(drop=True)
        if "binary_content" not in materialized_df.columns:
            for idx in masked_indices:
                yield idx, None
            return
        for i, idx in enumerate(masked_indices):
            row_bytes = materialized_df.iloc[i]["binary_content"]
            yield idx, bytes(row_bytes) if isinstance(row_bytes, (bytes, bytearray)) else None

    def annotate(self, task: InterleavedBatch, df: pd.DataFrame) -> pd.DataFrame:
        filtered = df[self.keep_mask(task, df)].copy()
        content_mask = filtered["modality"] != "metadata"
        if content_mask.any():
            content_by_position = filtered[content_mask].sort_values("position")
            reindexed = content_by_position.groupby("sample_id", sort=False).cumcount()
            filtered.loc[content_mask, "position"] = reindexed.astype(filtered["position"].dtype)
        content_sample_ids = set(filtered.loc[content_mask, "sample_id"])
        orphan_mask = (~content_mask) & (~filtered["sample_id"].isin(content_sample_ids))
        filtered = filtered[~orphan_mask]
        return filtered.sort_values(["sample_id", "position"])


@dataclass
class InterleavedAspectRatioFilterStage(BaseInterleavedFilterStage):
    """Filter interleaved image rows by aspect-ratio bounds (all image formats)."""

    min_aspect_ratio: float = 1.0
    max_aspect_ratio: float = 2.0
    name: str = "interleaved_aspect_ratio_filter"

    @staticmethod
    def _image_aspect_ratio(image_bytes: bytes) -> float | None:
        if Image is None:
            msg = (
                "Pillow is required for InterleavedAspectRatioFilterStage. "
                "Install dependency group `image_cpu` (or `pillow`)."
            )
            raise RuntimeError(msg)
        try:
            with Image.open(io.BytesIO(image_bytes)) as image:
                width, height = image.size
        except (OSError, SyntaxError, ValueError):
            return None
        if height <= 0:
            return None
        return float(width) / float(height)

    def _image_keep_mask(self, task: InterleavedBatch, df: pd.DataFrame) -> pd.Series:
        keep_mask = pd.Series(True, index=df.index, dtype=bool)
        image_mask = df["modality"] == "image"
        if not image_mask.any():
            return keep_mask
        for idx, image_bytes in self.iter_materialized_bytes(task=task, df=df, row_mask=image_mask):
            if image_bytes is None:
                keep_mask.loc[idx] = False
                continue
            aspect_ratio = self._image_aspect_ratio(image_bytes)
            if aspect_ratio is None:
                keep_mask.loc[idx] = False
                continue
            if aspect_ratio < self.min_aspect_ratio or aspect_ratio > self.max_aspect_ratio:
                keep_mask.loc[idx] = False
        return keep_mask

    def content_keep_mask(self, task: InterleavedBatch, df: pd.DataFrame) -> pd.Series:
        return self._image_keep_mask(task, df)
