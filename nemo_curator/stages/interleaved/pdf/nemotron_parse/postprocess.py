# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

"""CPU postprocess stage: parse model output, crop pictures, build interleaved rows."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import pyarrow as pa
from PIL import Image

from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.preprocess import _VERIFIED_BLANK
from nemo_curator.stages.interleaved.pdf.nemotron_parse.utils import (
    DEFAULT_MIN_CROP_PX,
    build_interleaved_rows,
)
from nemo_curator.stages.interleaved.utils.schema import resolve_schema
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import InterleavedBatch
from nemo_curator.tasks.interleaved import INTERLEAVED_SCHEMA

_PDF_SCHEMA = resolve_schema(
    None, {"url": pa.string(), "pdf_name": pa.string(), "page_number": pa.int32(), "element_class": pa.string()}
)


@dataclass
class NemotronParsePostprocessStage(ProcessingStage[InterleavedBatch, InterleavedBatch]):
    """CPU stage: parse raw model output and build the final interleaved schema.

    Reads page images from ``binary_content`` and raw Nemotron-Parse output
    from ``text_content``, then constructs one row per element (text, image,
    table, metadata) in the interleaved schema.

    Parameters
    ----------
    min_crop_px
        Minimum pixel dimension for image crops.  Smaller crops (typically
        degenerate bboxes) are filtered out.
    """

    min_crop_px: int = DEFAULT_MIN_CROP_PX
    name: str = "nemotron_parse_postprocess"
    resources: Resources = field(default_factory=lambda: Resources(cpus=2.0))

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def _tracked_rows(self, pages: pd.DataFrame) -> list[dict[str, Any]]:
        """Keep one physical outcome even when a page has no decoded elements."""
        first = int(pages["position"].iloc[0])
        if (
            pages["position"].tolist() != list(range(first, first + len(pages)))
            or not pages["pdf_name"].eq(pages["pdf_name"].iloc[0]).all()
        ):
            msg = "Tracked pages must be contiguous physical pages from a single PDF"
            raise ValueError(msg)
        sample, url, name = (str(pages[key].iloc[0]) for key in ("sample_id", "url", "pdf_name"))
        rows = build_interleaved_rows(sample, url, name, [], [])
        outcomes = []
        # Keep the PNG buffers in Arrow until the individual page needs decoding.
        images = pages["binary_content"].array
        for index, page in enumerate(pages.drop(columns="binary_content").to_dict("records")):
            number = first + index
            error = page.get("materialize_error")
            partial = page.get("partial_reason")
            elements = []
            if page.get("source_ref") == _VERIFIED_BLANK and not error:
                status, reason = "empty", "verified_blank"
            else:
                png = images[index]
                if not error and page["text_content"] and isinstance(png, bytes) and png:
                    try:
                        with Image.open(io.BytesIO(png)) as image:
                            elements = build_interleaved_rows(
                                sample,
                                url,
                                name,
                                [image],
                                [page["text_content"]],
                                min_crop_px=self.min_crop_px,
                                first_page=number,
                            )[1:]
                    except (ValueError, TypeError, KeyError, IndexError, OSError, OverflowError):
                        error = "decode_error"
                if elements:
                    status, reason = ("partial", partial) if partial else ("populated", None)
                else:
                    status, reason = "failed", error or "no_decoded_blocks"
                    elements = [
                        {
                            "sample_id": sample,
                            "pdf_name": name,
                            "url": url,
                            "modality": "text",
                            "page_number": number,
                            "source_ref": json.dumps({"page": number}),
                            "materialize_error": reason,
                        }
                    ]
            outcomes.append(
                {"page_number": number, "status": status, "reason": reason, "element_count": len(elements)}
            )
            for element in elements:
                element["position"] = len(rows) - 1
                rows.append(element)
        rows[0]["text_content"] = json.dumps(
            {"url": url, "pdf_name": name, "num_pages": len(pages), "page_outcomes": outcomes}
        )
        return rows

    def process(self, task: InterleavedBatch) -> InterleavedBatch | None:
        pages = task.to_pandas()
        tracked = bool(task._metadata.get("track_pages"))

        all_rows: list[dict[str, Any]] = []
        for sample_id, sample_group in pages.groupby("sample_id", sort=False):
            sorted_group = sample_group.sort_values("position")
            if tracked:
                all_rows.extend(self._tracked_rows(sorted_group))
                continue
            url = str(sorted_group["url"].iloc[0])
            pdf_name = str(sorted_group["pdf_name"].iloc[0])

            page_images = [Image.open(io.BytesIO(b)) for b in sorted_group["binary_content"]]
            page_outputs = [str(t) if t else "" for t in sorted_group["text_content"].tolist()]

            all_rows.extend(
                build_interleaved_rows(
                    str(sample_id), url, pdf_name, page_images, page_outputs, min_crop_px=self.min_crop_px
                )
            )

        if not all_rows:
            return None

        if tracked:
            # A task with no picture crops still needs a binary column, not a column of float NaNs.
            data = pa.Table.from_pylist(all_rows, schema=_PDF_SCHEMA)
        else:
            final_df = pd.DataFrame(all_rows)
            for col in INTERLEAVED_SCHEMA.names:
                if col not in final_df.columns:
                    final_df[col] = None
            data = pa.Table.from_pandas(final_df, preserve_index=False)

        return InterleavedBatch(
            dataset_name=task.dataset_name,
            data=data,
            _metadata=task._metadata,
            _stage_perf=task._stage_perf,
        )
