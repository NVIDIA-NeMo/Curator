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

"""CPU postprocess stage: parse model output, align images, build interleaved rows."""

from __future__ import annotations

import io
import json
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import pyarrow as pa
from PIL import Image

from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse._image_transport import image_to_bytes
from nemo_curator.stages.interleaved.pdf.nemotron_parse.page_budget import (
    PROVENANCE_FIELDS,
    ordered_chunk_pages,
    output_version,
)
from nemo_curator.stages.interleaved.pdf.nemotron_parse.validation import align_page_output
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import InterleavedBatch

DEFAULT_MIN_CROP_PX = 10


def crop_to_bbox(
    canvas: Image.Image,
    bbox: list[float] | None,
    proc_size: tuple[int, int],
    min_crop_px: int = DEFAULT_MIN_CROP_PX,
) -> Image.Image | None:
    """Crop a region from the padded canvas using normalized bbox coordinates.

    Returns None if the crop is too small (likely a degenerate bbox).
    """
    if bbox is None:
        return canvas
    proc_h, proc_w = proc_size
    x0 = int(bbox[0] * proc_w)
    y0 = int(bbox[1] * proc_h)
    x1 = int(bbox[2] * proc_w)
    y1 = int(bbox[3] * proc_h)
    x0, x1 = max(0, min(x0, x1)), min(proc_w, max(x0, x1))
    y0, y1 = max(0, min(y0, y1)), min(proc_h, max(y0, y1))
    if x1 - x0 < min_crop_px or y1 - y0 < min_crop_px:
        return None
    return canvas.crop((x0, y0, x1, y1))


def build_metadata_row(sample_id: str, url: str, pdf_name: str, num_pages: int, **details: Any) -> dict[str, Any]:  # noqa: ANN401
    """Return the document-level metadata row, which always sits at position -1."""
    return {
        "sample_id": sample_id,
        "position": -1,
        "modality": "metadata",
        "content_type": "application/json",
        "text_content": json.dumps({"url": url, "pdf_name": pdf_name, "num_pages": num_pages, **details}),
        "binary_content": None,
        "source_ref": None,
        "url": url,
        "page_number": None,
        "pdf_name": pdf_name,
        "element_class": None,
    }


def build_interleaved_rows(  # noqa: PLR0913
    sample_id: str,
    url: str,
    pdf_name: str,
    page_images: list[Image.Image],
    page_outputs: list[list[dict]],
    min_crop_px: int = DEFAULT_MIN_CROP_PX,
    *,
    page_numbers: list[int] | None = None,
    include_metadata: bool = True,
) -> list[dict[str, Any]]:
    """Convert Nemotron-Parse page outputs into interleaved-schema rows.

    Args:
        sample_id: Unique identifier for this PDF.
        url: Source URL of the PDF.
        pdf_name: Original PDF filename.
        page_images: Rendered page images.
        page_outputs: Decoded Parse 3.5 blocks in original image coordinates.
        min_crop_px: Minimum pixel dimension for image crops.
        page_numbers: PDF page index of each image. Defaults to ``0..n-1``.
        include_metadata: Include a document header when projecting whole documents.
    """
    rows = [build_metadata_row(sample_id, url, pdf_name, len(page_images))] if include_metadata else []

    position = 0
    numbers = range(len(page_images)) if page_numbers is None else page_numbers
    for page_num, page_img, elements in zip(numbers, page_images, page_outputs, strict=True):
        for elem in elements:
            cls = elem["class"]
            bbox = elem["bbox"]
            source_ref = json.dumps({"page": page_num, "bbox": bbox})

            if cls == "Picture":
                modality, content_type = "image", "image/png"
                cropped = crop_to_bbox(page_img, bbox, (page_img.height, page_img.width), min_crop_px)
                if cropped is None:
                    continue
                binary = image_to_bytes(cropped)
                if cropped is not page_img:
                    cropped.close()
                text = elem["content"]
            elif cls == "Table":
                modality, content_type = "table", "text/html"
                binary, text = None, elem["content"]
            else:
                modality, content_type = "text", "text/markdown"
                binary, text = None, elem["content"]

            rows.append(
                {
                    "sample_id": sample_id,
                    "position": position,
                    "modality": modality,
                    "content_type": content_type,
                    "text_content": text,
                    "binary_content": binary,
                    "source_ref": source_ref,
                    "url": url,
                    "page_number": page_num,
                    "pdf_name": pdf_name,
                    "element_class": cls,
                }
            )
            position += 1

    return rows


@dataclass
class NemotronParsePostprocessStage(ProcessingStage[InterleavedBatch, InterleavedBatch]):
    """Project decoded Parse 3.5 blocks and page outcomes to interleaved rows.

    min_crop_px sets the minimum dimension for retained image crops.
    """

    proc_size: tuple[int, int] = (2048, 1664)
    min_crop_px: int = DEFAULT_MIN_CROP_PX
    name: str = "nemotron_parse_postprocess"
    resources: Resources = field(default_factory=lambda: Resources(cpus=2.0))

    def ray_stage_spec(self) -> dict[str, Any]:
        # Page chunks are regrouped by document next; an intermediate repartition is redundant.
        return {"is_fanout_stage": False}

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def process(self, task: InterleavedBatch) -> InterleavedBatch | list[InterleavedBatch] | None:
        if task._metadata.get("pdf_page_chunks"):
            return self._process_page_chunks(task)
        return self._process_parse(task)

    def _process_page_chunks(self, task: InterleavedBatch) -> list[InterleavedBatch]:
        if task._metadata.get("parse_mode") != "single":
            msg = "Page budgeting requires served Parse 3.5 single mode"
            raise ValueError(msg)
        by_document: dict[str, list[dict[str, Any]]] = {}
        for page in task.to_pyarrow().to_pylist():
            by_document.setdefault(page.get("document_id"), []).append(page)
        chunks = task._metadata["pdf_page_chunks"]
        if set(by_document) != {chunk["document_id"] for chunk in chunks.values()}:
            msg = "Missing or unexpected document in page-budget postprocessing"
            raise ValueError(msg)
        results = []
        version = output_version(task._metadata)
        shared_metadata = task._metadata.copy()
        for key in ("source_files", "pdf_page_chunks", "partition_index"):
            shared_metadata.pop(key, None)
        for chunk in chunks.values():
            pages = by_document[chunk["document_id"]]
            content, outcomes = [], []
            for page in ordered_chunk_pages(chunk, pages):
                document = json.loads(page["parse_document"]) if page.get("parse_document") else {}
                projected = self._page_rows(page, document)
                for position, row in enumerate(projected, start=len(content)):
                    row.update(document_id=chunk["document_id"], position=position)
                    content.append(row)
                outcomes.append(
                    {
                        "page_number": page["page_number"],
                        "status": "failed" if page.get("materialize_error") else "success",
                        "element_count": len(projected),
                        **({"page_recovery": document["page_recovery"]} if "page_recovery" in document else {}),
                    }
                )
            provenance = {key: chunk[key] for key in PROVENANCE_FIELDS}
            metadata = build_metadata_row(
                chunk["sample_id"],
                pages[0].get("url"),
                chunk["pdf_name"],
                len(pages),
                pdf_provenance={**provenance, "output_version": version},
                page_outcomes=outcomes,
            )
            metadata.update(document_id=chunk["document_id"], materialize_error=None)
            table = align_page_output(pa.Table.from_pylist([metadata, *content]))
            results.append(
                InterleavedBatch(
                    dataset_name=task.dataset_name,
                    data=table,
                    _metadata={
                        **shared_metadata,
                        "source_files": [chunk["source_locator"]],
                        "pdf_document_id": chunk["document_id"],
                        "pdf_chunk": chunk,
                    },
                    _stage_perf=list(task._stage_perf),
                )
            )
        return results

    def _process_parse(self, task: InterleavedBatch) -> InterleavedBatch | None:
        documents: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for page in task.to_pyarrow().to_pylist():
            documents[page["sample_id"]].append(page)
        rows = []
        for sample_id, pages in documents.items():
            first = pages[0]
            rendered = [page for page in pages if page.get("page_number") is not None]
            rendered.sort(key=lambda page: page["page_number"])
            metadata = build_metadata_row(sample_id, first.get("url"), first.get("pdf_name"), len(rendered))
            rows.append({**metadata, "materialize_error": None if rendered else first.get("materialize_error")})
            content = (row for page in rendered for row in self._page_rows(page))
            rows.extend({**row, "position": position} for position, row in enumerate(content))
        if not rows:
            return None
        table = pa.Table.from_pylist(rows)
        # These columns can be all-null in one task. The writer stores populated strings as large_string
        # but all-null ones as string, and the reader cannot merge files that differ.
        for name in ("source_ref", "materialize_error"):
            table = table.set_column(table.schema.get_field_index(name), name, table[name].cast(pa.large_string()))
        return InterleavedBatch(
            dataset_name=task.dataset_name,
            data=table,
            _metadata=task._metadata,
            _stage_perf=task._stage_perf,
        )

    def _page_rows(self, page: dict[str, Any], document: dict | None = None) -> list[dict[str, Any]]:
        common = {key: page.get(key) for key in ("sample_id", "url", "pdf_name", "page_number")}
        if page.get("materialize_error"):
            common.update(
                modality="text",
                content_type=None,
                text_content=None,
                binary_content=None,
                source_ref=json.dumps({"page": page["page_number"]}),
                element_class=None,
                materialize_error=page["materialize_error"],
            )
            return [common]
        blocks = (document if document is not None else json.loads(page["parse_document"]))["blocks"]
        with Image.open(io.BytesIO(page["binary_content"])) as image:
            rows = build_interleaved_rows(
                common["sample_id"],
                common["url"],
                common["pdf_name"],
                [image],
                [blocks],
                min_crop_px=self.min_crop_px,
                page_numbers=[page["page_number"]],
                include_metadata=False,
            )
        for row in rows:
            del row["position"]
            row["materialize_error"] = None
        return rows
