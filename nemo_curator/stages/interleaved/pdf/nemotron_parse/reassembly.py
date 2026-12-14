# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reassemble extracted page ranges without shuffling raw rendered images."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from itertools import groupby
from operator import itemgetter
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.page_budget import (
    PROVENANCE_FIELDS,
    PDFPageExecutionStage,
    identity_digest,
    iter_manifest_documents,
    output_inventory_scope,
    valid_page_indices,
)
from nemo_curator.stages.interleaved.pdf.nemotron_parse.schema import PAGE_OUTPUT_SCHEMA, align_page_output
from nemo_curator.tasks import InterleavedBatch

_MERGE_BUFFER_BYTES = 512 * 1024**2

_row_header = itemgetter("sample_id", "pdf_name")
_CHUNK_IDENTITY_FIELDS = (*PROVENANCE_FIELDS, "total_pages", "sample_id", "pdf_name")


def validate_document_rows(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Check persisted page outcomes against actual extracted content rows."""
    metadata = [row for row in rows if row["modality"] == "metadata"]
    content = [row for row in rows if row["modality"] != "metadata"]
    if len(metadata) != 1 or metadata[0]["position"] != -1:
        msg = "Each document/range must have exactly one metadata row at position -1"
        raise ValueError(msg)
    info = json.loads(metadata[0]["text_content"])
    provenance = info["pdf_provenance"]
    outcomes = info["page_outcomes"]
    indexes = [outcome["page_number"] for outcome in outcomes]
    if (
        not valid_page_indices(indexes)
        or info["num_pages"] != len(indexes)
        or [row["position"] for row in content] != list(range(len(content)))
    ):
        msg = "Invalid page outcomes or document reading order"
        raise ValueError(msg)
    page_numbers = [row["page_number"] for row in content]
    counts = Counter(page_numbers)
    if set(counts) - set(indexes):
        msg = "Extracted content contains an unexpected physical page"
        raise ValueError(msg)
    if [page for page, _ in groupby(page_numbers)] != [page for page in indexes if page in counts]:
        msg = "Extracted content does not follow the declared physical-page selection order"
        raise ValueError(msg)
    failed = {row["page_number"] for row in content if row.get("materialize_error")}
    for outcome in outcomes:
        page = outcome["page_number"]
        if (
            type(outcome["element_count"]) is not int
            or outcome["element_count"] != counts[page]
            or outcome["status"] != ("failed" if page in failed else "success")
        ):
            msg = f"Page outcome does not match delivered elements/failure for page {page}"
            raise ValueError(msg)
    header = _row_header(metadata[0])
    if any(row.get("document_id") != provenance["document_id"] or _row_header(row) != header for row in rows):
        msg = "Mixed document identities in extracted output"
        raise ValueError(msg)
    return info, content


@dataclass
class PDFDocumentMergeStage(PDFPageExecutionStage, ProcessingStage[InterleavedBatch, InterleavedBatch]):
    """Merge a document's extracted ranges once they cover its declared pages.

    With a manifest, admitted ranges can arrive in any order and are held until the document is complete.
    The streaming buffer is limited to 512 MiB of Arrow input buffers.
    Final validation uses the same selection to catch missing documents. The standalone grouped form receives
    all ranges of a document at once. Fan-in is not checkpoint resumable.
    """

    name: str = "pdf_document_merge"
    is_resumable: bool = False
    manifest_path: str | None = field(default=None, kw_only=True)
    max_pdfs: int | None = field(default=None, kw_only=True)
    file_name_field: str = field(default="file_name", kw_only=True)
    _completed_by_id: dict[str, bool] | None = field(default=None, init=False, repr=False)
    _held: dict[str, tuple[int, int, dict[int, InterleavedBatch]]] = field(
        default_factory=dict, init=False, repr=False
    )
    _held_bytes: int = field(default=0, init=False, repr=False)
    _peak_buffered_bytes: int = field(default=0, init=False, repr=False)

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    @property
    def required_finalizer(self) -> str | tuple[str, str, int | None, str]:
        if self.manifest_path is None:
            return "pdf_page_budget_validation"
        return output_inventory_scope(self.manifest_path, self.max_pdfs, self.file_name_field)

    def ray_stage_spec(self) -> dict[str, Any]:
        if self.manifest_path is None:
            return super().ray_stage_spec()
        # Each admitted range contributes once to the same in-memory document inventory.
        return {"is_actor_stage": True, "ray_remote_args": {"max_restarts": 0, "max_task_retries": 0}}

    def num_workers(self) -> int | None:
        return 1 if self.manifest_path is not None else None

    def process(self, _task: InterleavedBatch) -> InterleavedBatch:
        msg = "PDFDocumentMergeStage receives page ranges through process_batch"
        raise RuntimeError(msg)

    def process_batch(self, tasks: list[InterleavedBatch]) -> list[InterleavedBatch]:
        self.require_page_executor_on_worker()
        if len(tasks) == 0:
            return []
        if self.manifest_path is None:
            return [self._merge(tasks)]
        if self._completed_by_id is None:
            self._completed_by_id = {
                doc["document_id"]: False
                for doc in iter_manifest_documents(self.manifest_path, self.max_pdfs, self.file_name_field)
            }
        documents = []
        for task in tasks:
            chunk = task._metadata["pdf_chunk"]
            document_id = chunk["document_id"]
            completed = self._completed_by_id.get(document_id)
            if completed is None:
                msg = f"Unexpected PDF range outside the admitted manifest: {document_id}"
                raise ValueError(msg)
            pages, document_bytes, ranges = self._held.get(document_id, (0, 0, {}))
            if completed or chunk["offset"] in ranges:
                msg = "PDF chunks must cover consecutive, nonoverlapping ranges of one versioned document"
                raise ValueError(msg)
            table = task.to_pyarrow()
            # Count backing buffers, including buffers kept alive by sliced columns.
            chunk_bytes = table.get_total_buffer_size()
            buffered_bytes = self._held_bytes + chunk_bytes
            if buffered_bytes > _MERGE_BUFFER_BYTES:
                msg = (
                    f"Streaming PDF merge needs {buffered_bytes:,} bytes for input buffers "
                    f"(limit {_MERGE_BUFFER_BYTES:,} bytes) while receiving {chunk['pdf_name']!r}. "
                    "Retry with a smaller manifest shard and a fresh output directory, or use grouped execution."
                )
                raise MemoryError(msg)
            self._peak_buffered_bytes = max(self._peak_buffered_bytes, buffered_bytes)
            task.data = table
            ranges[chunk["offset"]] = task
            pages += len(chunk["page_indices"])
            if pages < chunk["total_pages"]:
                self._held[document_id] = pages, document_bytes + chunk_bytes, ranges
                self._held_bytes = buffered_bytes
            else:
                documents.append(self._merge(list(ranges.values())))
                self._held.pop(document_id, None)
                self._held_bytes -= document_bytes
                self._completed_by_id[document_id] = True
                self._log_metric("merge_buffer_peak_bytes", float(self._peak_buffered_bytes))
        return documents

    def _merge(self, tasks: list[InterleavedBatch]) -> InterleavedBatch:
        ordered = sorted(tasks, key=lambda task: task._metadata["pdf_chunk"]["offset"])
        first = ordered[0]._metadata["pdf_chunk"]
        content, outcomes = [], []
        position = 0
        metadata_row = document_info = merged = None
        for task in ordered:
            chunk = task._metadata["pdf_chunk"]
            if any(chunk[key] != first[key] for key in _CHUNK_IDENTITY_FIELDS) or chunk["offset"] != len(outcomes):
                msg = "PDF chunks must cover consecutive, nonoverlapping ranges of one versioned document"
                raise ValueError(msg)
            table = align_page_output(task.to_pyarrow())
            rows = table.drop(["binary_content"]).to_pylist()
            info, elements = validate_document_rows(rows)
            if [outcome["page_number"] for outcome in info["page_outcomes"]] != chunk["page_indices"]:
                msg = "Chunk outcomes do not match the selected physical pages"
                raise ValueError(msg)
            chunk_metadata = next(row for row in rows if row["modality"] == "metadata")
            if document_info is None:
                document_info, metadata_row = info, chunk_metadata
            elif info["pdf_provenance"] != document_info["pdf_provenance"] or _row_header(
                chunk_metadata
            ) != _row_header(metadata_row):
                msg = "Inconsistent document identities or source/parser versions across PDF chunks"
                raise ValueError(msg)
            outcomes.extend(info["page_outcomes"])
            # A complete range already has document-relative positions. Reuse only a canonical header.
            if (
                len(ordered) == 1
                and rows[0] is chunk_metadata
                and not table["modality"].null_count
                and not table["binary_content"][0].is_valid
                and chunk_metadata["text_content"] == json.dumps({**info, "num_pages": len(outcomes)})
            ):
                merged = table
                continue
            element_table = table.filter(pc.not_equal(table["modality"], "metadata"))
            element_table = element_table.set_column(
                element_table.schema.get_field_index("position"),
                PAGE_OUTPUT_SCHEMA.field("position"),
                pa.array(range(position, position + len(elements)), type=pa.int32()),
            )
            content.append(element_table)
            position += len(elements)
        indexes = [outcome["page_number"] for outcome in outcomes]
        if (
            len(indexes) != first["total_pages"]
            or len(set(indexes)) != len(indexes)
            or identity_digest(indexes) != first["selection_sha256"]
        ):
            msg = "Incomplete or substituted PDF page selection; refusing to emit a partial document"
            raise ValueError(msg)
        if merged is None:
            document_info.update(num_pages=len(indexes), page_outcomes=outcomes)
            metadata_row["text_content"] = json.dumps(document_info)
            metadata_table = pa.Table.from_pylist([metadata_row], schema=PAGE_OUTPUT_SCHEMA)
            merged = pa.concat_tables([metadata_table, *content])
        output_id = identity_digest([first["document_id"], first["selection_sha256"], document_info["pdf_provenance"]])
        self._log_metrics({"merged_chunks": float(len(ordered)), "merged_pages": float(len(indexes))})
        return InterleavedBatch(
            dataset_name=ordered[0].dataset_name,
            data=merged,
            _metadata={
                **{
                    key: value
                    for key, value in ordered[0]._metadata.items()
                    if key not in {"pdf_page_chunks", "pdf_chunk", "partition_index"}
                },
                "source_files": [first["source_locator"]],
                "output_file_id": output_id,
            },
            _stage_perf=[stat for task in ordered for stat in task._stage_perf],
        )
