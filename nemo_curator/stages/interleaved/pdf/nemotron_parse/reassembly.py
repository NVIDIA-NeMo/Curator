# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reassemble extracted page ranges without shuffling raw rendered images."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.page_budget import (
    PDF_ROW_IDENTITY_FIELDS,
    PROVENANCE_FIELDS,
    PDFPageExecutionStage,
    identity_digest,
    iter_manifest_documents,
)
from nemo_curator.stages.interleaved.pdf.nemotron_parse.validation import (
    PAGE_OUTPUT_SCHEMA,
    align_page_output,
    validate_document_rows,
)
from nemo_curator.tasks import InterleavedBatch

_MERGE_BUFFER_BYTES = 512 * 1024**2

_CHUNK_IDENTITY_FIELDS = (*PROVENANCE_FIELDS, "total_pages", "sample_id", "pdf_name")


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
            info, chunk_metadata = validate_document_rows(rows)
            if [outcome["page_number"] for outcome in info["page_outcomes"]] != chunk["page_indices"]:
                msg = "Chunk outcomes do not match the selected physical pages"
                raise ValueError(msg)
            if document_info is None:
                document_info, metadata_row = info, chunk_metadata
            elif info["pdf_provenance"] != document_info["pdf_provenance"] or any(
                chunk_metadata[key] != metadata_row[key] for key in PDF_ROW_IDENTITY_FIELDS
            ):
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
            # Validation requires exactly one metadata row per range.
            end = position + len(rows) - 1
            element_table = table.filter(pc.not_equal(table["modality"], "metadata"))
            element_table = element_table.set_column(
                element_table.schema.get_field_index("position"),
                PAGE_OUTPUT_SCHEMA.field("position"),
                pa.array(range(position, end), type=pa.int32()),
            )
            content.append(element_table)
            position = end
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
