# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate PDF output fields, page outcomes and the files delivered for a manifest."""

from __future__ import annotations

import json
import os
import stat
from collections import Counter
from dataclasses import dataclass, field
from itertools import groupby
from operator import itemgetter
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.page_budget import (
    PDF_ROW_IDENTITY_FIELDS,
    PDFPageExecutionStage,
    identity_digest,
    is_sha256_hex,
    iter_manifest_documents,
    selected_pages,
    valid_page_indices,
    validate_boolean_flags,
)
from nemo_curator.stages.interleaved.utils.schema import align_table
from nemo_curator.tasks import FileGroupTask
from nemo_curator.tasks.interleaved import INTERLEAVED_SCHEMA

PAGE_OUTPUT_SCHEMA = pa.schema(
    [field.with_type(pa.large_string()) if pa.types.is_string(field.type) else field for field in INTERLEAVED_SCHEMA]
    + [
        pa.field("page_number", pa.int64()),
        pa.field("element_class", pa.large_string()),
        pa.field("url", pa.large_string()),
        pa.field("pdf_name", pa.large_string(), nullable=False),
        pa.field("document_id", pa.large_string(), nullable=False),
    ]
)
_row_header = itemgetter("sample_id", "pdf_name")
_COLUMNS = [
    *PDF_ROW_IDENTITY_FIELDS,
    "url",
    "position",
    "modality",
    "page_number",
    "text_content",
    "materialize_error",
]
_FileIdentity = tuple[int, int, int, int, int]


def align_page_output(table: pa.Table) -> pa.Table:
    """Align known PDF fields without silently discarding undeclared columns."""
    if unknown := set(table.column_names) - set(PAGE_OUTPUT_SCHEMA.names):
        msg = f"Undeclared output columns: {sorted(unknown)}"
        raise ValueError(msg)
    return align_table(table, PAGE_OUTPUT_SCHEMA)


def validate_document_rows(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Check the extracted rows and return the decoded document info and its metadata row."""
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
    return info, metadata[0]


def _check_output_version(expected_output_version: str) -> None:
    if not is_sha256_hex(expected_output_version):
        msg = "Final validation requires the admitted expected_output_version SHA256"
        raise ValueError(msg)


def _open_nonblocking(path: str, flags: int) -> int:
    # A path replaced by a FIFO must not block the driver during the local read.
    return os.open(path, flags | getattr(os, "O_NONBLOCK", 0))


def _file_identity(status: os.stat_result) -> _FileIdentity | None:
    if not stat.S_ISREG(status.st_mode):
        return None
    return status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns, status.st_ctime_ns


def _receipt(table: pa.Table) -> dict[str, Any]:
    """Check the published rows and keep what manifest reconciliation compares."""
    rows = table.to_pylist()
    info, metadata = validate_document_rows(rows)
    outcomes = info.pop("page_outcomes")
    return {
        "info": info,
        "pages": [outcome["page_number"] for outcome in outcomes],
        "failed": sum(outcome["status"] == "failed" for outcome in outcomes),
        "sample_id": metadata["sample_id"],
        "pdf_name": metadata["pdf_name"],
        "consistent_urls": all(row["url"] == info.get("url") for row in rows),
    }


def _local_receipt(path: str) -> dict[str, Any] | None:
    # Only the dataset reader interprets URI and Hive paths and diagnoses missing columns.
    if not isinstance(path, str) or "://" in path or "=" in path:
        return None
    try:
        with open(path, "rb", opener=_open_nonblocking) as file:
            identity = _file_identity(os.fstat(file.fileno()))
            if identity is None:
                return None
            with pq.ParquetFile(file) as reader:
                table = reader.read(columns=_COLUMNS, use_threads=False)
                if table.column_names != _COLUMNS or _file_identity(os.stat(path)) != identity:
                    return None
    except (OSError, pa.ArrowException):
        return None
    return _receipt(table)


def validate_page_budget_outputs(  # noqa: PLR0913
    manifest_path: str,
    output_paths: list[str],
    *,
    expected_output_version: str,
    max_pdfs: int | None = None,
    file_name_field: str = "file_name",
    url_field: str = "url",
    stream_page_tasks: bool = False,
) -> dict[str, Any]:
    """Read back published headers and page outcomes against every admitted PDF, including failed pages.

    The driver reads in delivery order. Streaming mode reads regular local Parquet files directly.
    """
    _check_output_version(expected_output_version)
    validate_boolean_flags(stream_page_tasks=stream_page_tasks)
    expected = {}
    for doc in iter_manifest_documents(manifest_path, max_pdfs, file_name_field):
        doc["pages"] = selected_pages(doc["entry"])
        doc["pdf_name"] = doc["entry"][file_name_field]
        doc["url"] = doc.pop("entry").get(url_field, "")
        expected[doc["document_id"]] = doc
    failed = pages = 0
    if len(output_paths) != len(set(output_paths)):
        msg = "Duplicate output paths in delivered inventory"
        raise ValueError(msg)
    for path in output_paths:
        receipt = _local_receipt(path) if stream_page_tasks else None
        if receipt is None:
            receipt = _receipt(pq.read_table(path, columns=_COLUMNS))
        info = receipt["info"]
        provenance = info["pdf_provenance"]
        if provenance.get("output_version") != expected_output_version:
            msg = "Delivered PDF extraction version differs from the admitted expected_output_version"
            raise ValueError(msg)
        key = provenance["document_id"]
        wanted = expected.pop(key, None)
        if wanted is None:
            msg = f"Unexpected or duplicate delivered PDF: {key}"
            raise ValueError(msg)
        if (
            any(provenance[field] != wanted[field] for field in ("source_locator", "source_version"))
            or provenance["selection_sha256"] != identity_digest(wanted["pages"])
            or receipt["pages"] != wanted["pages"]
            or receipt["sample_id"] != wanted["sample"]
            or receipt["pdf_name"] != wanted["pdf_name"]
            or info["url"] != wanted["url"]
            or not receipt["consistent_urls"]
        ):
            msg = f"Delivered PDF does not match original expected inventory: {key}"
            raise ValueError(msg)
        failed += receipt["failed"]
        pages += len(receipt["pages"])
    if expected:
        msg = f"Missing whole PDFs in delivered inventory: {sorted(expected)!r}"
        raise ValueError(msg)
    return {
        "coverage_passed": True,
        "documents": len(output_paths),
        "pages": pages,
        "successful_pages": pages - failed,
        "failed_pages": failed,
        "all_pages_succeeded": failed == 0,
        "extraction_quality_validated": False,
        "output_version": expected_output_version,
    }


@dataclass
class PDFPageBudgetValidationStage(PDFPageExecutionStage, ProcessingStage[FileGroupTask, FileGroupTask]):
    """Reconcile all document file references on the driver, including no results."""

    manifest_path: str
    expected_output_version: str
    max_pdfs: int | None = None
    file_name_field: str = "file_name"
    url_field: str = "url"
    stream_page_tasks: bool = field(default=False, kw_only=True)
    name: str = "pdf_page_budget_validation"
    is_resumable: bool = False

    def __post_init__(self) -> None:
        _check_output_version(self.expected_output_version)

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def process(self, _task: FileGroupTask) -> FileGroupTask:
        msg = "PDFPageBudgetValidationStage requires driver validation with PDFPageExecutor"
        raise RuntimeError(msg)

    def process_batch(self, tasks: list[FileGroupTask]) -> list[FileGroupTask]:
        self.require_page_executor_on_worker()
        if any(not isinstance(task, FileGroupTask) for task in tasks):
            msg = "PDFPageBudgetValidationStage requires FileGroupTask outputs from a writer"
            raise TypeError(msg)
        result = validate_page_budget_outputs(
            self.manifest_path,
            [path for task in tasks for path in task.data],
            expected_output_version=self.expected_output_version,
            max_pdfs=self.max_pdfs,
            file_name_field=self.file_name_field,
            url_field=self.url_field,
            stream_page_tasks=self.stream_page_tasks,
        )
        self._log_metrics(
            {"validated_documents": float(result["documents"]), "validated_pages": float(result["pages"])}
        )
        for task in tasks:
            task._metadata["pdf_page_budget_validation"] = result
        return tasks
