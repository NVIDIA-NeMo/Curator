# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reconcile served Parse 3.5 Parquet rows with the selected physical pages."""

from __future__ import annotations

import json
from collections import Counter
from itertools import groupby
from operator import itemgetter
from typing import TYPE_CHECKING, Any, Literal

import pyarrow.compute as pc
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, NonNegativeInt, PositiveInt, TypeAdapter

if TYPE_CHECKING:
    from collections.abc import Iterator


class _Outcome(BaseModel):
    model_config = ConfigDict(strict=True)
    page_number: NonNegativeInt
    status: Literal["populated", "partial", "empty", "failed"]
    reason: str | None
    element_count: NonNegativeInt


class _Document(BaseModel):
    model_config = ConfigDict(strict=True)
    pdf_name: str
    num_pages: PositiveInt
    page_outcomes: list[_Outcome]


def _rows(path: str) -> Iterator[dict[str, Any]]:
    # Read binary lengths without copying each image payload into Python.
    columns = [
        "pdf_name",
        "sample_id",
        "position",
        "page_number",
        "source_ref",
        "modality",
        "materialize_error",
        "text_content",
        "binary_content",
    ]
    with pq.ParquetFile(path) as reader:
        for batch in reader.iter_batches(batch_size=2048, columns=columns):
            if batch.schema.names != columns:
                msg = f"Missing Parse 3.5 columns in {path}"
                raise ValueError(msg)
            sizes = pc.call_function("binary_length", [batch.column("binary_content")]).to_pylist()
            for row, size in zip(batch.select(columns[:-1]).to_pylist(), sizes, strict=True):
                row["has_binary"] = bool(size)
                yield row


def _validate_page(outcome: _Outcome, rows: list[dict[str, Any]]) -> bool:
    if len(rows) != outcome.element_count:
        return False
    if outcome.status == "empty":
        return not rows and outcome.reason == "verified_blank"
    if not rows:
        return False
    has_content = any(row["has_binary"] or (row["text_content"] or "").strip() for row in rows)
    if outcome.status == "failed":
        return (
            len(rows) == 1
            and not has_content
            and bool(outcome.reason)
            and rows[0]["materialize_error"] == outcome.reason
        )
    valid_reason = (
        outcome.reason in {"length", "repetition"} if outcome.status == "partial" else outcome.reason is None
    )
    return has_content and valid_reason and all(row["materialize_error"] is None for row in rows)


def _document_statuses(name: str, count: int, group: Iterator[dict[str, Any]]) -> Iterator[str]:
    header = next(group)
    if header["modality"] != "metadata" or header["position"] != -1:
        msg = f"Missing metadata for {name}"
        raise ValueError(msg)
    doc = _Document.model_validate_json(header["text_content"])
    sample = name.rsplit(".", 1)[0]
    if (
        doc.pdf_name != name
        or header["sample_id"] != sample
        or doc.num_pages != count
        or len(doc.page_outcomes) != count
    ):
        msg = f"PDF identity or selected page count mismatch: {name}"
        raise ValueError(msg)
    position = 0
    for number, outcome in enumerate(doc.page_outcomes):
        rows = []
        for _ in range(outcome.element_count):
            row = next(group, None)
            ref = json.loads(row["source_ref"] or "{}") if row else {}
            if (
                not row
                or row["position"] != position
                or row["modality"] == "metadata"
                or row["page_number"] != number
                or row["sample_id"] != sample
                or not isinstance(ref, dict)
                or type(ref.get("page")) is not int
                or ref["page"] != number
            ):
                msg = f"Missing or misplaced element {position} in {name} on page {number}"
                raise ValueError(msg)
            rows.append(row)
            position += 1
        if outcome.page_number != number or not _validate_page(outcome, rows):
            msg = f"Inconsistent page outcome in {name} on page {number}"
            raise ValueError(msg)
        yield outcome.status
    if next(group, None) is not None:
        msg = f"Unexpected extra elements in {name}"
        raise ValueError(msg)


def validate_page_outputs(expected_pages: dict[str, int], output_paths: list[str]) -> dict[str, int]:
    """Check complete physical coverage and report outcomes, including failures.

    Args:
        expected_pages: Manifest filenames mapped to selected page counts after applying max_pages.
        output_paths: Parquets from the interleaved writer, with each PDF in one contiguous group.

    Returns:
        Counts of populated, partial, empty and failed pages. Coverage is not a quality judgment.

    Raises:
        ValueError: If a document, page or element is missing, duplicated or inconsistent.
    """
    pending = TypeAdapter(dict[str, PositiveInt]).validate_python(expected_pages, strict=True)
    totals: Counter[str] = Counter()
    if not pending or not output_paths:
        msg = "Expected a nonempty PDF inventory and Parquet paths"
        raise ValueError(msg)
    for path in output_paths:
        for name, group in groupby(_rows(path), itemgetter("pdf_name")):
            if name not in pending:
                msg = f"Unexpected or duplicate PDF: {name}"
                raise ValueError(msg)
            totals.update(_document_statuses(name, pending.pop(name), group))
    if pending:
        msg = f"Missing output for {len(pending)} PDFs, including {next(iter(pending))}"
        raise ValueError(msg)
    return dict(totals)
