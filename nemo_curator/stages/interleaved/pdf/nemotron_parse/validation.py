# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent manifest-to-Parquet reconciliation for bounded PDF experiments."""

from __future__ import annotations

import math
import os
import stat
from contextlib import closing, suppress
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

import pyarrow as pa
import pyarrow.parquet as pq
import ray
from ray.exceptions import RayError
from ray.util.client import ray as ray_client
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.page_budget import (
    PDF_ROW_IDENTITY_FIELDS,
    identity_digest,
    iter_manifest_documents,
    output_inventory_scope,
    selected_pages,
    validate_boolean_flags,
)
from nemo_curator.stages.interleaved.pdf.nemotron_parse.reassembly import validate_document_rows
from nemo_curator.tasks import FileGroupTask
from nemo_curator.utils.hash_utils import is_sha256_hex

if TYPE_CHECKING:
    from collections.abc import Generator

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
_LocalReceipt = tuple[_FileIdentity, dict[str, Any]]


def _check_output_version(expected_output_version: str) -> None:
    if not is_sha256_hex(expected_output_version):
        msg = "Final validation requires the admitted expected_output_version SHA256"
        raise ValueError(msg)


def _open_nonblocking(path: str, flags: int) -> int:
    # A path replaced by a FIFO must not block the driver while it checks a worker's read.
    return os.open(path, flags | getattr(os, "O_NONBLOCK", 0))


def _file_identity(fd: int) -> _FileIdentity | None:
    status = os.fstat(fd)
    if not stat.S_ISREG(status.st_mode):
        return None
    return status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns, status.st_ctime_ns


def _receipt(table: pa.Table) -> dict[str, Any]:
    """Check the published rows and keep what manifest reconciliation compares."""
    rows = table.to_pylist()
    info, _ = validate_document_rows(rows)
    outcomes = info.pop("page_outcomes")
    return {
        "info": info,
        "pages": [outcome["page_number"] for outcome in outcomes],
        "failed": sum(outcome["status"] == "failed" for outcome in outcomes),
        "sample_id": rows[0]["sample_id"],
        "pdf_name": rows[0]["pdf_name"],
        "consistent_urls": all(row["url"] == info.get("url") for row in rows),
    }


def _local_receipt(path: str) -> _LocalReceipt | None:
    # Only the dataset reader interprets URI and Hive paths and diagnoses missing columns.
    if not isinstance(path, str) or "://" in path or "=" in path:
        return None
    try:
        with open(path, "rb", opener=_open_nonblocking) as file:
            identity = _file_identity(file.fileno())
            if identity is None:
                return None
            with pq.ParquetFile(file) as reader:
                table = reader.read(columns=_COLUMNS, use_threads=False)
                if table.column_names != _COLUMNS or _file_identity(file.fileno()) != identity:
                    return None
    except (OSError, pa.ArrowException):
        return None
    return identity, _receipt(table)


def _file_receipt(path: str, *, direct_read: bool = True) -> dict[str, Any]:
    if direct_read and (local := _local_receipt(path)) is not None:
        return local[1]
    return _receipt(pq.read_table(path, columns=_COLUMNS))


def _driver_receipt(path: str, worker_result: _LocalReceipt | None) -> dict[str, Any]:
    if worker_result is not None:
        identity, receipt = worker_result
        with suppress(OSError), open(path, "rb", opener=_open_nonblocking) as file:
            if _file_identity(file.fileno()) == identity:
                return receipt
    return _file_receipt(path)


@ray.remote(num_cpus=1)
class _ReceiptReader:
    def read(self, paths: list[str]) -> list[_LocalReceipt | None]:
        """Read an ordered share. The driver retries any unreadable file on its own filesystem."""
        receipts: list[_LocalReceipt | None] = []
        for path in paths:
            try:
                receipts.append(_local_receipt(path))
            except Exception:  # noqa: BLE001 - Reproduce any file error in the calling process.
                receipts.append(None)
        return receipts


def _retire_reader(actor: ray.actor.ActorHandle, reference: ray.ObjectRef | None) -> list[_LocalReceipt | None] | None:
    """Take a ready result when requested and release the reader's CPU on every exit."""
    try:
        return ray.get(reference, timeout=0) if reference is not None else None
    except RayError:
        return None
    finally:
        with suppress(RayError):
            ray.kill(actor)


def _output_receipts(output_paths: list[str], *, stream_page_tasks: bool) -> Generator[dict[str, Any], None, None]:
    """Read in delivery order, accepting only worker results ready at the driver's turn."""
    if not stream_page_tasks:
        yield from (_file_receipt(path, direct_read=False) for path in output_paths)
        return
    cpus = 0
    if (
        len(output_paths) > 1
        and ray.is_initialized()
        and not ray_client.is_connected()
        and all(isinstance(path, str) and os.path.isabs(path) for path in output_paths)
    ):
        with suppress(RayError):
            cpus = int(ray.available_resources().get("CPU", 0))
    if cpus <= 1:
        yield from map(_file_receipt, output_paths)
        return

    size = math.ceil(len(output_paths) / cpus)
    shares = [output_paths[start : start + size] for start in range(0, len(output_paths), size)]
    pending = {}
    try:
        # Output paths are interpreted on the driver's filesystem, including paths on local disks.
        with suppress(RayError):
            local = NodeAffinitySchedulingStrategy(node_id=ray.get_runtime_context().get_node_id(), soft=False)
            reader = _ReceiptReader.options(scheduling_strategy=local)
            for index, share in enumerate(shares[1:], start=1):
                worker = reader.remote()
                try:
                    pending[index] = worker, worker.read.remote(share)
                except BaseException:
                    _retire_reader(worker, None)
                    raise

        for index, share in enumerate(shares):
            receipts = _retire_reader(*pending.pop(index)) if index in pending else None
            if receipts is None:
                yield from map(_file_receipt, share)
            else:
                yield from (_driver_receipt(path, receipt) for path, receipt in zip(share, receipts, strict=True))
    finally:
        for worker, _ in pending.values():
            _retire_reader(worker, None)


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

    Reads follow delivery order. Streaming mode can share local files across Ray workers on the driver's node.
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
    with closing(_output_receipts(output_paths, stream_page_tasks=stream_page_tasks)) as receipts:
        for receipt in receipts:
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
class PDFPageBudgetValidationStage(ProcessingStage[FileGroupTask, FileGroupTask]):
    """Reconcile all document file references on the driver, including no results."""

    manifest_path: str
    expected_output_version: str
    max_pdfs: int | None = None
    file_name_field: str = "file_name"
    url_field: str = "url"
    stream_page_tasks: bool = field(default=False, kw_only=True)
    name: str = "pdf_page_budget_validation"
    is_resumable: bool = False
    finalizes: ClassVar[str] = "pdf_page_budget_validation"

    def __post_init__(self) -> None:
        _check_output_version(self.expected_output_version)

    @property
    def finalizes_scope(self) -> tuple[str, str, int | None, str]:
        return output_inventory_scope(self.manifest_path, self.max_pdfs, self.file_name_field)

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def ray_stage_spec(self) -> dict[str, Any]:
        return {"run_on_driver": True}

    def process(self, _task: FileGroupTask) -> FileGroupTask:
        msg = "PDFPageBudgetValidationStage requires driver validation with RayDataExecutor"
        raise RuntimeError(msg)

    def process_batch(self, tasks: list[FileGroupTask]) -> list[FileGroupTask]:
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
