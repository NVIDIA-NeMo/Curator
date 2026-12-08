# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small, serializable provenance contracts for opt-in PDF page budgets."""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import re
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any

import ray

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from nemo_curator.backends.base import NodeInfo, WorkerMetadata

PAGE_BUDGET_SCHEMA = "pdf-page-budget.v1"
EXTRACTION_CONFIG_SCHEMA = "pdf-page-extraction.v1"
PDF_ROW_IDENTITY_FIELDS = ("sample_id", "pdf_name", "document_id")
PROVENANCE_FIELDS = ("document_id", "source_locator", "source_version", "selection_sha256")


class PDFPageExecutionStage:
    """A stage that needs whole-document scheduling and manifest validation."""

    # PDFPageExecutor sets this for the length of its run. A copy sent to a worker carries it.
    _run_by_page_executor = False

    def require_page_executor(self) -> None:
        if not self._run_by_page_executor:
            msg = f"{type(self).__name__} requires PDFPageExecutor"
            raise TypeError(msg)

    def setup_on_node(
        self, _node_info: NodeInfo | None = None, _worker_metadata: WorkerMetadata | None = None
    ) -> None:
        # The Ray backends set a stage up on each node before they dispatch any work.
        self.require_page_executor()

    def xenna_stage_spec(self) -> dict[str, Any]:
        # Xenna, the default backend, reads this before it starts a worker.
        self.require_page_executor()
        return {}

    def require_page_executor_on_worker(self) -> None:
        # A backend can skip node setup, as Ray Data does for a task stage when it ignores the only node.
        # Its worker still reaches the stage here. A direct call on the driver, as in a unit test, does not.
        if ray.is_initialized() and ray.get_runtime_context().worker.mode == ray.WORKER_MODE:
            self.require_page_executor()


class ExtractionConfigMismatchError(ValueError):
    """An admitted extraction contract differs from effective runtime settings."""


def validate_boolean_flags(**flags: object) -> None:
    for name, value in flags.items():
        if type(value) is not bool:
            msg = f"{name} must be a boolean"
            raise TypeError(msg)


def validate_extraction_config(config: dict[str, Any] | None) -> dict[str, Any]:
    """Copy and check a resolved contract; task layout is not part of it."""
    keys = {"schema", "parser", "model", "request", "render", "transport", "projection"}
    if not isinstance(config, dict) or set(config) != keys or config["schema"] != EXTRACTION_CONFIG_SCHEMA:
        msg = "Page budgeting requires a resolved pdf-page-extraction.v1 configuration"
        raise ValueError(msg)
    for key in keys - {"schema"}:
        if not isinstance(config[key], dict) or not config[key]:
            msg = f"Missing extraction configuration section: {key}"
            raise ValueError(msg)
    for section, key in (("parser", "source_sha256"), ("model", "artifacts_sha256")):
        if not is_sha256_hex(config[section].get(key)):
            msg = f"Extraction configuration requires {section}.{key}"
            raise ValueError(msg)
    if not config["parser"].get("version") or not config["model"].get("revision"):
        msg = "Extraction configuration requires parser version and immutable model revision"
        raise ValueError(msg)
    request = config["request"]
    if set(request) != {"model", "stage", "prompt", "generation"} or request["stage"] != "fullpage":
        msg = "Page budgeting requires the resolved served single-mode request"
        raise ValueError(msg)
    if not request["model"] or not request["prompt"] or not isinstance(request["generation"], dict):
        msg = "Extraction request must include model, prompt and generation settings"
        raise ValueError(msg)
    return json.loads(json.dumps(config, sort_keys=True, allow_nan=False))


def parser_package_identity() -> dict[str, str]:
    """Bind the distribution version and ordered Python source inventory."""
    spec = importlib.util.find_spec("nemotron_parse")
    if spec is None or spec.origin is None:
        msg = "The nemotron-parse package is required for page-budget extraction identity"
        raise ValueError(msg)
    root = Path(spec.origin).parent
    digest = hashlib.sha256()
    sources = sorted(root.rglob("*.py"))
    if not sources:
        msg = "Cannot attest nemotron-parse: its Python source inventory is empty"
        raise ValueError(msg)
    for path in sources:
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return {"version": importlib.metadata.version("nemotron-parse"), "source_sha256": digest.hexdigest()}


def identity_digest(value: Any) -> str:  # noqa: ANN401
    """Hash canonical JSON, independent of dictionary insertion order."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def is_sha256_hex(value: object) -> bool:
    """Check the full lowercase SHA-256 representation used for PDF provenance."""
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def document_identity(entry: dict[str, Any]) -> dict[str, str]:
    """Require an explicit canonical locator and immutable source version.

    A caller must supply a version that identifies the actual source bytes
    (for example their SHA256). URL, task size and page-count metadata are not
    identities: changing any of those must not rename the document.
    """
    source = {}
    for key in ("source_locator", "source_version"):
        value = entry.get(key)
        if not isinstance(value, str) or not value.strip() or value != value.strip():
            msg = f"Page budgeting requires a nonempty {key} for {entry.get('file_name')!r}"
            raise ValueError(msg)
        source[key] = value
    return {**source, "document_id": identity_digest(source)}


def valid_page_indices(pages: object) -> bool:
    """A selection has at least one distinct, nonnegative physical page number."""
    return (
        isinstance(pages, list)
        and bool(pages)
        and all(isinstance(page, int) and not isinstance(page, bool) and page >= 0 for page in pages)
        and len(set(pages)) == len(pages)
    )


def selected_pages(entry: dict[str, Any]) -> list[int]:
    """Resolve authoritative page selections without opening or rendering PDFs."""
    count = entry.get("num_pages")
    if count is not None and (isinstance(count, bool) or not isinstance(count, int) or count < 1):
        msg = f"num_pages must be a positive integer for {entry.get('file_name')!r}"
        raise ValueError(msg)
    selection = entry.get("selected_page_indices")
    if selection is not None:
        if not valid_page_indices(selection) or (count is not None and max(selection) >= count):
            msg = f"Invalid selected_page_indices for {entry.get('file_name')!r}"
            raise ValueError(msg)
        return list(selection)
    if count is None:
        msg = f"Page budgeting requires num_pages or selected_page_indices for {entry.get('file_name')!r}"
        raise ValueError(msg)
    return list(range(count))


def iter_manifest_documents(
    manifest_path: str, max_pdfs: int | None, file_name_field: str, *, file_names_field: str | None = None
) -> Iterator[dict[str, Any]]:
    """Read and uniquely identify counted manifest documents in their original order."""
    with open(manifest_path) as manifest:
        records = (json.loads(line) for line in manifest if line.strip())
        for identity, sample, entry in admitted_documents(
            records, file_name_field, max_pdfs, file_names_field=file_names_field
        ):
            yield {**identity, "sample": sample, "entry": entry}


def admitted_documents(
    records: Iterable[dict[str, Any]],
    file_name_field: str,
    max_pdfs: int | None = None,
    *,
    file_names_field: str | None = None,
) -> Iterator[tuple[dict[str, str], str, dict[str, Any]]]:
    """Check unique document and sample identities without changing the manifest items."""
    if max_pdfs is not None and max_pdfs < 0:
        msg = "max_pdfs must be nonnegative"
        raise ValueError(msg)
    seen, samples = set(), set()
    for entry in islice(records, max_pdfs):
        if file_names_field is not None:
            if file_names_field in entry:
                msg = "Page budgeting requires one counted, versioned PDF per manifest record"
                raise ValueError(msg)
            if not entry.get(file_name_field):
                msg = f"Page-budget manifest record lacks a nonempty {file_name_field!r}"
                raise ValueError(msg)
        identity = document_identity(entry)
        key = identity["document_id"]
        sample = entry[file_name_field].rsplit(".", 1)[0]
        if key in seen or sample in samples:
            msg = f"Duplicate document or ambiguous sample_id: {entry[file_name_field]!r}"
            raise ValueError(msg)
        seen.add(key)
        samples.add(sample)
        yield identity, sample, entry


def output_inventory_scope(
    manifest_path: str, max_pdfs: int | None, file_name_field: str
) -> tuple[str, str, int | None, str]:
    """Identify the finalizer for the same manifest selection."""
    return ("pdf_page_budget_validation", str(Path(manifest_path).resolve()), max_pdfs, file_name_field)


def ordered_chunk_pages(chunk: dict[str, Any], pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Check the actual input pages and return them in the admitted selection order."""
    expected = chunk["page_indices"]
    by_number = {page.get("page_number"): page for page in pages}
    if len(pages) != len(expected) or by_number.keys() != set(expected):
        actual = [page.get("page_number") for page in pages]
        msg = f"Missing, duplicate or unexpected physical pages for {chunk['document_id']}: {actual!r}"
        raise ValueError(msg)
    for page in pages:
        if any(page.get(key) != chunk[key] for key in PDF_ROW_IDENTITY_FIELDS):
            msg = f"Page provenance does not match document {chunk['document_id']}"
            raise ValueError(msg)
    return [by_number[number] for number in expected]


def output_version(metadata: dict[str, Any]) -> str:
    """Identify effective served semantics, independent of ignored/layout knobs."""
    config = validate_extraction_config(metadata.get("pdf_extraction_config"))
    return identity_digest({"schema": PAGE_BUDGET_SCHEMA, "extraction": config})


def check_task_extraction_identity(metadata: dict[str, Any], admitted: dict[str, Any] | None, role: str) -> None:
    if admitted is None or output_version(metadata) != output_version({"pdf_extraction_config": admitted}):
        msg = f"Page task does not match this {role}'s admitted extraction identity"
        raise ExtractionConfigMismatchError(msg)
