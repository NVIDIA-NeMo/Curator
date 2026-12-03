# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared PDF, served-parser and page-budget test fixtures."""

import base64
import io
import json
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict
from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pyarrow as pa
import pytest
from PIL import Image

from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.interleaved.io import InterleavedParquetWriterStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.composite import NemotronParsePDFReader
from nemo_curator.stages.interleaved.pdf.nemotron_parse.extraction import parser_package_identity
from nemo_curator.stages.interleaved.pdf.nemotron_parse.page_budget import output_version
from nemo_curator.stages.interleaved.pdf.nemotron_parse.partitioning import PDFPartitioningStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.postprocess import NemotronParsePostprocessStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.schema import PAGE_OUTPUT_SCHEMA
from nemo_curator.stages.interleaved.pdf.nemotron_parse.utils import image_to_bytes
from nemo_curator.stages.interleaved.pdf.nemotron_parse.validation import PDFPageBudgetValidationStage
from nemo_curator.tasks import EmptyTask, FileGroupTask, InterleavedBatch

TABLE = r"<x_0.1><y_0.1>\begin{tabular}{cc}A & B\\1 & 2\end{tabular}<x_0.9><y_0.9><class_Table>"

TEST_EXTRACTION_CONFIG = {
    "schema": "pdf-page-extraction.v1",
    "parser": {"version": "test-parser", "source_sha256": "a" * 64},
    "model": {"revision": "test-immutable-model", "artifacts_sha256": "b" * 64},
    "request": {
        "model": "model@immutable",
        "stage": "fullpage",
        "prompt": "test prompt",
        "generation": {"max_tokens": 8744, "temperature": 0.2, "seed": 0},
    },
    "render": {
        "dpi": 300,
        "proc_size": [2048, 1664],
        "timeout_s": 60,
        "recovery_budget_s": 120,
        "retry_timeout_s": 60,
        "max_attempts": 7,
    },
    "transport": {"request_timeout_s": 300.0, "max_retries": 3, "retry_base_delay_s": 1.0},
    "projection": {"schema": "pdf-page-budget.v1", "min_crop_px": 10},
}
TEST_OUTPUT_VERSION = output_version({"pdf_extraction_config": TEST_EXTRACTION_CONFIG})


reader_with_manifest = partial(NemotronParsePDFReader, manifest_path="input.jsonl")
served_reader = partial(reader_with_manifest, parse_mode="single", inference_server_endpoint="http://unused/v1")
page_reader = partial(served_reader, pages_per_task=64, page_budget_extraction_config=TEST_EXTRACTION_CONFIG)


def fullpage_request(model: str, prompt: str, settings: dict) -> dict:
    from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import _server_generation_config

    generation = _server_generation_config({**settings, "skip_special_tokens": False})
    return {"model": model, "stage": "fullpage", "prompt": prompt, "generation": asdict(generation)}


def served_extraction_config(package: ModuleType) -> dict:
    return {
        **TEST_EXTRACTION_CONFIG,
        "parser": parser_package_identity(),
        "request": fullpage_request("served", package.PROMPT, asdict(package.GenerationSettings())),
    }


def chat_request_spec(name: str, properties: dict, **schemas: dict) -> dict:
    """Build an OpenAPI request route whose body points to a named schema."""
    body = {"content": {"application/json": {"schema": {"$ref": f"#/components/schemas/{name}"}}}}
    return {
        "paths": {"/v1/chat/completions": {"post": {"requestBody": body}}},
        "components": {"schemas": {name: {"properties": properties}, **schemas}},
    }


def request_colour(image_url: str) -> tuple[int, int, int]:
    with Image.open(io.BytesIO(base64.b64decode(image_url.split(",", 1)[1]))) as image:
        return image.convert("RGB").getpixel((0, 0))


def serve_colours(
    endpoint: SimpleNamespace, before_reply: Callable | None = None, *, refused: tuple | None = None, step: int = 1
) -> None:
    """Answer with the page's colour so requests and retained output can be matched independently."""

    def respond(image_url: str) -> tuple[int, str]:
        colour = tuple(round(channel / step) for channel in request_colour(image_url))
        if before_reply is not None:
            before_reply(colour)
        answer = "<x_0.1><y_0.1>CELL-{}-{}-{}<x_0.9><y_0.9><class_Text>".format(*colour)
        return (400 if colour == refused else 200), answer

    endpoint.respond = respond


@contextmanager
def stage_lifecycle(stage: ProcessingStage, *, setup: bool = False) -> Iterator[None]:
    """Set up the stage when requested and tear it down even if a test assertion fails."""
    if setup:
        stage.setup()
    try:
        yield
    finally:
        stage.teardown()


def blank_pdf(page_sizes: list[tuple[int, int]]) -> bytes:
    pdfium = pytest.importorskip("pypdfium2")
    with io.BytesIO() as stream, closing(pdfium.PdfDocument.new()) as pdf:
        for width, height in page_sizes:
            pdf.new_page(width, height).close()
        pdf.save(stream)
        return stream.getvalue()


def warn_writer(path: Path, **kwargs) -> InterleavedParquetWriterStage:
    return InterleavedParquetWriterStage(
        path=str(path), materialize_on_write=False, on_materialize_error="warn", **kwargs
    )


def page_output_writer(path: Path, *, use_output_file_id: bool = True) -> InterleavedParquetWriterStage:
    return warn_writer(
        path,
        schema=PAGE_OUTPUT_SCHEMA,
        reject_unknown_columns=True,
        atomic_local_write=True,
        use_output_file_id=use_output_file_id,
        mode="error",
    )


def page_validator(
    manifest: Path, *, expected_output_version: str = TEST_OUTPUT_VERSION, **options
) -> PDFPageBudgetValidationStage:
    return PDFPageBudgetValidationStage(str(manifest), expected_output_version, **options)


def manifest_task(*records: dict, metadata: dict | None = None) -> FileGroupTask:
    return FileGroupTask(
        dataset_name="test",
        data=[json.dumps(record) for record in records],
        _metadata={} if metadata is None else metadata,
    )


def pdf(name: str, pages: int = 1) -> dict:
    return {"file_name": name, "num_pages": pages}


def write_manifest(tmp_path: Path, entries: list[dict]) -> Path:
    manifest = tmp_path / "manifest.jsonl"
    records = [
        {
            "source_locator": f"file:///corpus/{entry['file_name']}",
            "source_version": "test-immutable-version",
            "url": "https://example.test/document",
            **entry,
        }
        for entry in entries
    ]
    manifest.write_text("".join(json.dumps(entry) + "\n" for entry in records))
    return manifest


def partition(tmp_path: Path, entries: list[dict], size: int = 64, pdfs: int = 8) -> tuple[Path, list]:
    manifest = write_manifest(tmp_path, entries)
    tasks = PDFPartitioningStage(manifest_path=str(manifest), pages_per_task=size, pdfs_per_task=pdfs).process(
        EmptyTask()
    )
    return manifest, tasks


def physical_pages(task: FileGroupTask) -> Iterator[dict]:
    for serialized in task.data:
        entry = json.loads(serialized)
        chunk = entry["_page_chunk"]
        for page in chunk["page_indices"]:
            yield {
                "sample_id": chunk["sample_id"],
                "document_id": chunk["document_id"],
                "pdf_name": entry["file_name"],
                "url": entry["url"],
                "page_number": page,
            }


def parsed_pages(task: FileGroupTask, content: Callable[[int], dict], **metadata) -> InterleavedBatch:
    """Build the page inputs to postprocessing from a real partitioner's physical page identities."""
    rows = [{**source, **content(source["page_number"])} for source in physical_pages(task)]
    return InterleavedBatch(
        dataset_name="test",
        data=pa.Table.from_pylist(rows),
        _metadata={
            **task._metadata,
            "parse_mode": "single",
            "pdf_extraction_config": TEST_EXTRACTION_CONFIG,
            **metadata,
        },
    )


def project(
    task: FileGroupTask,
    *,
    failed: set[int] | None = None,
    no_elements: set[int] | None = None,
    text_only: set[int] | None = None,
) -> list[InterleavedBatch]:
    failed, no_elements = failed or set(), no_elements or set()

    def content(page: int) -> dict:
        blocks = [
            {"class": "Text", "bbox": [0.1, 0.1, 0.9, 0.9], "content": f"page {page}"},
            {"class": "Table", "bbox": [0.1, 0.1, 0.9, 0.9], "content": "<table/>"},
            {"class": "Picture", "bbox": [0.1, 0.1, 0.9, 0.9], "content": "picture"},
        ]
        if text_only is not None and page in text_only:
            blocks = blocks[:1]
        if page in no_elements:
            blocks = [{"class": "Picture", "bbox": [0, 0, 0, 0], "content": ""}]
        error = json.dumps({"stage": "fullpage", "type": "GenerationError", "message": "retained"})
        return {
            "binary_content": image_to_bytes(Image.new("RGB", (20, 20), (page % 256, 0, 0))),
            "parse_document": None if page in failed else json.dumps({"blocks": blocks}),
            "materialize_error": error if page in failed else None,
        }

    return NemotronParsePostprocessStage().process(parsed_pages(task, content, model_path="model@immutable"))


def projected_ranges(
    tmp_path: Path, entries: list[dict], size: int = 64, **outcomes
) -> tuple[Path, list[InterleavedBatch]]:
    """Partition the manifest and run real postprocessing on every range."""
    manifest, tasks = partition(tmp_path, entries, size)
    return manifest, [chunk for task in tasks for chunk in project(task, **outcomes)]


@contextmanager
def edit_page_rows(batch: InterleavedBatch, *, renumber: bool = False) -> Iterator[tuple[dict, list[dict]]]:
    """Edit projected rows, optionally restoring contiguous positions before rebuilding the Arrow table."""
    rows = batch.data.to_pylist()
    info = json.loads(rows[0]["text_content"])
    yield info, rows
    if renumber:
        for position, row in enumerate(rows[1:]):
            row["position"] = position
    rows[0]["text_content"] = json.dumps(info)
    batch.data = pa.Table.from_pylist(rows, schema=batch.data.schema)
