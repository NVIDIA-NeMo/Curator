# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared PDF, served-parser and page-budget test helpers."""

import base64
import io
import json
import os
import zipfile
from collections.abc import Callable, Collection, Iterable, Iterator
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
from nemo_curator.stages.interleaved.pdf.nemotron_parse._image_transport import image_to_bytes
from nemo_curator.stages.interleaved.pdf.nemotron_parse.composite import NemotronParsePDFReader
from nemo_curator.stages.interleaved.pdf.nemotron_parse.page_budget import output_version, parser_package_identity
from nemo_curator.stages.interleaved.pdf.nemotron_parse.partitioning import PDFPartitioningStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.postprocess import NemotronParsePostprocessStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.reassembly import PDFDocumentMergeStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.validation import PDFPageBudgetValidationStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.writer import PDFPageParquetWriter
from nemo_curator.tasks import EmptyTask, FileGroupTask, InterleavedBatch
from tests.utils.nemotron_parse_pdf_helpers import TEST_EXTRACTION_CONFIG, write_manifest

TABLE = r"<x_0.1><y_0.1>\begin{tabular}{cc}A & B\\1 & 2\end{tabular}<x_0.9><y_0.9><class_Table>"

TEST_OUTPUT_VERSION = output_version({"pdf_extraction_config": TEST_EXTRACTION_CONFIG})


reader_with_manifest = partial(NemotronParsePDFReader, manifest_path="input.jsonl")
served_reader = partial(reader_with_manifest, parse_mode="single", inference_server_endpoint="http://unused/v1")
page_reader = partial(served_reader, pages_per_task=64, page_budget_extraction_config=TEST_EXTRACTION_CONFIG)


def fullpage_request(model: str, prompt: str, settings: dict) -> dict:
    from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import _server_generation_config

    generation = _server_generation_config({**settings, "skip_special_tokens": False})
    return {"model": model, "stage": "fullpage", "prompt": prompt, "generation": asdict(generation)}


def served_page_reader(
    package: ModuleType, manifest: Path, pdf_dir: Path, endpoint: str, **options
) -> NemotronParsePDFReader:
    config = {
        **TEST_EXTRACTION_CONFIG,
        "parser": parser_package_identity(),
        "request": fullpage_request("served", package.PROMPT, asdict(package.GenerationSettings())),
    }
    reader = page_reader(
        manifest_path=str(manifest),
        pdf_dir=str(pdf_dir),
        inference_server_endpoint=endpoint,
        page_budget_extraction_config=config,
        inference_server_model_name="served",
        inference_server_client_num_workers=1,
        **options,
    )
    # A prestarted Ray worker needs the parser path provided by the driver fixture.
    if pythonpath := os.environ.get("PYTHONPATH"):
        reader.with_({reader._inference.name: {"runtime_env": {"env_vars": {"PYTHONPATH": pythonpath}}}})
    return reader


def chat_request_spec(name: str, properties: dict, **schemas: dict) -> dict:
    """Build an OpenAPI request route whose body points to a named schema."""
    body = {"content": {"application/json": {"schema": {"$ref": f"#/components/schemas/{name}"}}}}
    return {
        "paths": {"/v1/chat/completions": {"post": {"requestBody": body}}},
        "components": {"schemas": {name: {"properties": properties}, **schemas}},
    }


def write_cc_pdf_zip(root: Path, content: bytes) -> None:
    directory = root / "0000-0999"
    directory.mkdir()
    with zipfile.ZipFile(directory / "0001.zip", "w") as archive:
        archive.writestr("0001234.pdf", content)


def write_pdf_jsonl(path: Path, pdfs: Iterable[bytes]) -> list[int]:
    """Write one base64 PDF per record and return its starting byte offset."""
    offsets = []
    with path.open("wb") as stream:
        for pdf in pdfs:
            offsets.append(stream.tell())
            record = {"content": base64.b64encode(pdf).decode("ascii")}
            stream.write((json.dumps(record) + "\n").encode())
    return offsets


def write_colour_pdf(path: Path, colours: Iterable[str | tuple[int, ...]], size: tuple[int, int] = (37, 29)) -> None:
    first, *rest = (Image.new("RGB", size, colour) for colour in colours)
    first.save(path, format="PDF", save_all=True, append_images=rest)


def serve_colours(
    endpoint: SimpleNamespace, before_reply: Callable | None = None, *, refused: tuple | None = None, step: int = 1
) -> None:
    """Answer with the page's colour so requests and retained output can be matched independently."""

    def respond(image_url: str) -> tuple[int, str]:
        with Image.open(io.BytesIO(base64.b64decode(image_url.split(",", 1)[1]))) as image:
            pixel = image.convert("RGB").getpixel((0, 0))
        colour = tuple(round(channel / step) for channel in pixel)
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


def page_output_writer(path: Path) -> PDFPageParquetWriter:
    return PDFPageParquetWriter(path=str(path))


def page_validator(
    manifest: Path, *, expected_output_version: str = TEST_OUTPUT_VERSION, **options
) -> PDFPageBudgetValidationStage:
    return PDFPageBudgetValidationStage(str(manifest), expected_output_version, **options)


def page_output_stages(tmp_path: Path, manifest: Path, *, streaming_merge: bool = True) -> list[ProcessingStage]:
    return [
        PDFDocumentMergeStage(manifest_path=str(manifest) if streaming_merge else None),
        page_output_writer(tmp_path / "out"),
        page_validator(manifest),
    ]


def manifest_task(*records: dict, metadata: dict | None = None) -> FileGroupTask:
    return FileGroupTask(
        dataset_name="test",
        data=[json.dumps(record) for record in records],
        _metadata={} if metadata is None else metadata,
    )


def pdf(name: str, pages: int = 1) -> dict:
    return {"file_name": name, "num_pages": pages}


def partition(tmp_path: Path, entries: list[dict], size: int = 64, pdfs: int = 8) -> tuple[Path, list]:
    manifest = write_manifest(tmp_path, entries)
    tasks = PDFPartitioningStage(manifest_path=str(manifest), pages_per_task=size, pdfs_per_task=pdfs).process(
        EmptyTask()
    )
    return manifest, tasks


def parsed_pages(task: FileGroupTask, content: Callable[[int], dict], **metadata) -> InterleavedBatch:
    """Build the page inputs to postprocessing from a real partitioner's physical page identities."""
    rows = []
    for serialized in task.data:
        entry = json.loads(serialized)
        chunk = entry["_page_chunk"]
        source = {
            "sample_id": chunk["sample_id"],
            "document_id": chunk["document_id"],
            "pdf_name": entry["file_name"],
            "url": entry["url"],
        }
        rows.extend({**source, "page_number": page, **content(page)} for page in chunk["page_indices"])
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


def _page_content(
    page: int, *, failed: Collection[int] = (), no_elements: Collection[int] = (), text_only: Collection[int] = ()
) -> dict:
    image = image_to_bytes(Image.new("RGB", (20, 20), (page % 256, 0, 0)))
    if page in failed:
        error = json.dumps({"stage": "fullpage", "type": "GenerationError", "message": "retained"})
        return {"binary_content": image, "parse_document": None, "materialize_error": error}
    blocks = [{"class": "Text", "bbox": [0.1, 0.1, 0.9, 0.9], "content": f"page {page}"}]
    if page in no_elements:
        blocks = [{"class": "Picture", "bbox": [0, 0, 0, 0], "content": ""}]
    elif page not in text_only:
        blocks += [
            {"class": "Table", "bbox": [0.1, 0.1, 0.9, 0.9], "content": "<table/>"},
            {"class": "Picture", "bbox": [0.1, 0.1, 0.9, 0.9], "content": "picture"},
        ]
    return {"binary_content": image, "parse_document": json.dumps({"blocks": blocks}), "materialize_error": None}


def projected_ranges(
    tmp_path: Path, entries: list[dict], size: int = 64, **outcomes
) -> tuple[Path, list[InterleavedBatch]]:
    """Partition the manifest and run real postprocessing on every range."""
    manifest, tasks = partition(tmp_path, entries, size)
    content = partial(_page_content, **outcomes)
    ranges = []
    for task in tasks:
        batch = parsed_pages(task, content, model_path="model@immutable")
        ranges.extend(NemotronParsePostprocessStage().process(batch))
    return manifest, ranges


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
