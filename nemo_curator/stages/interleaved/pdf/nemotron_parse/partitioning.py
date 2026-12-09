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

"""Partitioning stage for PDF processing pipelines."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from loguru import logger

from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.page_budget import (
    identity_digest,
    iter_manifest_documents,
    selected_pages,
)
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import EmptyTask, FileGroupTask


def _partition_resources() -> Resources:
    return Resources(cpus=0.5)


@dataclass
class PDFPartitioningStage(ProcessingStage[EmptyTask, FileGroupTask]):
    """Read a JSONL manifest and produce FileGroupTasks for downstream processing.

    Each line in the JSONL file must contain at least a ``file_name`` field.
    An optional ``url`` field is preserved for provenance tracking.

    For CC-MAIN-2021-31-PDF-UNTRUNCATED datasets, the manifest can also use the
    ``cc_pdf_file_names`` field (a list of filenames per URL entry) along with
    ``url``.  Each filename is expanded into an individual entry.

    Example JSONL formats::

        # Simple: one PDF per line
        {"file_name": "0001234.pdf", "url": "http://example.com/doc.pdf"}

        # CC-MAIN: multiple PDFs per URL
        {"cc_pdf_file_names": ["0001234.pdf", "0001235.pdf"], "url": "http://..."}

    Parameters
    ----------
    manifest_path
        Path to a JSONL file listing PDFs to process.
    pdfs_per_task
        Number of PDFs per task in legacy mode. Ignored with pages_per_task.
    pages_per_task
        Sole task-size limit in page mode. Every task except the final tail
        contains this many selected pages, independent of document boundaries.
    max_pdfs
        If set, limit the total number of PDFs to process.
    dataset_name
        Name assigned to output tasks.
    file_name_field
        JSONL field containing a single PDF filename.
    file_names_field
        JSONL field containing a list of PDF filenames (CC-MAIN style).
    url_field
        JSONL field containing the source URL.
    """

    manifest_path: str
    pdfs_per_task: int = 10
    max_pdfs: int | None = None
    dataset_name: str = "pdf_dataset"
    file_name_field: str = "file_name"
    file_names_field: str = "cc_pdf_file_names"
    url_field: str = "url"
    pages_per_task: int | None = field(default=None, kw_only=True)
    name: str = "pdf_partitioning"
    resources: Resources = field(default_factory=_partition_resources)
    _extraction_config: dict = field(default_factory=dict, init=False, repr=False)
    range_per_task: bool = field(default=False, kw_only=True)
    _reader_source: bool = field(default=False, init=False, repr=False)

    @property
    def _prefer_driver_as_source(self) -> bool:
        # A caller may configure the expanded stage directly after the reader is built.
        return (
            self._reader_source
            and not self.runtime_env
            and self.resources == _partition_resources()
            and self.num_workers() == 1
            and self.num_workers_per_node() is None
            and self.ray_stage_spec() == {"is_fanout_stage": True}
        )

    def __post_init__(self) -> None:
        if self.range_per_task and self.pages_per_task is None:
            msg = "range_per_task requires pages_per_task"
            raise ValueError(msg)
        if self.pages_per_task is not None:
            value = self.pages_per_task
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                msg = "pages_per_task must be a positive integer"
                raise ValueError(msg)

    def inputs(self) -> tuple[list[str], list[str]]:
        return [], []

    def outputs(self) -> tuple[list[str], list[str]]:
        return [], []

    def num_workers(self) -> int | None:
        return 1

    def _parse_manifest(self) -> list[str]:
        """Read manifest and return list of JSON-serialized entries."""
        if self.max_pdfs is not None and self.max_pdfs < 0:
            msg = "max_pdfs must be nonnegative"
            raise ValueError(msg)
        if self.max_pdfs == 0:
            return []
        entries: list[str] = []

        with open(self.manifest_path) as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    continue
                record = json.loads(line)
                url = record.get(self.url_field, "")

                if self.file_names_field in record:
                    # CC-MAIN style: multiple filenames per line, no per-file extra fields
                    file_names = record[self.file_names_field]
                    extra: dict = {}
                elif self.file_name_field in record:
                    # Single file per line — preserve extra fields (e.g. jsonl_file, byte_offset)
                    file_names = [record[self.file_name_field]]
                    extra = record
                else:
                    logger.warning(f"Skipping manifest line: no '{self.file_name_field}' or '{self.file_names_field}'")
                    continue

                for fname in dict.fromkeys(file_names):
                    if not fname:
                        continue
                    entries.append(json.dumps(self._file_entry(fname, url, extra)))

                if self.max_pdfs and len(entries) >= self.max_pdfs:
                    entries = entries[: self.max_pdfs]
                    break

        return entries

    def _file_entry(self, filename: str, url: str, record: dict) -> dict:
        omitted = (self.file_name_field, self.url_field, self.file_names_field, "file_name", "url")
        return {
            "file_name": filename,
            "url": url,
            **{key: value for key, value in record.items() if key not in omitted},
        }

    def process(self, _: EmptyTask) -> list[FileGroupTask]:
        if self.pages_per_task is not None:
            return self._chunk_tasks()
        entries = self._parse_manifest()
        batches = (entries[i : i + self.pdfs_per_task] for i in range(0, len(entries), self.pdfs_per_task))
        tasks = [self._make_task(batch, index) for index, batch in enumerate(batches)]
        logger.info(f"Created {len(tasks)} tasks from {len(entries)} PDFs")
        return tasks

    def _chunk_tasks(self) -> list[FileGroupTask]:
        tasks, batch, chunks = [], [], {}
        batch_pages = 0
        documents = iter_manifest_documents(
            self.manifest_path, self.max_pdfs, self.file_name_field, file_names_field=self.file_names_field
        )
        pdf_count = 0
        for document in documents:
            pdf_count += 1
            raw = document.pop("entry")
            entry = self._file_entry(raw[self.file_name_field], raw.get(self.url_field, ""), raw)
            indexes = selected_pages(entry)
            sample = document.pop("sample")
            chunk_identity = {**document, "pdf_name": entry["file_name"], "sample_id": sample}
            selection_sha256 = identity_digest(indexes)
            offset = 0
            while offset < len(indexes):
                if batch_pages == self.pages_per_task:
                    batch_pages = 0
                selected = indexes[offset : offset + self.pages_per_task - batch_pages]
                chunk = {
                    **chunk_identity,
                    "offset": offset,
                    "total_pages": len(indexes),
                    "selection_sha256": selection_sha256,
                    "page_indices": selected,
                }
                chunks[entry["file_name"]] = chunk
                batch.append(json.dumps({**entry, "selected_page_indices": selected, "_page_chunk": chunk}))
                batch_pages += len(selected)
                offset += len(selected)
                if self.range_per_task or batch_pages == self.pages_per_task:
                    tasks.append(self._make_task(batch, len(tasks), chunks))
                    batch, chunks = [], {}
        if batch:
            tasks.append(self._make_task(batch, len(tasks), chunks))
        logger.info(f"Created {len(tasks)} page-budget tasks from {pdf_count} PDFs")
        return tasks

    def _make_task(self, batch: list[str], index: int, chunks: dict | None = None) -> FileGroupTask:
        metadata = {"source_files": batch, "partition_index": index}
        if chunks is not None:
            metadata.update(
                pdf_page_chunks=chunks,
                pdf_extraction_config=self._extraction_config,
            )
        return FileGroupTask(dataset_name=self.dataset_name, data=batch, _metadata=metadata)
