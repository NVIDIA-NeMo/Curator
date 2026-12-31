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

"""Composite stage that bundles the full PDF -> Nemotron-Parse -> interleaved pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from nemo_curator.stages.base import CompositeStage, ProcessingStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL_NAME,
    NemotronParseHTTPClientStage,
)
from nemo_curator.stages.interleaved.pdf.nemotron_parse.partitioning import PDFPartitioningStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.postprocess import NemotronParsePostprocessStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.preprocess import PDFPreprocessStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.reassembly import PDFDocumentMergeStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.utils import DEFAULT_MAX_PAGE_SIZE
from nemo_curator.tasks import EmptyTask, InterleavedBatch


@dataclass
class NemotronParsePDFReader(CompositeStage[EmptyTask, InterleavedBatch]):
    """Composite reader: partition -> preprocess -> infer -> postprocess.

    Decomposes into four execution stages:

    1. :class:`PDFPartitioningStage` — read manifest, create FileGroupTasks
    2. :class:`PDFPreprocessStage` — extract PDFs, render pages to images
    3. :class:`NemotronParseHTTPClientStage` — Nemotron-Parse 3.5 on an inference server
    4. :class:`NemotronParsePostprocessStage` — parse output, crop pictures

    With ``pages_per_task``, a fifth :class:`PDFDocumentMergeStage` reassembles split PDFs.

    Parameters
    ----------
    manifest_path
        Path to JSONL manifest listing PDFs.
    zip_base_dir
        Root of CC-MAIN zip archive hierarchy.
    pdf_dir
        Directory containing PDF files.
    jsonl_base_dir
        Root directory for JSONL-based PDF datasets (e.g. GitHub PDFs).
    pdfs_per_task
        Number of PDFs per processing task.
    pages_per_task
        With ``track_pages``, pack consecutive page ranges into tasks of at most
        this many pages instead of using ``pdfs_per_task``. Every manifest entry
        needs a positive ``num_pages``. One merge actor publishes each PDF as one
        sample.
    max_pdfs
        Maximum PDFs to process (for testing).
    dpi
        PDF rendering resolution.
    max_pages
        Maximum pages to render per PDF.
    max_page_size
        ``(width, height)`` box each rendered page must fit in.
    inference_batch_size
        Maximum concurrent page requests from each HTTP client worker; tune
        it on the target hardware and corpus.
    max_tokens
        Maximum output tokens per page.
    min_crop_px
        Minimum pixel dimension for image crops.
    dataset_name
        Name assigned to output tasks.
    file_name_field
        JSONL field containing a single PDF filename.
    file_names_field
        JSONL field containing a list of PDF filenames (CC-MAIN style).
    url_field
        JSONL field containing the source URL.
    inference_server_endpoint
        OpenAI-compatible endpoint that serves Nemotron-Parse 3.5.
    inference_server_model_name
        Served model name used in requests.
    inference_server_client_num_workers
        Fixed number of concurrent HTTP client stage workers. Use four times
        the number of inference GPUs.
    inference_server_concurrent_tasks
        Maximum simultaneous tasks per HTTP client worker with the Ray Data
        executor. All of a worker's tasks share its ``inference_batch_size``
        requests, so a worker can start the next task while one finishes.
    inference_server_sampling_params
        Request fields that override the Nemotron-Parse defaults sent to the
        inference server.
    track_pages
        Keep every physical page and record each page's outcome in the
        metadata row's ``page_outcomes``. A failed render or request becomes a
        row with ``materialize_error`` instead of dropping the page or failing
        the task, so write with ``on_materialize_error="warn"``.
    verify_blank_pages
        With ``track_pages``, skip inference for all-white pages whose PDF text
        layer is empty and record them as ``empty``.
    recover_partial_pages
        With ``track_pages``, keep verified blocks from generations stopped by
        the token limit or a repetition stop, recorded as ``partial``.
    """

    manifest_path: str | None = None
    zip_base_dir: str | None = None
    pdf_dir: str | None = None
    jsonl_base_dir: str | None = None
    pdfs_per_task: int = 10
    pages_per_task: int | None = None
    max_pdfs: int | None = None
    dpi: int = 300
    max_pages: int = 50
    max_page_size: tuple[int, int] = DEFAULT_MAX_PAGE_SIZE
    inference_batch_size: int = 64
    max_tokens: int = DEFAULT_MAX_TOKENS
    min_crop_px: int = 10
    dataset_name: str = "pdf_dataset"
    file_name_field: str = "file_name"
    file_names_field: str = "cc_pdf_file_names"
    url_field: str = "url"
    inference_server_endpoint: str | None = None
    inference_server_model_name: str = DEFAULT_MODEL_NAME
    inference_server_client_num_workers: int = 4
    inference_server_concurrent_tasks: int = 1
    inference_server_request_timeout_s: float = 300.0
    inference_server_max_retries: int = 3
    inference_server_sampling_params: dict[str, Any] = field(default_factory=dict)
    track_pages: bool = False
    verify_blank_pages: bool = False
    recover_partial_pages: bool = False

    def __post_init__(self) -> None:
        super().__init__()
        if self.manifest_path is None or self.inference_server_endpoint is None:
            msg = "manifest_path and inference_server_endpoint are required"
            raise ValueError(msg)
        if self.inference_server_client_num_workers < 1:
            msg = "inference_server_client_num_workers must be at least 1"
            raise ValueError(msg)
        if (self.verify_blank_pages or self.recover_partial_pages) and not self.track_pages:
            msg = "verify_blank_pages and recover_partial_pages require track_pages"
            raise ValueError(msg)
        if self.pages_per_task is not None and not self.track_pages:
            msg = "pages_per_task requires track_pages"
            raise ValueError(msg)
        self._partitioner = PDFPartitioningStage(
            manifest_path=self.manifest_path,
            pdfs_per_task=self.pdfs_per_task,
            max_pdfs=self.max_pdfs,
            dataset_name=self.dataset_name,
            file_name_field=self.file_name_field,
            file_names_field=self.file_names_field,
            url_field=self.url_field,
            pages_per_task=self.pages_per_task,
            max_pages=self.max_pages,
        )
        self._preprocessor = PDFPreprocessStage(
            zip_base_dir=self.zip_base_dir,
            pdf_dir=self.pdf_dir,
            jsonl_base_dir=self.jsonl_base_dir,
            dpi=self.dpi,
            max_pages=self.max_pages,
            max_size=self.max_page_size,
            track_pages=self.track_pages,
            verify_blank_pages=self.verify_blank_pages,
            page_batch_size=self.inference_batch_size,
        )
        self._inference = NemotronParseHTTPClientStage(
            endpoint=self.inference_server_endpoint,
            model_name=self.inference_server_model_name,
            request_timeout_s=self.inference_server_request_timeout_s,
            max_retries=self.inference_server_max_retries,
            inference_batch_size=self.inference_batch_size,
            max_tokens=self.max_tokens,
            sampling_params=self.inference_server_sampling_params,
            recover_partial_pages=self.recover_partial_pages,
            concurrent_tasks=self.inference_server_concurrent_tasks,
        ).with_(num_workers=self.inference_server_client_num_workers)
        self._postprocessor = NemotronParsePostprocessStage(
            min_crop_px=self.min_crop_px,
        )

    def inputs(self) -> tuple[list[str], list[str]]:
        return self._partitioner.inputs()

    def outputs(self) -> tuple[list[str], list[str]]:
        return self._postprocessor.outputs()

    def decompose(self) -> list[ProcessingStage]:
        stages = [self._partitioner, self._preprocessor, self._inference, self._postprocessor]
        return stages if self.pages_per_task is None else [*stages, PDFDocumentMergeStage()]
