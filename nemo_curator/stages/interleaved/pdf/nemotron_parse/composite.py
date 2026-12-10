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

from nemo_curator.backends.utils import get_configured_actor_pool_sizing_keys
from nemo_curator.stages.base import CompositeStage, ProcessingStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse._early_admission import EarlyAdmissionStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL_PATH,
    NemotronParseHTTPClientStage,
    RepetitionDetection,
    _validate_repetition_detection,
)
from nemo_curator.stages.interleaved.pdf.nemotron_parse.page_budget import (
    validate_boolean_flags,
    validate_extraction_config,
)
from nemo_curator.stages.interleaved.pdf.nemotron_parse.partitioning import PDFPartitioningStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.postprocess import NemotronParsePostprocessStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.preprocess import DEFAULT_RASTER_MAX_SIZE, PDFPreprocessStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.reassembly import PDFDocumentMergeStage
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import EmptyTask, InterleavedBatch

_MAX_OVERLAP_PAGES = 64


@dataclass
class NemotronParsePDFReader(CompositeStage[EmptyTask, InterleavedBatch]):
    """Composite reader: partition -> preprocess -> infer -> postprocess.

    Decomposes into four execution stages:

    1. :class:`PDFPartitioningStage` — read manifest, create FileGroupTasks
    2. :class:`PDFPreprocessStage` — extract PDFs, render pages to images
    3. :class:`NemotronParseHTTPClientStage` — served Parse 3.5 inference
    4. :class:`NemotronParsePostprocessStage` — parse output, align, crop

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
    model_path
        HuggingFace model ID or local path.
    backend
        Historical reader argument. Use ``"vllm"`` with a served Parse 3.5 endpoint.
    pdfs_per_task
        Number of PDFs per task when pages_per_task is unset.
    pages_per_task
        Opt-in page-only task budget. Pack across documents and split long PDFs
        without dropping pages. Requires served single mode and PDFPageExecutor.
    max_pdfs
        Maximum PDFs to process (for testing).
    dpi
        PDF rendering resolution ceiling in dots per inch.
    raster_max_size
        Maximum rendered width and height in pixels, preserving the page aspect ratio.
    persistent_rendering
        Reuse an isolated PDFium process within each render actor.
    overlap_rendering
        Run HTTP inference as completed render ranges become available. Requires
        served single mode and a page budget of at most 64 pages.
    stream_page_tasks
        Stream tasks from the partitioner through document publication and validation.
        Requires overlap_rendering.
    range_per_task
        Give each render range its own Ray task, with separate rendering and HTTP actor pools.
    inference_concurrent_ranges
        Range calls Ray may run at once on each HTTP client worker. They share the worker's
        client and inference_batch_size request limit, and each postprocess task takes this
        many finished ranges. Requires range_per_task.
    max_pages
        Per-PDF page limit when pages_per_task is unset.
    inference_batch_size
        Maximum concurrent page requests per HTTP client worker. Start with 32
        and tune on the target hardware and corpus.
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
    parse_mode
        Parse 3.5 parsing mode. Defaults to single and also supports double or triple.
    triple_regions
        Combine detector and full-page regions (union), or use detector alone.
    inference_server_endpoint
        Required OpenAI-compatible Parse 3.5 inference endpoint.
    inference_server_client_num_workers
        Fixed number of concurrent HTTP client stage workers. Use four times
        the number of inference GPUs.
    inference_server_reuse_encoded_images
        Reuse verified unchanged producer PNGs in served single mode. Disabled
        by default; unverified images keep the ordinary encoding path.
    inference_server_repetition_detection
        ``(max_pattern_size, min_count[, min_pattern_size])``: ask vLLM to end a
        generation that repeats a pattern ``min_count`` times. Such a page fails
        with finish reason ``repetition``. Unset by default. Requires
        pages_per_task, whose extraction configuration must record it, and an
        external vLLM endpoint whose OpenAPI schema declares the field.

    page_budget_extraction_config
        Resolved effective parser, model, request, rendering and projection
        identity for page mode. This record verifies settings; it does not
        override them. Required when pages_per_task is set.
    """

    manifest_path: str | None = None
    zip_base_dir: str | None = None
    pdf_dir: str | None = None
    jsonl_base_dir: str | None = None
    model_path: str = DEFAULT_MODEL_PATH
    backend: str = "vllm"
    pdfs_per_task: int = 10
    pages_per_task: int | None = field(default=None, kw_only=True)
    page_budget_extraction_config: dict | None = field(default=None, kw_only=True)
    max_pdfs: int | None = None
    dpi: int = 300
    raster_max_size: tuple[int, int] = field(default=DEFAULT_RASTER_MAX_SIZE, kw_only=True)
    persistent_rendering: bool = field(default=False, kw_only=True)
    overlap_rendering: bool = field(default=False, kw_only=True)
    stream_page_tasks: bool = field(default=False, kw_only=True)
    range_per_task: bool = field(default=False, kw_only=True)
    inference_concurrent_ranges: int = field(default=1, kw_only=True)
    max_pages: int = 50
    inference_batch_size: int = 4
    max_num_seqs: int = 64
    max_tokens: int = DEFAULT_MAX_TOKENS
    text_in_pic: bool = False
    enforce_eager: bool = False
    min_crop_px: int = 10
    dataset_name: str = "pdf_dataset"
    file_name_field: str = "file_name"
    file_names_field: str = "cc_pdf_file_names"
    url_field: str = "url"
    parse_mode: str = field(default="single", kw_only=True)
    triple_regions: str = field(default="union", kw_only=True)
    inference_server_endpoint: str | None = None
    inference_server_model_name: str | None = None
    inference_server_client_num_workers: int = 4
    inference_server_request_timeout_s: float = 300.0
    inference_server_max_retries: int = 3
    inference_server_reuse_encoded_images: bool = field(default=False, kw_only=True)
    inference_server_repetition_detection: RepetitionDetection | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        super().__init__()
        self._validate_overlap()
        validate_boolean_flags(inference_server_reuse_encoded_images=self.inference_server_reuse_encoded_images)
        if self.inference_server_reuse_encoded_images and self.parse_mode != "single":
            msg = "Encoded image reuse requires served Parse 3.5 single mode"
            raise ValueError(msg)
        self.inference_server_repetition_detection = _validate_repetition_detection(
            self.inference_server_repetition_detection, supported=self.pages_per_task is not None
        )
        if not self.inference_server_endpoint:
            msg = "Parse 3.5 requires inference_server_endpoint with an external or Dynamo-managed server"
            raise ValueError(msg)
        if self.backend != "vllm":
            msg = "Parse 3.5 uses served inference. Supply an endpoint and remove the in-process backend"
            raise ValueError(msg)
        if self.manifest_path is None:
            msg = "manifest_path is required"
            raise ValueError(msg)
        if self.pages_per_task is not None and self.parse_mode != "single":
            msg = "pages_per_task requires served Parse 3.5 single mode and PDFPageExecutor"
            raise ValueError(msg)
        if self.pages_per_task is not None:
            self.page_budget_extraction_config = validate_extraction_config(self.page_budget_extraction_config)
        self._partitioner = PDFPartitioningStage(
            manifest_path=self.manifest_path,
            pdfs_per_task=self.pdfs_per_task,
            range_per_task=self.range_per_task,
            pages_per_task=self.pages_per_task,
            max_pdfs=self.max_pdfs,
            dataset_name=self.dataset_name,
            file_name_field=self.file_name_field,
            file_names_field=self.file_names_field,
            url_field=self.url_field,
        )
        self._preprocessor = PDFPreprocessStage(
            zip_base_dir=self.zip_base_dir,
            pdf_dir=self.pdf_dir,
            jsonl_base_dir=self.jsonl_base_dir,
            dpi=self.dpi,
            raster_max_size=self.raster_max_size,
            persistent_rendering=self.persistent_rendering,
            max_pages=self.max_pages,
            retain_failures=True,
            reuse_encoded_images=self.inference_server_reuse_encoded_images,
        )
        if self.inference_server_client_num_workers < 1:
            msg = "inference_server_client_num_workers must be at least 1"
            raise ValueError(msg)
        if self.range_per_task:
            self._preprocessor = self._preprocessor.with_(num_workers=self.inference_server_client_num_workers)
        self._inference = NemotronParseHTTPClientStage(
            endpoint=self.inference_server_endpoint,
            parse_mode=self.parse_mode,
            triple_regions=self.triple_regions,
            model_name=self.inference_server_model_name or self.model_path,
            model_path=self.model_path,
            max_tokens=self.max_tokens,
            text_in_pic=self.text_in_pic,
            request_timeout_s=self.inference_server_request_timeout_s,
            max_retries=self.inference_server_max_retries,
            inference_batch_size=self.inference_batch_size,
            reuse_encoded_images=self.inference_server_reuse_encoded_images,
            repetition_detection=self.inference_server_repetition_detection,
            concurrent_ranges=self.inference_concurrent_ranges,
        ).with_(num_workers=self.inference_server_client_num_workers)
        # Ray takes about as long to launch a one-range task as the task takes to run. With concurrent
        # ranges, hand over as many finished ranges as one HTTP worker serves at once.
        self._postprocessor = NemotronParsePostprocessStage(min_crop_px=self.min_crop_px).with_(
            batch_size=self.inference_concurrent_ranges if self.inference_concurrent_ranges > 1 else None
        )
        self._merger = None
        if self.pages_per_task is not None:
            self._merger = PDFDocumentMergeStage(
                manifest_path=self.manifest_path if self.stream_documents else None,
                max_pdfs=self.max_pdfs,
                file_name_field=self.file_name_field,
            )
            self._configure_page_budget()

    @property
    def stream_documents(self) -> bool:
        return self.stream_page_tasks or self.range_per_task

    def _validate_overlap(self) -> None:
        validate_boolean_flags(
            overlap_rendering=self.overlap_rendering,
            stream_page_tasks=self.stream_page_tasks,
            range_per_task=self.range_per_task,
        )
        if self.range_per_task and (self.overlap_rendering or self.stream_page_tasks or self.pages_per_task is None):
            msg = "range_per_task requires pages_per_task and separate rendering and HTTP stages"
            raise ValueError(msg)
        if self.inference_concurrent_ranges != 1 and not self.range_per_task:
            msg = "inference_concurrent_ranges requires range_per_task"
            raise ValueError(msg)
        if self.stream_page_tasks and not self.overlap_rendering:
            msg = "stream_page_tasks requires overlap_rendering"
            raise ValueError(msg)
        if self.overlap_rendering and not (
            type(self.pages_per_task) is int and 1 <= self.pages_per_task <= _MAX_OVERLAP_PAGES
        ):
            msg = "Overlapping rendering requires a page budget between 1 and 64"
            raise ValueError(msg)

    def _configure_page_budget(self) -> None:
        self._partitioner._reader_source = self.stream_documents
        self._inference.extraction_config = self.page_budget_extraction_config
        self._partitioner._extraction_config = self.page_budget_extraction_config
        self._preprocessor._extraction_config = self.page_budget_extraction_config
        render = self.page_budget_extraction_config["render"]
        max_size = None if self.raster_max_size == DEFAULT_RASTER_MAX_SIZE else list(self.raster_max_size)
        if (
            render.get("dpi") != self.dpi
            or render.get("proc_size") != list(self._inference.proc_size)
            or render.get("raster_max_size") != max_size
        ):
            msg = "Page-budget extraction configuration does not match rendering settings"
            raise ValueError(msg)
        projection = self.page_budget_extraction_config["projection"].copy()
        if "page_recovery" in projection and (
            projection.pop("page_recovery") != "strict-v1" or self._inference.repetition_detection is None
        ):
            msg = "Page recovery requires strict-v1 and configured repetition detection"
            raise ValueError(msg)
        if projection != {"schema": "pdf-page-budget.v1", "min_crop_px": self.min_crop_px}:
            msg = "Page-budget extraction configuration does not match projection settings"
            raise ValueError(msg)

    def decompose(self) -> list[ProcessingStage]:
        stages = [self._partitioner, self._preprocessor, self._inference, self._postprocessor]
        return stages if self._merger is None else [*stages, self._merger]

    def decompose_and_apply_with(self) -> list[ProcessingStage]:
        stages = super().decompose_and_apply_with()
        if self.stream_documents and stages[0] is not self._partitioner:
            # with_ returns a configured copy. Leave it to the regular worker adapter,
            # which applies and validates caller-provided runtime and resource options.
            stages[0]._reader_source = False
        if not self.overlap_rendering:
            return stages

        partitioner, renderer, inference, *rest = stages
        if renderer.resources.requires_gpu or inference.resources.requires_gpu:
            msg = "Overlapping rendering and served inference use a CPU-only actor"
            raise ValueError(msg)
        if renderer.runtime_env and inference.runtime_env and renderer.runtime_env != inference.runtime_env:
            msg = "Overlapping rendering requires a single compatible Ray runtime environment"
            raise ValueError(msg)
        ray_spec = inference.ray_stage_spec()
        if not ray_spec.get("is_actor_stage"):
            msg = "Overlapping rendering requires an HTTP inference actor"
            raise ValueError(msg)
        render_spec = renderer.ray_stage_spec()
        if (
            any(render_spec[key] != ray_spec.get(key) for key in get_configured_actor_pool_sizing_keys(render_spec))
            or (renderer.num_workers() is not None and renderer.num_workers() != inference.num_workers())
            or (
                renderer.num_workers_per_node() is not None
                and renderer.num_workers_per_node() != inference.num_workers_per_node()
            )
            or ("batch_size" in vars(renderer) and renderer.batch_size != inference.batch_size)
        ):
            msg = "Overlapping rendering requires compatible renderer and inference worker counts and batch sizes"
            raise ValueError(msg)
        renderer_remote_args = render_spec.get("ray_remote_args") or {}
        inference_remote_args = ray_spec.get("ray_remote_args") or {}
        if any(
            renderer_remote_args[key] != inference_remote_args[key]
            for key in renderer_remote_args.keys() & inference_remote_args.keys()
        ):
            msg = "Overlapping rendering requires compatible Ray actor options"
            raise ValueError(msg)
        if renderer_remote_args:
            ray_spec = {**ray_spec, "ray_remote_args": renderer_remote_args | inference_remote_args}
        render_cpus = render_spec.get("ray_num_cpus")
        infer_cpus = ray_spec.get("ray_num_cpus")
        cpus = (renderer.resources.cpus if render_cpus is None else render_cpus) + (
            inference.resources.cpus if infer_cpus is None else infer_cpus
        )
        if render_cpus is not None or infer_cpus is not None:
            ray_spec = {**ray_spec, "ray_num_cpus": cpus}
        fused = EarlyAdmissionStage(renderer, inference, stream_page_tasks=self.stream_page_tasks).with_(
            name=inference.name,
            resources=Resources(cpus=cpus),
            batch_size=inference.batch_size,
            num_workers=inference.num_workers(),
            num_workers_per_node=inference.num_workers_per_node(),
            runtime_env=inference.runtime_env or renderer.runtime_env,
            ray_stage_spec=ray_spec,
        )
        return [partitioner, fused, *rest]
