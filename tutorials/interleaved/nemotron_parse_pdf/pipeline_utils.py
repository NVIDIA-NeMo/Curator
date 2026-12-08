# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

"""Shared argument and pipeline builders for the Nemotron-Parse PDF tutorial."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING

from nemo_curator.pipeline import Pipeline
from nemo_curator.stages.interleaved.io import InterleavedParquetWriterStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse import NemotronParsePDFReader
from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import DEFAULT_MAX_TOKENS
from nemo_curator.stages.interleaved.pdf.nemotron_parse.page_budget import output_version
from nemo_curator.stages.interleaved.pdf.nemotron_parse.preprocess import DEFAULT_RASTER_MAX_SIZE
from nemo_curator.stages.interleaved.pdf.nemotron_parse.validation import PDFPageBudgetValidationStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.writer import PDFMergeAndWriteStage, PDFPageParquetWriter
from nemo_curator.utils.operation_utils import make_named_temporary_file

if TYPE_CHECKING:
    from nemo_curator.backends.base import BaseExecutor
    from nemo_curator.stages.base import ProcessingStage


def validate_manifest_path(manifest_path: str) -> None:
    """Reject missing or unreadable local manifests before starting serving."""
    with Path(manifest_path).open():
        pass


def validate_output_directory(output_dir: str | Path, *, require_fresh: bool = False) -> None:
    """Check local creation/write access without changing existing output files."""
    output_dir = Path(output_dir)
    output_exists = output_dir.exists()
    if require_fresh and output_exists:
        msg = f"Output directory {output_dir} already exists"
        raise FileExistsError(msg)
    probe_dir = output_dir if output_exists else output_dir.parent
    probe_dir.mkdir(parents=True, exist_ok=True)
    with make_named_temporary_file(target_dir=probe_dir, prefix=".curator-write-check-") as probe:
        probe.write_bytes(b"\0")


def create_nemotron_parse_pdf_argparser() -> argparse.ArgumentParser:
    """Create the argument parser for the Nemotron-Parse PDF pipeline."""
    parser = argparse.ArgumentParser(description="Process PDFs through Nemotron-Parse into interleaved parquet")

    parser.add_argument("--manifest", required=True, help="Path to JSONL manifest listing PDFs")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pdf-dir", help="Directory containing PDF files")
    source.add_argument("--zip-base-dir", help="Root of CC-MAIN zip archive hierarchy")
    source.add_argument("--jsonl-base-dir", help="Root of JSONL-based PDF dataset (e.g. GitHub PDFs)")

    parser.add_argument("--output-dir", required=True, help="Output directory for parquet files")
    parser.add_argument("--dataset-name", default="pdf_dataset", help="Dataset name for output tasks")

    parser.add_argument(
        "--model-path",
        default="nvidia/Nemotron-3.5-Parse",
        help="HuggingFace model ID or local path",
    )
    parser.add_argument(
        "--pdfs-per-task", type=int, default=10, help="PDFs per task in legacy mode; ignored with --pages-per-task"
    )
    parser.add_argument(
        "--pages-per-task",
        type=int,
        default=None,
        help="Optional page budget per task; requires a counted/versioned manifest and served Parse 3.5 single mode",
    )
    parser.add_argument("--max-pdfs", type=int, default=None, help="Limit total PDFs (for testing)")
    parser.add_argument(
        "--page-budget-extraction-config",
        help="Resolved served extraction JSON required with --pages-per-task; records identities, not tuning overrides",
    )
    parser.add_argument("--dpi", type=int, default=300, help="PDF rendering resolution")
    parser.add_argument(
        "--raster-max-size",
        type=int,
        nargs=2,
        metavar=("WIDTH", "HEIGHT"),
        default=DEFAULT_RASTER_MAX_SIZE,
        help="Cap the rendered page dimensions in pixels while preserving its aspect ratio",
    )
    for flag, help_text in (
        ("--persistent-rendering", "Reuse an isolated PDFium process across render ranges"),
        (
            "--overlap-rendering",
            "Submit completed render ranges while rendering continues in served page mode (up to 64 pages per task)",
        ),
        (
            "--stream-page-tasks",
            "Stream page tasks through document publication and validation (requires --overlap-rendering)",
        ),
    ):
        parser.add_argument(flag, action="store_true", help=help_text)
    parser.add_argument(
        "--max-pages",
        type=int,
        default=50,
        help="Legacy per-PDF page limit; page mode processes the complete manifest selection",
    )
    parser.add_argument("--min-crop-size", type=int, default=10, help="Min pixel dimension for image crops")
    parser.add_argument(
        "--text-in-pic",
        action="store_true",
        help="Predict text inside pictures (v1.2+ only). Default: no text in pictures.",
    )

    parser.add_argument(
        "--inference-batch-size",
        type=int,
        default=4,
        help="Pages per HF GPU pass or maximum concurrent inference-server page requests",
    )
    parser.add_argument("--max-num-seqs", type=int, default=64, help="Max concurrent sequences (vLLM only)")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="Maximum output tokens per page")
    parser.add_argument(
        "--enforce-eager",
        action="store_true",
        help="Disable vLLM CUDA graph capture (enforce_eager=True). Startup time and inference throughput "
        "depend on the runtime, hardware, and workload.",
    )

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--parse-mode", choices=["single", "double", "triple"], default="single")
    mode.add_argument(
        "--legacy-parse",
        action="store_const",
        const=None,
        dest="parse_mode",
        help="Use the v1.2 inference path; also set --model-path to the v1.2 model",
    )
    parser.add_argument(
        "--nemotron-parse-path",
        default=None,
        help="Complete local Parse 3.5 model repository for Curator-managed Dynamo serving",
    )
    parser.add_argument("--triple-regions", choices=["union", "detector"], default="union")
    parser.add_argument("--inference-server-endpoint", default=None, help="Use an existing OpenAI-compatible endpoint")
    parser.add_argument("--inference-server-model-name", default=None, help="Model name exposed by that endpoint")
    parser.add_argument("--client-num-workers", type=int, default=None, help="Number of HTTP client workers")
    parser.add_argument(
        "--reuse-encoded-images",
        action="store_true",
        help="Reuse verified producer PNGs in served single mode; otherwise encode normally",
    )
    parser.add_argument(
        "--repetition-detection",
        type=int,
        nargs="+",
        metavar="N",
        help="MAX_PATTERN_SIZE MIN_COUNT [MIN_PATTERN_SIZE]. Stop a generation that repeats a pattern in this "
        "range MIN_COUNT times. The page fails (requires an external vLLM --inference-server-endpoint, "
        "--pages-per-task, and matching extraction config)",
    )

    parser.add_argument("--file-name-field", default="file_name", help="JSONL field for single PDF filename")
    parser.add_argument(
        "--file-names-field", default="cc_pdf_file_names", help="JSONL field for list of PDF filenames"
    )
    parser.add_argument("--url-field", default="url", help="JSONL field for source URL")

    return parser


def create_page_budget_executor(args: argparse.Namespace) -> BaseExecutor | None:
    """Select the page executor before starting inference serving."""
    if args.pages_per_task is None:
        return None
    if args.executor not in {"ray-data", "ray_data"}:
        msg = "--pages-per-task requires the Ray Data executor"
        raise ValueError(msg)

    from nemo_curator.stages.interleaved.pdf.nemotron_parse.executor import PDFPageExecutor

    return PDFPageExecutor()


def create_nemotron_parse_pdf_pipeline(
    args: argparse.Namespace,
    *,
    inprocess_backend: str = "vllm",
    inference_server_endpoint: str | None = None,
    inference_server_model_name: str | None = None,
    inference_server_client_num_workers: int = 4,
) -> Pipeline:
    """Build the PDF pipeline, optionally using an inference server.

    For an inference-server deployment, use four HTTP client workers per
    serving GPU and start with ``args.inference_batch_size=32``. Tune request
    concurrency on the target hardware and corpus.
    """
    stream_page_tasks = getattr(args, "stream_page_tasks", False)
    pages_per_task = getattr(args, "pages_per_task", None)
    page_budget = pages_per_task is not None
    extraction_config = None
    if page_budget:
        config_path = getattr(args, "page_budget_extraction_config", None)
        if not config_path:
            msg = "--pages-per-task requires --page-budget-extraction-config"
            raise ValueError(msg)
        extraction_config = json.loads(Path(config_path).read_text())
        expected_version = output_version({"pdf_extraction_config": extraction_config})
    reader = NemotronParsePDFReader(
        manifest_path=args.manifest,
        zip_base_dir=args.zip_base_dir,
        pdf_dir=args.pdf_dir,
        jsonl_base_dir=args.jsonl_base_dir,
        model_path=args.model_path,
        backend=inprocess_backend,
        pdfs_per_task=args.pdfs_per_task,
        pages_per_task=pages_per_task,
        page_budget_extraction_config=extraction_config,
        max_pdfs=args.max_pdfs,
        dpi=args.dpi,
        raster_max_size=tuple(getattr(args, "raster_max_size", DEFAULT_RASTER_MAX_SIZE)),
        persistent_rendering=getattr(args, "persistent_rendering", False),
        overlap_rendering=getattr(args, "overlap_rendering", False),
        stream_page_tasks=stream_page_tasks,
        max_pages=args.max_pages,
        inference_batch_size=args.inference_batch_size,
        max_num_seqs=args.max_num_seqs,
        max_tokens=args.max_tokens,
        text_in_pic=args.text_in_pic,
        enforce_eager=args.enforce_eager,
        parse_mode=args.parse_mode,
        triple_regions=args.triple_regions,
        min_crop_px=args.min_crop_size,
        dataset_name=args.dataset_name,
        file_name_field=args.file_name_field,
        file_names_field=args.file_names_field,
        url_field=args.url_field,
        inference_server_endpoint=inference_server_endpoint,
        inference_server_model_name=inference_server_model_name,
        inference_server_client_num_workers=inference_server_client_num_workers,
        inference_server_request_timeout_s=getattr(args, "inference_server_request_timeout_s", 300.0),
        inference_server_max_retries=getattr(args, "inference_server_max_retries", 3),
        inference_server_reuse_encoded_images=getattr(args, "reuse_encoded_images", False),
        inference_server_repetition_detection=getattr(args, "repetition_detection", None),
    )
    stages: list[ProcessingStage] = [reader]
    if page_budget:
        writer = PDFPageParquetWriter(path=args.output_dir)
        if stream_page_tasks:
            *stages, merger = reader.decompose_and_apply_with()
            stages.append(PDFMergeAndWriteStage(merger, writer))
        else:
            stages.append(writer)
        stages.append(
            PDFPageBudgetValidationStage(
                manifest_path=args.manifest,
                expected_output_version=expected_version,
                stream_page_tasks=stream_page_tasks,
                max_pdfs=args.max_pdfs,
                file_name_field=args.file_name_field,
                url_field=args.url_field,
            )
        )
    else:
        stages.append(
            InterleavedParquetWriterStage(
                path=args.output_dir, materialize_on_write=False, on_materialize_error="warn"
            )
        )
    return Pipeline(
        name="nemotron_parse_pdf", description="PDF -> Nemotron-Parse -> Interleaved Parquet", stages=stages
    )
