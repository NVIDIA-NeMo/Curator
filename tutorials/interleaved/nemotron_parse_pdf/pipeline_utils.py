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
import os

from nemo_curator.pipeline import Pipeline
from nemo_curator.stages.interleaved.io import InterleavedParquetWriterStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse import NemotronParsePDFReader
from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import DEFAULT_MAX_TOKENS, DEFAULT_MODEL_NAME
from nemo_curator.stages.interleaved.pdf.nemotron_parse.utils import DEFAULT_MAX_PAGE_SIZE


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

    server = parser.add_mutually_exclusive_group(required=True)
    server.add_argument(
        "--inference-server-endpoint",
        help="OpenAI-compatible endpoint that serves Nemotron-Parse 3.5, for example http://localhost:8000/v1",
    )
    server.add_argument(
        "--model-path",
        type=os.path.abspath,
        help="Local copy of the model repository; Curator then serves it through Dynamo on this cluster's GPUs",
    )
    parser.add_argument("--inference-server-model-name", default=DEFAULT_MODEL_NAME, help="Served model name")
    parser.add_argument(
        "--client-num-workers",
        type=int,
        help="HTTP client workers; use four per serving GPU (default: 4, or eight per GPU with --model-path)",
    )
    parser.add_argument("--pdfs-per-task", type=int, default=10, help="PDFs per processing task")
    parser.add_argument("--max-pdfs", type=int, default=None, help="Limit total PDFs (for testing)")
    parser.add_argument("--dpi", type=int, default=300, help="PDF rendering resolution")
    parser.add_argument("--max-pages", type=int, default=50, help="Max pages per PDF")
    parser.add_argument(
        "--max-page-size",
        type=int,
        nargs=2,
        default=DEFAULT_MAX_PAGE_SIZE,
        metavar=("WIDTH", "HEIGHT"),
        help="Box each rendered page must fit in",
    )
    parser.add_argument("--min-crop-size", type=int, default=10, help="Min pixel dimension for image crops")

    parser.add_argument(
        "--inference-batch-size", type=int, default=64, help="Maximum concurrent page requests per HTTP client worker"
    )
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="Maximum output tokens per page")
    parser.add_argument(
        "--sampling-params",
        type=json.loads,
        default={},
        help="JSON object of request fields that override the defaults sent to the inference server",
    )
    parser.add_argument("--file-name-field", default="file_name", help="JSONL field for single PDF filename")
    parser.add_argument(
        "--file-names-field", default="cc_pdf_file_names", help="JSONL field for list of PDF filenames"
    )
    parser.add_argument("--url-field", default="url", help="JSONL field for source URL")

    return parser


def create_nemotron_parse_pdf_pipeline(args: argparse.Namespace) -> Pipeline:
    """Build the PDF pipeline against an inference server that serves Nemotron-Parse 3.5."""
    pipeline = Pipeline(
        name="nemotron_parse_pdf",
        description="PDF -> Nemotron-Parse -> Interleaved Parquet",
    )
    pipeline.add_stage(
        NemotronParsePDFReader(
            manifest_path=args.manifest,
            zip_base_dir=args.zip_base_dir,
            pdf_dir=args.pdf_dir,
            jsonl_base_dir=args.jsonl_base_dir,
            pdfs_per_task=args.pdfs_per_task,
            max_pdfs=args.max_pdfs,
            dpi=args.dpi,
            max_pages=args.max_pages,
            max_page_size=tuple(args.max_page_size),
            inference_batch_size=args.inference_batch_size,
            max_tokens=args.max_tokens,
            min_crop_px=args.min_crop_size,
            dataset_name=args.dataset_name,
            file_name_field=args.file_name_field,
            file_names_field=args.file_names_field,
            url_field=args.url_field,
            inference_server_endpoint=args.inference_server_endpoint,
            inference_server_model_name=args.inference_server_model_name,
            inference_server_client_num_workers=args.client_num_workers or 4,
            inference_server_sampling_params=args.sampling_params,
        )
    )
    pipeline.add_stage(
        InterleavedParquetWriterStage(
            path=args.output_dir,
            materialize_on_write=False,
        )
    )
    return pipeline
