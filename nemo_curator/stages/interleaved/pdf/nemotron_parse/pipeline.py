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

"""Build the served PDF extraction pipeline from a configured reader."""

from __future__ import annotations

from typing import TYPE_CHECKING

from nemo_curator.pipeline import Pipeline
from nemo_curator.stages.interleaved.io import InterleavedParquetWriterStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.page_budget import output_version
from nemo_curator.stages.interleaved.pdf.nemotron_parse.validation import PDFPageBudgetValidationStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.writer import PDFPageParquetWriter
from nemo_curator.stages.resources import Resources

if TYPE_CHECKING:
    from nemo_curator.stages.base import ProcessingStage
    from nemo_curator.stages.interleaved.pdf.nemotron_parse.composite import NemotronParsePDFReader


def build_pdf_pipeline(reader: NemotronParsePDFReader, output_dir: str) -> Pipeline:
    """Select the writer and final validation for the reader's execution mode."""
    stages: list[ProcessingStage] = [reader]
    if reader.pages_per_task is not None:
        writer: ProcessingStage = PDFPageParquetWriter(path=output_dir)
        if reader.stream_documents:
            *stages, merger = reader.decompose_and_apply_with()
            # Reserve both actors without increasing the sink's total CPU reservation.
            stages.append(merger.with_(resources=Resources(cpus=0.5)))
            writer = writer.with_(
                resources=Resources(cpus=0.5), num_workers=1, ray_stage_spec={"is_actor_stage": True}
            )
        stages.append(writer)
        stages.append(
            PDFPageBudgetValidationStage(
                manifest_path=reader.manifest_path,
                expected_output_version=output_version(
                    {"pdf_extraction_config": reader.page_budget_extraction_config}
                ),
                stream_page_tasks=reader.stream_documents,
                max_pdfs=reader.max_pdfs,
                file_name_field=reader.file_name_field,
                url_field=reader.url_field,
            )
        )
    else:
        stages.append(
            InterleavedParquetWriterStage(path=output_dir, materialize_on_write=False, on_materialize_error="warn")
        )
    return Pipeline(
        name="nemotron_parse_pdf", description="PDF -> Nemotron-Parse -> Interleaved Parquet", stages=stages
    )
