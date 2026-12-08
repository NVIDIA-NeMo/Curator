# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

from nemo_curator.stages.interleaved.pdf.nemotron_parse.pipeline import build_pdf_pipeline
from nemo_curator.stages.interleaved.pdf.nemotron_parse.writer import PDFMergeAndWriteStage
from tests.stages.interleaved.pdf.nemotron_parse.utils import page_reader


@pytest.mark.parametrize("stream", [False, True])
def test_page_pipeline_selects_document_sink(tmp_path: Path, stream: bool):
    reader = page_reader(overlap_rendering=True, stream_page_tasks=stream)
    pipeline = build_pdf_pipeline(reader, str(tmp_path / "output"))
    pipeline.build()
    if stream:
        source, client, _, sink, validator = pipeline.stages
        assert isinstance(sink, PDFMergeAndWriteStage)
        merge, writer = sink.merger, sink.writer
    else:
        source, client, _, merge, writer, validator = pipeline.stages
    assert source._prefer_driver_as_source is stream
    assert client.stream_page_tasks is stream
    assert (merge.manifest_path is not None) is stream
    assert writer.schema is not None
    assert writer.mode == "error"
    assert validator.stream_page_tasks is stream
