# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

from nemo_curator.backends.ray_data.adapter import RayDataStageAdapter
from nemo_curator.stages.interleaved.pdf.nemotron_parse.executor import PDFPageExecutor
from nemo_curator.stages.interleaved.pdf.nemotron_parse.pipeline import build_pdf_pipeline
from nemo_curator.stages.interleaved.pdf.nemotron_parse.writer import PDFMergeAndWriteStage
from tests.stages.interleaved.pdf.nemotron_parse.utils import page_reader


@pytest.mark.parametrize("mode", ["grouped", "stream", "ranges"])
def test_page_pipeline_selects_document_sink(tmp_path: Path, mode: str):
    stream = mode != "grouped"
    reader = page_reader(
        overlap_rendering=mode != "ranges",
        stream_page_tasks=mode == "stream",
        range_per_task=mode == "ranges",
        inference_server_client_num_workers=3,
    )
    pipeline = build_pdf_pipeline(reader, str(tmp_path / "output"))
    pipeline.build()
    if stream:
        source, *extraction, _, sink, validator = pipeline.stages
        assert isinstance(sink, PDFMergeAndWriteStage)
        merge, writer = sink.merger, sink.writer
    else:
        source, *extraction, _, merge, writer, validator = pipeline.stages
    if mode == "ranges":
        renderer, client = extraction
        executor = PDFPageExecutor()
        for stage in (renderer, client):
            assert type(executor._stage_adapter(stage)) is RayDataStageAdapter
            assert stage.num_workers() == 3
    else:
        (client,) = extraction
        assert client.stream_page_tasks is stream
    assert source._prefer_driver_as_source is stream
    assert (merge.manifest_path is not None) is stream
    assert writer.schema is not None
    assert writer.mode == "error"
    assert validator.stream_page_tasks is stream
