# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Physical-page accounting through the stock interleaved Parquet writer."""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from nemo_curator.stages.interleaved.io import InterleavedParquetWriterStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.postprocess import NemotronParsePostprocessStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.utils import image_to_bytes
from nemo_curator.stages.interleaved.pdf.nemotron_parse.validation import validate_page_outputs
from nemo_curator.tasks import InterleavedBatch


@pytest.fixture
def published(tmp_path: Path, parse_blocks: list[dict]) -> Path:
    """Write a document with a failed render between two usable physical pages."""
    parse_blocks.append({"class": "Text", "bbox": [0.0, 0.0, 1.0, 1.0], "content": "Test"})
    png = image_to_bytes(Image.new("RGB", (64, 64), "blue"))
    rows = [
        {
            "sample_id": "document",
            "pdf_name": "document.pdf",
            "url": "",
            "position": i,
            "modality": "image",
            "binary_content": png if i in (0, 2) else None,
            "text_content": "<x_0.00><y_0.00>Test<x_1.00><y_1.00><class_Text>" if i in (0, 2) else "",
            "source_ref": '{"verified_blank":true}' if i == 3 else None,
            "materialize_error": "render_error" if i == 1 else None,
            "partial_reason": "length" if i == 2 else None,
        }
        for i in range(4)
    ]
    task = InterleavedBatch(dataset_name="test", data=pa.Table.from_pylist(rows), _metadata={"track_pages": True})
    result = NemotronParsePostprocessStage().process(task)
    assert result is not None
    directory = tmp_path / "published"
    writer = InterleavedParquetWriterStage(
        path=str(directory), materialize_on_write=False, on_materialize_error="warn"
    )
    writer.process(result)
    (path,) = directory.glob("*.parquet")
    return path


def test_validate_page_outputs(published: Path) -> None:
    """Count recoveries separately and reject missing, duplicated or renumbered documents."""
    expected = {"document.pdf": 4}
    assert validate_page_outputs(expected, [str(published)]) == {"populated": 1, "partial": 1, "failed": 1, "empty": 1}
    assert expected == {"document.pdf": 4}
    with pytest.raises(ValueError, match="Missing output"):
        validate_page_outputs({**expected, "missing.pdf": 1}, [str(published)])
    with pytest.raises(ValueError, match="duplicate"):
        validate_page_outputs(expected, [str(published)] * 2)
    with pytest.raises(ValueError, match="page count"):
        validate_page_outputs({"document.pdf": 3}, [str(published)])


@pytest.mark.parametrize("issue", ["shift", "bad_ref", "missing", "hidden_failure", "unverified_blank"])
def test_reject_inconsistent_rows(published: Path, issue: str) -> None:
    """Do not accept a valid metadata header as proof that the rows were delivered."""
    table = pq.read_table(published)
    rows = table.to_pylist()
    if issue == "shift":
        rows[-1]["page_number"] = 1
    elif issue == "bad_ref":
        rows[-1]["source_ref"] = '{"page":1}'
    elif issue == "missing":
        rows.pop()
    elif issue == "hidden_failure":
        rows[2]["materialize_error"] = None
    else:
        info = json.loads(rows[0]["text_content"])
        info["page_outcomes"][-1]["reason"] = None
        rows[0]["text_content"] = json.dumps(info)
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), published)
    with pytest.raises(ValueError, match=r"element|outcome"):
        validate_page_outputs({"document.pdf": 4}, [str(published)])
