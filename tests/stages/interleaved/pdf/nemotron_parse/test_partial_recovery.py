# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from unittest.mock import Mock

import pytest
from PIL import Image


def test_partial_requires_clean_body_and_known_stop():
    parser = pytest.importorskip("nemotron_parse.inference")
    from nemotron_parse.postprocessing import PostprocessOptions
    from tokenizers import Tokenizer, models, pre_tokenizers

    from nemo_curator.stages.interleaved.pdf.nemotron_parse._image_transport import image_to_bytes
    from nemo_curator.stages.interleaved.pdf.nemotron_parse._partial_recovery import recover

    unknown = "[UNK]"
    tokenizer = Tokenizer(models.WordLevel({unknown: 0, "loop": 1}, unk_token=unknown))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    body = "<x_0.1><y_0.1>A source page contains these eight different body words.<x_0.9><y_0.9><class_Text>"
    loop = " loop" * 220

    def check(reason: str, raw: str) -> dict | None:
        error = parser.GenerationError("fullpage", {"finish_reason": reason, "raw_out": raw})
        return recover(error, (100, 100), PostprocessOptions(), tokenizer, (1, 200, 1))

    assert check("repetition", body + loop)["page_recovery"]["state"] == "partial"
    assert check("length", body)["page_recovery"]["tail_tokens_removed"] == 0
    assert check("repetition", body) is None
    assert check("repetition", loop) is None
    assert check("length", body + loop) is None
    assert check("length", body.replace("class_Text", "class_Title")) is None
    assert check("stop", body) is None

    from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import NemotronParseHTTPClientStage

    stage = NemotronParseHTTPClientStage(endpoint="http://unused", model_name="model", parse_mode="single")
    stage._parser = Mock(options=PostprocessOptions())
    stage._parser.parse.side_effect = parser.GenerationError(
        "fullpage", {"finish_reason": "repetition", "raw_out": body + loop}
    )
    row = {"binary_content": image_to_bytes(Image.new("RGB", (100, 100), "white"))}
    assert stage._parse_page(row, False)["materialize_error"]
    stage.repetition_detection = (1, 200, 1)
    stage._recovery_tokenizer = tokenizer
    partial = json.loads(stage._parse_page(row, False)["parse_document"])
    assert partial["page_recovery"]["stop_reason"] == "repetition"
    blank = stage._parse_page({**row, "source_ref": '{"verified_blank":true}'}, False)
    assert json.loads(blank["parse_document"])["page_recovery"]["state"] == "empty"
    assert stage._parser.parse.call_count == 2
