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

"""Tests for Nemotron-Parse inference-server configuration."""

from pathlib import Path

import jinja2
import pytest

from nemo_curator.core.serve import DynamoServerConfig, DynamoVLLMModelConfig
from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import PROMPT
from nemo_curator.stages.interleaved.pdf.nemotron_parse.server import create_nemotron_parse_inference_server


def test_server_serves_the_model_repository_through_dynamo() -> None:
    server = create_nemotron_parse_inference_server(
        model_path="/models/nemotron-parse",
        num_replicas=2,
        engine_kwargs={"enforce_eager": True},
        request_timeout_s=123,
    )

    model = server.models[0]
    assert isinstance(model, DynamoVLLMModelConfig)
    assert model.model_identifier == "/models/nemotron-parse"
    assert model.model_name == "nemotron-parse"
    assert model.num_replicas == 2
    assert model.engine_kwargs["limit_mm_per_prompt"] == {"image": 1}
    assert model.engine_kwargs["enforce_eager"] is True
    assert model.engine_kwargs["speculative_config"]["model"] == "/models/nemotron-parse/dflash2"
    assert model.runtime_env["uv"]["packages"] == ["flashinfer-jit-cache==0.7.2.post1"]
    assert isinstance(server.backend, DynamoServerConfig)
    assert server.backend.router.router_kwargs == {
        "model_name": "nemotron-parse",
        "model_path": "/models/nemotron-parse",
    }
    assert server.backend.subprocess_env == {"DYN_TCP_REQUEST_TIMEOUT": "123", "VLLM_PLUGINS": ""}


def test_chat_template_puts_the_image_before_the_prompt() -> None:
    server = create_nemotron_parse_inference_server(model_path="/models/nemotron-parse")
    template = jinja2.Template(Path(server.models[0].dynamo_kwargs["custom_jinja_template"]).read_text())
    content = [
        {"type": "text", "text": PROMPT},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
    ]

    assert template.render(messages=[{"role": "user", "content": content}]) == "<pad>\n" + PROMPT


def test_relative_model_path_becomes_absolute() -> None:
    server = create_nemotron_parse_inference_server(model_path="models/nemotron-parse")

    expected = str(Path("models/nemotron-parse").absolute())
    assert server.models[0].model_identifier == expected
    assert server.models[0].engine_kwargs["speculative_config"]["model"] == f"{expected}/dflash2"


@pytest.mark.parametrize("num_replicas", [0, -1])
def test_rejects_non_positive_replica_count(num_replicas: int) -> None:
    with pytest.raises(ValueError, match="num_replicas must be at least 1"):
        create_nemotron_parse_inference_server(model_path="/models/nemotron-parse", num_replicas=num_replicas)
