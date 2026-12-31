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

import pytest
from jinja2 import Environment, StrictUndefined, Template, TemplateError
from ray.runtime_env import RuntimeEnv

from nemo_curator.core.serve import DynamoServerConfig, DynamoVLLMModelConfig
from nemo_curator.core.serve.dynamo.vllm import dynamo_runtime_env, merge_model_runtime_envs
from nemo_curator.stages.interleaved.pdf.nemotron_parse.server import create_nemotron_parse_inference_server


@pytest.mark.parametrize(
    ("options", "message"),
    [
        pytest.param({"nemotron_parse_path": None}, "requires nemotron_parse_path", id="missing-package"),
        pytest.param({"num_replicas": 0}, "num_replicas must be at least 1", id="zero-replicas"),
        pytest.param({"num_replicas": -1}, "num_replicas must be at least 1", id="negative-replicas"),
        pytest.param({"request_timeout_s": 0}, "request_timeout_s must be at least 1", id="zero-timeout"),
        pytest.param({"dynamo_chat_processor": "unknown"}, "Unsupported Dynamo chat processor", id="chat-processor"),
        pytest.param({"backend": "ray-serve"}, "requires the dynamo backend", id="ray-serve"),
    ],
)
def test_invalid_server_settings(options: dict, message: str) -> None:
    settings = {"nemotron_parse_path": "/models/parse35", **options}
    with pytest.raises(ValueError, match=message):
        create_nemotron_parse_inference_server(**settings)


@pytest.mark.parametrize("driver_torch", ["2.10.0+cu130", "2.10.0+cpu"])
def test_local_parse_model_configures_dynamo_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, driver_torch: str
) -> None:
    monkeypatch.setattr(
        "nemo_curator.stages.interleaved.pdf.nemotron_parse.server.importlib.metadata.version", lambda _: driver_torch
    )
    model_path = str(tmp_path)
    server = create_nemotron_parse_inference_server(
        model_path=model_path,
        model_name="nemotron-parse",
        num_replicas=2,
        request_timeout_s=123,
        engine_kwargs={"max_num_seqs": 64, "enforce_eager": True, "enable_prefix_caching": True},
        nemotron_parse_path=model_path,
    )

    model = server.models[0]
    assert isinstance(model, DynamoVLLMModelConfig)
    assert (model.model_identifier, model.model_name, model.num_replicas) == (model_path, "nemotron-parse", 2)
    assert model.engine_kwargs["limit_mm_per_prompt"] == {"image": 1}
    assert model.engine_kwargs["enforce_eager"] is True
    assert model.engine_kwargs["enable_prefix_caching"] is True
    assert "attention_backend" not in model.engine_kwargs
    assert isinstance(server.backend, DynamoServerConfig)
    assert server.backend.request_plane == "tcp"
    assert server.backend.subprocess_env == {"DYN_TCP_REQUEST_TIMEOUT": "123"}
    assert model.runtime_env["uv"]["packages"] == [
        "albumentations==2.0.8",
        "openai>=3.37,<4",
        "flashinfer-python==0.6.14",
        "flashinfer-cubin==0.6.14",
        "quack-kernels==0.6.3",
        model_path,
    ]
    reinstall = ["--reinstall-package", "torch", "--reinstall-package", "torchvision"]
    assert model.runtime_env["uv"]["uv_pip_install_options"] == (
        ["--extra-index-url", "https://flashinfer.ai/whl"] + (reinstall if driver_torch.endswith("+cpu") else [])
    )
    for runtime_env in (dynamo_runtime_env(model), merge_model_runtime_envs([model])):
        assert set(model.runtime_env["uv"]["packages"]) <= set(runtime_env["uv"]["packages"])
        serialized = RuntimeEnv(**runtime_env).serialize()
        assert RuntimeEnv.deserialize(serialized)["uv"]["packages"] == runtime_env["uv"]["packages"]
        assert "--override" in runtime_env["uv"]["uv_pip_install_options"]
        assert "https://flashinfer.ai/whl" in runtime_env["uv"]["uv_pip_install_options"]
    assert model.engine_kwargs["tensor_parallel_size"] == 1
    assert model.engine_kwargs["distributed_executor_backend"] == "uni"
    assert model.engine_kwargs["max_model_len"] == 16384
    assert model.engine_kwargs["max_num_batched_tokens"] == 16384
    assert model.engine_kwargs["max_num_seqs"] == 64
    assert "attention_config" not in model.engine_kwargs
    assert server.backend.router.router_kwargs == {
        "dyn_chat_processor": "dynamo",
        "model_name": "nemotron-parse",
        "model_path": model_path,
    }
    assert model.engine_kwargs["trust_remote_code"] is True
    template_path = Path(model.dynamo_kwargs["custom_jinja_template"])
    assert template_path.is_file()
    assert model.dynamo_kwargs["enable_multimodal"] is True


def test_python_frontend_uses_model_template_without_native_override(tmp_path: Path) -> None:
    server = create_nemotron_parse_inference_server(
        model_path=str(tmp_path),
        nemotron_parse_path=str(tmp_path),
        dynamo_chat_processor="vllm",
    )
    assert server.backend.router.router_kwargs == {
        "dyn_chat_processor": "vllm",
        "model_name": str(tmp_path),
        "model_path": str(tmp_path),
        "trust_remote_code": True,
        "chat_template": str(tmp_path / "chat_template.jinja"),
    }
    assert server.models[0].dynamo_kwargs == {"enable_multimodal": True}


@pytest.fixture
def native_template(tmp_path: Path) -> Template:
    server = create_nemotron_parse_inference_server(nemotron_parse_path=str(tmp_path))
    path = Path(server.models[0].dynamo_kwargs["custom_jinja_template"])
    return Environment(undefined=StrictUndefined, autoescape=False).from_string(path.read_text())  # noqa: S701


@pytest.mark.parametrize("image_type", ["image", "image_url"])
def test_native_template_preserves_image_placeholders_and_prompt(image_type: str, native_template: Template) -> None:
    # Native content arrays carry image URLs separately. The placeholder must
    # match the model's processor while the parser's prompt remains untouched.
    messages = [
        {"content": [{"type": "text", "text": "system\n"}]},
        {"content": [{"type": "text", "text": "extract <table>\n"}, {"type": image_type, image_type: "page.png"}]},
    ]
    assert native_template.render(messages=messages) == "system\n<pad>\nextract <table>\n"


def test_native_template_rejects_unexpanded_string_content(native_template: Template) -> None:
    def raise_exception(message: str) -> None:
        raise TemplateError(message)

    with pytest.raises(TemplateError, match="requires content arrays"):
        native_template.render(messages=[{"content": "not a multimodal array"}], raise_exception=raise_exception)


def test_parse_hub_identifier_is_not_a_frontend_local_path(tmp_path: Path) -> None:
    server = create_nemotron_parse_inference_server(
        model_path="nvidia/Nemotron-3.5-Parse",
        nemotron_parse_path=str(tmp_path),
    )
    router = server.backend.router.router_kwargs
    assert router["model_name"] == "nvidia/Nemotron-3.5-Parse"
    assert "model_path" not in router
