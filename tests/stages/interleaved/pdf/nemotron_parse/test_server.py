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

from nemo_curator.core.serve.dynamo.vllm import dynamo_runtime_env, merge_model_runtime_envs
from nemo_curator.stages.interleaved.pdf.nemotron_parse.server import (
    _check_parse_worker_dependencies,
    create_nemotron_parse_inference_server,
)


def test_dynamo_server_requires_local_parse_package() -> None:
    with pytest.raises(ValueError, match="requires nemotron_parse_path"):
        create_nemotron_parse_inference_server()


@pytest.mark.parametrize("num_replicas", [0, -1])
def test_rejects_non_positive_replica_count(num_replicas: int) -> None:
    with pytest.raises(ValueError, match="num_replicas must be at least 1"):
        create_nemotron_parse_inference_server(num_replicas=num_replicas)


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
        engine_kwargs={"max_num_seqs": 64},
        nemotron_parse_path=model_path,
    )

    model = server.models[0]
    assert model.runtime_env["uv"]["packages"] == [
        "albumentations==2.0.8",
        "openai>=3.37,<4",
        "flashinfer-python==0.6.14",
        "flashinfer-cubin==0.6.14",
        model_path,
    ]
    reinstall = ["--reinstall-package", "torch", "--reinstall-package", "torchvision"]
    assert model.runtime_env["uv"]["uv_pip_install_options"] == (
        ["--extra-index-url", "https://flashinfer.ai/whl"] + (reinstall if driver_torch.endswith("+cpu") else [])
    )
    for runtime_env in (dynamo_runtime_env(model), merge_model_runtime_envs([model])):
        assert runtime_env["worker_process_setup_hook"] is _check_parse_worker_dependencies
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


def test_worker_preflight_imports_installed_flashinfer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FLASHINFER_WORKSPACE_BASE", str(tmp_path))
    pytest.importorskip("flashinfer")
    _check_parse_worker_dependencies()


def test_worker_preflight_rejects_mismatched_flashinfer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.metadata

    distributions = {}
    for package, version in (
        ("flashinfer-python", "0.6.14"),
        ("flashinfer-cubin", "0.6.11.post2"),
        ("vllm", "0.26.0"),
    ):
        path = tmp_path / f"{package}.dist-info"
        path.mkdir()
        (path / "METADATA").write_text(f"Name: {package}\nVersion: {version}\n")
        distributions[package] = importlib.metadata.PathDistribution(path)
    monkeypatch.setattr(importlib.metadata, "distribution", distributions.__getitem__)
    with pytest.raises(RuntimeError, match="matching FlashInfer Python/cubin versions"):
        _check_parse_worker_dependencies()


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


def test_rejects_unknown_dynamo_chat_processor() -> None:
    with pytest.raises(ValueError, match="Unsupported Dynamo chat processor"):
        create_nemotron_parse_inference_server(dynamo_chat_processor="unknown")


def test_parse_hub_identifier_is_not_a_frontend_local_path(tmp_path: Path) -> None:
    server = create_nemotron_parse_inference_server(
        model_path="nvidia/Nemotron-3.5-Parse",
        nemotron_parse_path=str(tmp_path),
    )
    router = server.backend.router.router_kwargs
    assert router["model_name"] == "nvidia/Nemotron-3.5-Parse"
    assert "model_path" not in router


def test_local_parse_model_rejects_ray_serve() -> None:
    with pytest.raises(ValueError, match="requires the dynamo backend"):
        create_nemotron_parse_inference_server(backend="ray-serve", nemotron_parse_path="/models/parse35")
