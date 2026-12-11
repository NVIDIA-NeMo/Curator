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

"""Inference-server configuration for Nemotron-Parse."""

from __future__ import annotations

import contextlib
import importlib.metadata
import os
from pathlib import Path
from typing import Any, Literal

from loguru import logger

from nemo_curator.core.serve import (
    DynamoRouterConfig,
    DynamoServerConfig,
    DynamoVLLMModelConfig,
    InferenceServer,
)
from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import DEFAULT_MODEL_PATH

NemotronParseServerBackend = Literal["dynamo"]

_DEFAULT_ENGINE_KWARGS: dict[str, Any] = {
    "trust_remote_code": True,
    "dtype": "bfloat16",
    "limit_mm_per_prompt": {"image": 1},
    "enable_prefix_caching": False,
    "disable_hybrid_kv_cache_manager": False,
    "tensor_parallel_size": 1,
    "distributed_executor_backend": "uni",
    "max_model_len": 16384,
    "max_num_batched_tokens": 16384,
}


def _check_parse_worker_dependencies() -> None:
    """Check FlashInfer inside the actor's installed environment before serving."""
    versions: dict[str, str] = {}
    for package in ("flashinfer-python", "flashinfer-cubin", "vllm"):
        distribution = importlib.metadata.distribution(package)
        versions[package] = distribution.version
        logger.info("Parse worker: {}=={} at {}", package, distribution.version, distribution.locate_file(""))
    if versions["flashinfer-python"] != versions["flashinfer-cubin"]:
        msg = f"Parse worker requires matching FlashInfer Python/cubin versions, got {versions}"
        raise RuntimeError(msg)
    for name in ("flashinfer", "flashinfer_cubin"):
        module = importlib.import_module(name)
        logger.info("Parse worker imported {} from {}", name, module.__file__)


def _dynamo_options(
    model_path: str, model_name: str | None, nemotron_parse_path: str, chat_processor: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    dynamo_kwargs: dict[str, Any] = {"enable_multimodal": True}
    router_kwargs: dict[str, Any] = {"dyn_chat_processor": chat_processor, "model_name": model_name or model_path}
    if chat_processor == "dynamo":
        # Native processing needs image placeholders in content arrays;
        # the model's vLLM template expects already-expanded content.
        dynamo_kwargs["custom_jinja_template"] = str(Path(__file__).with_name("parse35_dynamo.jinja"))
    else:
        router_kwargs.update(
            trust_remote_code=True,
            chat_template=os.path.join(nemotron_parse_path, "chat_template.jinja"),
        )
    # The frontend's --model-path accepts only local directories.
    if Path(model_path).is_dir():
        router_kwargs["model_path"] = model_path
    return router_kwargs, dynamo_kwargs


def create_nemotron_parse_inference_server(  # noqa: PLR0913
    *,
    model_path: str = DEFAULT_MODEL_PATH,
    model_name: str | None = None,
    backend: NemotronParseServerBackend = "dynamo",
    num_replicas: int = 1,
    engine_kwargs: dict[str, Any] | None = None,
    request_timeout_s: float = 300.0,
    health_check_timeout_s: int = 900,
    nemotron_parse_path: str | None = None,
    dynamo_chat_processor: Literal["dynamo", "vllm"] = "dynamo",
) -> InferenceServer:
    """Return an inference server configured for Nemotron-Parse PDFs.

    The returned server is not started. Use it as a context manager or call
    :meth:`InferenceServer.start` and :meth:`InferenceServer.stop` explicitly.
    Set ``nemotron_parse_path`` to a local Nemotron Parse 3.5 model repository
    to serve that model through Dynamo: its package is installed on every
    serving worker. Parse 3.5 uses Dynamo's native Rust chat frontend with
    the bundled multimodal template by default. Set ``dynamo_chat_processor``
    to ``"vllm"`` for Dynamo's Python frontend with the model's vLLM template.
    Local model and template paths must be accessible on the serving nodes.
    """
    if num_replicas < 1:
        msg = f"num_replicas must be at least 1, got {num_replicas}"
        raise ValueError(msg)
    if request_timeout_s < 1:
        msg = f"request_timeout_s must be at least 1, got {request_timeout_s}"
        raise ValueError(msg)
    if dynamo_chat_processor not in ("dynamo", "vllm"):
        msg = f"Unsupported Dynamo chat processor: {dynamo_chat_processor}"
        raise ValueError(msg)
    if backend != "dynamo":
        msg = f"Managed Parse 3.5 requires the dynamo backend, got {backend}"
        raise ValueError(msg)
    if not nemotron_parse_path:
        msg = "Managed Parse 3.5 requires nemotron_parse_path to the local model repository"
        raise ValueError(msg)

    # The driver's OpenAI client can predate the response types vLLM's tool parsers import.
    worker_install: dict[str, Any] = {
        # Actor installs can upgrade flashinfer-python while retaining the driver's old cubin.
        "packages": [
            "albumentations==2.0.8",
            "openai>=3.37,<4",
            "flashinfer-python==0.6.14",
            "flashinfer-cubin==0.6.14",
            nemotron_parse_path,
        ],
        "uv_pip_install_options": ["--extra-index-url", "https://flashinfer.ai/whl"],
    }
    # A Ray actor cloned from a CPU driver needs CUDA wheels for Parse's vLLM worker.
    with contextlib.suppress(importlib.metadata.PackageNotFoundError):
        if importlib.metadata.version("torch").endswith("+cpu"):
            worker_install["uv_pip_install_options"].extend(
                [
                    "--reinstall-package",
                    "torch",
                    "--reinstall-package",
                    "torchvision",
                ]
            )

    router_kwargs, dynamo_kwargs = _dynamo_options(model_path, model_name, nemotron_parse_path, dynamo_chat_processor)
    model = DynamoVLLMModelConfig(
        model_identifier=model_path,
        model_name=model_name,
        engine_kwargs={**_DEFAULT_ENGINE_KWARGS, **(engine_kwargs or {})},
        runtime_env={"uv": worker_install, "worker_process_setup_hook": _check_parse_worker_dependencies},
        num_replicas=num_replicas,
        dynamo_kwargs=dynamo_kwargs,
    )
    server_config = DynamoServerConfig(
        request_plane="tcp",
        router=DynamoRouterConfig(router_kwargs=router_kwargs),
        subprocess_env={"DYN_TCP_REQUEST_TIMEOUT": str(int(request_timeout_s))},
    )
    return InferenceServer(models=[model], backend=server_config, health_check_timeout_s=health_check_timeout_s)
