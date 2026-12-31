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

"""Inference-server configuration for Nemotron-Parse 3.5."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from nemo_curator.core.serve import (
    DynamoRouterConfig,
    DynamoServerConfig,
    DynamoVLLMModelConfig,
    InferenceServer,
)
from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import DEFAULT_MODEL_NAME

# Serving flags from the model repository's DFlash2 profile (`reference/dflash2-passes/serve-single.sh`).
_DEFAULT_ENGINE_KWARGS: dict[str, Any] = {
    "trust_remote_code": True,
    "dtype": "bfloat16",
    "distributed_executor_backend": "uni",
    "max_model_len": 16384,
    "max_num_seqs": 128,
    "max_num_batched_tokens": 32768,
    "enable_prefix_caching": False,
    "mm_processor_cache_gb": 0,
    "async_scheduling": True,
    "limit_mm_per_prompt": {"image": 1},
    "attention_config": {"backend": "FLASH_ATTN", "flash_attn_version": 3},
    # Without the capture sizes the larger speculative-decoding batches run uncaptured,
    # which cost 8% of the pages per second at the default page size and 17-29% at 1024x1024.
    "compilation_config": {
        "mode": 0,
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "cudagraph_capture_sizes": [
            *[1, 2, 4, 8, 16, 17, 32, 34, 64, 68, 128, 136, 256, 272, 512, 544],
            *[1024, 1088, 2048, 2176, 4096, 4352, 8192, 8704],
        ],
    },
}


def create_nemotron_parse_inference_server(  # noqa: PLR0913
    *,
    model_path: str,
    model_name: str = DEFAULT_MODEL_NAME,
    num_replicas: int = 1,
    engine_kwargs: dict[str, Any] | None = None,
    request_timeout_s: float = 300.0,
    health_check_timeout_s: int = 900,
) -> InferenceServer:
    """Return a Dynamo inference server configured for Nemotron-Parse 3.5.

    ``model_path`` is a local copy of the model repository that the serving
    nodes can read. It must hold the ``dflash2`` draft model, which the
    repository's ``main`` branch has.

    The returned server is not started. Use it as a context manager or call
    :meth:`InferenceServer.start` and :meth:`InferenceServer.stop` explicitly.
    """
    if num_replicas < 1:
        msg = f"num_replicas must be at least 1, got {num_replicas}"
        raise ValueError(msg)
    if request_timeout_s < 1:
        msg = f"request_timeout_s must be at least 1, got {request_timeout_s}"
        raise ValueError(msg)
    # The workers load the model from their own working directories.
    model_path = str(Path(model_path).absolute())
    draft_model = {"method": "dflash", "model": f"{model_path}/dflash2", "num_speculative_tokens": 16}

    model = DynamoVLLMModelConfig(
        model_identifier=model_path,
        model_name=model_name,
        engine_kwargs={**_DEFAULT_ENGINE_KWARGS, "speculative_config": draft_model, **(engine_kwargs or {})},
        num_replicas=num_replicas,
        # Prebuilt kernels for the FlashInfer that Dynamo's vLLM installs; without them
        # every server start compiles kernels for about 10 minutes.
        runtime_env={
            "uv": {
                "packages": ["flashinfer-jit-cache==0.7.2.post1"],
                "uv_pip_install_options": ["--extra-index-url", "https://flashinfer.ai/whl/cu130"],
            }
        },
        # Dynamo's own chat processor needs a template that places the image itself; the
        # model's template leaves that to vLLM's processor, which is about 4x slower.
        dynamo_kwargs={
            "enable_multimodal": True,
            "custom_jinja_template": str(Path(__file__).with_name("dynamo_chat_template.jinja")),
        },
    )
    backend = DynamoServerConfig(
        request_plane="tcp",
        router=DynamoRouterConfig(router_kwargs={"model_name": model_name, "model_path": model_path}),
        # No vLLM plugins: Dynamo's vLLM serves the model itself, and the plugin of the model's
        # package, which the workers inherit from a driver with the `nemotron_parse` extra, refuses it.
        subprocess_env={"DYN_TCP_REQUEST_TIMEOUT": str(int(request_timeout_s)), "VLLM_PLUGINS": ""},
    )
    return InferenceServer(models=[model], backend=backend, health_check_timeout_s=health_check_timeout_s)
