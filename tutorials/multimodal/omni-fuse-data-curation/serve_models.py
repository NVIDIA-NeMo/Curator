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

"""Standalone self-hosting launcher using NeMo Curator's InferenceServer (Ray Serve + vLLM).

Serves the Omni-Fuse describer (`nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16`) and/or
text embedder (`nvidia/Nemotron-3.5-Embed-1B-BF16`) behind a single OpenAI-compatible endpoint
for `1_sns.py`, `2_embed.py`, `1_2_parallel.py`, and `4_datablend.py`.

Requires the optional `serve` dependency extra (`uv sync --extra serve`).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import signal
import tempfile
import threading
from pathlib import Path
from typing import Any

from omnifuse_tutorial.nvidia_api import DESCRIBER_MODEL, EMBEDDING_MODEL

from nemo_curator.core.client import RayClient
from nemo_curator.core.serve import InferenceServer, RayServeModelConfig

DEFAULT_DESCRIBER_HF_MODEL = "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16"
DEFAULT_EMBEDDER_HF_MODEL = "nvidia/Nemotron-3.5-Embed-1B-BF16"
# Nemotron-3.5-Embed-1B requires transformers v5 (`ministral3`), while the tutorial's main venv
# pins transformers<5 for LanguageBind / GroundingDINO / omni-embed-nemotron-3b. Ray Serve
# isolates transformers v5 inside the embedder actor via `runtime_env`.
DEFAULT_EMBEDDER_TRANSFORMERS_VERSION = "5.19.0"
DEFAULT_RAY_TEMP_DIR = str(Path(tempfile.gettempdir()) / "ray-omnifuse-serve")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the standalone InferenceServer launcher."""
    parser = argparse.ArgumentParser(
        description="Self-host the Omni-Fuse describer and/or embedder via NeMo Curator InferenceServer."
    )
    parser.add_argument(
        "--models",
        choices=("all", "describer", "embedder"),
        default="all",
        help="Which model(s) to deploy behind the OpenAI-compatible endpoint (default: all).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="HTTP port for the OpenAI-compatible endpoint (default: 8000).",
    )
    parser.add_argument(
        "--describer-model",
        default=DEFAULT_DESCRIBER_HF_MODEL,
        help=f"Hugging Face model ID or local path for the multimodal describer (default: {DEFAULT_DESCRIBER_HF_MODEL}).",
    )
    parser.add_argument(
        "--embedder-model",
        default=DEFAULT_EMBEDDER_HF_MODEL,
        help=f"Hugging Face model ID or local path for the text embedder (default: {DEFAULT_EMBEDDER_HF_MODEL}).",
    )
    parser.add_argument(
        "--describer-tp",
        type=int,
        default=2,
        help="Tensor parallel size for the 30B describer (default: 2 for 46 GiB GPUs; use 1 on 80+ GiB GPUs).",
    )
    parser.add_argument(
        "--describer-max-model-len",
        type=int,
        default=32768,
        help="Max sequence length for the describer (default: 32768).",
    )
    parser.add_argument(
        "--embedder-max-model-len",
        type=int,
        default=32768,
        help="Max sequence length for the embedder (default: 32768).",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.90,
        help="vLLM gpu_memory_utilization fraction per GPU (default: 0.90).",
    )
    parser.add_argument(
        "--max-num-seqs",
        type=int,
        default=8,
        help="Max concurrent sequences for the describer (default: 8).",
    )
    parser.add_argument(
        "--video-pruning-rate",
        type=float,
        default=0.5,
        help="Redundant video token pruning rate for Nemotron-3-Nano-Omni (default: 0.5).",
    )
    parser.add_argument(
        "--video-fps",
        type=int,
        default=2,
        help="Video sampling FPS passed via vLLM media_io_kwargs (default: 2).",
    )
    parser.add_argument(
        "--video-num-frames",
        type=int,
        default=64,
        help="Max sampled video frames passed via vLLM media_io_kwargs (default: 64).",
    )
    parser.add_argument(
        "--embedder-transformers-version",
        default=DEFAULT_EMBEDDER_TRANSFORMERS_VERSION,
        help=(
            "transformers v5 version installed in the embedder Ray actor runtime_env "
            f"(default: {DEFAULT_EMBEDDER_TRANSFORMERS_VERSION})."
        ),
    )
    parser.add_argument(
        "--enforce-eager",
        action="store_true",
        help="Disable CUDA graph capture in vLLM for faster startup and lower memory overhead.",
    )
    parser.add_argument(
        "--health-check-timeout",
        type=int,
        default=1200,
        help="Seconds to wait for InferenceServer health checks before timing out (default: 1200).",
    )
    parser.add_argument(
        "--num-gpus",
        type=int,
        default=None,
        help="GPUs to expose to the standalone Ray cluster (default: all GPUs visible via CUDA_VISIBLE_DEVICES).",
    )
    parser.add_argument(
        "--ray-temp-dir",
        default=DEFAULT_RAY_TEMP_DIR,
        help=(
            "Isolated Ray temp directory when starting a standalone cluster (ignored if RAY_ADDRESS is set; "
            f"default: {DEFAULT_RAY_TEMP_DIR})."
        ),
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show verbose Ray Serve and vLLM engine logs.",
    )
    args = parser.parse_args()
    if args.describer_tp < 1:
        parser.error("--describer-tp must be >= 1")
    if args.port < 1:
        parser.error("--port must be >= 1")
    return args


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def _check_serve_dependencies(*, need_embedder: bool) -> None:
    missing = [pkg for pkg in ("vllm", "ray.serve.llm") if not _has_module(pkg)]
    if missing:
        msg = (
            f"Missing self-hosting dependencies ({', '.join(missing)}). "
            "Install the optional `serve` extra first: `uv sync --extra serve`."
        )
        raise RuntimeError(msg)
    if need_embedder and shutil.which("uv") is None:
        msg = (
            "`uv` must be on PATH to launch the embedder actor's isolated transformers v5 runtime_env. "
            "Install uv or add it to PATH."
        )
        raise RuntimeError(msg)


def _worker_env_vars() -> dict[str, str]:
    env_vars: dict[str, str] = {}
    # FlashInfer's top-k/top-p sampler JIT-compiles via nvcc, which is absent in cuda-runtime images
    # and hosts without the CUDA toolkit. Fall back to PyTorch sampling automatically when nvcc is missing.
    if shutil.which("nvcc") is None and "VLLM_USE_FLASHINFER_SAMPLER" not in os.environ:
        env_vars["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    return env_vars


def build_describer_config(args: argparse.Namespace) -> RayServeModelConfig:
    """Build the RayServeModelConfig for the multimodal describer."""
    engine_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "tensor_parallel_size": args.describer_tp,
        "max_model_len": args.describer_max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "video_pruning_rate": args.video_pruning_rate,
        "limit_mm_per_prompt": {"video": 1, "image": 1, "audio": 1},
        "media_io_kwargs": {
            "video": {"fps": args.video_fps, "num_frames": args.video_num_frames},
        },
        "reasoning_parser": "nemotron_v3",
    }
    if args.enforce_eager:
        engine_kwargs["enforce_eager"] = True

    env_vars = _worker_env_vars()
    runtime_env = {"env_vars": env_vars} if env_vars else None

    return RayServeModelConfig(
        model_identifier=args.describer_model,
        model_name=DESCRIBER_MODEL,
        deployment_config={"autoscaling_config": {"min_replicas": 1, "max_replicas": 1}},
        engine_kwargs=engine_kwargs,
        runtime_env=runtime_env,
    )


def build_embedder_config(args: argparse.Namespace) -> RayServeModelConfig:
    """Build the RayServeModelConfig for the text embedder."""
    engine_kwargs: dict[str, Any] = {
        "dtype": "bfloat16",
        "max_model_len": args.embedder_max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        # Workaround for vLLM 0.22 + transformers v5: Nemotron-3.5-Embed-1B is a Mistral3 VLM
        # checkpoint, so disabling image inputs avoids dummy-image encoder profiling failure when
        # vLLM falls back to TransformersMultiModalEmbeddingModel (this tutorial only embeds text).
        "limit_mm_per_prompt": {"image": 0},
    }
    if args.enforce_eager:
        engine_kwargs["enforce_eager"] = True

    runtime_env: dict[str, Any] = {
        "uv": {"packages": [f"transformers=={args.embedder_transformers_version}"]},
    }
    if env_vars := _worker_env_vars():
        runtime_env["env_vars"] = env_vars

    return RayServeModelConfig(
        model_identifier=args.embedder_model,
        model_name=EMBEDDING_MODEL,
        deployment_config={"autoscaling_config": {"min_replicas": 1, "max_replicas": 1}},
        engine_kwargs=engine_kwargs,
        runtime_env=runtime_env,
    )


def main() -> None:
    args = parse_args()
    serve_describer = args.models in {"all", "describer"}
    serve_embedder = args.models in {"all", "embedder"}
    _check_serve_dependencies(need_embedder=serve_embedder)

    models: list[RayServeModelConfig] = []
    if serve_describer:
        models.append(build_describer_config(args))
    if serve_embedder:
        models.append(build_embedder_config(args))

    # Propagate the FlashInfer fallback to the local Ray head/workers if nvcc is absent.
    for key, value in _worker_env_vars().items():
        os.environ.setdefault(key, value)

    stop_event = threading.Event()

    def _handle_signal(signum: int, _frame: object) -> None:
        print(f"\nReceived signal {signum}; shutting down InferenceServer...", flush=True)
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    # Use an isolated ray_temp_dir when RAY_ADDRESS is unset so separate pipeline runs
    # (1_sns.py / 2_embed.py / 1_2_parallel.py) using the default /tmp/ray do not attach to
    # this server's GPU-occupied Ray cluster.
    ray_client = RayClient(
        ray_temp_dir=args.ray_temp_dir,
        num_gpus=args.num_gpus,
        include_dashboard=False,
    )
    ray_client.start()
    try:
        with InferenceServer(
            models=models,
            port=args.port,
            health_check_timeout_s=args.health_check_timeout,
            verbose=args.verbose,
        ) as server:
            env_hints = {}
            if serve_describer:
                env_hints["NVIDIA_API_BASE_URL"] = server.endpoint
            if serve_embedder:
                env_hints["NVIDIA_EMBEDDING_BASE_URL"] = server.endpoint

            summary = {
                "endpoint": server.endpoint,
                "models": [model.resolved_model_name for model in models],
                "env": env_hints,
            }
            print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
            print("InferenceServer is running. Press Ctrl+C to stop.", flush=True)
            stop_event.wait()
    finally:
        ray_client.stop()


if __name__ == "__main__":
    main()
