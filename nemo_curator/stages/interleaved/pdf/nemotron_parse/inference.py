# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

"""In-process and HTTP inference stages for Nemotron-Parse."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import importlib.metadata
import io
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar, copy_context
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import torch
from loguru import logger
from packaging.version import Version
from PIL import Image

from nemo_curator.models.client.llm_client import GenerationConfig
from nemo_curator.models.client.openai_client import AsyncOpenAIClient
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse._image_transport import has_png_batch_provenance
from nemo_curator.stages.interleaved.pdf.nemotron_parse.extraction import parser_package_identity
from nemo_curator.stages.interleaved.pdf.nemotron_parse.page_budget import (
    ExtractionConfigMismatchError,
    output_version,
    validate_extraction_config,
)
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import InterleavedBatch

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable


DEFAULT_MODEL_PATH = "nvidia/NVIDIA-Nemotron-Parse-v1.2"
PROMPT_BASE = "</s><s><predict_bbox><predict_classes><output_markdown>"
DEFAULT_MAX_TOKENS = 8192
_RECOMMENDED_HTTP_CONCURRENCY = 32
_AMPERE_COMPUTE_CAPABILITY_MAJOR = 8
_BLACKWELL_COMPUTE_CAPABILITY_MAJOR = 10

_NEMOTRON_PARSE_SAMPLING_PARAMS: dict[str, Any] = {
    "temperature": 0,
    "top_p": 1.0,
    "top_k": 1,
    "repetition_penalty": 1.1,
    "max_tokens": DEFAULT_MAX_TOKENS,
    "skip_special_tokens": False,
    "seed": None,
}
_OPENAI_GENERATION_CONFIG_FIELDS = {"max_tokens", "seed", "temperature", "top_p"}


@dataclass
class _ActiveParseRequests:
    tasks: set[asyncio.Task] = field(default_factory=set)
    closed: bool = False

    def cancel(self) -> None:
        # New requests and active HTTP retries for this parser share its cancellation scope.
        if not self.closed:
            self.closed = True
            for request in self.tasks:
                request.cancel()

    async def wait_for_parser(self, work: asyncio.Future) -> dict[str, Any]:
        try:
            # Cancelling an asyncio waiter cannot stop a parser thread.
            return await asyncio.shield(work)
        except asyncio.CancelledError:
            self.cancel()
            # Keep the request slot and the caller's PNG credit until the thread exits.
            while not work.done():
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.wait((work,))
            if not work.cancelled():
                work.exception()
            raise


_PARSE_ACTIVE_REQUESTS: ContextVar[_ActiveParseRequests | None] = ContextVar("active_parse_requests", default=None)
_PARSE_TRANSPORT: ContextVar[tuple[AsyncOpenAIClient, asyncio.AbstractEventLoop]] = ContextVar("parse_transport")
_PARSE_REQUESTS: ContextVar[list[dict[str, Any]]] = ContextVar("parse_requests")
_PARSE_ENCODED_IMAGE: ContextVar[tuple[bytes, tuple[int, int], bytes] | None] = ContextVar(
    "parse_encoded_image", default=None
)
_PARSE_IMAGE_METRICS: ContextVar[dict[str, int] | None] = ContextVar("parse_image_metrics", default=None)
_PARSE_INSTALL_HINT = (
    "Served Parse 3.5 requires the model team's nemotron-parse package. "
    "Install nemo-curator[interleaved_cpu,text_cpu,cv2] for client dependencies, then install nemotron-parse --no-deps."
)


def _nemotron_parse_sampling_params(max_tokens: int) -> dict[str, Any]:
    return {**_NEMOTRON_PARSE_SAMPLING_PARAMS, "max_tokens": max_tokens}


def _nemotron_parse_server_generation_config(max_tokens: int) -> GenerationConfig:
    return _server_generation_config(_nemotron_parse_sampling_params(max_tokens))


def _server_generation_config(sampling_params: dict[str, Any]) -> GenerationConfig:
    config_params = {key: value for key, value in sampling_params.items() if key in _OPENAI_GENERATION_CONFIG_FIELDS}
    extra_body = {key: value for key, value in sampling_params.items() if key not in config_params}
    return GenerationConfig(**config_params, extra_kwargs={"extra_body": extra_body})


RepetitionDetection = tuple[int, int] | tuple[int, int, int]
_REPETITION_FIELDS = ("max_pattern_size", "min_count", "min_pattern_size")


def _validate_repetition_detection(limits: Any, *, supported: bool) -> RepetitionDetection | None:  # noqa: ANN401
    """Validate the maximum pattern size, repeat count, and optional minimum pattern size."""
    if limits is None:
        return None
    if not supported:
        msg = "Repetition detection requires served Parse 3.5 single mode, pages_per_task, and an admitted extraction configuration"
        raise ValueError(msg)
    # vLLM reads a maximum of zero as "off" and rejects a count below two.
    if isinstance(limits, (tuple, list)) and len(limits) in (2, 3) and all(type(value) is int for value in limits):
        max_pattern_size, min_count, *minimum = limits
        if max_pattern_size >= 1 and min_count > 1 and (not minimum or 0 <= minimum[0] <= max_pattern_size):
            return tuple(limits)
    msg = (
        "repetition_detection must be (max_pattern_size >= 1, min_count >= 2) "
        "with an optional third integer 0 <= min_pattern_size <= max_pattern_size"
    )
    raise ValueError(msg)


def set_nemotron_parse_attention_backend(engine_kwargs: dict[str, Any]) -> None:
    """Select Triton where Nemotron-Parse is incompatible with vLLM's default."""
    if "attention_backend" in engine_kwargs or not torch.cuda.is_available():
        return

    capability_major = torch.cuda.get_device_capability()[0]
    if capability_major == _AMPERE_COMPUTE_CAPABILITY_MAJOR:
        engine_kwargs["attention_backend"] = "TRITON_ATTN"
        return

    if capability_major != _BLACKWELL_COMPUTE_CAPABILITY_MAJOR:
        return

    try:
        vllm_version = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        return
    if Version(vllm_version) < Version("0.23"):
        engine_kwargs["attention_backend"] = "TRITON_ATTN"


def build_task_prompt(*, text_in_pic: bool = False) -> str:
    """Build the Nemotron-Parse task prompt with the appropriate text-in-pic token."""
    suffix = "<predict_text_in_pic>" if text_in_pic else "<predict_no_text_in_pic>"
    return f"{PROMPT_BASE}{suffix}"


@dataclass
class NemotronParseInferenceStage(ProcessingStage[InterleavedBatch, InterleavedBatch]):
    """GPU stage: run Nemotron-Parse inference on pre-rendered page images.

    Reads PNG page images from ``binary_content``, runs model inference, and
    writes raw Nemotron-Parse output into ``text_content``.

    Supports two inference backends:

    - ``"vllm"`` (recommended): vLLM offline mode with continuous batching.
      Batching is handled internally by vLLM via ``max_num_seqs``.
    - ``"hf"``: HuggingFace Transformers with manual micro-batching via
      ``inference_batch_size``.

    Parameters
    ----------
    model_path
        HuggingFace model ID or local path (e.g. ``nvidia/NVIDIA-Nemotron-Parse-v1.2``).
    text_in_pic
        Whether to predict text inside pictures. When ``True``, uses the
        ``<predict_text_in_pic>`` prompt token; when ``False`` (default), uses
        ``<predict_no_text_in_pic>``. Only applies to Nemotron-Parse v1.2+.
    task_prompt
        Override the full prompt string. When set, ``text_in_pic`` is ignored.
    backend
        Inference backend: ``"vllm"`` or ``"hf"``.
    inference_batch_size
        Pages per GPU forward pass (HF backend only).
    max_num_seqs
        Maximum concurrent sequences (vLLM backend only).
    max_tokens
        Maximum number of generated tokens (vLLM backend only).
    engine_kwargs
        Extra keyword arguments forwarded to the vLLM engine (e.g.
        ``gpu_memory_utilization``, ``max_num_batched_tokens``). vLLM backend only.
    """

    model_path: str = DEFAULT_MODEL_PATH
    text_in_pic: bool = False
    task_prompt: str | None = None
    backend: str = "vllm"
    inference_batch_size: int = 4
    max_num_seqs: int = 64
    max_tokens: int = DEFAULT_MAX_TOKENS
    enforce_eager: bool = False
    engine_kwargs: dict[str, Any] | None = None
    name: str = "nemotron_parse_inference"
    resources: Resources = field(default_factory=lambda: Resources(cpus=4.0, gpus=1.0))

    def __post_init__(self) -> None:
        if self.task_prompt is None:
            self.task_prompt = build_task_prompt(text_in_pic=self.text_in_pic)

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    # -- setup / teardown --

    def setup_on_node(self, node_info: dict | None = None, worker_metadata: dict | None = None) -> None:  # noqa: ARG002
        """Initialize model once per node (serially) to avoid torch.compile race conditions."""
        self._initialize_model()

    def setup(self, worker_metadata: dict | None = None) -> None:  # noqa: ARG002
        if not (hasattr(self, "_llm") or hasattr(self, "_model")):
            self._initialize_model()

    def _initialize_model(self) -> None:
        if self.backend == "vllm":
            self._setup_vllm()
        else:
            self._setup_hf()

    def _setup_hf(self) -> None:
        from transformers import AutoModel, AutoProcessor, AutoTokenizer, GenerationConfig

        device = f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
        logger.info(f"[HF] Loading {self.model_path} on {device}")
        self._device = device
        self._model = (
            AutoModel.from_pretrained(
                self.model_path,
                trust_remote_code=True,
                torch_dtype=torch.bfloat16,
            )
            .to(device)
            .eval()
        )
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self._processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
        self._gen_config = GenerationConfig.from_pretrained(self.model_path, trust_remote_code=True)
        self._proc_size: tuple[int, int] = tuple(self._processor.image_processor.final_size)
        logger.info(f"[HF] Model loaded, proc_size={self._proc_size}")

    def _setup_vllm(self) -> None:
        from vllm import SamplingParams

        from nemo_curator.utils.vllm_utils import create_vllm_llm, resolve_local_model_path

        resolved_path = resolve_local_model_path(self.model_path)
        engine_kwargs = {
            "max_num_seqs": self.max_num_seqs,
            "enforce_eager": self.enforce_eager,
            **(self.engine_kwargs or {}),
        }
        set_nemotron_parse_attention_backend(engine_kwargs)
        self._llm = create_vllm_llm(resolved_path, **engine_kwargs)
        self._sampling_params = SamplingParams(**_nemotron_parse_sampling_params(self.max_tokens))
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(resolved_path, trust_remote_code=True)
        self._proc_size = tuple(processor.image_processor.final_size)
        del processor

    def teardown(self) -> None:
        if self.backend == "vllm":
            for attr in ("_llm", "_sampling_params"):
                with contextlib.suppress(AttributeError):
                    delattr(self, attr)
        else:
            for attr in ("_model", "_tokenizer", "_processor", "_gen_config"):
                with contextlib.suppress(AttributeError):
                    delattr(self, attr)
        torch.cuda.empty_cache()

    # -- inference --

    @torch.inference_mode()
    def _infer_batch_hf(self, images: list[Image.Image]) -> list[str]:
        if not images:
            return []
        inputs = self._processor(
            images=images,
            text=[self.task_prompt] * len(images),
            return_tensors="pt",
            add_special_tokens=False,
            padding=True,
        ).to(self._device)
        outputs = self._model.generate(**inputs, generation_config=self._gen_config)
        return self._processor.batch_decode(outputs, skip_special_tokens=True)

    def _reset_vllm(self) -> None:
        """Teardown and reinit vLLM engine (mirrors Cosmos Curate's _reset pattern)."""
        logger.warning("[vLLM] Resetting engine after inference failure")
        with contextlib.suppress(Exception):
            del self._llm
            del self._sampling_params
            torch.cuda.empty_cache()
        self._setup_vllm()

    @staticmethod
    def _vllm_metrics_from_outputs(  # noqa: PLR0913
        outputs: list[Any],
        *,
        inference_time_s: float,
        num_input_pages: int,
        num_valid_pages: int,
        num_skipped_pages: int,
        vllm_retries: int = 0,
    ) -> dict[str, float]:
        """Build additive per-task vLLM metrics for TaskPerfUtils aggregation."""
        total_prompt_tokens = 0
        total_output_tokens = 0
        total_output_chars = 0
        num_length_truncated = 0
        num_empty_outputs = 0

        for req_out in outputs:
            prompt_ids = getattr(req_out, "prompt_token_ids", None)
            if prompt_ids is not None:
                total_prompt_tokens += len(prompt_ids)

            if not req_out.outputs:
                num_empty_outputs += 1
                continue

            completion = req_out.outputs[0]
            token_ids = getattr(completion, "token_ids", None)
            if token_ids is not None:
                total_output_tokens += len(token_ids)

            text = getattr(completion, "text", "") or ""
            total_output_chars += len(text)
            if not text.strip():
                num_empty_outputs += 1

            if getattr(completion, "finish_reason", None) == "length":
                num_length_truncated += 1

        return {
            "vllm_inference_time": inference_time_s,
            "num_input_pages": float(num_input_pages),
            "num_valid_pages": float(num_valid_pages),
            "num_skipped_pages": float(num_skipped_pages),
            "total_prompt_tokens": float(total_prompt_tokens),
            "total_output_tokens": float(total_output_tokens),
            "total_output_chars": float(total_output_chars),
            "num_output_length_truncated": float(num_length_truncated),
            "num_empty_outputs": float(num_empty_outputs),
            "vllm_retries": float(vllm_retries),
        }

    def _infer_vllm(self, images: list[Image.Image]) -> tuple[list[str], list[Any], int]:
        if not images:
            return [], [], 0
        prompts = [{"prompt": self.task_prompt, "multi_modal_data": {"image": img}} for img in images]

        max_retries = 3
        vllm_retries = 0
        for attempt in range(1, max_retries + 1):
            try:
                outputs = self._llm.generate(prompts, self._sampling_params)
            except Exception as e:
                logger.warning(f"[vLLM] Inference failed (attempt {attempt}/{max_retries}): {e}")
                if attempt < max_retries:
                    vllm_retries += 1
                    self._reset_vllm()
                else:
                    raise
            else:
                texts = [output.outputs[0].text if output.outputs else "" for output in outputs]
                return texts, outputs, vllm_retries
        msg = "unreachable"
        raise RuntimeError(msg)

    def _infer_hf(self, images: list[Image.Image]) -> list[str]:
        all_outputs: list[str] = []
        for start in range(0, len(images), self.inference_batch_size):
            batch = images[start : start + self.inference_batch_size]
            try:
                all_outputs.extend(self._infer_batch_hf(batch))
            except (RuntimeError, ValueError, TypeError) as e:
                logger.warning(f"Batch inference failed for pages {start}-{start + len(batch) - 1}: {e}")
                all_outputs.extend(self._infer_hf_single_fallback(batch))
        return all_outputs

    def _infer_hf_single_fallback(self, images: list[Image.Image]) -> list[str]:
        """Process each image individually when batch inference fails."""
        results: list[str] = []
        for img in images:
            try:
                results.extend(self._infer_batch_hf([img]))
            except (RuntimeError, ValueError, TypeError) as e:
                logger.warning(f"Single page fallback failed: {e}")
                raise
        return results

    # -- process --

    def process(self, task: InterleavedBatch) -> InterleavedBatch | None:
        task_df = task.to_pandas()
        images = []
        image_t0 = time.perf_counter()
        for idx, b in enumerate(task_df["binary_content"]):
            try:
                images.append(Image.open(io.BytesIO(b)))
            except Exception as e:  # noqa: BLE001
                logger.warning(f"Skipping page {idx} in {task.task_id}: {e}")
                images.append(None)
        self._log_metrics({"image_load_time": time.perf_counter() - image_t0})
        valid_mask = [img is not None for img in images]
        valid_images = [img for img in images if img is not None]
        if not valid_images:
            return None

        if self.backend == "vllm":
            t0 = time.perf_counter()
            valid_outputs, raw_outputs, vllm_retries = self._infer_vllm(valid_images)
            inference_time_s = time.perf_counter() - t0
            self._log_metrics(
                self._vllm_metrics_from_outputs(
                    raw_outputs,
                    inference_time_s=inference_time_s,
                    num_input_pages=len(images),
                    num_valid_pages=len(valid_images),
                    num_skipped_pages=len(images) - len(valid_images),
                    vllm_retries=vllm_retries,
                )
            )
        else:
            valid_outputs = self._infer_hf(valid_images)
            self._log_metrics(
                {
                    "num_input_pages": float(len(images)),
                    "num_valid_pages": float(len(valid_images)),
                    "num_skipped_pages": float(len(images) - len(valid_images)),
                }
            )

        all_outputs = []
        valid_iter = iter(valid_outputs)
        for is_valid in valid_mask:
            all_outputs.append(next(valid_iter) if is_valid else "")

        task_df["text_content"] = all_outputs

        metadata = dict(task._metadata)
        metadata["proc_size"] = list(self._proc_size)
        metadata["model_path"] = self.model_path

        return InterleavedBatch(
            dataset_name=task.dataset_name,
            data=pa.Table.from_pandas(task_df, preserve_index=False),
            _metadata=metadata,
            _stage_perf=task._stage_perf,
        )


@dataclass
class _HTTPPageResult:
    text: str = ""
    prompt_tokens: int = 0
    output_tokens: int = 0
    finish_reason: str | None = None


@dataclass
class NemotronParseHTTPClientStage(ProcessingStage[InterleavedBatch, InterleavedBatch]):
    """Call Nemotron-Parse through an OpenAI-compatible HTTP endpoint.

    ``model_name`` is the served name used in requests. ``model_path`` is the
    underlying model identifier recorded for postprocessing and defaults to the
    served name. We validated ``inference_batch_size=32`` on 8 H100 GPUs as a
    starting point; tune the concurrency on the target hardware and corpus.
    ``proc_size`` must match the served model's image processor.
    A page request that still fails after client retries raises the whole task,
    matching in-process inference and preventing partial document output.
    With parse_mode set, the model package owns parsing and failed pages become
    materialize_error rows, and setup fails unless the endpoint lists ``model_name``.
    Model prompts and sampling then come from the package;
    text_in_pic, task_prompt and max_tokens apply only to the legacy path.
    ``reuse_encoded_images`` reuses verified, unchanged producer PNGs in served
    single mode. It is disabled by default; unverified inputs are encoded normally.
    ``repetition_detection`` is ``(max_pattern_size, min_count[, min_pattern_size])``,
    sent as vLLM's field of that name; a page the server stops fails with finish
    reason ``repetition``. Unset by default. It requires single mode, an
    ``extraction_config`` that records it, and an endpoint whose ``/openapi.json``
    declares the field.
    """

    endpoint: str
    model_name: str
    model_path: str | None = None
    parse_mode: str | None = field(default=None, kw_only=True)
    triple_regions: str = field(default="union", kw_only=True)
    text_in_pic: bool = False
    task_prompt: str | None = None
    request_timeout_s: float = 300.0
    max_retries: int = 3
    retry_base_delay_s: float = 1.0
    inference_batch_size: int = 4
    max_tokens: int = DEFAULT_MAX_TOKENS
    proc_size: tuple[int, int] = (2048, 1664)
    reuse_encoded_images: bool = field(default=False, kw_only=True)
    repetition_detection: RepetitionDetection | None = field(default=None, kw_only=True)

    extraction_config: dict[str, Any] | None = field(default=None, kw_only=True)
    name: str = "nemotron_parse_inference"
    resources: Resources = field(default_factory=lambda: Resources(cpus=1.0))

    _recovery_tokenizer = None

    def __post_init__(self) -> None:
        if type(self.reuse_encoded_images) is not bool:
            msg = "reuse_encoded_images must be a boolean"
            raise TypeError(msg)
        if self.reuse_encoded_images and self.parse_mode != "single":
            msg = "Encoded image reuse requires served Parse 3.5 single mode"
            raise ValueError(msg)
        self.repetition_detection = _validate_repetition_detection(
            self.repetition_detection, supported=self.parse_mode == "single"
        )
        if self.parse_mode not in (None, "single", "double", "triple"):
            msg = "parse_mode must be single, double or triple"
            raise ValueError(msg)
        if self.triple_regions not in ("union", "detector"):
            msg = "triple_regions must be union or detector"
            raise ValueError(msg)
        if self.task_prompt is None:
            self.task_prompt = build_task_prompt(text_in_pic=self.text_in_pic)
        self.max_retries = max(0, int(self.max_retries))
        self.inference_batch_size = int(self.inference_batch_size)
        if self.inference_batch_size < 1:
            msg = "inference_batch_size must be at least 1"
            raise ValueError(msg)
        if self.inference_batch_size < _RECOMMENDED_HTTP_CONCURRENCY:
            logger.warning(
                "NemotronParseHTTPClientStage inference_batch_size={} may underutilize the server; "
                "start with 32 concurrent requests per HTTP worker and tune on the target hardware and corpus",
                self.inference_batch_size,
            )
        self._generation_config = _nemotron_parse_server_generation_config(self.max_tokens)

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def ray_stage_spec(self) -> dict[str, Any]:
        return {"is_actor_stage": self.parse_mode is not None}

    def setup(self, worker_metadata: dict | None = None) -> None:  # noqa: ARG002
        # The admitted request is the only record of this setting in the output.
        _validate_repetition_detection(self.repetition_detection, supported=self.extraction_config is not None)
        if self.parse_mode is not None:
            try:
                from nemotron_parse.inference import DocumentParser
            except ImportError as exc:
                raise ImportError(_PARSE_INSTALL_HINT) from exc
            self._require_served_model()
            self._parser = DocumentParser(model=self.model_name, backend=self._parse_backend)
            if self.extraction_config is not None:
                from nemotron_parse.inference import PROMPT

                self.extraction_config = validate_extraction_config(self.extraction_config)
                if self.parse_mode != "single" or self.extraction_config["parser"] != parser_package_identity():
                    msg = "Admitted parser package or parse mode differs from this worker"
                    raise ExtractionConfigMismatchError(msg)
                if self.extraction_config["transport"] != {
                    "request_timeout_s": self.request_timeout_s,
                    "max_retries": self.max_retries,
                    "retry_base_delay_s": self.retry_base_delay_s,
                }:
                    msg = "Admitted HTTP timeout/retry settings differ from this worker"
                    raise ExtractionConfigMismatchError(msg)
                generation = self._parse_generation_config(self._parser.settings["fullpage"])
                self._check_extraction_request(PROMPT, "fullpage", generation)
                if self.repetition_detection is not None:
                    self._require_repetition_detection()
                policy = self.extraction_config["projection"].get("page_recovery")
                if policy is not None:
                    if policy != "strict-v1" or self.repetition_detection is None or not self.model_path:
                        msg = "Page recovery requires strict-v1, repetition detection and a local model path"
                        raise ValueError(msg)
                    from pathlib import Path

                    from tokenizers import Tokenizer

                    self._recovery_tokenizer = Tokenizer.from_file(str(Path(self.model_path) / "tokenizer.json"))

    def _parse_generation_config(self, settings: Any) -> GenerationConfig:  # noqa: ANN401
        sampling = {**asdict(settings), "skip_special_tokens": False}
        if self.repetition_detection is not None:
            limits = dict(zip(_REPETITION_FIELDS, self.repetition_detection, strict=False))
            # vLLM checks the length cap first, and a zero or absent minimum pattern size means one token.
            shortest_stop = (limits.get("min_pattern_size") or 1) * limits["min_count"]
            if max(shortest_stop, limits["max_pattern_size"]) >= settings.max_tokens:
                msg = (
                    "repetition_detection needs max_pattern_size and min_pattern_size * min_count "
                    f"below the parser limit of {settings.max_tokens} tokens"
                )
                raise ValueError(msg)
            sampling["repetition_detection"] = limits
        return _server_generation_config(sampling)

    def _check_extraction_request(self, prompt: str, stage: str, generation: GenerationConfig) -> None:
        if self.extraction_config is not None:
            request = {
                "model": self.model_name,
                "stage": stage,
                "prompt": prompt,
                "generation": asdict(generation),
            }
            if request != self.extraction_config["request"]:
                msg = "Effective served request differs from admitted extraction configuration"
                raise ExtractionConfigMismatchError(msg)

    def _require_repetition_detection(self) -> None:
        # A vLLM build without the field accepts and ignores it, so only its schema shows the guard is missing.
        url = self.endpoint.rstrip("/").removesuffix("/v1") + "/openapi.json"
        sent = _REPETITION_FIELDS[: len(self.repetition_detection)]
        try:
            with urllib.request.urlopen(url, timeout=5) as response:  # noqa: S310
                spec = json.load(response)
            body = spec["paths"]["/v1/chat/completions"]["post"]["requestBody"]
            ref = body["content"]["application/json"]["schema"]["$ref"]
            schemas = spec["components"]["schemas"]
            properties = schemas[ref.removeprefix("#/components/schemas/")]["properties"]
            field_schema = properties.get("repetition_detection", {})
            for option in field_schema.get("anyOf", [field_schema]):
                resolved = (
                    schemas[option["$ref"].removeprefix("#/components/schemas/")] if "$ref" in option else option
                )
                if set(sent) <= resolved.get("properties", {}).keys():
                    return
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            msg = f"Cannot verify repetition_detection in the external vLLM chat request schema at {url}: {exc}"
            raise RuntimeError(msg) from exc
        msg = f"The chat request schema at {url} does not declare repetition_detection with {', '.join(sent)}"
        raise RuntimeError(msg)

    def _require_served_model(self) -> None:
        # Page failures become rows rather than raising, so an unusable endpoint must fail here.
        url = f"{self.endpoint.rstrip('/')}/models"
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(url, timeout=5) as response:  # noqa: S310
                    served = {model["id"] for model in json.loads(response.read())["data"]}
                break
            except (OSError, ValueError, KeyError, TypeError) as exc:
                if attempt == self.max_retries:
                    msg = f"Cannot list models at {url}: {exc}"
                    raise RuntimeError(msg) from exc
                time.sleep(self.retry_base_delay_s * 2**attempt)
        if self.model_name not in served:
            msg = f"{url} does not serve {self.model_name!r}; it serves {sorted(served)}"
            raise RuntimeError(msg)

    def teardown(self) -> None:
        if getattr(self, "_parser", None) is not None:
            self._parser.close()
            self._parser = None

    def _parse_backend(self, image: Image.Image, *, prompt: str, stage: str, settings: Any) -> dict:  # noqa: ANN401
        client, loop = _PARSE_TRANSPORT.get()
        prepared = _PARSE_ENCODED_IMAGE.get()
        if (
            self.reuse_encoded_images
            and self.parse_mode == "single"
            and stage == "fullpage"
            and prepared is not None
            and image.mode == "RGB"
            and image.size == prepared[1]
            and not image.info
            and not getattr(image, "encoderinfo", {})
            and hashlib.sha256(image.tobytes()).digest() == prepared[2]
        ):
            image_bytes = prepared[0]
            reused = True
        else:
            stream = io.BytesIO()
            image.save(stream, format="PNG")
            image_bytes = stream.getvalue()
            reused = False
        if (metrics := _PARSE_IMAGE_METRICS.get()) is not None:
            key = "image_reuse_count" if reused else "image_encode_count"
            metrics[key] = metrics.get(key, 0) + 1
            if self.reuse_encoded_images and not reused:
                metrics["image_reuse_fallback_count"] = metrics.get("image_reuse_fallback_count", 0) + 1
        generation = self._parse_generation_config(settings)
        self._check_extraction_request(prompt, stage, generation)
        response = asyncio.run_coroutine_threadsafe(
            self._query_parse_page(
                client,
                image_bytes,
                prompt=prompt,
                generation=generation,
                stage=stage,
                requests=_PARSE_REQUESTS.get(),
            ),
            loop,
        ).result()
        return {
            "raw_out": response.text,
            "finish_reason": response.finish_reason,
            "usage": {"prompt_tokens": response.prompt_tokens, "completion_tokens": response.output_tokens},
        }

    async def _query_parse_page(  # noqa: PLR0913
        self,
        client: AsyncOpenAIClient,
        image_bytes: bytes,
        *,
        prompt: str,
        generation: GenerationConfig,
        stage: str,
        requests: list[dict[str, Any]],
    ) -> _HTTPPageResult:
        record: dict[str, Any] = {"stage": stage}
        requests.append(record)
        active = _PARSE_ACTIVE_REQUESTS.get()
        task = asyncio.current_task()
        if active is not None:
            if active.closed:
                raise asyncio.CancelledError
            if task is not None:
                active.tasks.add(task)
        try:
            response = await self._query_page(
                client, image_bytes, "image/png", prompt=prompt, generation_config=generation
            )
        except Exception as exc:
            record["error"] = type(exc).__name__
            raise
        finally:
            if active is not None and task is not None:
                active.tasks.discard(task)
        record.update(
            raw_out=response.text,
            finish_reason=response.finish_reason,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.output_tokens,
        )
        return response

    async def _parse_pages(
        self, pages: list[dict[str, Any]], *, reuse_encoded_images: bool = False
    ) -> list[dict[str, Any]]:
        async with self._page_parser() as parse_page:
            return list(await asyncio.gather(*(parse_page(row, reuse_encoded_images) for row in pages)))

    @contextlib.asynccontextmanager
    async def _page_parser(
        self, *, settle_on_cancel: bool = False
    ) -> AsyncIterator[Callable[[dict[str, Any], bool], Awaitable[dict[str, Any]]]]:
        """Share the same HTTP client and bounded parser pool across an entire parent."""
        client = AsyncOpenAIClient(
            max_concurrent_requests=self.inference_batch_size,
            max_retries=self.max_retries,
            base_delay=self.retry_base_delay_s,
            api_key="unused",  # pragma: allowlist secret
            base_url=self.endpoint.rstrip("/"),
            timeout=self.request_timeout_s,
        )
        loop = asyncio.get_running_loop()
        # Not the default executor: the OpenAI client needs that pool while parser threads wait on requests.
        parser_pool = ThreadPoolExecutor(max_workers=self.inference_batch_size)
        token = _PARSE_TRANSPORT.set((client, loop))
        semaphore = asyncio.Semaphore(self.inference_batch_size)

        running: dict[asyncio.Future, _ActiveParseRequests] = {}
        closed = False

        async def parse_page(row: dict[str, Any], reuse_encoded_images: bool) -> dict[str, Any]:
            if row.get("materialize_error"):
                return {**row, "parse_document": None}
            async with semaphore:
                if closed:
                    raise asyncio.CancelledError
                context = copy_context()
                active = _ActiveParseRequests() if settle_on_cancel else None
                context.run(_PARSE_ACTIVE_REQUESTS.set, active)
                work = loop.run_in_executor(parser_pool, context.run, self._parse_page, row, reuse_encoded_images)
                if active is None:
                    return await work
                running[work] = active
                try:
                    return await active.wait_for_parser(work)
                finally:
                    del running[work]

        try:
            yield parse_page
        finally:
            closed = True
            if settle_on_cancel:
                for active in running.values():
                    active.cancel()
                await asyncio.to_thread(parser_pool.shutdown, wait=True, cancel_futures=True)
            else:
                parser_pool.shutdown(wait=False, cancel_futures=True)
            _PARSE_TRANSPORT.reset(token)
            if hasattr(client, "client"):
                with contextlib.suppress(Exception):
                    await client.client.close()

    def _parse_page(self, row: dict[str, Any], reuse_encoded_images: bool) -> dict[str, Any]:
        requests: list[dict[str, Any]] = []
        request_token = _PARSE_REQUESTS.set(requests)
        image_metrics: dict[str, int] = {}
        image_token = _PARSE_IMAGE_METRICS.set(image_metrics)
        document = None
        try:
            image_args = (row["binary_content"], True) if reuse_encoded_images else (row["binary_content"],)
            verified_blank = (
                self._recovery_tokenizer is not None and row.get("source_ref") == '{"verified_blank":true}'
            )
            document = (
                {"blocks": [], "page_recovery": {"state": "empty", "reason": "verified_blank"}}
                if verified_blank
                else self._parse_image(*image_args)
            )
            if not verified_blank and (not isinstance(document, dict) or not document.get("blocks")):
                error = {
                    "stage": "parse_output",
                    "type": "NoDecodedBlocks",
                    "message": "Model response produced no decoded blocks",
                    "raw_response": document,
                    "requests": requests,
                }
                result = {**row, "parse_document": None, "materialize_error": json.dumps(error)}
            else:
                result = {**row, "parse_document": json.dumps(document), "materialize_error": None}
        except Exception as exc:
            if isinstance(exc, ExtractionConfigMismatchError):
                raise
            error = {
                "stage": getattr(exc, "stage", "parse_request"),
                "type": type(exc).__name__,
                "message": str(exc),
            }
            if (response := getattr(exc, "response", None)) is not None:
                error["raw_response"] = (
                    response
                    if isinstance(response, dict)
                    else {
                        "status_code": getattr(response, "status_code", None),
                        "body": getattr(exc, "body", None),
                    }
                )
            if requests:
                error["requests"] = requests
            result = {**row, "parse_document": None, "materialize_error": json.dumps(error)}
        finally:
            _PARSE_REQUESTS.reset(request_token)
            _PARSE_IMAGE_METRICS.reset(image_token)
        result["_parse_metrics"] = {
            "num_requests": len(requests),
            "num_failed_requests": sum("error" in request for request in requests),
            "total_prompt_tokens": sum(request.get("prompt_tokens", 0) for request in requests),
            "total_output_tokens": sum(request.get("completion_tokens", 0) for request in requests),
            "repetition_stops": sum(request.get("finish_reason") == "repetition" for request in requests),
            **image_metrics,
        }
        return result

    def _parse_image(self, image_bytes: bytes, reuse_encoded_image: bool = False) -> dict[str, Any]:
        with io.BytesIO(image_bytes) as stream, Image.open(stream) as image:
            prepared = None
            if reuse_encoded_image and self.reuse_encoded_images and self.parse_mode == "single":
                image.load()
                if (
                    image.format == "PNG"
                    and image.mode == "RGB"
                    and not image.info
                    and not getattr(image, "encoderinfo", {})
                    and image.n_frames == 1
                ):
                    prepared = (image_bytes, image.size, hashlib.sha256(image.tobytes()).digest())
            token = _PARSE_ENCODED_IMAGE.set(prepared)
            try:
                return self._parser.parse(image, mode=self.parse_mode, triple_regions=self.triple_regions)
            except Exception as exc:
                if self._recovery_tokenizer is not None:
                    from nemotron_parse.inference import GenerationError

                    from nemo_curator.stages.interleaved.pdf.nemotron_parse._partial_recovery import recover

                    if isinstance(exc, GenerationError):
                        partial = recover(
                            exc, image.size, self._parser.options, self._recovery_tokenizer, self.repetition_detection
                        )
                        if partial is not None:
                            return partial
                raise
            finally:
                _PARSE_ENCODED_IMAGE.reset(token)

    def _check_parse_task(self, metadata: dict[str, Any]) -> None:
        if getattr(self, "_parser", None) is None:
            msg = "Call setup() before processing served Parse 3.5 pages"
            raise RuntimeError(msg)
        if "pdf_page_chunks" in metadata and (
            self.extraction_config is None
            or output_version(metadata) != output_version({"pdf_extraction_config": self.extraction_config})
        ):
            msg = "Page task does not match this worker's admitted extraction identity"
            raise ExtractionConfigMismatchError(msg)

    def _process_parse(self, task: InterleavedBatch) -> InterleavedBatch:
        self._check_parse_task(task._metadata)
        started = time.perf_counter()
        table = task.to_pyarrow()
        if "page_number" not in table.column_names:
            msg = "Served Parse 3.5 requires physical page numbers; use PDFPreprocessStage(retain_failures=True)"
            raise ValueError(msg)
        pages = table.to_pylist()
        reuse_encoded_images = self.reuse_encoded_images and has_png_batch_provenance(
            task._metadata, (row.get("binary_content") for row in pages)
        )
        rows = asyncio.run(self._parse_pages(pages, reuse_encoded_images=reuse_encoded_images))
        return self._finish_parse_task(task, rows, started)

    def _finish_parse_task(
        self, task: InterleavedBatch, rows: list[dict[str, Any]], started: float, *, includes_rendering: bool = False
    ) -> InterleavedBatch:
        time_metric = "render_parse_time" if includes_rendering else "inference_server_request_time"
        metrics = {
            time_metric: time.perf_counter() - started,
            "num_input_pages": float(sum(row.get("page_number") is not None for row in rows)),
            "num_error_pages": float(
                sum(row.get("page_number") is not None and bool(row.get("materialize_error")) for row in rows)
            ),
            "num_valid_pages": float(
                sum(row.get("page_number") is not None and not row.get("materialize_error") for row in rows)
            ),
        }
        for name in (
            "num_requests",
            "num_failed_requests",
            "total_prompt_tokens",
            "total_output_tokens",
            "repetition_stops",
            "image_reuse_count",
            "image_encode_count",
            "image_reuse_fallback_count",
        ):
            metrics[name] = float(sum(row.get("_parse_metrics", {}).get(name, 0) for row in rows))
        for row in rows:
            row.pop("_parse_metrics", None)
        self._log_metrics(metrics)
        return InterleavedBatch(
            dataset_name=task.dataset_name,
            data=pa.Table.from_pylist(rows),
            _metadata={
                **task._metadata,
                "proc_size": list(self.proc_size),
                "model_path": self.model_path or self.model_name,
                "parse_mode": self.parse_mode,
                "inference_server_endpoint": self.endpoint,
            },
            _stage_perf=task._stage_perf,
        )

    async def _query_page(
        self,
        client: AsyncOpenAIClient,
        image_bytes: bytes,
        content_type: str,
        *,
        prompt: str | None = None,
        generation_config: GenerationConfig | None = None,
    ) -> _HTTPPageResult:
        image_url = f"data:{content_type};base64,{base64.b64encode(image_bytes).decode('ascii')}"
        response = await client.query_model_response(
            model=self.model_name,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt if prompt is not None else self.task_prompt or ""},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                }
            ],
            generation_config=generation_config or self._generation_config,
        )

        choice = response.choices[0] if response.choices else None
        usage = response.usage
        return _HTTPPageResult(
            text=str(getattr(getattr(choice, "message", None), "content", "") or ""),
            prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            finish_reason=getattr(choice, "finish_reason", None),
        )

    async def _query_pages(self, images: list[tuple[bytes, str]]) -> list[_HTTPPageResult]:
        client = AsyncOpenAIClient(
            max_concurrent_requests=self.inference_batch_size,
            max_retries=self.max_retries,
            base_delay=self.retry_base_delay_s,
            api_key="unused",  # pragma: allowlist secret
            base_url=self.endpoint.rstrip("/"),
            timeout=self.request_timeout_s,
        )
        try:
            return list(
                await asyncio.gather(
                    *(self._query_page(client, image_bytes, content_type) for image_bytes, content_type in images)
                )
            )
        finally:
            if hasattr(client, "client"):
                with contextlib.suppress(Exception):
                    await client.client.close()

    def _build_metrics(
        self,
        results: list[_HTTPPageResult],
        *,
        request_time_s: float,
        num_input_pages: int,
        num_valid_pages: int,
    ) -> dict[str, float]:
        total_output_tokens = float(sum(result.output_tokens for result in results))
        total_output_chars = float(sum(len(result.text) for result in results))
        return {
            "inference_server_request_time": request_time_s,
            "num_input_pages": float(num_input_pages),
            "num_valid_pages": float(num_valid_pages),
            "num_skipped_pages": float(num_input_pages - num_valid_pages),
            "total_prompt_tokens": float(sum(result.prompt_tokens for result in results)),
            "total_output_tokens": total_output_tokens,
            "total_output_chars": total_output_chars,
            "num_output_length_truncated": float(sum(result.finish_reason == "length" for result in results)),
            "num_empty_outputs": float(sum(not result.text.strip() for result in results)),
        }

    def process(self, task: InterleavedBatch) -> InterleavedBatch | None:
        if self.parse_mode is not None:
            return self._process_parse(task)
        task_df = task.to_pandas()
        valid_mask: list[bool] = []
        images: list[tuple[bytes, str]] = []

        for _, row in task_df.iterrows():
            raw_bytes = row.get("binary_content")
            try:
                image_bytes = bytes(raw_bytes) if raw_bytes is not None else b""
            except TypeError:
                image_bytes = b""
            is_valid = bool(image_bytes)
            valid_mask.append(is_valid)
            if is_valid:
                images.append((image_bytes, str(row.get("content_type") or "image/png")))

        if not images:
            return None

        request_start = time.perf_counter()
        results = asyncio.run(self._query_pages(images))
        request_time_s = time.perf_counter() - request_start
        self._log_metrics(
            self._build_metrics(
                results,
                request_time_s=request_time_s,
                num_input_pages=len(valid_mask),
                num_valid_pages=len(images),
            )
        )

        result_iter = iter(result.text for result in results)
        task_df["text_content"] = [next(result_iter) if is_valid else "" for is_valid in valid_mask]

        metadata = dict(task._metadata)
        metadata["proc_size"] = list(self.proc_size)
        metadata["model_path"] = self.model_path or self.model_name
        metadata["inference_server_endpoint"] = self.endpoint

        return InterleavedBatch(
            dataset_name=task.dataset_name,
            data=pa.Table.from_pandas(task_df, preserve_index=False),
            _metadata=metadata,
            _stage_perf=task._stage_perf,
        )
