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

"""HTTP inference stage for Nemotron-Parse 3.5."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import time
from dataclasses import dataclass, field
from typing import Any

import pyarrow as pa

from nemo_curator.models.client.llm_client import GenerationConfig
from nemo_curator.models.client.openai_client import AsyncOpenAIClient
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import InterleavedBatch

# The served name in the model card's `vllm serve` command.
DEFAULT_MODEL_NAME = "nemotron-parse"
# Prompt and request settings from the model's own package (nemotron_parse.inference).
PROMPT = "</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>"
DEFAULT_MAX_TOKENS = 8744

_NEMOTRON_PARSE_SAMPLING_PARAMS: dict[str, Any] = {
    "temperature": 0.2,
    "top_p": 1.0,
    "top_k": 50,
    "repetition_penalty": 1.05,
    "skip_special_tokens": False,
    "seed": 0,
}
_OPENAI_GENERATION_CONFIG_FIELDS = {"max_tokens", "seed", "temperature", "top_p"}


def _nemotron_parse_server_generation_config(
    max_tokens: int, overrides: dict[str, Any] | None = None
) -> GenerationConfig:
    sampling_params = {**_NEMOTRON_PARSE_SAMPLING_PARAMS, "max_tokens": max_tokens, **(overrides or {})}
    config_params = {key: value for key, value in sampling_params.items() if key in _OPENAI_GENERATION_CONFIG_FIELDS}
    extra_body = {key: value for key, value in sampling_params.items() if key not in config_params}
    return GenerationConfig(**config_params, extra_kwargs={"extra_body": extra_body})


@dataclass
class _HTTPPageResult:
    text: str = ""
    prompt_tokens: int = 0
    output_tokens: int = 0
    finish_reason: str | None = None

    @property
    def complete(self) -> bool:
        """Whether generation ended on its own, not at the token limit or a repetition stop."""
        return self.finish_reason in (None, "stop", "eos")


@dataclass
class NemotronParseHTTPClientStage(ProcessingStage[InterleavedBatch, InterleavedBatch]):
    """Call Nemotron-Parse 3.5 through an OpenAI-compatible HTTP endpoint.

    ``model_name`` is the served name used in requests.
    ``inference_batch_size`` is the number of concurrent page requests per
    worker; tune it on the target hardware and corpus.
    ``sampling_params`` overrides request fields, for example a server-specific
    field such as vLLM's ``repetition_detection``.
    A page request that still fails after client retries raises the whole task,
    preventing partial document output. A page whose generation stops at the
    token limit or a repetition stop produces no rows and is counted in the
    ``num_incomplete_outputs`` metric.
    """

    endpoint: str
    model_name: str = DEFAULT_MODEL_NAME
    request_timeout_s: float = 300.0
    max_retries: int = 3
    retry_base_delay_s: float = 1.0
    inference_batch_size: int = 64
    max_tokens: int = DEFAULT_MAX_TOKENS
    sampling_params: dict[str, Any] = field(default_factory=dict)
    name: str = "nemotron_parse_inference"
    resources: Resources = field(default_factory=lambda: Resources(cpus=1.0))

    def __post_init__(self) -> None:
        self.max_retries = max(0, int(self.max_retries))
        self.inference_batch_size = int(self.inference_batch_size)
        if self.inference_batch_size < 1:
            msg = "inference_batch_size must be at least 1"
            raise ValueError(msg)
        self._generation_config = _nemotron_parse_server_generation_config(self.max_tokens, self.sampling_params)

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def ray_stage_spec(self) -> dict[str, Any]:
        return {"is_actor_stage": False}

    async def _query_page(
        self,
        client: AsyncOpenAIClient,
        image_bytes: bytes,
        content_type: str,
    ) -> _HTTPPageResult:
        image_url = f"data:{content_type};base64,{base64.b64encode(image_bytes).decode('ascii')}"
        response = await client.query_model_response(
            model=self.model_name,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": PROMPT},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                }
            ],
            generation_config=self._generation_config,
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
        return {
            "inference_server_request_time": request_time_s,
            "num_input_pages": float(num_input_pages),
            "num_valid_pages": float(num_valid_pages),
            "num_skipped_pages": float(num_input_pages - num_valid_pages),
            "total_prompt_tokens": float(sum(result.prompt_tokens for result in results)),
            "total_output_tokens": float(sum(result.output_tokens for result in results)),
            "total_output_chars": float(sum(len(result.text) for result in results)),
            "num_incomplete_outputs": float(sum(not result.complete for result in results)),
            "num_empty_outputs": float(sum(not result.text.strip() for result in results)),
        }

    def process(self, task: InterleavedBatch) -> InterleavedBatch | None:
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

        # An incomplete page is mostly repeated text; drop it, as the model's own client does.
        result_iter = iter(result.text if result.complete else "" for result in results)
        task_df["text_content"] = [next(result_iter) if is_valid else "" for is_valid in valid_mask]

        return InterleavedBatch(
            dataset_name=task.dataset_name,
            data=pa.Table.from_pandas(task_df, preserve_index=False),
            _metadata=task._metadata,
            _stage_perf=task._stage_perf,
        )
