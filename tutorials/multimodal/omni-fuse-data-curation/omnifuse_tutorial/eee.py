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

"""Expert Embedding Engine: text-based, fusion (LanguageBind), and e2e (Omni-Embed) experts."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from omnifuse_tutorial.config import EMBEDDING_DIM, MODALITIES
from omnifuse_tutorial.data import fingerprint, unit
from omnifuse_tutorial.models import LANGUAGEBIND_REPOS, LanguageBind, OmniEmbed
from omnifuse_tutorial.nvidia_api import NvidiaApi

if TYPE_CHECKING:
    from collections.abc import Iterable

    from omnifuse_tutorial.config import EEEConfig

EEE_PROMPTS = {
    "image": "Describe this image in detail.",
    "audio": "Transcribe and describe this audio. What sounds do you hear?",
    "video": "Describe what happens in this video in detail.",
}


class EEEBackend:
    """The text-based expert embeds NVIDIA API descriptions with the API text encoder; fusion and e2e run locally."""

    def __init__(self, eee: EEEConfig):
        self.eee, self.dim, self.api = eee, EMBEDDING_DIM, None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.omni = OmniEmbed(self.device)
        self.languagebind: LanguageBind | None = None
        self.adapter = None

    def download(
        self,
        modalities: Iterable[str] = MODALITIES,
        experts: Iterable[str] | None = None,
    ) -> None:
        """Download local EEE model weights needed for the active experts and modalities."""
        active_experts = set(self.eee.experts if experts is None else experts)
        if "e2e" in active_experts:
            self.omni.download()
        if "fusion" in active_experts:
            LanguageBind.download(modalities)

    def load(
        self,
        modalities: Iterable[str] = MODALITIES,
        experts: Iterable[str] | None = None,
    ) -> None:
        """Load local EEE tokenizers/processors and models onto the target device from local cache."""
        active_experts = set(self.eee.experts if experts is None else experts)
        if "e2e" in active_experts:
            self.omni.load_processor()
            self.omni.load_model()
        if "fusion" in active_experts:
            if self.languagebind is None:
                self.languagebind = LanguageBind(self.device)
            self.languagebind.load_tokenizer()
            for modality in sorted({"video", *(m for m in modalities if m in LANGUAGEBIND_REPOS)}):
                self.languagebind.load_modality(modality)

    def embed_raw(self, record: dict[str, Any], expert: str) -> np.ndarray:
        if expert == "text-based":
            return self.embed_query(self._describe(record), expert)
        modality = record["modality"]
        value = raw_value(record, modality)
        if modality == "text":
            return self.embed_query(value, expert)
        if expert == "fusion":
            if self.languagebind is None:
                msg = "EEEBackend.load() must be called before using the fusion expert."
                raise RuntimeError(msg)
            return self._adapt(self.languagebind.encode_media(value, modality))
        return unit(self.omni.encode_media(value, modality), self.dim)

    def embed_annotation(self, record: dict[str, Any], expert: str) -> np.ndarray:
        text = next(
            (v.strip() for k in ("sns_annotation", "annotation") if isinstance(v := record.get(k), str) and v.strip()),
            "",
        )
        return self.embed_query(text, expert)

    def embed_query(self, text: str, expert: str = "text-based") -> np.ndarray:
        if expert == "text-based":
            if self.api is None:
                self.api = NvidiaApi(self.eee)
            return unit(self.api.embed([text], "query")[0], self.dim, np.float64)
        if expert == "fusion":
            if self.languagebind is None:
                msg = "EEEBackend.load() must be called before using the fusion expert."
                raise RuntimeError(msg)
            return self._adapt(self.languagebind.encode_text(text))
        return unit(self.omni.encode_texts([text], batch_size=1)[0], self.dim)

    def _describe(self, record: dict[str, Any]) -> str:
        if text := next(
            (v.strip() for k in ("sns_raw_text", "raw_text") if isinstance(v := record.get(k), str) and v.strip()),
            None,
        ):
            return text
        modality = record.get("modality") or "text"
        path = Path(record["raw_path"]) if record.get("raw_path") else None
        if modality not in EEE_PROMPTS or path is None or not path.exists():
            return feature_text(record)
        if self.api is None:
            self.api = NvidiaApi(self.eee)
        return self.api.describe(path, modality, EEE_PROMPTS[modality])

    def _adapt(self, vector: np.ndarray) -> np.ndarray:
        """Project LanguageBind features to `embedding_dim` with a fixed-seed random matrix."""
        vector = np.asarray(vector, dtype=np.float32).reshape(-1)
        if vector.shape[0] != self.dim:
            if self.adapter is None or self.adapter.shape[0] != vector.shape[0]:
                weights = np.random.default_rng(13).standard_normal((vector.shape[0], self.dim)).astype(np.float32)
                self.adapter = weights / np.sqrt(max(1, vector.shape[0]))
            vector = (vector[None, :] @ self.adapter)[0]
        return unit(vector, self.dim)


def raw_value(record: dict[str, Any], modality: str) -> str:
    """Raw text for text records (from the record or its file); otherwise the media path."""
    if modality == "text":
        if text := next(
            (v.strip() for k in ("sns_raw_text", "raw_text") if isinstance(v := record.get(k), str) and v.strip()),
            None,
        ):
            return text
        path = Path(record["raw_path"]) if record.get("raw_path") else None
        if path and path.exists():
            return path.read_text(encoding="utf-8").strip()
    return str(record["raw_path"]) if record.get("raw_path") else str(record.get("raw_text") or "")


def feature_text(record: dict[str, Any]) -> str:
    """Modality-aware text stand-in for raw media: modality, pool, path tokens, file fingerprint, and metadata."""
    path = Path(record["raw_path"]) if isinstance(record.get("raw_path"), str) else None
    parts = [
        f"modality:{record.get('modality')}",
        f"pool:{record.get('pool')}",
        f"path:{path.name if path else record.get('raw_path')}",
    ]
    if path:
        parts += [fingerprint(path), *re.findall(r"[a-zA-Z0-9]+", path.stem)]
    raw_meta = record.get("metadata")
    if isinstance(raw_meta, str) and raw_meta:
        metadata = json.loads(raw_meta)
    else:
        metadata = raw_meta if isinstance(raw_meta, dict) else {}
    parts += [f"{key}:{value}" for key, value in sorted(metadata.items()) if value is not None and value != ""]
    text = next(
        (v.strip() for k in ("sns_raw_text", "raw_text") if isinstance(v := record.get(k), str) and v.strip()),
        None,
    )
    return " ".join(parts + ([text] if text else []))
