# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recover complete body blocks from a stopped single-pass response."""

from __future__ import annotations

import re
from itertools import groupby
from typing import TYPE_CHECKING, Any

import numpy as np
from nemotron_parse.postprocessing import postprocess_document

if TYPE_CHECKING:
    from nemotron_parse.inference import GenerationError
    from nemotron_parse.postprocessing import PostprocessOptions
    from tokenizers import Tokenizer

_NON_BODY = {"Page-header", "Page-footer", "Page-number", "Title", "Section-header", "Picture"}
_MIN_BODY_WORDS = 8
_MIN_IDENTICAL_BLOCKS = 10
_MIN_BLOCK_CHARS = 3
_MIN_BOILERPLATE_REMAINDER = 200
_CLASS = re.compile(r"<class_[^>]+>")
_BOILERPLATE = re.compile(
    r"will be able to (?:provide|use)|This means that the number of users|return to the same as|"
    r"to the same as we can use|This work was supported by the National Science Foundation|"
    r"[Tt]he number of users|Figure 1: The number of nodes"
)


def _suspect_output(raw: str) -> bool:
    text = re.sub(r"<[xy]_[0-9.]+>", "", raw).lstrip()
    if (
        _BOILERPLATE.match(text)
        and len(re.sub(r"\W+", "", _BOILERPLATE.sub("", _CLASS.sub(" ", text)))) < _MIN_BOILERPLATE_REMAINDER
    ):
        return True
    blocks = (part.strip() for part in _CLASS.split(text))
    for block, run in groupby(filter(None, blocks)):
        if len(block) >= _MIN_BLOCK_CHARS and sum(1 for _ in run) >= _MIN_IDENTICAL_BLOCKS:
            return True
    # A run of N equal characters at offset P spans N + P characters.
    chars = np.frombuffer(_CLASS.sub("", text).encode("utf-32-le"), dtype="<u4")
    for period in range(1, min(400, len(chars) // 20) + 1):
        different = np.flatnonzero(chars[period:] != chars[:-period])
        longest = np.diff(different, prepend=-1, append=len(chars) - period).max() - 1
        if longest + period >= max(400, 20 * period):
            return True
    return False


def _trim_loop(raw: str, tokenizer: Tokenizer, limits: tuple[int, ...]) -> tuple[str, int]:
    encoding = tokenizer.encode(raw, add_special_tokens=False)
    ids = encoding.ids
    maximum, repeats, *minimum = limits
    removed = 0
    for period in range((minimum[0] if minimum else 1) or 1, min(maximum, len(ids) // repeats) + 1):
        length = period * repeats
        motif = ids[-period:]
        if ids[-length:] == motif * repeats:
            while length + period <= len(ids) and ids[-length - period : -length] == motif:
                length += period
            removed = max(removed, length)
    return (raw[: encoding.offsets[-removed][0]], removed) if removed else ("", 0)


def recover(
    error: GenerationError,
    size: tuple[int, int],
    options: PostprocessOptions,
    tokenizer: Tokenizer,
    limits: tuple[int, ...],
) -> dict[str, Any] | None:
    """Keep a labeled partial only if the parser and residual-output checks accept it."""
    response = error.response
    reason, raw = response.get("finish_reason"), response.get("raw_out")
    if (
        error.stage != "fullpage"
        or reason not in {"length", "repetition"}
        or response.get("error")
        or not isinstance(raw, str)
    ):
        return None
    raw, removed = _trim_loop(raw, tokenizer, limits) if reason == "repetition" else (raw, 0)
    if not raw or _suspect_output(raw):
        return None
    try:
        document = postprocess_document(raw, image_size=size, options=options)
    except (ValueError, TypeError, KeyError, IndexError, RuntimeError, OverflowError, AttributeError):
        return None
    if document.get("warnings") or not any(
        b["class"] not in _NON_BODY
        and len(re.findall(r"[^\W_]+", re.sub(r"<[^>]*>", " ", b.get("content") or ""))) >= _MIN_BODY_WORDS
        for b in document["blocks"]
    ):
        return None
    document["page_recovery"] = {"state": "partial", "stop_reason": reason, "tail_tokens_removed": removed}
    return document
