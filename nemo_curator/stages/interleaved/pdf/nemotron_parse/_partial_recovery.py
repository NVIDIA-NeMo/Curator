# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Conservative recovery of complete Parse 3.5 body blocks."""

from __future__ import annotations

import re
from typing import Literal

from nemotron_parse.engine.text_cleanup import BLOCK
from nemotron_parse.postprocessing import PostprocessOptions, postprocess_document

_BODY_CLASSES = {"Text", "List-item", "Code", "Formula", "Table"}


def recover(raw: str, reason: Literal["length", "repetition"]) -> str:
    """Return only intact model markup, or an empty string if recovery is unsafe."""
    if reason == "repetition":
        # A remote server need not expose its tokenizer. Require a literal
        # repeated suffix before trusting any prefix of a repetition stop.
        loop = re.match(r"(.+?)\1{2,}", raw[::-1], re.DOTALL)
        if not loop or not re.search(r"[^\W_]", loop[1]):
            return ""
        raw = raw[: -loop.end()]

    complete = [match[0] for match in BLOCK.finditer(raw) if match[6] in _BODY_CLASSES]
    if not complete:
        return ""
    candidate = "".join(complete)
    try:
        # Default deduplication would hide a loop of identical complete blocks.
        document = postprocess_document(candidate, options=PostprocessOptions(deduplicate=False))
    except (ValueError, TypeError, KeyError, IndexError, OverflowError):
        return ""
    if document["warnings"] or len(document["blocks"]) != len(complete):
        return ""

    seen = set()
    for block in document["blocks"]:
        x1, y1, x2, y2 = block["bbox"]
        text = " ".join(re.sub(r"<[^>]*>", " ", block["content"]).split()).casefold()
        if (
            not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1)
            or re.search(r"<(?:x|y|class)_", block["text"])
            or not re.search(r"[^\W_]", text)
            or text in seen
            or re.search(r"(.{1,400}?)\1{3,}", text)
        ):
            return ""
        seen.add(text)
    return candidate
