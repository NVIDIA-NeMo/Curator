# Copyright (c) 2027, NVIDIA CORPORATION.  All rights reserved.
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

"""Contextual-ASR context and instruction prompt variants from a model's context-extraction reply."""

import json
import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from string import Formatter
from typing import Any, ClassVar

from nemo_curator.stages.audio._agent._agent_ready import AgentReady, IOSpec, Role, StageContract
from nemo_curator.stages.audio.text_filtering.language_utils import LANG_CODE_TO_NAME
from nemo_curator.stages.audio.utils import row_rng, set_note
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import AudioTask

# The schema the extraction prompt asks for: nine entity buckets, five speaking styles, at most
# three domain labels and eight distractors, and 1-5 scales.
ENTITY_CATEGORIES = (
    "person_name",
    "company_name",
    "product_name",
    "drug_name",
    "location_name",
    "organization_name",
    "event_name",
    "technical_term",
    "abbreviation",
)
SPEAKING_STYLES = frozenset({"formal", "conversational", "technical", "narrative", "instructional"})
_MAX_COARSE_TERMS = 3
_MAX_DISTRACTOR_TERMS = 8

PROMPT_VARIANTS = (
    "coarse_context_prompt",
    "fine_context_prompt",
    "distractor_prompt",
    "partial_context_prompt",
    "negative_context_prompt",
)
# Each template pool and the placeholders its templates may use.
_TEMPLATE_FIELDS = {
    "coarse": {"domain"},
    "coarse_language": {"domain", "language"},
    "fine": {"domain", "entities"},
    "fine_language": {"domain", "entities", "language"},
}
_ENTITY_STYLES = ("comma", "and", "semicolon", "quoted", "numbered")
_DEFAULT_DOMAIN = "General"
_FALLBACK_WRONG_DOMAIN = "Unrelated Topic"
_PARTIAL_KEEP = (0.5, 0.8)  # share of the terms the partial variant keeps, drawn per row
_MIN_TERMS_FOR_PARTIAL = 3
_NEGATIVE_TERMS = 3

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
_JSON_OBJECT = re.compile(r"\{[\s\S]*\}")
_COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*", re.DOTALL)
_TRAILING_COMMA = re.compile(r",\s*([}\]])")


def _parse_reply(reply: str) -> dict[str, Any] | None:
    """The JSON object in a model reply, or None when it holds none."""
    # shortcut: the object is taken from the first "{" to the last "}", so a reply with a second object or a later
    # "}" is not parsed; scan with json.JSONDecoder.raw_decode if such replies appear.
    match = _JSON_OBJECT.search(_THINK_BLOCK.sub("", reply))
    if match is None:
        return None
    text = match.group()
    # Valid JSON is read as it stands; comments and trailing commas are removed only from a reply that fails to
    # parse, because that removal also cuts a string holding "//".
    for candidate in (text, _TRAILING_COMMA.sub(r"\1", _COMMENT.sub("", text))):
        try:
            parsed = json.loads(candidate, strict=False)
        except (ValueError, RecursionError):
            continue
        return parsed if isinstance(parsed, dict) else None
    return None


def _str_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if isinstance(item, (str, int, float)) and str(item).strip()]


def _int_in_range(value: object, low: int, high: int, default: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return max(low, min(high, number))


def _normalize(extracted: dict[str, Any]) -> dict[str, Any]:
    """The reply's fields in their documented types; a missing or malformed field gets its default."""
    categories = extracted.get("entity_categories")
    categories = categories if isinstance(categories, dict) else {}
    entity_categories = {name: _str_list(categories.get(name)) for name in ENTITY_CATEGORIES}
    fine_terms = _str_list(extracted.get("fine_context_terms"))
    if not fine_terms:
        # The prompt asks for the union of the buckets; a reply that fills only the buckets keeps its terms.
        fine_terms = sorted({term for terms in entity_categories.values() for term in terms})
    style = str(extracted.get("speaking_style", "")).strip().lower()
    return {
        "coarse_context_terms": _str_list(extracted.get("coarse_context_terms"))[:_MAX_COARSE_TERMS],
        "fine_context_terms": fine_terms,
        "entity_categories": entity_categories,
        "distractor_terms": _str_list(extracted.get("distractor_terms"))[:_MAX_DISTRACTOR_TERMS],
        "confidence_coarse": _int_in_range(extracted.get("confidence_coarse"), 1, 5, 1),
        "confidence_fine": _int_in_range(extracted.get("confidence_fine"), 1, 5, 1),
        "speaking_style": style if style in SPEAKING_STYLES else "conversational",
        "estimated_difficulty": _int_in_range(extracted.get("estimated_difficulty"), 1, 5, 3),
    }


def _join_entities(entities: list[str], style: str) -> str:
    if style == "and" and len(entities) > 1:
        return ", ".join(entities[:-1]) + ", and " + entities[-1]
    if style == "semicolon":
        return "; ".join(entities)
    if style == "quoted":
        return ", ".join(f'"{entity}"' for entity in entities)
    if style == "numbered":
        return "; ".join(f"({number}) {entity}" for number, entity in enumerate(entities, 1))
    return ", ".join(entities)


@dataclass
class ContextualASRPromptVariantStage(AgentReady, ProcessingStage[AudioTask, AudioTask]):
    """Turn a model's context-extraction reply into a row's contextual-ASR context and five instruction prompts.

    ``reply_key`` holds the text a chat model returned for a context-extraction prompt (for example the output of
    ``AudioTextLLMStage``): one JSON object describing the transcript. This stage parses it, brings every field to
    its documented type, and renders five instruction prompts that give an ASR model different amounts of context.
    It runs on CPU, sends no request and reads no audio.

    ``context_key`` receives one mapping per row, or ``None`` when the reply is empty or holds no JSON object:

    - ``coarse_context_terms``: up to three domain labels, most specific first.
    - ``fine_context_terms``: the entities and terms of the transcript; when the reply lists none, the sorted
      union of ``entity_categories``.
    - ``entity_categories``: the same terms in nine buckets (``ENTITY_CATEGORIES``), each a list.
    - ``distractor_terms``: up to eight same-domain terms the model says are absent from the transcript.
    - ``confidence_coarse``, ``confidence_fine``: the model's own 1-5 rating of the two term lists (default 1).
    - ``speaking_style``: one of ``SPEAKING_STYLES`` (default ``conversational``).
    - ``estimated_difficulty``: the model's own 1-5 rating (default 3).
    - ``coarse_context_prompt``: names the domain (the first coarse term, or ``General``).
    - ``fine_context_prompt``: names the domain and lists the fine terms.
    - ``distractor_prompt``: the fine terms shuffled together with the distractor terms. Without distractor
      terms it lists the fine terms alone, in shuffled order.
    - ``partial_context_prompt``: a random 50-80% of the fine terms, when there are at least three.
    - ``negative_context_prompt``: a domain from ``domain_pool`` that is none of the row's coarse terms, with the
      first three fine terms when there are any.

    A variant that lacks its terms repeats a simpler one: without fine terms the fine and partial prompts equal
    the coarse prompt, the distractor prompt does too unless distractor terms exist, and with fewer than three
    fine terms the partial prompt equals the fine prompt.

    Every value comes from the model's reply, and nothing is checked against the transcript or the audio: the
    terms can be wrong or invented, and the ratings are not calibrated. The template, the list style and the
    kept terms of each prompt are drawn from a generator seeded with ``seed`` and the row's ``sample_id_key``
    value alone, so a row gets the same prompts in any batch, worker or run order; a different Python version
    may draw differently. ``notes_key`` records ``applied``, ``skipped (empty)`` or ``fallback (invalid_json)``
    under the stage name. Rows are never dropped or flagged, and ``reply_key`` keeps the reply.

    Args:
        templates: Prompt templates in four pools. ``coarse`` templates use ``{domain}``; ``fine`` templates
            use ``{domain}`` and ``{entities}``; ``coarse_language`` and ``fine_language`` may also use
            ``{language}`` and join their pool only for a row with a language. ``coarse`` and ``fine`` must
            not be empty. Changing a pool's size or order changes which template each row draws.
        domain_pool: Domain labels the negative prompt draws its wrong domain from.
        reply_key: The model's context-extraction reply, a JSON object as text. A row needs the key; an empty
            or ``None`` value yields no context.
        context_key: Where the context mapping described above, or ``None``, is written.
        sample_id_key: A value that identifies the row and stays the same across runs, such as its audio
            path. It seeds the row's draws; a row with a usable reply and no such value raises ``ValueError``.
        language_key: Optional source language, a code or a name; a known code is written as its English
            name. It fills ``{language}`` and adds the two language pools to the draw.
        notes_key: Shared audit mapping, augmented with this stage's outcome.
        seed: Seed combined with each row's ``sample_id_key`` value.
    """

    templates: dict[str, list[str]]
    domain_pool: list[str]
    reply_key: str = "context_asr_raw"
    context_key: str = "context_asr"
    sample_id_key: str = "audio_filepath"
    language_key: str = "source_lang"
    notes_key: str = "additional_notes"
    seed: int = 42
    name: str = "ContextualASRPromptVariant"
    resources: Resources = field(default_factory=lambda: Resources(cpus=1.0))

    # No shared role fits these keys, so a planner matches each by its literal name.
    KEY_ROLE_OVERRIDES: ClassVar[dict[str, Role]] = {
        "reply_key": "unknown",
        "context_key": "unknown",
        "sample_id_key": "unknown",
        "language_key": "unknown",
        "notes_key": "unknown",
    }

    def __post_init__(self) -> None:
        if not isinstance(self.templates, Mapping) or set(self.templates) != set(_TEMPLATE_FIELDS):
            msg = f"templates must map exactly {sorted(_TEMPLATE_FIELDS)} to lists of templates"
            raise ValueError(msg)
        for pool, allowed in _TEMPLATE_FIELDS.items():
            for template in self._strings(self.templates[pool], f"templates[{pool!r}]"):
                try:
                    used = {name for _, name, _, _ in Formatter().parse(template) if name is not None}
                except ValueError as exc:
                    msg = f"templates[{pool!r}] has a malformed template {template!r}: {exc}"
                    raise ValueError(msg) from exc
                if not used <= allowed:
                    msg = f"templates[{pool!r}] may only use {sorted(allowed)}, got {sorted(used)} in {template!r}"
                    raise ValueError(msg)
        self.templates = {pool: list(self.templates[pool]) for pool in _TEMPLATE_FIELDS}
        self.domain_pool = self._strings(self.domain_pool, "domain_pool")
        for required in ("coarse", "fine"):
            if not self.templates[required]:
                msg = f"templates[{required!r}] must not be empty"
                raise ValueError(msg)
        if not self.domain_pool:
            msg = "domain_pool must not be empty"
            raise ValueError(msg)

    @staticmethod
    def _strings(value: object, label: str) -> list[str]:
        if (
            isinstance(value, str)
            or not isinstance(value, Sequence)
            or not all(isinstance(item, str) and item.strip() for item in value)
        ):
            msg = f"{label} must be a list of non-empty strings"
            raise ValueError(msg)
        return list(value)

    def describe(self) -> StageContract:
        return StageContract(
            reads=IOSpec(data_keys=[self.reply_key, self.sample_id_key]),
            optional_reads=IOSpec(data_keys=[self.language_key, self.notes_key]),
            writes=IOSpec(data_keys=[self.context_key, self.notes_key]),
            cardinality="1:1",
        )

    def inputs(self) -> tuple[list[str], list[str]]:
        return [], [self.reply_key, self.sample_id_key]

    def outputs(self) -> tuple[list[str], list[str]]:
        return [], [self.context_key, self.notes_key]

    def process(self, task: AudioTask) -> AudioTask:
        data = task.data
        reply = data.get(self.reply_key)
        if reply is not None and not isinstance(reply, str):
            msg = f"{self.reply_key} must be a string"
            raise TypeError(msg)
        reply = (reply or "").strip()
        parsed = _parse_reply(reply) if reply else None
        if parsed is None:
            data[self.context_key] = None
            set_note(data, self.name, "fallback (invalid_json)" if reply else "skipped (empty)", self.notes_key)
            return task
        context = _normalize(parsed)
        rng = row_rng(self.seed, data.get(self.sample_id_key), self.sample_id_key)
        context.update(self._prompt_variants(context, rng, self._language(data)))
        data[self.context_key] = context
        set_note(data, self.name, "applied", self.notes_key)
        return task

    def _language(self, data: dict[str, Any]) -> str | None:
        language = data.get(self.language_key)
        language = str(language).strip() if language is not None else ""
        return LANG_CODE_TO_NAME.get(language.lower(), language) or None

    def _coarse(self, domain: str, rng: random.Random, language: str | None) -> str:
        pool = self.templates["coarse"] + (self.templates["coarse_language"] if language else [])
        return rng.choice(pool).format(domain=domain, language=language)

    def _fine(self, domain: str, entities: list[str], rng: random.Random, language: str | None) -> str:
        pool = self.templates["fine"] + (self.templates["fine_language"] if language else [])
        template = rng.choice(pool)
        style = rng.choice(_ENTITY_STYLES)
        return template.format(domain=domain, entities=_join_entities(entities, style), language=language)

    def _prompt_variants(self, context: dict[str, Any], rng: random.Random, language: str | None) -> dict[str, str]:
        """The five prompts of one row. The order of the draws is part of the output: changing it changes every row."""
        coarse_terms = context["coarse_context_terms"]
        fine_terms = context["fine_context_terms"]
        distractor_terms = context["distractor_terms"]
        domain = coarse_terms[0] if coarse_terms else _DEFAULT_DOMAIN

        coarse = self._coarse(domain, rng, language)
        fine = self._fine(domain, fine_terms, rng, language) if fine_terms else coarse
        distractor = coarse
        if fine_terms or distractor_terms:
            mixed = fine_terms + distractor_terms
            rng.shuffle(mixed)
            distractor = self._fine(domain, mixed, rng, language)
        partial = fine
        if len(fine_terms) >= _MIN_TERMS_FOR_PARTIAL:
            keep = max(1, int(len(fine_terms) * rng.uniform(*_PARTIAL_KEEP)))
            partial = self._fine(domain, rng.sample(fine_terms, keep), rng, language)
        other_domains = [candidate for candidate in self.domain_pool if candidate not in coarse_terms]
        wrong_domain = rng.choice(other_domains) if other_domains else _FALLBACK_WRONG_DOMAIN
        if fine_terms:
            negative = self._fine(wrong_domain, fine_terms[:_NEGATIVE_TERMS], rng, language)
        else:
            negative = self._coarse(wrong_domain, rng, language)
        return dict(zip(PROMPT_VARIANTS, (coarse, fine, distractor, partial, negative), strict=True))
