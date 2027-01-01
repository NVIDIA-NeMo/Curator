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

"""Pack a row's processed text fields into prompt/target instruction records (CPU only)."""

import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

from nemo_curator.stages.audio._agent._agent_ready import (
    AgentReady,
    ConditionalWrite,
    Gates,
    IOSpec,
    Role,
    StageContract,
)
from nemo_curator.stages.audio.text_filtering.code_switch_guard import code_switch_problem, repair_code_switch
from nemo_curator.stages.audio.text_filtering.language_utils import LANG_CODE_TO_NAME
from nemo_curator.stages.audio.utils import row_rng, set_note
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import AudioTask

# Prompts that fit a transcript with or without punctuation; they go in front of the "tn-pnc" and "tn" pools.
_TRANSCRIPTION = "transcription"
_POOL_NAMES = frozenset(
    {_TRANSCRIPTION, "tn-pnc", "tn", "itn", "itn_no-disfluencies", "captioning", "code_switched", "translation"}
)
# Prompt fields of the context mapping, in packing order; the instruction type is the field name without "_prompt".
_CONTEXT_PROMPT_FIELDS = (
    "coarse_context_prompt",
    "fine_context_prompt",
    "distractor_prompt",
    "partial_context_prompt",
    "negative_context_prompt",
)
_MAX_EDITS_IN_NOTE = 4


def _has_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _language_name(code: object) -> str:
    # shortcut: a code missing from LANG_CODE_TO_NAME goes into the prompt as the raw code; use an ISO 639 lookup
    # once translations in languages outside that table are packed.
    code = str(code or "")
    return LANG_CODE_TO_NAME.get(code.lower(), code)


def _instruction(prompt: str, target: str, kind: str, target_lang: object) -> dict[str, Any]:
    return {"prompt": prompt, "target": target.strip(), "tags": {"type": kind, "target_lang": target_lang}}


def _parse_speech_qa(raw: object) -> tuple[str, str] | None:
    """Question and answer of a two-line ``Q: ...`` / ``A: ...`` reply; None for ``SKIP`` or a reply without both."""
    if not isinstance(raw, str) or raw.strip().upper() == "SKIP":
        return None
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    question = next((line[2:].strip().lstrip(":").strip() for line in lines if line.lower().startswith("q:")), "")
    answer = next((line[2:].strip().lstrip(":").strip() for line in lines if line.lower().startswith("a:")), "")
    return (question, answer) if question and answer else None


@dataclass
class InstructionPackerStage(AgentReady, ProcessingStage[AudioTask, AudioTask]):
    """Pack a row's processed text fields into prompt/target instructions for training a speech-language model.

    Every text field the row carries becomes one instruction, a ``{"prompt", "target", "tags"}`` record whose
    target is that text; the list is written to ``output_key``. In order:

    * transcription: the target is the ``tn_key`` text, or the ``pnc_key`` text when that one is empty. The type is
      ``tn-pnc`` and the prompt comes from the ``transcription`` and ``tn-pnc`` pools; when the note of
      ``pnc_stage_name`` says punctuation was not restored (it does not start with ``applied``) the type is ``tn``
      and the prompt comes from the ``transcription`` and ``tn`` pools.
    * ``itn``, ``itn_no-disfluencies``, ``captioning`` and ``code_switched``: the field's text under a prompt of the
      pool with the same name.
    * ``speech_qa``: the ``Q:`` line of ``speech_qa_key`` is the prompt and its ``A:`` line the target.
    * ``context_asr-<variant>``: each prompt text in the ``context_asr_key`` mapping (``coarse_context_prompt``,
      ``fine_context_prompt``, ``distractor_prompt``, ``partial_context_prompt``, ``negative_context_prompt``),
      with the transcription target.
    * ``translation``: one per language of the ``translations_key`` mapping
      (``{code: {"translation_raw", "translation_quality_score"}}``) whose score is at least
      ``min_translation_score``, under a ``translation`` prompt filled with the two language names.

    A task is skipped when the row has no text in its field or when ``prompt_pools`` has no pool for it, so the
    stage runs after any subset of the text stages. A row with nothing to pack passes through without
    ``output_key``.

    Prompts are drawn by a generator seeded from ``seed`` and the row's ``sample_id_key`` value alone: a row gets
    the same prompts in every run, batch and worker.

    With ``code_switch_guard`` the code-switched text is checked against the transcription target without a model
    (see ``code_switch_guard.py``). Commentary, a text far longer than the transcript and a whole translation are
    not packed. Otherwise an English word that neither sounds like the word it replaces nor appears in another
    transcript of the row (``code_switch_witness_keys``) is put back to the transcript's wording in the packed
    target. Either outcome is recorded under this stage's name in ``notes_key``; ``code_switched_key`` itself is
    never changed.

    Output ``output_key``: a list of instruction records, each a separate training example for the row's audio.
    A record is ``{"prompt": str, "target": str, "tags": {"type": str, "target_lang": str | None}}``.
    ``target_lang`` is the row's ``language_key`` value, and the target language code for a translation. Prompts
    come from ``prompt_pools``, the row's own question or its context prompts; targets are the row's text fields
    with surrounding whitespace removed, so they are as correct as the stages that wrote them. The value belongs
    to one row and no other field is changed or removed. Wrong reading: a row with instructions passed the
    pipeline's checks. The stage does not read the skip flag and packs the text left by a step that fell back to
    its input, so select rows by the skip flag before training on the instructions.

    Args:
        prompt_pools: Prompt lists by pool name: ``transcription``, ``tn-pnc``, ``tn``, ``itn``,
            ``itn_no-disfluencies``, ``captioning``, ``code_switched`` and ``translation``. A task without a pool
            is not packed. Translation prompts may use ``{source_lang}`` and ``{target_lang}``.
        output_key: List of instruction records; absent when nothing was packed.
        pnc_key: Transcript with punctuation and capitalization.
        tn_key: Normalized transcript, preferred over ``pnc_key`` as the transcription target.
        itn_key: Transcript in written form (digits, symbols).
        itn_no_disfluencies_key: Written-form transcript without disfluencies.
        captioning_key: Short description of the clip's content.
        code_switched_key: Transcript with English words restored to Latin script.
        speech_qa_key: ``Q: ...`` / ``A: ...`` question-answer pair, or ``SKIP``.
        context_asr_key: Mapping of context-biased transcription prompts; None never packs them.
        translations_key: Mapping of translations by target language code; None never packs them.
        min_translation_score: Lowest ``translation_quality_score`` packed; a translation without a numeric score
            is not packed.
        language_key: The row's language, copied to ``tags.target_lang`` and used by the guard.
        notes_key: Audit mapping: read for the punctuation note, written by the guard.
        pnc_stage_name: Name under which the punctuation stage writes its note.
        code_switch_guard: Check the code-switched text before packing it.
        code_switch_witness_keys: Other transcripts of the row; an English word one of them has is kept.
        sample_id_key: Stable row identifier that seeds the row's prompt choice. Every row needs a non-empty
            value; a row without one raises ``ValueError``.
        seed: Seed combined with the row identifier.
    """

    prompt_pools: dict[str, list[str]]
    output_key: str = "preference_instructions"
    pnc_key: str = "pnc_text"
    tn_key: str = "tn_raw"
    itn_key: str = "itn_raw"
    itn_no_disfluencies_key: str = "itn_clean"
    captioning_key: str = "captioning_text"
    code_switched_key: str = "code_switched_text"
    speech_qa_key: str = "speech_qa_text"
    context_asr_key: str | None = "context_asr"
    translations_key: str | None = "translations"
    min_translation_score: float = 0.7
    language_key: str = "source_lang"
    notes_key: str = "additional_notes"
    pnc_stage_name: str = "PnCRestoration"
    code_switch_guard: bool = True
    code_switch_witness_keys: tuple[str, ...] = (
        "best_prediction",
        "primary_model_prediction",
        "fallback_model_prediction",
        "granary_v1_prediction",
        "cleaned_text",
    )
    sample_id_key: str = "audio_filepath"
    seed: int = 42
    name: str = "InstructionPacker"
    resources: Resources = field(default_factory=lambda: Resources(cpus=1.0))

    KEY_ROLE_OVERRIDES: ClassVar[dict[str, Role]] = {
        "pnc_key": "text",
        "tn_key": "text",
        "itn_key": "text",
        "itn_no_disfluencies_key": "text",
        "captioning_key": "text",
        "code_switched_key": "text",
        "speech_qa_key": "text",
        "context_asr_key": "unknown",
        "translations_key": "unknown",
        "language_key": "unknown",
        "notes_key": "unknown",
        "sample_id_key": "unknown",
    }

    def __post_init__(self) -> None:
        pools: dict[str, list[str]] = {}
        for name, prompts in self.prompt_pools.items():
            if name not in _POOL_NAMES:
                msg = f"Unknown prompt pool {name!r}; the pools are {sorted(_POOL_NAMES)}"
                raise ValueError(msg)
            if (
                isinstance(prompts, str)
                or not isinstance(prompts, Sequence)
                or not all(_has_text(prompt) for prompt in prompts)
            ):
                msg = f"Prompt pool {name!r} must be a list of non-empty strings"
                raise ValueError(msg)
            pools[name] = list(prompts)
        for prompt in pools.get("translation", []):
            try:
                prompt.format(source_lang="", target_lang="")
            except (IndexError, KeyError, ValueError) as exc:
                msg = f"Translation prompt {prompt!r} may only use {{source_lang}} and {{target_lang}}"
                raise ValueError(msg) from exc
        self.prompt_pools = pools
        self.code_switch_witness_keys = tuple(self.code_switch_witness_keys)

    def inputs(self) -> tuple[list[str], list[str]]:
        return [], [self.sample_id_key]

    def outputs(self) -> tuple[list[str], list[str]]:
        return [], [self.output_key]

    def describe(self) -> StageContract:
        optional_reads = [
            self.pnc_key,
            self.tn_key,
            self.itn_key,
            self.itn_no_disfluencies_key,
            self.captioning_key,
            self.code_switched_key,
            self.speech_qa_key,
            self.context_asr_key,
            self.translations_key,
            self.language_key,
            self.notes_key,
            *(self.code_switch_witness_keys if self.code_switch_guard else ()),
        ]
        conditional_writes = [
            ConditionalWrite(
                writes=IOSpec(data_keys=[self.output_key]),
                condition="at least one instruction is packed for the row",
            )
        ]
        if self.code_switch_guard:
            conditional_writes.append(
                ConditionalWrite(
                    writes=IOSpec(data_keys=[self.notes_key]),
                    condition=f"the guard does not pack, or puts words back in, the text of '{self.code_switched_key}'",
                    value_origin="augments_upstream_same_key",
                )
            )
        return StageContract(
            reads=IOSpec(data_keys=[self.sample_id_key]),
            optional_reads=IOSpec(data_keys=list(dict.fromkeys(key for key in optional_reads if key))),
            conditional_writes=conditional_writes,
            cardinality="1:1",
            # Prompts are drawn by a generator seeded from the row's own identifier, never from shared state.
            gates=Gates(per_row_independent=True),
        )

    def process(self, task: AudioTask) -> AudioTask:
        data = task.data
        instructions = self._pack(data, row_rng(self.seed, data.get(self.sample_id_key), self.sample_id_key))
        if instructions:
            data[self.output_key] = instructions
        return task

    def _pnc_applied(self, data: dict[str, Any]) -> bool:
        """False only when the punctuation stage left a note that does not start with ``applied``."""
        notes = data.get(self.notes_key)
        note = notes.get(self.pnc_stage_name) if isinstance(notes, dict) else None
        return not (isinstance(note, str) and bool(note) and not note.startswith("applied"))

    def _guarded_code_switch(self, data: dict[str, Any], transcript: str, target: str) -> str | None:
        """The code-switched text to pack, with unsupported words put back; None when it cannot be used."""
        witnesses = [data.get(key) for key in self.code_switch_witness_keys]
        language = str(data.get(self.language_key) or "")
        reason = code_switch_problem(transcript, target, witnesses, language)
        if reason:
            set_note(data, self.name, f"code_switched instruction not packed: {reason}", self.notes_key)
            return None
        target, reverted = repair_code_switch(transcript, target, witnesses, language)
        if reverted:
            edits = "; ".join(reverted[:_MAX_EDITS_IN_NOTE])
            set_note(
                data, self.name, f"code_switched instruction: put back to the transcript: {edits}", self.notes_key
            )
        return target

    def _pack(self, data: dict[str, Any], rng: random.Random) -> list[dict[str, Any]]:
        pools = self.prompt_pools
        language = data.get(self.language_key)
        transcript = next((text for text in (data.get(self.tn_key), data.get(self.pnc_key)) if _has_text(text)), "")
        transcription = "tn-pnc" if self._pnc_applied(data) else "tn"
        packed: list[dict[str, Any]] = []
        for kind, pool, target in (
            (transcription, pools.get(_TRANSCRIPTION, []) + pools.get(transcription, []), transcript),
            ("itn", pools.get("itn"), data.get(self.itn_key)),
            ("itn_no-disfluencies", pools.get("itn_no-disfluencies"), data.get(self.itn_no_disfluencies_key)),
            ("captioning", pools.get("captioning"), data.get(self.captioning_key)),
        ):
            if pool and _has_text(target):
                packed.append(_instruction(rng.choice(pool), target, kind, language))

        code_switched = data.get(self.code_switched_key)
        pool = pools.get("code_switched")
        if pool and _has_text(code_switched):
            # Drawn whatever the guard decides, so the prompts of the later instructions do not depend on it.
            prompt = rng.choice(pool)
            if self.code_switch_guard:
                code_switched = self._guarded_code_switch(data, transcript, code_switched)
            if code_switched is not None:
                packed.append(_instruction(prompt, code_switched, "code_switched", language))

        speech_qa = _parse_speech_qa(data.get(self.speech_qa_key))
        if speech_qa:
            packed.append(_instruction(*speech_qa, "speech_qa", language))

        context = data.get(self.context_asr_key)
        if transcript and isinstance(context, dict):
            for name in _CONTEXT_PROMPT_FIELDS:
                if _has_text(context.get(name)):
                    kind = f"context_asr-{name.removesuffix('_prompt')}"
                    packed.append(_instruction(context[name].strip(), transcript, kind, language))

        return packed + self._translations(data, language, rng)

    def _translations(self, data: dict[str, Any], language: object, rng: random.Random) -> list[dict[str, Any]]:
        """One instruction per translation scored ``min_translation_score`` or more, in language-code order."""
        translations = data.get(self.translations_key)
        pool = self.prompt_pools.get("translation")
        if not pool or not isinstance(translations, dict):
            return []
        packed = []
        for code in sorted(translations):
            entry = translations[code] if isinstance(translations[code], dict) else {}
            text, score = entry.get("translation_raw"), entry.get("translation_quality_score")
            if _has_text(text) and isinstance(score, int | float) and score >= self.min_translation_score:
                prompt = rng.choice(pool).format(
                    source_lang=_language_name(language), target_lang=_language_name(code)
                )
                packed.append(_instruction(prompt, text, "translation", code))
        return packed
