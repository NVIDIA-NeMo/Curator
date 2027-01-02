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

import json

import pytest

from nemo_curator.stages.audio._agent._conformance import assert_agent_ready
from nemo_curator.stages.audio.text_filtering.contextual_asr_prompt_variant import (
    ENTITY_CATEGORIES,
    PROMPT_VARIANTS,
    ContextualASRPromptVariantStage,
)
from nemo_curator.tasks import AudioTask

# Marked templates: "-lang" names a language pool, [..] holds the domain and <..> the entity list.
TEMPLATES = {
    "coarse": ["coarse-a [{domain}]", "coarse-b [{domain}]"],
    "coarse_language": ["coarse-lang [{domain}] in {language}"],
    "fine": ["fine-a [{domain}] <{entities}>", "fine-b [{domain}] <{entities}>"],
    "fine_language": ["fine-lang [{domain}] in {language} <{entities}>"],
}
DOMAINS = ["Cooking", "Astronomy", "Cardiology"]
REPLY = {
    "coarse_context_terms": ["Cardiology"],
    "fine_context_terms": ["Dr. Patel", "stent", "Ozempic", "MRI"],
    "entity_categories": {
        "person_name": ["Dr. Patel"],
        "drug_name": ["Ozempic"],
        "technical_term": ["stent"],
        "abbreviation": ["MRI"],
    },
    "distractor_terms": ["Dr. Chen", "angioplasty"],
    "confidence_coarse": 5,
    "confidence_fine": 4,
    "speaking_style": "Technical",
    "estimated_difficulty": 4,
}
NOTE = "ContextualASRPromptVariant"


def _stage(**kwargs: object) -> ContextualASRPromptVariantStage:
    return ContextualASRPromptVariantStage(templates=TEMPLATES, domain_pool=DOMAINS, **kwargs)


def _row(reply: object = REPLY, audio: str = "clip_0.wav", **data: object) -> AudioTask:
    raw = reply if reply is None or isinstance(reply, str) else json.dumps(reply)
    return AudioTask(data={"context_asr_raw": raw, "audio_filepath": audio, **data})


def _context(stage: ContextualASRPromptVariantStage, *args: object, **data: object) -> dict:
    return stage.process(_row(*args, **data)).data["context_asr"]


def test_stage_is_agent_ready_and_declares_its_keys() -> None:
    stage = _stage()
    contract = assert_agent_ready(
        stage, _row, available_keys={"context_asr_raw", "audio_filepath"}, expected_cardinality="1:1"
    )

    assert contract.reads.data_keys == ["context_asr_raw", "audio_filepath"]
    assert set(contract.optional_reads.data_keys) == {"source_lang", "additional_notes"}
    assert contract.writes.data_keys == ["context_asr", "additional_notes"]
    assert stage.validate_input(_row())
    assert not stage.validate_input(AudioTask(data={"audio_filepath": "clip_0.wav"}))


def test_reply_becomes_a_typed_context_with_five_prompts() -> None:
    reply = json.dumps(
        {
            **REPLY,
            "coarse_context_terms": ["Cardiology", "Medicine", "Health", "Science"],
            "entity_categories": {"person_name": ["Dr. Patel", 7, "", None], "not_a_bucket": ["x"]},
            "distractor_terms": [f"term {number}" for number in range(12)],
            "confidence_fine": "9",
            "estimated_difficulty": None,
        }
    )
    task = _stage().process(_row(reply))
    context = task.data["context_asr"]

    assert context["coarse_context_terms"] == ["Cardiology", "Medicine", "Health"]
    assert context["fine_context_terms"] == REPLY["fine_context_terms"]
    # Every bucket is present; values that are not text or numbers, and unknown buckets, are dropped.
    buckets = context["entity_categories"]
    assert list(buckets) == list(ENTITY_CATEGORIES)
    assert {name: terms for name, terms in buckets.items() if terms} == {"person_name": ["Dr. Patel", "7"]}
    assert context["distractor_terms"] == [f"term {number}" for number in range(8)]
    assert (context["confidence_coarse"], context["confidence_fine"], context["estimated_difficulty"]) == (5, 5, 3)
    assert context["speaking_style"] == "technical"
    assert all(isinstance(context[name], str) and context[name] for name in PROMPT_VARIANTS)
    assert set(context) == {*PROMPT_VARIANTS, *REPLY}
    # The model's reply stays as it was, and the outcome is noted under the stage name.
    assert task.data["context_asr_raw"] == reply
    assert task.data["additional_notes"] == {NOTE: "applied"}


def test_missing_fields_get_their_defaults_and_fine_terms_the_union_of_the_buckets() -> None:
    reply = {
        "entity_categories": {"drug_name": ["Ozempic"], "abbreviation": ["MRI", "Ozempic"]},
        "speaking_style": "loud",
    }
    context = _context(_stage(), reply)

    assert context["fine_context_terms"] == ["MRI", "Ozempic"]
    assert (context["coarse_context_terms"], context["distractor_terms"]) == ([], [])
    assert (context["confidence_coarse"], context["confidence_fine"], context["estimated_difficulty"]) == (1, 1, 3)
    assert context["speaking_style"] == "conversational"
    assert "[General]" in context["coarse_context_prompt"]


@pytest.mark.parametrize(
    ("reply", "note"),
    [
        (None, "skipped (empty)"),
        ("", "skipped (empty)"),
        ("  \n", "skipped (empty)"),
        ("I cannot extract anything from this transcript.", "fallback (invalid_json)"),
        ('{"coarse_context_terms": ["Cardiology"', "fallback (invalid_json)"),
        ('["Cardiology"]', "fallback (invalid_json)"),
    ],
)
def test_a_reply_without_a_json_object_yields_no_context(reply: str | None, note: str) -> None:
    # Such a row draws nothing, so it needs no sample id either.
    task = _stage().process(_row(reply, audio=""))

    assert task.data["context_asr"] is None
    assert task.data["additional_notes"] == {NOTE: note}


def test_reasoning_fences_and_loose_json_around_the_object_are_tolerated() -> None:
    stage = _stage()
    wrapped = (
        '<think>{"coarse_context_terms": ["Wrong"]}</think>Here it is:\n```json\n'
        '{"coarse_context_terms": ["Cardiology"], "fine_context_terms": ["https://example.org"]}\n```'
    )
    loose = '{"coarse_context_terms": ["Cardiology",], /* domain */\n "fine_context_terms": ["stent"], // terms\n}'

    context = _context(stage, wrapped)
    # Valid JSON is read as it stands: the "//" inside a term is not taken for a comment.
    assert (context["coarse_context_terms"], context["fine_context_terms"]) == (
        ["Cardiology"],
        ["https://example.org"],
    )
    context = _context(stage, loose)
    assert (context["coarse_context_terms"], context["fine_context_terms"]) == (["Cardiology"], ["stent"])


def test_each_variant_carries_its_own_amount_of_context() -> None:
    context = _context(_stage())
    fine, distractors = REPLY["fine_context_terms"], REPLY["distractor_terms"]

    assert "[Cardiology]" in context["coarse_context_prompt"]
    assert "<" not in context["coarse_context_prompt"]
    assert all(term in context["fine_context_prompt"] for term in fine)
    assert not any(term in context["fine_context_prompt"] for term in distractors)
    assert all(term in context["distractor_prompt"] for term in fine + distractors)
    # 50-80% of four terms.
    assert sum(term in context["partial_context_prompt"] for term in fine) in (2, 3)
    assert not any(term in context["partial_context_prompt"] for term in distractors)
    # A domain of the pool that is not the row's own, with the first three terms.
    assert any(f"[{domain}]" in context["negative_context_prompt"] for domain in ("Cooking", "Astronomy"))
    assert [term in context["negative_context_prompt"] for term in fine] == [True, True, True, False]


def test_a_variant_without_its_terms_repeats_a_simpler_prompt() -> None:
    stage = _stage()

    no_terms = _context(stage, {"coarse_context_terms": ["Cardiology"]})
    for name in ("fine_context_prompt", "distractor_prompt", "partial_context_prompt"):
        assert no_terms[name] == no_terms["coarse_context_prompt"]
    assert "[Cardiology]" not in no_terms["negative_context_prompt"]
    assert "<" not in no_terms["negative_context_prompt"]

    # Fewer than three terms: no partial list. No distractor terms: the distractor prompt lists the terms alone.
    two_terms = _context(stage, {"coarse_context_terms": ["Cardiology"], "fine_context_terms": ["stent", "MRI"]})
    assert two_terms["partial_context_prompt"] == two_terms["fine_context_prompt"]
    assert all(term in two_terms["distractor_prompt"] for term in ("stent", "MRI"))

    only_distractors = _context(stage, {"distractor_terms": ["angioplasty"]})
    assert "angioplasty" in only_distractors["distractor_prompt"]
    assert only_distractors["fine_context_prompt"] == only_distractors["coarse_context_prompt"]


def test_prompts_depend_only_on_the_row_and_the_seed() -> None:
    clips = [f"clip_{number}.wav" for number in range(8)]
    one_by_one = {clip: _context(_stage(), audio=clip, source_lang="en") for clip in clips}
    batch = _stage().process_batch([_row(audio=clip, source_lang="en") for clip in reversed(clips)])
    other_seed = {clip: _context(_stage(seed=7), audio=clip, source_lang="en") for clip in clips}

    # The same row gets the same prompts alone, in a batch and in another order.
    assert {task.data["audio_filepath"]: task.data["context_asr"] for task in batch} == one_by_one
    # Rows differ from each other, and another seed redraws them.
    assert len({context["distractor_prompt"] for context in one_by_one.values()}) > 1
    assert other_seed != one_by_one


def test_language_templates_are_drawn_only_for_a_row_with_a_language() -> None:
    stage = _stage()
    clips = [f"clip_{number}.wav" for number in range(40)]
    plain = [_context(stage, audio=clip)[name] for clip in clips for name in PROMPT_VARIANTS]
    french = [_context(stage, audio=clip, source_lang="fr")[name] for clip in clips for name in PROMPT_VARIANTS]

    assert not any("-lang" in prompt for prompt in plain)
    # The language templates join the draw without replacing the others, and a known code is written as its name.
    assert any("-lang" in prompt for prompt in french)
    assert any("-lang" not in prompt for prompt in french)
    assert all("in French" in prompt for prompt in french if "-lang" in prompt)
    # A value that is no known code is used as given.
    klingon = [_context(stage, audio=clip, source_lang="Klingon")["coarse_context_prompt"] for clip in clips]
    assert any("in Klingon" in prompt for prompt in klingon)


def test_a_row_with_a_context_needs_a_sample_id_and_a_text_reply() -> None:
    with pytest.raises(ValueError, match="audio_filepath"):
        _stage().process(_row(audio=""))
    with pytest.raises(TypeError, match="context_asr_raw must be a string"):
        _stage().process(AudioTask(data={"context_asr_raw": REPLY, "audio_filepath": "clip_0.wav"}))


@pytest.mark.parametrize(
    ("templates", "domain_pool", "message"),
    [
        ({**TEMPLATES, "other": []}, DOMAINS, "templates must map exactly"),
        ({"coarse": ["[{domain}]"], "fine": ["<{entities}>"]}, DOMAINS, "templates must map exactly"),
        ({**TEMPLATES, "coarse": []}, DOMAINS, "must not be empty"),
        ({**TEMPLATES, "coarse": ["[{domain}] <{entities}>"]}, DOMAINS, "may only use"),
        ({**TEMPLATES, "fine": ["[{domain}] in {language}"]}, DOMAINS, "may only use"),
        ({**TEMPLATES, "fine": ["[{domain}] <{entities}> {"]}, DOMAINS, "malformed template"),
        ({**TEMPLATES, "fine": "[{domain}] <{entities}>"}, DOMAINS, "list of non-empty strings"),
        (TEMPLATES, [], "domain_pool must not be empty"),
        (TEMPLATES, ["Cooking", ""], "domain_pool must be a list of non-empty strings"),
    ],
)
def test_bad_templates_or_domain_pool_are_rejected_at_construction(
    templates: dict, domain_pool: list[str], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        ContextualASRPromptVariantStage(templates=templates, domain_pool=domain_pool)
