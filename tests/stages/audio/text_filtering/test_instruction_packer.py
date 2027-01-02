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

import copy

import pytest

from nemo_curator.stages.audio._agent._conformance import assert_agent_ready
from nemo_curator.stages.audio.text_filtering import InstructionPackerStage
from nemo_curator.tasks import AudioTask

POOLS = {
    "transcription": [f"Transcribe, wording {n}." for n in range(4)],
    "tn-pnc": [f"Transcribe with punctuation, wording {n}." for n in range(4)],
    "tn": [f"Transcribe without punctuation, wording {n}." for n in range(4)],
    "itn": [f"Transcribe in written form, wording {n}." for n in range(4)],
    "itn_no-disfluencies": [f"Transcribe cleanly, wording {n}." for n in range(4)],
    "captioning": [f"Caption, wording {n}." for n in range(4)],
    "code_switched": [f"Transcribe with English in Latin script, wording {n}." for n in range(4)],
    "translation": [f"Translate this {{source_lang}} audio into {{target_lang}}, wording {n}." for n in range(4)],
}
# An English row as the text stages leave it.
ROW = {
    "audio_filepath": "/clips/a.opus",
    "source_lang": "en",
    "additional_notes": {"PnCRestoration": "applied (modified)"},
    "pnc_text": "We paid twenty dollars.",
    "tn_raw": "We paid twenty dollars.",
    "itn_raw": "We paid $20.",
    "itn_clean": " We paid $20. ",
    "captioning_text": "A payment.",
    "code_switched_text": "We paid twenty dollars.",
    "speech_qa_text": "Q: How much was paid?\nA: Twenty dollars.",
}
BULGARIAN = {"audio_filepath": "/clips/b.opus", "source_lang": "bg", "tn_raw": "Европейския съюз е тук"}  # noqa: RUF001


def _pack(row: dict, **kwargs: object) -> dict:
    stage = InstructionPackerStage(**{"prompt_pools": POOLS, **kwargs})
    return stage.process(AudioTask(data=copy.deepcopy(row))).data


def _row(**fields: object) -> dict:
    return {"audio_filepath": "/clips/a.opus", **fields}


def _types(data: dict) -> list[str]:
    return [instruction["tags"]["type"] for instruction in data["preference_instructions"]]


def _targets(data: dict) -> dict[str, str]:
    return {instruction["tags"]["type"]: instruction["target"] for instruction in data["preference_instructions"]}


def test_each_text_field_becomes_one_instruction_under_a_prompt_of_its_pool() -> None:
    data = _pack(ROW)

    instructions = data["preference_instructions"]
    assert _targets(data) == {
        "tn-pnc": "We paid twenty dollars.",
        "itn": "We paid $20.",
        "itn_no-disfluencies": "We paid $20.",
        "captioning": "A payment.",
        "code_switched": "We paid twenty dollars.",
        "speech_qa": "Twenty dollars.",
    }
    assert _types(data) == ["tn-pnc", "itn", "itn_no-disfluencies", "captioning", "code_switched", "speech_qa"]
    assert instructions[0]["prompt"] in POOLS["transcription"] + POOLS["tn-pnc"]
    assert all(instruction["prompt"] in POOLS[instruction["tags"]["type"]] for instruction in instructions[1:5])
    assert instructions[5]["prompt"] == "How much was paid?"
    assert {instruction["tags"]["target_lang"] for instruction in instructions} == {"en"}
    # Nothing else on the row changes.
    assert {key: value for key, value in data.items() if key != "preference_instructions"} == ROW


@pytest.mark.parametrize(
    ("row", "kind", "target"),
    [
        (
            _row(pnc_text="hello there", additional_notes={"PnCRestoration": "skipped (flagged)"}),
            "tn",
            "hello there",
        ),
        (_row(pnc_text="Hello there.", tn_raw=" "), "tn-pnc", "Hello there."),
    ],
)
def test_the_transcription_type_follows_the_punctuation_note(row: dict, kind: str, target: str) -> None:
    data = _pack(row)

    assert _targets(data) == {kind: target}
    assert data["preference_instructions"][0]["prompt"] in POOLS["transcription"] + POOLS[kind]


def test_a_rows_prompts_depend_on_its_identifier_and_the_seed_alone() -> None:
    rows = [{**ROW, "audio_filepath": f"/clips/{n}.opus"} for n in range(6)]
    alone = [_pack(row)["preference_instructions"] for row in rows]

    stage = InstructionPackerStage(prompt_pools=POOLS)
    batch = stage.process_batch([AudioTask(data=dict(row)) for row in reversed(rows)])

    assert [task.data["preference_instructions"] for task in reversed(batch)] == alone
    assert [_pack(row, seed=7)["preference_instructions"] for row in rows] != alone


@pytest.mark.parametrize(
    "row",
    [
        _row(source_lang="en"),
        _row(pnc_text="", captioning_text=None, speech_qa_text="SKIP", context_asr={}, translations={}),
        _row(speech_qa_text="Q: A question without an answer?"),
    ],
)
def test_a_row_with_nothing_to_pack_passes_through_unchanged(row: dict) -> None:
    assert _pack(row) == row


@pytest.mark.parametrize("row", [{"tn_raw": "hello there"}, {"tn_raw": "hello there", "audio_filepath": ""}])
def test_a_row_without_an_identifier_is_rejected(row: dict) -> None:
    stage = InstructionPackerStage(prompt_pools=POOLS)

    # Such rows would all draw the same prompts, so the stage stops instead of packing them.
    with pytest.raises(ValueError, match="audio_filepath"):
        stage.process(AudioTask(data=row))
    assert not stage.validate_input(AudioTask(data={"tn_raw": "hello there"}))


def test_a_task_without_a_prompt_pool_is_not_packed() -> None:
    pools = {name: pool for name, pool in POOLS.items() if name not in {"captioning", "transcription", "tn-pnc"}}

    assert _types(_pack(ROW, prompt_pools=pools)) == ["itn", "itn_no-disfluencies", "code_switched", "speech_qa"]


def test_context_prompts_and_scored_translations_are_packed_when_the_row_has_them() -> None:
    row = {
        **ROW,
        "context_asr": {
            "distractor_prompt": "Transcribe. Names that may occur: Ada.",
            "coarse_context_prompt": " Transcribe. The topic is a payment. ",
            "fine_context_prompt": "",
        },
        "translations": {
            "fr": {"translation_raw": "Nous avons payé vingt dollars.", "translation_quality_score": 0.5},
            "de": {"translation_raw": "Wir haben zwanzig Dollar bezahlt.", "translation_quality_score": 0.9},
            "it": {"translation_raw": "Abbiamo pagato venti dollari."},
            "es": {"translation_raw": "", "translation_quality_score": 0.9},
        },
    }
    pools = {**POOLS, "translation": ["Translate this {source_lang} audio into {target_lang}."]}

    added = _pack(row, prompt_pools=pools)["preference_instructions"][6:]

    assert added == [
        {
            "prompt": "Transcribe. The topic is a payment.",
            "target": "We paid twenty dollars.",
            "tags": {"type": "context_asr-coarse_context", "target_lang": "en"},
        },
        {
            "prompt": "Transcribe. Names that may occur: Ada.",
            "target": "We paid twenty dollars.",
            "tags": {"type": "context_asr-distractor", "target_lang": "en"},
        },
        {
            "prompt": "Translate this English audio into German.",
            "target": "Wir haben zwanzig Dollar bezahlt.",
            "tags": {"type": "translation", "target_lang": "de"},
        },
    ]
    assert len(_pack(row, context_asr_key=None, translations_key=None)["preference_instructions"]) == 6


def test_a_respelled_english_word_is_packed_without_a_note() -> None:
    data = _pack({**BULGARIAN, "tn_raw": "това е компютър", "code_switched_text": "това е computer"})  # noqa: RUF001

    assert _targets(data) == {"tn-pnc": "това е компютър", "code_switched": "това е computer"}  # noqa: RUF001
    assert "additional_notes" not in data


def test_translated_words_are_put_back_in_the_packed_target_only() -> None:
    data = _pack({**BULGARIAN, "code_switched_text": "European Union е тук"})  # noqa: RUF001

    assert _targets(data) == {"tn-pnc": BULGARIAN["tn_raw"], "code_switched": BULGARIAN["tn_raw"]}
    assert data["additional_notes"]["InstructionPacker"].startswith("code_switched instruction: put back")
    assert data["code_switched_text"] == "European Union е тук"  # noqa: RUF001


def test_a_whole_translation_is_not_packed() -> None:
    data = _pack({**BULGARIAN, "code_switched_text": "The European Union is here"})

    assert _types(data) == ["tn-pnc"]
    assert data["additional_notes"]["InstructionPacker"].startswith("code_switched instruction not packed")


def test_without_the_guard_the_code_switched_text_is_packed_as_it_is() -> None:
    data = _pack({**BULGARIAN, "code_switched_text": "The European Union is here"}, code_switch_guard=False)

    assert _targets(data)["code_switched"] == "The European Union is here"
    assert "additional_notes" not in data


def test_leaving_out_the_code_switched_text_keeps_the_other_prompts() -> None:
    row = {
        **BULGARIAN,
        "itn_raw": BULGARIAN["tn_raw"],
        "captioning_text": "A caption.",
        "translations": {"en": {"translation_raw": "The European Union is here.", "translation_quality_score": 0.9}},
    }

    kept = _pack({**row, "code_switched_text": BULGARIAN["tn_raw"]})["preference_instructions"]
    dropped = _pack({**row, "code_switched_text": "The European Union is here"})["preference_instructions"]

    assert [instruction for instruction in kept if instruction["tags"]["type"] != "code_switched"] == dropped
    assert [instruction["tags"]["type"] for instruction in dropped] == ["tn-pnc", "itn", "captioning", "translation"]


@pytest.mark.parametrize(
    ("pools", "message"),
    [
        ({"caption": ["Caption."]}, "Unknown prompt pool 'caption'"),
        ({"captioning": "Caption."}, "must be a list of non-empty strings"),
        ({"captioning": ["Caption.", ""]}, "must be a list of non-empty strings"),
        ({"translation": ["Translate into {language}."]}, "may only use"),
    ],
)
def test_a_wrong_prompt_pool_is_rejected_when_the_stage_is_built(pools: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        InstructionPackerStage(prompt_pools=pools)


def test_the_contract_declares_every_key_the_stage_touches() -> None:
    row = {**BULGARIAN, "code_switched_text": "European Union е тук"}  # noqa: RUF001

    contract = assert_agent_ready(
        InstructionPackerStage(prompt_pools=POOLS),
        lambda: AudioTask(data=dict(row)),
        available_keys=row,
        expected_cardinality="1:1",
    )

    assert contract.reads.data_keys == ["audio_filepath"]
    assert not contract.writes.data_keys
    assert [write.writes.data_keys for write in contract.conditional_writes] == [
        ["preference_instructions"],
        ["additional_notes"],
    ]
    assert set(row) <= {*contract.reads.data_keys, *contract.optional_reads.data_keys}
    assert contract.gates.per_row_independent is True
