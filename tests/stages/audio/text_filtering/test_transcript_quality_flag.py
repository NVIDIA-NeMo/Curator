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

from typing import Any

import pytest

from nemo_curator.stages.audio._agent._conformance import assert_agent_ready
from nemo_curator.stages.audio.text_filtering import TranscriptQualityFlagStage
from nemo_curator.tasks import AudioTask


def _row(**changes: Any) -> dict[str, Any]:  # noqa: ANN401
    """An unflagged two-second English row whose two model transcripts agree."""
    row = {
        "primary_model_prediction": "Hello, world.",
        "fallback_model_prediction": "hello world",
        "tn_raw": "Hello, world.",
        "duration": 2.0,
        "source_lang": "en",
        "_skipme": "",
    }
    row.update(changes)
    return row


def _flag(stage: TranscriptQualityFlagStage | None = None, **changes: Any) -> dict[str, Any]:  # noqa: ANN401
    return (stage or TranscriptQualityFlagStage()).process(AudioTask(data=_row(**changes))).data


def test_transcripts_that_differ_only_in_case_and_punctuation_are_high_quality() -> None:
    data = _flag()

    assert (data["wer_for_filtration"], data["high_quality"]) == (0.0, True)
    assert data["_skipme"] == ""
    assert "additional_notes" not in data


@pytest.mark.parametrize(("max_wer_pct", "high_quality"), [(1.0, False), (25.0, True)])
def test_the_error_rate_is_a_percentage_compared_with_the_threshold(max_wer_pct: float, high_quality: bool) -> None:
    data = _flag(
        TranscriptQualityFlagStage(max_wer_pct=max_wer_pct),
        primary_model_prediction="we went to market",
        fallback_model_prediction="we went to marked",
    )

    assert (data["wer_for_filtration"], data["high_quality"]) == (25.0, high_quality)
    assert data["_skipme"] == ""


def test_a_row_flagged_earlier_keeps_its_flag_and_loses_an_earlier_result() -> None:
    row = _row(_skipme="Wrong language:LanguageID", wer_for_filtration=0.0, high_quality=True)

    data = _flag(**row)

    assert data == {**row, "wer_for_filtration": None, "high_quality": False}


@pytest.mark.parametrize(
    ("text", "duration", "reason", "note"),
    [
        ("a b", 10.0, "Low character rate", "low character rate (0.30 chars/s)"),
        ("ab " * 21, 2.0, "High character rate", "high character rate (31.00 chars/s)"),
        ("Five percent of the people agreed", 4.0, "Hallucination", "hallucination (starts with 'five percent')"),
        ("we met 3 times", 2.0, "Digits in text", "digits in text (tn_raw)"),
    ],
)
def test_an_implausible_normalized_transcript_flags_the_row(
    text: str, duration: float, reason: str, note: str
) -> None:
    data = _flag(tn_raw=text, duration=duration)

    assert data["_skipme"] == f"{reason}:TranscriptQualityFlag"
    assert data["additional_notes"] == {"TranscriptQualityFlag": note}
    # The two model transcripts agree, but a row flagged here gets no error rate.
    assert (data["wer_for_filtration"], data["high_quality"]) == (None, False)


def test_a_language_without_spaces_uses_character_error_rate_and_its_own_minimum_rate() -> None:
    # 7 characters in 3 s is below 4 chars/s, and as words the spaced reference would differ entirely.
    data = _flag(
        source_lang="ja",
        tn_raw="こんにちは世界",
        duration=3.0,
        primary_model_prediction="こんにちは 世界",
        fallback_model_prediction="こんにちは世界。",
    )

    assert data["_skipme"] == ""
    assert (data["wer_for_filtration"], data["high_quality"]) == (0.0, True)


def test_human_label_keys_compare_the_human_transcript_with_the_primary_model() -> None:
    stage = TranscriptQualityFlagStage(
        reference_text_key="granary_v1_prediction", hypothesis_text_key="primary_model_prediction"
    )

    data = _flag(stage, granary_v1_prediction="hello world", fallback_model_prediction="something else entirely")

    assert (data["wer_for_filtration"], data["high_quality"]) == (0.0, True)


@pytest.mark.parametrize(
    ("reference", "hypothesis", "error_rate"),
    [
        (None, "hello world", None),
        ("  ", "hello world", None),
        ("hello world", None, None),
        ("hello world", "", 100.0),
    ],
)
def test_a_missing_transcript_gives_no_error_rate_and_an_empty_hypothesis_a_full_one(
    reference: str | None, hypothesis: str | None, error_rate: float | None
) -> None:
    data = _flag(primary_model_prediction=reference, fallback_model_prediction=hypothesis)

    assert (data["wer_for_filtration"], data["high_quality"]) == (error_rate, False)
    assert data["_skipme"] == ""


def test_the_stage_is_agent_ready_and_fails_validation_without_a_key_it_compares() -> None:
    stage = TranscriptQualityFlagStage()

    contract = assert_agent_ready(
        stage, lambda: AudioTask(data=_row()), available_keys=_row(), expected_cardinality="1:1"
    )

    assert contract.writes.data_keys == ["wer_for_filtration", "high_quality"]
    assert contract.gates.per_row_independent is True
    row = _row()
    del row["fallback_model_prediction"]
    assert not stage.validate_input(AudioTask(data=row))
