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

# ruff: noqa: INP001

import pytest

from nemo_curator.stages.audio.text_filtering.code_switch_guard import code_switch_problem, sounds_like


@pytest.mark.parametrize(
    ("transcript", "target", "language"),
    [
        ("това е компютър", "това е computer", "bg"),  # noqa: RUF001
        ("मीटिंग में", "Meeting में", "hi"),
        ("ήταν ίντερνετ εκεί", "ήταν internet εκεί", "el"),
        ("Bol to meeting včera.", "bol to meeting včera", "sk"),
        ("the same text", "the same text", "en"),
    ],
)
def test_respelled_english_words_pass(transcript: str, target: str, language: str) -> None:
    assert code_switch_problem(transcript, target, [], language) == ""


@pytest.mark.parametrize(
    ("transcript", "target", "language"),
    [
        ("Европейския съюз е тук", "European Union е тук", "bg"),  # noqa: RUF001
        ("par cilvēktiesībām šodien", "par human rights šodien", "lv"),
        ("ήταν έλεγχο εκεί", "ήταν check εκεί", "el"),
        ("wir haben fünf Punkte", "wir haben five Punkte", "de"),
    ],
)
def test_translated_native_words_are_reported(transcript: str, target: str, language: str) -> None:
    reason = code_switch_problem(transcript, target, [transcript], language)
    assert "neither heard nor a respelling" in reason or "rewords the transcript" in reason


def test_english_word_heard_by_another_transcript_passes() -> None:
    assert code_switch_problem("ήταν έλεγχο εκεί", "ήταν check εκεί", ["ήταν check εκεί"], "el") == ""


def test_model_commentary_is_reported() -> None:
    target = "The input text contains no English-origin transliterated words.\n\n野茂だから"
    assert code_switch_problem("野茂だから", target, [], "ja") == "model commentary in target"


def test_whole_translation_is_reported() -> None:
    reason = code_switch_problem(
        "それが 自信と やる気の 法則", "That is the law of confidence and motivation", [], "ja"
    )
    assert reason == "target is a translation into Latin script"


def test_unspaced_language_skips_word_test() -> None:
    assert code_switch_problem("チーム日本のお家芸復活へ", "Team Japanのお家芸復活へ", [], "ja") == ""


def test_sounds_like() -> None:
    assert sounds_like("कैबिनेट", "Cabinet")
    assert sounds_like("компютър", "computer")
    assert not sounds_like("пристанище", "harbour")
    assert not sounds_like("会議", "meeting")


@pytest.mark.parametrize(
    ("transcript", "target", "language"),
    [
        ("bol to mítink včera", "bol to meeting včera", "sk"),
        ("Bu çizim yüzeylerine projeksiyon denir.", "Bu çizim yüzeylerine projection denir.", "tr"),
    ],
)
def test_rewording_in_latin_script_is_dropped(transcript: str, target: str, language: str) -> None:
    assert code_switch_problem(transcript, target, (), language)
