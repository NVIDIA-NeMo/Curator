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

import pytest

from nemo_curator.stages.audio.text_filtering.code_switch_guard import (
    code_switch_problem,
    repair_code_switch,
    sounds_like,
    spells_acronym,
)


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
    assert repair_code_switch(transcript, target, [], language) == (target, [])


@pytest.mark.parametrize(
    ("transcript", "target", "language", "repaired"),
    [
        ("Европейския съюз е тук", "European Union е тук", "bg", "Европейския съюз е тук"),  # noqa: RUF001
        ("par cilvēktiesībām šodien", "par human rights šodien", "lv", "par cilvēktiesībām šodien"),
        ("ήταν έλεγχο εκεί", "ήταν check εκεί", "el", "ήταν έλεγχο εκεί"),
        ("wir haben fünf Punkte", "wir haben five Punkte", "de", "wir haben fünf Punkte"),
        # only the unsupported edit is put back: "computer" is a respelling and stays
        ("компютър в Европейския съюз", "computer в European Union", "bg", "computer в Европейския съюз"),
    ],
)
def test_translated_native_words_are_put_back(transcript: str, target: str, language: str, repaired: str) -> None:
    assert code_switch_problem(transcript, target, [transcript], language) == ""
    fixed, reverted = repair_code_switch(transcript, target, [transcript], language)
    assert fixed == repaired
    assert reverted


def test_english_word_heard_by_another_transcript_passes() -> None:
    target = "ήταν check εκεί"
    assert repair_code_switch("ήταν έλεγχο εκεί", target, [target], "el") == (target, [])


@pytest.mark.parametrize(
    ("transcript", "target", "language"),
    [
        ("इंश्योरेंस एजेंसी में", "Insurance agency में", "hi"),
        ("आई सी यू में", "ICU में", "hi"),
        ("in nineteen eighty one", "in 1981", "en"),
        ("यह कंटेंट है", "यह content है", "hi"),
    ],
)
def test_loanwords_acronyms_and_digits_stay(transcript: str, target: str, language: str) -> None:
    assert repair_code_switch(transcript, target, [], language) == (target, [])


def test_latin_script_rewording_puts_the_whole_target_back() -> None:
    transcript = "he paid one point seven million dollars to Mister Smith"
    fixed, reverted = repair_code_switch(transcript, "he paid $1.7 million to Mr. Smith yesterday", [], "en")
    assert fixed == transcript
    assert reverted


def test_spells_acronym() -> None:
    assert spells_acronym("आई सी यू", "ICU")
    assert not spells_acronym("ДДС", "VAT")
    assert not spells_acronym("компютър", "computer")


def test_model_commentary_is_reported() -> None:
    target = "The input text contains no English-origin transliterated words.\n\n野茂だから"
    assert code_switch_problem("野茂だから", target, [], "ja") == "model commentary in target"


def test_whole_translation_is_reported() -> None:
    reason = code_switch_problem(
        "それが 自信と やる気の 法則", "That is the law of confidence and motivation", [], "ja"
    )
    assert reason == "target is a translation into Latin script"


@pytest.mark.parametrize("language", ["ja", "ja-JP"])
def test_unspaced_language_skips_word_test(language: str) -> None:
    target = "Team Japanのお家芸復活へ"
    assert code_switch_problem("チーム日本のお家芸復活へ", target, [], language) == ""
    assert repair_code_switch("チーム日本のお家芸復活へ", target, [], language) == (target, [])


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
def test_rewording_in_latin_script_is_put_back(transcript: str, target: str, language: str) -> None:
    assert repair_code_switch(transcript, target, (), language)[0] == transcript


def test_number_written_as_digits_stays_in_latin_script() -> None:
    assert code_switch_problem("tengo cinco libros", "tengo 5 libros", (), "es") == ""
    assert repair_code_switch("tengo cinco libros", "tengo 5 libros", (), "es") == ("tengo 5 libros", [])


def test_digit_does_not_carry_changed_words() -> None:
    transcript = "wir haben fünf rote Autos"
    fixed, reverted = repair_code_switch(transcript, "wir haben 5 blue cars", (), "de")
    assert fixed == transcript
    assert reverted


def test_respelling_does_not_carry_a_translated_word() -> None:
    transcript = "этот супермаркет рядом"
    fixed, reverted = repair_code_switch(transcript, "этот supermarket nearby", (), "ru")
    assert "nearby" not in fixed
    assert reverted


@pytest.mark.parametrize(
    ("transcript", "target", "witnesses", "language"),
    [
        ("यह ए आई है", "यह AI है", ["यह AI है"], "hi"),  # two-letter word another transcript has
        ("это computer и компютър", "это computer и computer", [], "ru"),
        ("फर्स्ट इयर में", "first year में", [], "hi"),
        ("я читаю нью йорк таймс", "я читаю New York Times", [], "ru"),
    ],
)
def test_supported_english_words_stay(transcript: str, target: str, witnesses: list[str], language: str) -> None:
    assert repair_code_switch(transcript, target, witnesses, language) == (target, [])


def test_fully_english_utterance_is_not_a_translation() -> None:
    assert code_switch_problem("компютър интернет", "computer internet", ["computer internet"], "bg") == ""
    assert code_switch_problem("четири седем осем", "4 7 8", [], "bg") == "target is a translation into Latin script"


def test_shortened_target_is_still_a_translation() -> None:
    reason = code_switch_problem("компютър е много полезен computer", "computer", (), "bg")  # noqa: RUF001
    assert reason == "target is a translation into Latin script"


def test_restored_word_beside_the_same_english_word_is_not_a_dropped_word() -> None:
    target = "computer computer internet server"
    assert code_switch_problem("компютър computer интернет сървър", target, [target], "bg") == ""
