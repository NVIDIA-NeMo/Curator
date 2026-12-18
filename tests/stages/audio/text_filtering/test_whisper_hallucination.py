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

from pathlib import Path

import pytest
from omegaconf import OmegaConf

from nemo_curator.config.run import create_pipeline_from_yaml
from nemo_curator.pipeline import Pipeline
from nemo_curator.stages.audio.text_filtering.whisper_hallucination import WhisperHallucinationStage
from nemo_curator.tasks import AudioTask

_TEXT_KEY = "pred_text"
_SKIP_KEY = "_skipme"
_REPO_ROOT = Path(__file__).resolve().parents[4]
_EXAMPLE_DIR = _REPO_ROOT / "tutorials" / "audio" / "whisper_hallucination"
_JA_LONG = "なんかおばあちゃんのレシピみたいなあのどんな思い出とか食べ物とかでどんな思い出とかあったりしますか"


def _make_stage(tmp_path: Path, phrases: list[str], **kwargs) -> WhisperHallucinationStage:
    phrase_file = tmp_path / "phrases.txt"
    phrase_file.write_text("\n".join(phrases), encoding="utf-8")
    stage = WhisperHallucinationStage(common_hall_file=str(phrase_file), **kwargs)
    stage.setup()
    return stage


@pytest.mark.parametrize(
    ("text", "duration", "expected_reason"),
    [
        ("yes yes yes yes yes yes", 5.0, "repeated_ngrams"),
        (f"the {'a' * 30} here", 5.0, "long_word"),
        ("cat verylongwordindeed", 5.0, "long_word"),
        ("the quick brown fox jumps over the lazy dog", 0.1, "high_char_rate"),
    ],
)
def test_detector_flags_and_reports_reason(tmp_path: Path, text: str, duration: float, expected_reason: str) -> None:
    stage = _make_stage(tmp_path, [])
    result = stage.process(AudioTask(data={_TEXT_KEY: text, _SKIP_KEY: "", "duration": duration}))

    assert result.data[_SKIP_KEY] == "Hallucination:WhisperHallucination"
    assert expected_reason in result.data["additional_notes"]["WhisperHallucination"]


@pytest.mark.parametrize(("duration", "flagged"), [(0.45, False), (0.3, True)])
def test_character_rate_does_not_count_combining_marks(tmp_path: Path, duration: float, flagged: bool) -> None:
    # 23 code points, 13 without the vowel signs and viramas: 51 code points but 29 characters per second at 0.45 s.
    stage = _make_stage(tmp_path, [])

    result = stage.process(AudioTask(data={_TEXT_KEY: "मेरे दोस्त कल दिल्ली जाएंगे", _SKIP_KEY: "", "duration": duration}))

    assert bool(result.data[_SKIP_KEY]) is flagged


def test_clean_text_passes(tmp_path: Path) -> None:
    stage = _make_stage(tmp_path, [])
    result = stage.process(AudioTask(data={_TEXT_KEY: "the cat sat on the mat today", _SKIP_KEY: ""}))

    assert result.data[_SKIP_KEY] == ""
    assert result.data["additional_notes"]["WhisperHallucination"] == "passed"


@pytest.mark.parametrize(
    ("text", "expected_flag"),
    [
        ("the cat sat on the mat today", ""),
        ("yes yes yes yes yes yes", "Hallucination:WhisperHallucination"),
    ],
)
def test_batch_accepts_missing_skip_flag(tmp_path: Path, text: str, expected_flag: str) -> None:
    stage = _make_stage(tmp_path, [])
    task = AudioTask(data={_TEXT_KEY: text, "duration": 5.0})

    result = stage.process_batch([task])[0]

    assert result.data[_SKIP_KEY] == expected_flag


@pytest.mark.parametrize(
    "text",
    ["Thank you", "Thank you.", "Merci,", "Thank-you", "Thank you for your time today.", "Thank-you for watching"],
)
def test_phrase_matching_covers_expected_exact_and_prefix_behavior(tmp_path: Path, text: str) -> None:
    stage = _make_stage(tmp_path, ["Thank you", "Merci"])
    result = stage.process(AudioTask(data={_TEXT_KEY: text, _SKIP_KEY: ""}))

    assert result.data[_SKIP_KEY] == "Hallucination:WhisperHallucination"
    assert result.data["additional_notes"]["WhisperHallucination"] == "hallucination (phrase_match)"


@pytest.mark.parametrize("text", ["thank you", "THANK YOU"])
def test_phrase_matching_remains_case_sensitive(tmp_path: Path, text: str) -> None:
    stage = _make_stage(tmp_path, ["Thank you", "Merci"])
    result = stage.process(AudioTask(data={_TEXT_KEY: text, _SKIP_KEY: "", "duration": 5.0}))

    assert result.data[_SKIP_KEY] == ""
    assert result.data["additional_notes"]["WhisperHallucination"] == "passed"


@pytest.mark.parametrize(
    ("phrase", "text"),
    [
        ("Fifty-four", "Fifty-four"),
        ("Sì, è vero", "Sì, è vero"),
        ("Това е първият въпрос.", "Това е първият въпрос."),  # noqa: RUF001
        ("¿Y qué tal?", "¿Y qué tal?"),
    ],
)
def test_punctuated_corpus_phrases_remain_reachable(tmp_path: Path, phrase: str, text: str) -> None:
    stage = _make_stage(tmp_path, [phrase])
    result = stage.process(AudioTask(data={_TEXT_KEY: text, _SKIP_KEY: ""}))

    assert result.data[_SKIP_KEY] == "Hallucination:WhisperHallucination"
    assert result.data["additional_notes"]["WhisperHallucination"] == "hallucination (phrase_match)"


@pytest.mark.parametrize("text", ["Fifty four dollars", "Fiftyfour dollars"])
def test_hyphen_normalization_does_not_broaden_prefix_matches(tmp_path: Path, text: str) -> None:
    stage = _make_stage(tmp_path, ["Fifty-four"])
    result = stage.process(AudioTask(data={_TEXT_KEY: text, _SKIP_KEY: "", "duration": 5.0}))

    assert result.data[_SKIP_KEY] == ""
    assert result.data["additional_notes"]["WhisperHallucination"] == "passed"


def test_setup_normalizes_supported_corpus_punctuation(tmp_path: Path) -> None:
    stage = _make_stage(tmp_path, ["Thank you!", "MERCI,", "Fifty-four"])
    assert stage._phrases == {"Thank you", "MERCI", "Fifty-four"}


@pytest.mark.parametrize(
    ("text", "loose_flagged", "strict_flagged"),
    [
        ("Merci.", True, True),
        ("Sì, è vero", True, True),
        ("Merci,", True, False),
        ("Thank-you", True, False),
        ("Thank you", True, False),
    ],
)
def test_loose_phrase_match_controls_commas_hyphens_and_corpus_punctuation(
    tmp_path: Path, text: str, loose_flagged: bool, strict_flagged: bool
) -> None:
    for loose, expected in ((True, loose_flagged), (False, strict_flagged)):
        stage = _make_stage(tmp_path, ["Merci", "Sì, è vero", "Thank you!"], loose_phrase_match=loose)
        result = stage.process(AudioTask(data={_TEXT_KEY: text, _SKIP_KEY: "", "duration": 5.0}))
        assert (result.data[_SKIP_KEY] == "Hallucination:WhisperHallucination") is expected, loose


@pytest.mark.parametrize("text", ["", None])
def test_empty_or_non_string_text_is_skipped(tmp_path: Path, text: str | None) -> None:
    stage = _make_stage(tmp_path, [])
    result = stage.process(AudioTask(data={_TEXT_KEY: text, _SKIP_KEY: ""}))

    assert result.data[_SKIP_KEY] == ""
    assert result.data["additional_notes"]["WhisperHallucination"] == "skipped (empty text)"


def test_preserves_existing_skip_reason_when_overwrite_is_disabled(tmp_path: Path) -> None:
    stage = _make_stage(tmp_path, [])
    result = stage.process(AudioTask(data={_TEXT_KEY: "yes yes yes yes yes yes", _SKIP_KEY: "Wrong language"}))

    assert result.data[_SKIP_KEY] == "Wrong language"
    assert result.data["additional_notes"]["WhisperHallucination"] == "skipped (flagged)"


@pytest.mark.parametrize(
    ("language", "word_length", "kwargs", "expected_flagged"),
    [
        ("fi", 34, {}, False),
        ("fi", 36, {}, True),
        ("fi", 26, {"agglutinative_long_word_threshold": 25}, True),
        ("en", 26, {"long_word_threshold": 25}, True),
    ],
)
def test_language_appropriate_absolute_long_word_threshold_is_configurable(
    tmp_path: Path, language: str, word_length: int, kwargs: dict[str, int], expected_flagged: bool
) -> None:
    stage = _make_stage(tmp_path, [], **kwargs)
    text = f"the {'a' * word_length} here"
    result = stage.process(AudioTask(data={_TEXT_KEY: text, _SKIP_KEY: "", "language": language}))

    assert bool(result.data[_SKIP_KEY]) is expected_flagged


@pytest.mark.parametrize(
    ("language", "word_length", "expected_flagged"),
    [("ml", 30, False), ("ml", 36, True), ("sa", 45, False), ("sa", 51, True), ("hi", 30, True)],
)
def test_per_language_long_word_threshold_overrides_the_default(
    tmp_path: Path, language: str, word_length: int, expected_flagged: bool
) -> None:
    stage = _make_stage(tmp_path, [], long_word_threshold_by_lang={"ml": 35, "sa": 50})
    word = "a" * word_length
    result = stage.process(AudioTask(data={_TEXT_KEY: f"{word} {word}", _SKIP_KEY: "", "language": language}))

    assert bool(result.data[_SKIP_KEY]) is expected_flagged


def test_long_word_length_ignores_combining_marks(tmp_path: Path) -> None:
    stage = _make_stage(tmp_path, [])
    word = "கேட்டுக்கொள்ளப்பட்டுள்ளது"  # 25 code points, 14 letters
    result = stage.process(AudioTask(data={_TEXT_KEY: f"{word} {word}", _SKIP_KEY: "", "language": "ta"}))

    assert result.data[_SKIP_KEY] == ""


def test_agglutinative_language_skips_relative_long_word_check(tmp_path: Path) -> None:
    stage = _make_stage(tmp_path, [])
    result = stage.process(AudioTask(data={_TEXT_KEY: "a természetvédelmi cat", _SKIP_KEY: "", "language": "hu"}))
    assert result.data[_SKIP_KEY] == ""


def test_long_japanese_utterance_does_not_trigger_word_checks(tmp_path: Path) -> None:
    stage = _make_stage(tmp_path, [])
    result = stage.process(AudioTask(data={_TEXT_KEY: _JA_LONG, _SKIP_KEY: "", "language": "ja"}))

    assert result.data[_SKIP_KEY] == ""
    assert result.data["additional_notes"]["WhisperHallucination"] == "passed"


@pytest.mark.parametrize("language", ["ja", "zh", "th", "zh-CN", "yue", "Japanese"])
def test_no_space_languages_skip_word_checks(tmp_path: Path, language: str) -> None:
    stage = _make_stage(tmp_path, [])
    result = stage.process(AudioTask(data={_TEXT_KEY: "字" * 60, _SKIP_KEY: "", "language": language}))

    assert result.data[_SKIP_KEY] == ""


def test_no_space_language_skips_repeated_word_check(tmp_path: Path) -> None:
    stage = _make_stage(tmp_path, [])
    result = stage.process(
        AudioTask(data={_TEXT_KEY: "字 字 字 字 字 字", _SKIP_KEY: "", "language": "ja", "duration": 20.0})
    )

    assert result.data[_SKIP_KEY] == ""


def test_identical_long_text_still_uses_word_checks_for_english(tmp_path: Path) -> None:
    stage = _make_stage(tmp_path, [])
    result = stage.process(AudioTask(data={_TEXT_KEY: _JA_LONG, _SKIP_KEY: "", "language": "en"}))

    assert result.data[_SKIP_KEY] == "Hallucination:WhisperHallucination"
    assert "long_word" in result.data["additional_notes"]["WhisperHallucination"]


def test_no_space_language_still_triggers_phrase_match(tmp_path: Path) -> None:
    phrase = "ご視聴ありがとうございました"
    stage = _make_stage(tmp_path, [phrase])
    result = stage.process(AudioTask(data={_TEXT_KEY: phrase, _SKIP_KEY: "", "language": "ja"}))

    assert result.data[_SKIP_KEY] == "Hallucination:WhisperHallucination"
    assert result.data["additional_notes"]["WhisperHallucination"] == "hallucination (phrase_match)"


def test_no_space_language_still_triggers_high_character_rate(tmp_path: Path) -> None:
    stage = _make_stage(tmp_path, [], max_char_rate=40.0)
    result = stage.process(AudioTask(data={_TEXT_KEY: "字" * 100, _SKIP_KEY: "", "language": "ja", "duration": 1.0}))

    assert result.data[_SKIP_KEY] == "Hallucination:WhisperHallucination"
    assert result.data["additional_notes"]["WhisperHallucination"] == "hallucination (high_char_rate)"


def test_missing_duration_disables_character_rate_check(tmp_path: Path) -> None:
    stage = _make_stage(tmp_path, [])
    result = stage.process(AudioTask(data={_TEXT_KEY: "the quick brown fox jumps", _SKIP_KEY: ""}))
    assert result.data[_SKIP_KEY] == ""


def test_overwrite_recovers_owned_hallucination_flag(tmp_path: Path) -> None:
    stage = _make_stage(tmp_path, [], overwrite=True, recovery_value="RECOVERED_BY_QWEN")
    task = AudioTask(
        data={
            _TEXT_KEY: "the cat sat on the mat today",
            _SKIP_KEY: "Hallucination:First",
            "additional_notes": {"Earlier": "keep"},
        }
    )
    result = stage.process(task)

    assert result.data[_SKIP_KEY] == ""
    assert result.data["additional_notes"] == {
        "Earlier": "keep",
        "WhisperHallucination": "recovered_by_qwen",
    }


def test_overwrite_keeps_flagging_owned_hallucination(tmp_path: Path) -> None:
    stage = _make_stage(tmp_path, [], overwrite=True)
    result = stage.process(AudioTask(data={_TEXT_KEY: "yes yes yes yes yes yes", _SKIP_KEY: "Hallucination:First"}))

    assert result.data[_SKIP_KEY] == "Hallucination:WhisperHallucination"


@pytest.mark.parametrize("text", ["the cat sat on the mat today", "yes yes yes yes yes yes"])
def test_overwrite_never_replaces_a_foreign_flag(tmp_path: Path, text: str) -> None:
    stage = _make_stage(tmp_path, [], overwrite=True)
    result = stage.process(AudioTask(data={_TEXT_KEY: text, _SKIP_KEY: "Wrong language"}))

    assert result.data[_SKIP_KEY] == "Wrong language"


def test_prefix_minimum_and_counters_match_reference_contract(tmp_path: Path) -> None:
    stage = _make_stage(tmp_path, ["Thank you"], _PREFIX_MATCH_MIN_LEN=20)
    result = stage.process(AudioTask(data={_TEXT_KEY: "Thank you for watching", _SKIP_KEY: ""}))

    assert result.data[_SKIP_KEY] == ""
    assert stage._n_processed == 1
    assert stage._n_flagged == 0


def test_missing_required_text_key_raises(tmp_path: Path) -> None:
    stage = _make_stage(tmp_path, [])
    with pytest.raises(KeyError, match=_TEXT_KEY):
        stage.process(AudioTask(data={_SKIP_KEY: ""}))


def test_stage_declares_its_io_contract(tmp_path: Path) -> None:
    stage = _make_stage(tmp_path, [])
    assert stage.inputs() == ([], [_TEXT_KEY, "duration"])
    assert stage.outputs() == ([], [_SKIP_KEY, "additional_notes"])


@pytest.mark.parametrize(
    ("text", "flagged"),
    [
        ("Terima kasih telah menonton!", True),
        ("Terima kasih kerana menonton!", True),
        ("Terima kasih sudah menonton dan sampai jumpa", True),
        ("Salamat sa panonood!", True),
        ("Terima kasih banyak atas bantuannya.", False),
    ],
)
def test_shipped_phrases_flag_malay_indonesian_and_tagalog_outros(text: str, flagged: bool) -> None:
    stage = WhisperHallucinationStage(common_hall_file=str(_EXAMPLE_DIR / "phrases.txt"))
    stage.setup()

    result = stage.process(AudioTask(data={_TEXT_KEY: text, _SKIP_KEY: "", "duration": 5.0}))

    assert bool(result.data[_SKIP_KEY]) is flagged


def test_example_yaml_exposes_supported_filter_controls(tmp_path: Path) -> None:
    cfg = OmegaConf.load(_EXAMPLE_DIR / "pipeline.yaml")
    cfg.manifest_path = str(tmp_path / "asr_manifest.jsonl")
    cfg.output_path = str(tmp_path / "filtered_manifest.jsonl")

    pipeline = create_pipeline_from_yaml(cfg, log_config=False)

    assert isinstance(pipeline, Pipeline)
    stage = pipeline.stages[1]
    assert isinstance(stage, WhisperHallucinationStage)
    assert stage.common_hall_file == "tutorials/audio/whisper_hallucination/phrases.txt"
    assert stage.unique_words_threshold == 0.4
    assert stage.long_word_threshold == 25
    assert stage.agglutinative_long_word_threshold == 35
    assert stage.long_word_rel_threshold == 3.0
    assert stage.max_char_rate == 40.0
    assert stage.overwrite is False
    assert stage.recovery_value == ""
