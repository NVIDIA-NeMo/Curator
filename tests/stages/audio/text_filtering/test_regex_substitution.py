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

import json
import re
from pathlib import Path

import pytest
import yaml

from nemo_curator.stages.audio.text_filtering.abbreviation_concat import AbbreviationConcatStage
from nemo_curator.stages.audio.text_filtering.regex_substitution import RegexSubstitutionStage
from nemo_curator.tasks import AudioTask


def _rules(tmp_path: Path, rules: object) -> str:
    path = tmp_path / "rules.yaml"
    path.write_text(yaml.safe_dump(rules, sort_keys=False), encoding="utf-8")
    return str(path)


def test_applies_ordered_rules_and_normalizes_whitespace(tmp_path: Path) -> None:
    stage = RegexSubstitutionStage(
        regex_params_yaml=_rules(
            tmp_path,
            [
                {"pattern": r"\bfoo\b", "repl": "A P I"},
                {"pattern": r"\bA P I\b", "repl": "G P U"},
                {"pattern": r"\bG P U\b", "repl": "GPU"},
            ],
        )
    )
    stage.setup()
    task = AudioTask(data={"pred_text": "  foo   acceleration  "})

    stage.process(task)

    assert task.data["text"] == "GPU acceleration"


def test_preserves_skipped_rows(tmp_path: Path) -> None:
    stage = RegexSubstitutionStage(regex_params_yaml=_rules(tmp_path, []))
    stage.setup()
    task = AudioTask(data={"pred_text": "ignored", "text": "preserved", "_skipme": "read_error"})

    stage.process(task)

    assert task.data["text"] == "preserved"
    assert task.data["_skipme"] == "read_error"


def test_marks_rows_that_clean_to_empty(tmp_path: Path) -> None:
    stage = RegexSubstitutionStage(regex_params_yaml=_rules(tmp_path, [{"pattern": r"\S+", "repl": ""}]))
    stage.setup()
    task = AudioTask(data={"pred_text": "remove me"})

    stage.process(task)

    assert task.data["text"] == ""
    assert task.data["_skipme"] == "Empty after regex cleaning"


@pytest.mark.parametrize("pred_text", ["", "   "])
def test_does_not_mark_rows_already_empty(tmp_path: Path, pred_text: str) -> None:
    stage = RegexSubstitutionStage(regex_params_yaml=_rules(tmp_path, [{"pattern": r"\w+", "repl": ""}]))
    stage.setup()
    task = AudioTask(data={"pred_text": pred_text, "_skipme": ""})

    stage.process(task)

    assert task.data["text"] == ""
    assert task.data["_skipme"] == ""


@pytest.mark.parametrize("rule", [{"pattern": "foo"}, {"repl": "bar"}])
def test_rejects_invalid_rule_shape(tmp_path: Path, rule: dict[str, str]) -> None:
    stage = RegexSubstitutionStage(regex_params_yaml=_rules(tmp_path, [rule]))

    with pytest.raises(ValueError, match="pattern and repl"):
        stage.setup()


def test_honors_rule_count_and_custom_fields(tmp_path: Path) -> None:
    stage = RegexSubstitutionStage(
        regex_params_yaml=_rules(tmp_path, [{"pattern": "bad", "repl": "good", "count": 1}]),
        text_key="transcript",
        output_text_key="normalized",
    )
    stage.setup()
    task = AudioTask(data={"transcript": "bad bad"})

    stage.process(task)

    assert task.data["normalized"] == "good bad"
    assert task.data["transcript"] == "bad bad"


def test_inherited_batch_processing_and_default_stage_chain(tmp_path: Path) -> None:
    regex_stage = RegexSubstitutionStage(regex_params_yaml=_rules(tmp_path, [{"pattern": r"\bum\b", "repl": ""}]))
    regex_stage.setup()
    abbreviation_stage = AbbreviationConcatStage()
    tasks = [
        AudioTask(data={"pred_text": "um A P I on G P U", "source_lang": "en"}),
        AudioTask(data={"pred_text": "N V I D I A", "source_lang": "en"}),
    ]

    normalized = regex_stage.process_batch(tasks)
    results = abbreviation_stage.process_batch(normalized)

    assert [task.data["text"] for task in results] == ["API on GPU", "NVIDIA"]


def test_stage_chain_preserves_contraction_pronoun(tmp_path: Path) -> None:
    regex_stage = RegexSubstitutionStage(regex_params_yaml=_rules(tmp_path, [{"pattern": "\u2019", "repl": "'"}]))
    regex_stage.setup()
    task = AudioTask(data={"pred_text": "A B I’m ready"})  # noqa: RUF001

    regex_stage.process(task)
    AbbreviationConcatStage().process(task)

    assert task.data["text"] == "AB I'm ready"


# Golden outputs of the regex and abbreviation stage chain.
@pytest.mark.parametrize(
    ("rules", "raw", "language", "expected"),
    [
        ([{"pattern": "’", "repl": "'"}], "we’re  A P I", "en", ("we're A P I", "we're API")),  # noqa: RUF001
        (
            [
                {"pattern": r"\bfoo\b", "repl": "A P I"},
                {"pattern": r"\bA P I\b", "repl": "G P U"},
            ],
            "foo",
            "en",
            ("G P U", "GPU"),
        ),
        ([], "  А Б В  ", "ru", ("А Б В", "АБВ")),  # noqa: RUF001
    ],
)
def test_reference_compatible_stage_chain(
    tmp_path: Path,
    rules: list[dict[str, object]],
    raw: str,
    language: str,
    expected: tuple[str, str],
) -> None:
    regex_stage = RegexSubstitutionStage(
        regex_params_yaml=_rules(tmp_path, rules),
        text_key="raw",
        output_text_key="cleaned",
        skip_me_key="skip_reason",
    )
    abbreviation_stage = AbbreviationConcatStage(
        text_key="cleaned",
        output_text_key="normalized",
        skip_me_key="skip_reason",
        source_lang_key="language",
    )
    regex_stage.setup()
    tasks = [AudioTask(data={"raw": raw, "language": language, "skip_reason": ""})]

    cleaned = regex_stage.process_batch(tasks)
    results = abbreviation_stage.process_batch(cleaned)
    expected_cleaned, expected_normalized = expected

    assert results[0].data["raw"] == raw
    assert results[0].data["cleaned"] == expected_cleaned
    assert results[0].data["normalized"] == expected_normalized
    assert results[0].data["skip_reason"] == ""


def test_non_string_input_stabilizes_output_schema(tmp_path: Path) -> None:
    stage = RegexSubstitutionStage(
        regex_params_yaml=_rules(tmp_path, []),
        text_key="raw",
        output_text_key="cleaned",
    )
    stage.setup()
    task = AudioTask(data={"raw": None})

    stage.process(task)

    assert task.data["raw"] is None
    assert task.data["cleaned"] == ""


@pytest.mark.parametrize("document", [None, False, 0, {}, ""])
def test_rejects_falsey_non_list_yaml(tmp_path: Path, document: object) -> None:
    stage = RegexSubstitutionStage(regex_params_yaml=_rules(tmp_path, document))

    with pytest.raises(TypeError, match="must contain a list"):
        stage.setup()


@pytest.mark.parametrize("document", [{"pattern": "foo", "repl": "bar"}, "not a list", 1])
def test_rejects_truthy_non_list_yaml(tmp_path: Path, document: object) -> None:
    stage = RegexSubstitutionStage(regex_params_yaml=_rules(tmp_path, document))

    with pytest.raises(TypeError, match="must contain a list"):
        stage.setup()


def test_rejects_blank_yaml(tmp_path: Path) -> None:
    path = tmp_path / "blank.yaml"
    path.write_text("", encoding="utf-8")
    stage = RegexSubstitutionStage(regex_params_yaml=str(path))

    with pytest.raises(TypeError, match="must contain a list"):
        stage.setup()


def test_rejects_non_mapping_rule(tmp_path: Path) -> None:
    stage = RegexSubstitutionStage(regex_params_yaml=_rules(tmp_path, ["not a rule"]))

    with pytest.raises(TypeError, match="must be a mapping"):
        stage.setup()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("pattern", None),
        ("pattern", 1),
        ("repl", None),
        ("repl", ["replacement"]),
    ],
)
def test_rejects_non_string_pattern_or_repl(tmp_path: Path, field: str, value: object) -> None:
    rule: dict[str, object] = {"pattern": "foo", "repl": "bar"}
    rule[field] = value
    stage = RegexSubstitutionStage(regex_params_yaml=_rules(tmp_path, [rule]))

    with pytest.raises(TypeError, match=rf"{field} must be a string"):
        stage.setup()


@pytest.mark.parametrize("count", [None, "1", 1.0, True])
def test_rejects_non_integer_count(tmp_path: Path, count: object) -> None:
    stage = RegexSubstitutionStage(
        regex_params_yaml=_rules(tmp_path, [{"pattern": "foo", "repl": "bar", "count": count}])
    )

    with pytest.raises(TypeError, match="count must be an integer"):
        stage.setup()


def test_rejects_negative_count(tmp_path: Path) -> None:
    stage = RegexSubstitutionStage(
        regex_params_yaml=_rules(tmp_path, [{"pattern": "foo", "repl": "bar", "count": -1}])
    )

    with pytest.raises(ValueError, match="count must be non-negative"):
        stage.setup()


def test_rejects_invalid_regex(tmp_path: Path) -> None:
    stage = RegexSubstitutionStage(regex_params_yaml=_rules(tmp_path, [{"pattern": "[", "repl": ""}]))

    with pytest.raises(re.error):
        stage.setup()


def test_rejects_malformed_yaml(tmp_path: Path) -> None:
    path = tmp_path / "malformed.yaml"
    path.write_text("- pattern: [\n", encoding="utf-8")
    stage = RegexSubstitutionStage(regex_params_yaml=str(path))

    with pytest.raises(yaml.YAMLError):
        stage.setup()


def test_rejects_invalid_replacement(tmp_path: Path) -> None:
    stage = RegexSubstitutionStage(regex_params_yaml=_rules(tmp_path, [{"pattern": "(foo)", "repl": r"\2"}]))

    with pytest.raises(re.error):
        stage.setup()


@pytest.mark.parametrize(
    "rules",
    [
        [],
        [
            {"pattern": r"\bfoo\b", "repl": "A P I", "count": 1},
            {"pattern": r"\bA P I\b", "repl": "GPU"},
        ],
        [{"pattern": r"\S+", "repl": ""}],
    ],
)
def test_inline_rules_match_file_results(tmp_path: Path, rules: list[dict[str, object]]) -> None:
    file_stage = RegexSubstitutionStage(regex_params_yaml=_rules(tmp_path, rules))
    inline_stage = RegexSubstitutionStage(rules=rules)
    rows = [
        {"pred_text": "  foo   foo  "},
        {"pred_text": "   ", "_skipme": ""},
        {"pred_text": "foo", "text": "preserved", "_skipme": "read_error"},
    ]
    file_stage.setup()
    inline_stage.setup()

    file_results = file_stage.process_batch([AudioTask(data=dict(row)) for row in rows])
    inline_results = inline_stage.process_batch([AudioTask(data=dict(row)) for row in rows])

    assert [task.data for task in inline_results] == [task.data for task in file_results]


@pytest.mark.parametrize(
    ("rules", "error", "message"),
    [
        ({}, TypeError, "must contain a list"),
        (["not a rule"], TypeError, "must be a mapping"),
        ([{"pattern": "foo"}], ValueError, "pattern and repl"),
        ([{"pattern": "foo", "repl": "bar", "count": True}], TypeError, "count must be an integer"),
        ([{"pattern": "[", "repl": ""}], re.error, "unterminated character set"),
    ],
)
def test_rejects_invalid_inline_rules(rules: object, error: type[Exception], message: str) -> None:
    stage = RegexSubstitutionStage(rules=rules)

    with pytest.raises(error, match=message):
        stage.setup()


@pytest.mark.parametrize(
    ("regex_params_yaml", "rules"), [("", None), ("rules.yaml", []), ("rules.yaml", [{"pattern": "x", "repl": ""}])]
)
def test_requires_exactly_one_rules_source(regex_params_yaml: str, rules: list[dict[str, str]] | None) -> None:
    with pytest.raises(ValueError, match="exactly one of regex_params_yaml or rules"):
        RegexSubstitutionStage(regex_params_yaml=regex_params_yaml, rules=rules)


@pytest.mark.parametrize(
    "document",
    [
        {"default": [{"pattern": "a", "repl": "b"}], "indic": [{"pattern": "a", "repl": "c"}]},
        [{"pattern": "a", "repl": "c"}],
    ],
)
def test_rule_set_selects_one_named_list(tmp_path: Path, document: object) -> None:
    path = _rules(tmp_path, document)
    stage = RegexSubstitutionStage(regex_params_yaml=path, rule_set="indic")
    stage.setup()
    task = AudioTask(data={"pred_text": "aa"})

    stage.process(task)

    assert task.data["text"] == "cc"


@pytest.mark.parametrize(
    ("document", "rule_set", "error", "message"),
    [
        ({"default": [{"pattern": "a", "repl": "b"}]}, "", TypeError, "must contain a list"),
        ({"default": [{"pattern": "a", "repl": "b"}]}, "indic", ValueError, r"no rule set 'indic'.*\['default'\]"),
        ("just text", "default", TypeError, "maps names to lists"),
    ],
)
def test_rule_set_errors(
    tmp_path: Path, document: object, rule_set: str, error: type[Exception], message: str
) -> None:
    stage = RegexSubstitutionStage(regex_params_yaml=_rules(tmp_path, document), rule_set=rule_set)

    with pytest.raises(error, match=message):
        stage.setup()


def test_rule_set_needs_a_rules_file() -> None:
    with pytest.raises(ValueError, match="cannot be used with inline rules"):
        RegexSubstitutionStage(rules=[{"pattern": "a", "repl": "b"}], rule_set="default")


def test_text_is_nfc_normalized_before_the_rules() -> None:
    stage = RegexSubstitutionStage(rules=[{"pattern": "\u00e9", "repl": "e"}])
    stage.setup()
    task = AudioTask(data={"pred_text": "cafe\u0301"})

    stage.process(task)

    assert task.data["text"] == "cafe"


def _lang_stage(rules: list[dict[str, object]]) -> RegexSubstitutionStage:
    stage = RegexSubstitutionStage(rules=rules)
    stage.setup()
    return stage


@pytest.mark.parametrize(
    ("language", "expected"),
    [("el", "a; b"), ("el-GR", "a; b"), ("EL", "a; b"), ("en", "a, b"), (None, "a, b"), ("", "a, b")],
)
def test_exclude_langs_skips_listed_languages(language: str | None, expected: str) -> None:
    stage = _lang_stage([{"pattern": ";", "repl": ",", "exclude_langs": ["el"]}])
    data = {"pred_text": "a; b"}
    if language is not None:
        data["source_lang"] = language
    task = AudioTask(data=data)

    stage.process(task)

    assert task.data["text"] == expected


@pytest.mark.parametrize(("language", "expected"), [("el", "a; b"), ("el_GR", "a; b"), ("en", "a? b"), (None, "a? b")])
def test_langs_applies_only_to_listed_languages(language: str | None, expected: str) -> None:
    stage = _lang_stage([{"pattern": r"\?", "repl": ";", "langs": ["el"]}])
    data = {"pred_text": "a? b"}
    if language is not None:
        data["source_lang"] = language
    task = AudioTask(data=data)

    stage.process(task)

    assert task.data["text"] == expected


def test_language_key_is_configurable() -> None:
    stage = RegexSubstitutionStage(rules=[{"pattern": "x", "repl": "y", "langs": ["el"]}], language_key="lang")
    stage.setup()
    task = AudioTask(data={"pred_text": "x", "lang": "el", "source_lang": "en"})

    stage.process(task)

    assert task.data["text"] == "y"


@pytest.mark.parametrize(
    ("rule", "error", "message"),
    [
        (
            {"pattern": "x", "repl": "", "langs": ["el"], "exclude_langs": ["en"]},
            ValueError,
            "both langs and exclude_langs",
        ),
        ({"pattern": "x", "repl": "", "langs": "el"}, TypeError, "langs must be a non-empty list"),
        ({"pattern": "x", "repl": "", "langs": []}, TypeError, "langs must be a non-empty list"),
        ({"pattern": "x", "repl": "", "exclude_langs": [""]}, TypeError, "exclude_langs must be a non-empty list"),
        ({"pattern": "x", "repl": "", "exclude_langs": [1]}, TypeError, "exclude_langs must be a non-empty list"),
    ],
)
def test_rejects_invalid_language_filters(rule: dict[str, object], error: type[Exception], message: str) -> None:
    stage = RegexSubstitutionStage(rules=[rule])
    with pytest.raises(error, match=message):
        stage.setup()


_GRANARY_V2_DIR = Path(__file__).resolve().parents[4] / "tutorials" / "audio" / "granary_v2"


@pytest.mark.parametrize(
    ("text", "language", "expected"),
    [
        # Greek ';' is the question mark: kept, and Latin '?' / U+037E are unified to it.
        ("Πού τα βρήκατε;", "el", "Πού τα βρήκατε;"),
        ("Πού τα βρήκατε?", "el", "Πού τα βρήκατε;"),
        ("Πού τα βρήκατε\u037e", "el", "Πού τα βρήκατε;"),
        ("Ήρθε; Όχι ακόμα.", "el", "Ήρθε; Όχι ακόμα."),
        # Ano teleia (Greek semicolon) becomes a comma.
        ("Ήρθε· μετά έφυγε.", "el", "Ήρθε, μετά έφυγε."),
        ("Ήρθε· μετά έφυγε.", "el", "Ήρθε, μετά έφυγε."),
        # Other languages keep the old behaviour.
        ("first; second", "en", "first, second"),
        ("Where is it?", "en", "Where is it?"),
        ("premier; second", "fr", "premier, second"),
        ("first; second", None, "first, second"),
    ],
)
def test_default_rules_keep_greek_question_mark(text: str, language: str | None, expected: str) -> None:
    stage = _granary_stage("default")
    data = {"pred_text": text}
    if language is not None:
        data["source_lang"] = language
    task = AudioTask(data=data)

    stage.process(task)

    assert task.data["text"] == expected


_GRANARY_REGEX_YAML = _GRANARY_V2_DIR / "asr_pipeline" / "prompts" / "regex.yaml"
_INDIC_REGEX_YAML = _GRANARY_V2_DIR.parent / "granary_v3_indic" / "asr_pipeline" / "prompts" / "regex.yaml"


@pytest.mark.parametrize(
    "text",
    [
        "mình cũng biết mà",  # vi: ũ U+0169
        "nghĩ về chuyện cũ",  # vi: ĩ U+0129 and ũ
        "một bác sĩ giỏi",  # vi: ĩ
        "NOËL",  # fr: Ë U+00CB
        "AOÛT",  # fr: Û U+00DB
        "MAÏS",  # fr: Ï U+00CF
        "όλους τους ανθρώπους",  # el: final sigma ς U+03C2
        "Ίσως Ύστερα Ώρα",  # el: Ί U+038A, Ύ U+038E, Ώ U+038F
        "προϋπόθεση ταΐζω",  # el: ϋ U+03CB, ΐ U+0390
        "ΠΡΟΫΠΟΘΕΣΗ ΤΑΪΖΩ",  # el: Ϋ U+03AB, Ϊ U+03AA
        "naţiune Ţara",  # ro: legacy cedilla ţ U+0163, Ţ U+0162 (no language set)
        "\u0391\u0384 Παγκόσμιος Πόλεμος",  # el: numeral sign/keraia U+0384
        "тя ѝ каза",  # bg: ѝ U+045D
        "Ѝ и ѐ",  # bg: Ѝ U+040D, ѐ U+0450
        "ĳsje",  # nl: ĳ U+0133
        "人々は時々",  # ja: 々 U+3005
        "二〇二四年",  # zh/ja: ideographic number zero U+3007
    ],
)
def test_default_whitelist_preserves_covered_language_letters(text: str) -> None:
    """Letters absent from the whitelist are silently replaced by a space.

    Ĩĩ/Ũũ and the uppercase Ë/Ï/Û were missing, so correct predictions lost them
    mid-word: "cũng" became "c ng" and "NOËL" became "NO L". The same gap hit the
    Greek final sigma ς ("τους" -> "του "), Romanian cedilla ţ, Bulgarian ѝ and the
    CJK iteration mark 々 ("人々" -> "人 "). Every one of these languages is in the
    rule file's declared coverage, so a covered letter must survive intact.
    """
    stage = RegexSubstitutionStage(
        regex_params_yaml=str(_GRANARY_REGEX_YAML),
        rule_set="default",
        text_key="pred_text",
        output_text_key="cleaned_text",
    )
    stage.setup()
    task = AudioTask(data={"pred_text": text})

    stage.process(task)

    assert task.data["cleaned_text"] == text


def _granary_stage(rule_set: str) -> RegexSubstitutionStage:
    path = _GRANARY_REGEX_YAML if rule_set == "default" else _INDIC_REGEX_YAML
    stage = RegexSubstitutionStage(regex_params_yaml=str(path), rule_set=rule_set)
    stage.setup()
    return stage


@pytest.mark.parametrize(
    ("language", "text", "default", "indic"),
    [
        # Only the Indic rules keep Meetei Mayek, sentence marks included.
        ("mni", "ꯃꯅꯤꯄꯨꯔ ꯂꯣꯟ ꯫", "", "ꯃꯅꯤꯄꯨꯔ ꯂꯣꯟ ꯫"),
        # Only the default rules keep Greek's final sigma (ς) and question mark (;).
        ("el", "Πώς είσαι;", "Πώς είσαι;", "Πώ είσαι,"),
        # Both map the danda to a full stop.
        ("hi", "क्या हाल है।", "क्या हाल है.", "क्या हाल है."),
    ],
)
def test_granary_rule_sets_differ_where_expected(language: str, text: str, default: str, indic: str) -> None:
    for rule_set, expected in (("default", default), ("indic", indic)):
        task = AudioTask(data={"pred_text": text, "source_lang": language})

        _granary_stage(rule_set).process(task)

        assert task.data["text"] == expected, rule_set


@pytest.mark.parametrize(
    "text", ["\u0d0e\u0d7b\u0d31\u0d46", "\u0d0e\u0d28\u0d4d\u200d\u0d31\u0d46", "\u0d0e\u0d7b\u0d4d\u0d31\u0d46"]
)
def test_indic_rules_spell_malayalam_nta_one_way(text: str) -> None:
    task = AudioTask(data={"pred_text": text, "source_lang": "ml"})

    _granary_stage("indic").process(task)

    assert task.data["text"] == "\u0d0e\u0d28\u0d4d\u0d31\u0d46"


def test_indic_rules_drop_the_unknown_token_marker() -> None:
    task = AudioTask(data={"pred_text": "क्या हाल है<unk>", "source_lang": "hi"})

    _granary_stage("indic").process(task)

    assert task.data["text"] == "क्या हाल है"


@pytest.mark.parametrize(
    ("language", "text", "expected"),
    [("el", "Πού ήσουν?? Εδώ;; Γιατί;;", "Πού ήσουν; Εδώ; Γιατί;"), ("en", "Where?? Here;;", "Where? Here,")],
)
def test_shipped_rules_collapse_repeated_question_marks(language: str, text: str, expected: str) -> None:
    stage = _granary_stage("default")
    task = AudioTask(data={"pred_text": text, "source_lang": language})

    stage.process(task)

    assert task.data["text"] == expected


@pytest.mark.parametrize(
    ("language", "text", "expected"),
    [
        # ro: legacy cedilla \u0163/\u0162/\u015f/\u015e -> comma-below \u021b/\u021a/\u0219/\u0218
        ("ro", "na\u0163iune \u0162ara a\u015fa \u015etefan", "na\u021biune \u021aara a\u0219a \u0218tefan"),
        ("ro-RO", "na\u0163iune", "na\u021biune"),
        # tr: the cedilla \u015f/\u015e is the correct Turkish letter and must survive
        ("tr", "ya\u015f\u0131yor \u015ei\u015fli", "ya\u015f\u0131yor \u015ei\u015fli"),
    ],
)
def test_shipped_rules_romanian_cedilla_to_comma(language: str, text: str, expected: str) -> None:
    """Romanian \u0219/\u021b are often typed as the legacy cedilla forms, so one corpus mixes both spellings.

    Only Romanian is normalized: Turkish needs the cedilla \u015f.
    """
    stage = _granary_stage("default")
    task = AudioTask(data={"pred_text": text, "source_lang": language})

    stage.process(task)

    assert task.data["text"] == expected


_CJK_FIXTURE = json.loads((Path(__file__).parent / "fixtures/common_regex_cjk.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("language", _CJK_FIXTURE["cjk_languages"])
@pytest.mark.parametrize(
    ("text", "expected"), [(case["text"], case["expected"]) for case in _CJK_FIXTURE["cjk_cases"]]
)
def test_shipped_rules_preserve_native_cjk_punctuation(language: str, text: str, expected: str) -> None:
    stage = _granary_stage("default")
    task = AudioTask(data={"pred_text": text, "source_lang": language, "additional_notes": {"existing": "kept"}})

    stage.process(task)

    assert task.data["text"] == expected
    assert task.data["pred_text"] == text
    assert task.data["additional_notes"] == {"existing": "kept"}
    assert not task.data.get("_skipme")


@pytest.mark.parametrize(
    ("language", "expected"), [(case["language"], case["expected"]) for case in _CJK_FIXTURE["legacy_cases"]]
)
def test_shipped_rules_keep_non_cjk_golden_outputs(language: str | None, expected: str) -> None:
    """Outputs for every other language are frozen from the rules before the CJK-specific cleanup."""
    stage = _granary_stage("default")
    data = {"pred_text": _CJK_FIXTURE["legacy_text"]}
    if language is not None:
        data["source_lang"] = language
    task = AudioTask(data=data)

    stage.process(task)

    assert task.data["text"] == expected
    assert task.data["pred_text"] == _CJK_FIXTURE["legacy_text"]
    assert not task.data.get("_skipme")
