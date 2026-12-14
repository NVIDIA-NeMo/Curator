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


"""Checks that a code-switched transcript only restores English words that were spoken.

The CodeSwitching LLM stage is asked to put English words back into Latin script. It also returns commentary
("The input text contains no English-origin words ..."), whole translations, and translations of single native
words ("Европейския съюз" -> "European Union"). Without a model:

* ``code_switch_problem`` reports a target that is not a rendering of the transcript at all (commentary, far
  longer, a whole translation). Such a target cannot be used.
* ``repair_code_switch`` checks the remaining targets word by word and puts every unsupported edit back to the
  transcript's wording. An English word is supported when another transcript of the same audio has it, when it
  sounds like the word it replaces, or when it is an acronym whose letter names the transcript spells.

Dropping a target for one unsupported word lost about one good target in three (Gemini check of 924 dropped
targets, December 2026); repairing keeps them.
"""

from __future__ import annotations

import difflib
import re
import unicodedata as ud
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable


_META = re.compile(
    r"\*\*|The input text|Your task|language expert|English-origin|transliterated words|phonetic restoration|"
    r"Therefore, the text|remains unchanged|is returned|no changes|Note:\s|Here is the",
    re.IGNORECASE,
)
_MIN_SOUND_RATIO = 0.6
_MIN_SKELETON_RATIO = 0.66
_MIN_SKELETON_LEN = 2
_EXTRA_LENGTH = 40
_NATIVE_MAX_LATIN = 0.3
_TRANSLATION_MIN_LATIN = 0.98
_MIN_WORDS_FOR_SCRIPT_TEST = 2
_MIN_ENGLISH_WORD_LEN = 3
_SYLLABLE_NAME_LEN = 3
_LATIN_LANGUAGE_MIN = 0.8
_FOLD = str.maketrans(
    {
        "c": "k",
        "q": "k",
        "w": "v",
        "z": "s",
        "y": "i",
        "j": "k",
        "x": "s",
        "f": "p",
        "b": "p",
        "d": "t",
        "g": "k",
        "h": "",
    }
)


# English spelling to sound, applied to Latin-script words before comparing them with a romanized native word
_EN_SOUND = [
    (re.compile(pattern), sound)
    for pattern, sound in (
        (r"tion|sion", "shn"),
        (r"ph", "f"),
        (r"ck", "k"),
        (r"qu", "kv"),
        (r"x", "ks"),
        (r"c(?=[eiy])", "s"),
        (r"g(?=[eiy])", "j"),
        (r"dg", "j"),
    )
]
_LETTER_NAMES = dict(
    zip(
        "abcdefghijklmnopqrstuvwxyz",
        [
            "e",
            "bi",
            "si",
            "di",
            "i",
            "ef",
            "ji",
            "ech",
            "ai",
            "je",
            "ke",
            "el",
            "em",
            "en",
            "o",
            "pi",
            "kyu",
            "ar",
            "es",
            "ti",
            "yu",
            "vi",
            "dablyu",
            "eks",
            "vai",
            "zed",
        ],
        strict=True,
    )
)
_MIN_ACRONYM_LEN = 2
_MAX_ACRONYM_LEN = 6


_CYR = dict(
    zip(
        "абвгдежзийклмнопрстуфхцчшщъыьэюяёіїєґ",
        "a b v g d e zh z i i k l m n o p r s t u f h ts ch sh sht a y - e yu ya yo i i e g".replace("-", "").split(
            " "
        ),
        strict=True,
    )
)
_ALPHABETIC = {"GREEK", "CYRILLIC", "HEBREW", "ARABIC", "ARMENIAN", "GEORGIAN"}
_UNSPACED = {"ja", "zh", "yue", "th", "km", "lo", "my"}  # no word boundaries: the word-level test cannot run
_INDIC = {"DEVANAGARI", "BENGALI", "GURMUKHI", "GUJARATI", "ORIYA", "TAMIL", "TELUGU", "KANNADA", "MALAYALAM"}


def _latin_share(s: str) -> float:
    letters = [c for c in s if c.isalpha()]
    return sum(1 for c in letters if c.isascii()) / len(letters) if letters else 1.0


def romanize(s: str) -> str:
    """Rough romanization from Unicode names; '' when a character has no phonetic reading (CJK ideographs)."""
    out = []
    for c in ud.normalize("NFD", s.lower()):
        if c.isascii():
            out.append(c if c.isalpha() else "")
            continue
        if ud.combining(c) and not c.isalpha():
            continue
        if c in _CYR:
            out.append(_CYR[c])
            continue
        name = ud.name(c, "")
        if "IDEOGRAPH" in name or not name:
            return ""
        if "ANUSVARA" in name or "CANDRABINDU" in name:
            out.append("n")  # nasal: कंटेंट = "content"
            continue
        if "SIGN" in name and "VOWEL" not in name:
            continue
        last = name.split(" ")[-1].lower()
        if name.split(" ")[0] in _INDIC and "LETTER" in name and len(last) > 1 and last.endswith("a"):
            last = last[:-1]  # consonant letters are named with their inherent vowel
        last = re.sub(r"(.)\1", r"\1", last)
        out.append(last[0] if name.split(" ")[0] in _ALPHABETIC or len(last) > _SYLLABLE_NAME_LEN else last)
    return "".join(out)


def _skeleton(s: str) -> str:
    s = s.translate(_FOLD)
    s = re.sub(r"[aeiou]", "", s)
    return re.sub(r"(.)\1+", r"\1", s)


def _en_sound(s: str) -> str:
    for pattern, sound in _EN_SOUND:
        s = pattern.sub(sound, s)
    return s


def spells_acronym(old: str, new: str) -> bool:
    """True when ``new`` is an acronym (ICU) and ``old`` spells its letter names in native script (आई सी यू)."""
    letters = "".join(c for c in new if c.isalpha())
    if not (_MIN_ACRONYM_LEN <= len(letters) <= _MAX_ACRONYM_LEN and letters.isascii() and letters.isupper()):
        return False
    r_old = "" if old.isascii() else romanize(old).replace("dzh", "j")
    if not r_old:
        return False
    names = "".join(_LETTER_NAMES[c] for c in letters.lower())
    sk_old = _skeleton(r_old)
    return difflib.SequenceMatcher(None, r_old, names, autojunk=False).ratio() >= _MIN_SOUND_RATIO or (
        bool(sk_old) and sk_old == _skeleton(names)
    )


def sounds_like(old: str, new: str) -> bool:
    """True when ``new`` (Latin) reads like ``old`` (any script): a respelling, not a translation."""
    r_old, r_new = romanize(old), romanize(new)
    if not r_old or not r_new:
        return False
    r_old = r_old.replace("dzh", "j")
    if new.isascii():
        r_new = _en_sound(r_new)
    if old.isascii():
        r_old = _en_sound(r_old)
    full = difflib.SequenceMatcher(None, r_old, r_new, autojunk=False).ratio()
    sk_old, sk_new = _skeleton(r_old), _skeleton(r_new)
    skel = difflib.SequenceMatcher(None, sk_old, sk_new, autojunk=False).ratio() if sk_old and sk_new else 0.0
    return full >= _MIN_SOUND_RATIO or (
        skel >= _MIN_SKELETON_RATIO and min(len(sk_old), len(sk_new)) >= _MIN_SKELETON_LEN
    )


def _plain(s: str) -> str:
    return "".join(c for c in s.casefold() if c.isalnum())


def _word_key(s: str) -> str:
    """Like _plain but keeps combining marks: Indic vowel signs and the anusvara are part of the word."""
    return "".join(c for c in s.casefold() if c.isalnum() or ud.category(c)[0] == "M")


def _whole_text_problem(tn: str, target: str) -> str:
    if _META.search(target) and not _META.search(tn):
        return "model commentary in target"
    if len(target) > 2 * len(tn) + _EXTRA_LENGTH:
        return "target much longer than the transcript"
    if (
        _latin_share(tn) < _NATIVE_MAX_LATIN
        and _latin_share(target) > _TRANSLATION_MIN_LATIN
        and len(tn.split()) >= _MIN_WORDS_FOR_SCRIPT_TEST
    ):
        return "target is a translation into Latin script"
    return ""


def _has_digit(tokens: list[str]) -> bool:
    return any(c.isdigit() for t in tokens for c in t)


def _base_language(language: str) -> str:
    return str(language or "").lower().replace("_", "-").split("-")[0]


def _english_edit_supported(  # noqa: PLR0913, PLR0917
    replaces: bool,
    old: list[str],
    new: list[str],
    old_keys: list[str],
    new_keys: list[str],
    have: set[str],
    heard: set[str],
) -> bool:
    """One edit in a language not written in Latin script: may the new words stay?"""
    english = [
        w for w in new_keys if len(w) >= _MIN_ENGLISH_WORD_LEN and w.isascii() and not w.isdigit() and w not in have
    ]
    if not english:
        return False  # no new English word: a reworded native word is put back
    english = [w for w in english if w not in heard]
    if not english:
        return True  # another transcript of the audio has every English word
    return replaces and (
        sounds_like("".join(old_keys), "".join(new_keys))
        or spells_acronym(" ".join(old), " ".join(new))
        or (len(english) == 1 and any(sounds_like(o, english[0]) for o in old_keys if o))
    )


def repair_code_switch(
    transcript: str, target: str, witnesses: Iterable[str | None] = (), language: str = ""
) -> tuple[str, list[str]]:
    """Return ``target`` with every unsupported edit put back to the transcript's wording, and those edits.

    Supported edits: case / punctuation / spacing; numbers written as digits; in a language not written in Latin
    script, an English word that one of ``witnesses`` (the other transcripts of the audio) has, that sounds like
    the word it replaces, or an acronym whose letter names the transcript spells. A reworded native word is put
    back. In a Latin-script language a foreign word is already in Latin letters, so one unsupported edit puts
    the whole target back to the transcript (no half-rewritten sentence). Languages written without spaces are
    returned unchanged.
    """
    tn = transcript
    if not isinstance(tn, str) or not tn or not isinstance(target, str) or target.strip() == tn.strip():
        return target, []
    if _base_language(language) in _UNSPACED:
        return target, []
    tw, cw = tn.split(), target.split()
    tk, ck = [_word_key(w) for w in tw], [_word_key(w) for w in cw]
    latin_language = _latin_share(tn) > _LATIN_LANGUAGE_MIN
    have = set(tk)
    heard = set() if latin_language else {_word_key(w) for v in witnesses if isinstance(v, str) for w in v.split()}
    out: list[str] = []
    reverted: list[str] = []
    for op, a0, a1, b0, b1 in difflib.SequenceMatcher(None, tk, ck, autojunk=False).get_opcodes():
        old, new = tw[a0:a1], cw[b0:b1]
        if op == "equal" or "".join(tk[a0:a1]) == "".join(ck[b0:b1]):
            out += new
            continue
        if op == "delete" and not latin_language:
            continue
        if op == "replace" and _has_digit(new) and not _has_digit(old):
            out += new
            continue
        supported = not latin_language and _english_edit_supported(
            op == "replace", old, new, tk[a0:a1], ck[b0:b1], have, heard
        )
        if supported:
            out += new
        else:
            out += old
            reverted.append(f"{' '.join(old) or '(nothing)'} -> {' '.join(new) or '(nothing)'}")
    if not reverted:
        return target, []
    fixed = " ".join(out)
    if latin_language or _plain(fixed) == _plain(tn):
        return tn.strip(), reverted
    return fixed, reverted


def code_switch_problem(transcript: str, target: str, witnesses: Iterable[str | None] = (), language: str = "") -> str:  # noqa: ARG001
    """Return why ``target`` is not a rendering of ``transcript`` at all ('' when it is).

    Reports model commentary, a target far longer than the transcript, and a whole translation into Latin script.
    Single unsupported words are not reported here: ``repair_code_switch`` puts them back. ``witnesses`` and
    ``language`` are accepted for the callers' convenience and are not used.
    """
    tn = transcript
    if not isinstance(tn, str) or not tn or not isinstance(target, str) or target.strip() == tn.strip():
        return ""
    return _whole_text_problem(tn, target)
