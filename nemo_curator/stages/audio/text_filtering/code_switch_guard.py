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
words ("Европейския съюз" -> "European Union"). ``code_switch_problem`` detects these without a model: an English
word is accepted when another transcript of the same audio has it, or when it sounds like the word it replaces.
"""

from __future__ import annotations

import difflib
import re
import unicodedata as ud
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable


class _Tok:
    """Whitespace tokens with punctuation and symbols stripped from both ends (keeps combining marks, so Indic and
    Hebrew words stay whole); tokens without a letter are dropped."""

    @staticmethod
    def findall(s: str) -> list[str]:
        out = []
        for piece in s.split():
            a, b = 0, len(piece)
            while a < b and ud.category(piece[a])[0] in "PSZC":
                a += 1
            while b > a and ud.category(piece[b - 1])[0] in "PSZC":
                b -= 1
            if any(c.isalpha() for c in piece[a:b]):
                out.append(piece[a:b])
        return out


_TOK = _Tok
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
_LATIN = re.compile(r"[A-Za-z]")
_FOLD = str.maketrans(
    {
        "c": "k",
        "q": "k",
        "w": "v",
        "z": "s",
        "y": "i",
        "j": "i",
        "x": "s",
        "f": "p",
        "b": "p",
        "d": "t",
        "g": "k",
        "h": "",
    }
)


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


def sounds_like(old: str, new: str) -> bool:
    """True when ``new`` (Latin) reads like ``old`` (any script): a respelling, not a translation."""
    r_old, r_new = romanize(old), romanize(new)
    if not r_old or not r_new:
        return False
    full = difflib.SequenceMatcher(None, r_old, r_new, autojunk=False).ratio()
    sk_old, sk_new = _skeleton(r_old), _skeleton(r_new)
    skel = difflib.SequenceMatcher(None, sk_old, sk_new, autojunk=False).ratio() if sk_old and sk_new else 0.0
    return full >= _MIN_SOUND_RATIO or (
        skel >= _MIN_SKELETON_RATIO and min(len(sk_old), len(sk_new)) >= _MIN_SKELETON_LEN
    )


def _plain(s: str) -> str:
    return "".join(c for c in s.casefold() if c.isalnum())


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
    if _latin_share(tn) > _LATIN_LANGUAGE_MIN and _plain(tn) != _plain(target):
        # a foreign word in a Latin-script language is already in Latin letters: any other wording is a rewrite
        return "Latin-script language: target rewords the transcript"
    return ""


def _unsupported_english(tn: str, target: str, witnesses: list[str | None]) -> list[str]:
    """Replacements that bring in English words which were neither heard nor are a respelling."""
    tw, cw = _TOK.findall(tn), _TOK.findall(target)
    tl, cl = [w.lower() for w in tw], [w.lower() for w in cw]
    have = set(tl)
    heard: set[str] | None = None
    bad = []
    for op, a0, a1, b0, b1 in difflib.SequenceMatcher(None, tl, cl, autojunk=False).get_opcodes():
        if op in ("equal", "delete"):
            continue
        new = [w for w in cl[b0:b1] if len(w) >= _MIN_ENGLISH_WORD_LEN and w.isascii() and w not in have]
        if not new:
            continue
        if heard is None:
            heard = {w.lower() for v in witnesses if isinstance(v, str) for w in _TOK.findall(v)}
        new = [w for w in new if w not in heard]
        if not new:
            continue
        if op == "replace" and (
            sounds_like("".join(tl[a0:a1]), "".join(cl[b0:b1]))
            or (len(new) == 1 and any(sounds_like(o, new[0]) for o in tl[a0:a1]))
        ):
            continue
        bad.append(f"{' '.join(tw[a0:a1]) or '(nothing)'} -> {' '.join(cw[b0:b1])}")
    return bad


def code_switch_problem(transcript: str, target: str, witnesses: Iterable[str | None] = (), language: str = "") -> str:
    """Return why ``target`` is not a valid code-switched rendering of ``transcript`` ('' when it is).

    ``witnesses`` are the other transcripts of the same audio (ASR hypotheses, the human label): an English word
    that one of them contains was heard and is accepted. Languages written without spaces only get the
    whole-text checks.
    """
    tn = transcript
    if not isinstance(tn, str) or not tn or not isinstance(target, str) or target.strip() == tn.strip():
        return ""
    reason = _whole_text_problem(tn, target)
    if reason or str(language or "").lower().replace("_", "-").split("-")[0] in _UNSPACED:
        return reason
    bad = _unsupported_english(tn, target, list(witnesses))
    if bad:
        return "English words that are neither heard nor a respelling: " + "; ".join(bad[:4])
    return ""
