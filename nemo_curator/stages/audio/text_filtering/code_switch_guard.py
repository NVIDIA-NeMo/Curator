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


"""Checks that a code-switched transcript only restores English words that were spoken.

A code-switching rewrite puts the English words of a transcript back into Latin script. A language model asked
for it can also return commentary ("The input text contains no English-origin words ..."), a whole translation,
or the translation of single native words ("Европейския съюз" -> "European Union"). Without a model:

* ``code_switch_problem`` reports a target that is not a rendering of the transcript at all (commentary, far
  longer, a whole translation). Such a target cannot be used.
* ``repair_code_switch`` checks the remaining targets word by word and puts every unsupported edit back to the
  transcript's wording. An English word is supported when another transcript of the same audio has it, when it
  sounds like the word it replaces, or when it is an acronym whose letter names the transcript spells.

A target with an unsupported word is repaired, not dropped, so its supported edits are kept.
"""

from __future__ import annotations

import difflib
import re
import unicodedata as ud
from typing import TYPE_CHECKING

from nemo_curator.stages.audio.text_filtering.scriptio_continua import is_scriptio_continua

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
_MIN_WORD_COVER = 0.5
_TRANSLATION = "target is a translation into Latin script"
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
        (r"ew", "yu"),
        (r"igh", "ai"),
        (r"ea", "i"),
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
        return _TRANSLATION
    return ""


def _has_digit(s: str) -> bool:
    return any(c.isdigit() for c in s)


def _unspaced(language: str) -> bool:
    """No word boundaries in this language, so the word-level test cannot run."""
    return is_scriptio_continua(str(language or "").lower().replace("_", "-").split("-")[0])


def _nearby(old_keys: list[str], j: int, n_new: int) -> list[str]:
    """The transcript words that new word ``j`` of ``n_new`` may respell: the ones at about the same position."""
    if n_new <= 1 or len(old_keys) <= 1:
        return old_keys
    centre = round(j * (len(old_keys) - 1) / (n_new - 1))
    return old_keys[max(0, centre - 1) : centre + 2]


def _joined_cover(old_keys: list[str], new_keys: list[str]) -> list[float] | None:
    """Compare the replaced words and the new words read as one string each ("फर्स्ट इयर" / "first year").

    None when the two do not sound alike; otherwise, for each new word, the share of its letters that the
    replaced words account for, so a translated word beside a long respelling still shows.
    """
    r_old = romanize("".join(old_keys)).replace("dzh", "j")
    parts = [(_en_sound(romanize(k)) if k.isascii() else romanize(k)) for k in new_keys]
    r_new = "".join(parts)
    if not r_old or not r_new:
        return None
    matcher = difflib.SequenceMatcher(None, r_old, r_new, autojunk=False)
    if matcher.ratio() < _MIN_SOUND_RATIO:
        return None
    hit = [False] * len(r_new)
    for _, b, size in matcher.get_matching_blocks():
        hit[b : b + size] = [True] * size
    cover, at = [], 0
    for part in parts:
        cover.append(sum(hit[at : at + len(part)]) / len(part) if part else 0.0)
        at += len(part)
    return cover


def _edit_support(  # noqa: PLR0913
    replaces: bool,
    old: list[str],
    new: list[str],
    old_keys: list[str],
    new_keys: list[str],
    heard: set[str],
    latin_language: bool,
) -> list[bool]:
    """For each new word of one edit: may it stay? Every word is checked on its own.

    A number written with digits stays when the replaced words had no digits. In a language not written in Latin
    script an English word stays when another transcript has it, when it is an acronym the replaced words spell,
    or when it sounds like a replaced word near the same position, or the replaced words read together account
    for it. A word too short to compare by sound stays only beside a supported English word of the same edit,
    when no other word of the edit is unsupported.
    """
    number_ok = replaces and not any(_has_digit(k) for k in old_keys)
    cover = None if latin_language or not replaces else _joined_cover(old_keys, new_keys)
    # one transcript word written as several English words ("에플와치" -> "Apple Watch"): compared as a whole
    one_word = replaces and not latin_language and len(old) == 1 and sounds_like(old_keys[0], "".join(new_keys))
    flags: list[bool | None] = []
    for j, (word, key) in enumerate(zip(new, new_keys, strict=True)):
        if not key or key in old_keys:
            flags.append(True)  # punctuation only, or a word the edit kept
        elif _has_digit(key):
            flags.append(number_ok)
        elif latin_language or not key.isascii():
            flags.append(False)  # a reworded word
        elif key in heard or spells_acronym(" ".join(old), word):
            flags.append(True)
        elif len(key) < _MIN_ENGLISH_WORD_LEN:
            flags.append(None)
        elif (
            any(sounds_like(o, key) for o in _nearby(old_keys, j, len(new)) if o)
            or (cover is not None and cover[j] >= _MIN_WORD_COVER)
            or one_word
        ):
            flags.append(True)
        else:
            flags.append(None if len(key) == _MIN_ENGLISH_WORD_LEN else False)  # "the", "two": too short to rule out
    anchored = all(f is not False for f in flags) and any(
        f is True and k.isascii() and len(k) >= _MIN_ENGLISH_WORD_LEN and k not in old_keys and not _has_digit(k)
        for f, k in zip(flags, new_keys, strict=True)
    )
    return [anchored if f is None else f for f in flags]


def repair_code_switch(
    transcript: str, target: str, witnesses: Iterable[str | None] = (), language: str = ""
) -> tuple[str, list[str]]:
    """Return ``target`` with every unsupported edit put back to the transcript's wording, and those edits.

    Supported edits: case / punctuation / spacing; a number written as digits; in a language not written in Latin
    script, an English word that one of ``witnesses`` (the other transcripts of the audio) has, that sounds like
    the word it replaces, or an acronym whose letter names the transcript spells. Each new word needs its own
    support: a number or a good respelling does not carry the words next to it, and one unsupported word puts
    its whole edit back. A reworded native word is put back. In a Latin-script language a foreign word is
    already in Latin letters, so one unsupported edit puts the whole target back to the transcript (no
    half-rewritten sentence). Languages written without spaces are returned unchanged.
    """
    tn = transcript
    if not isinstance(tn, str) or not tn or not isinstance(target, str) or target.strip() == tn.strip():
        return target, []
    if _unspaced(language):
        return target, []
    tw, cw = tn.split(), target.split()
    tk, ck = [_word_key(w) for w in tw], [_word_key(w) for w in cw]
    latin_language = _latin_share(tn) > _LATIN_LANGUAGE_MIN
    heard = set() if latin_language else {_word_key(w) for v in witnesses if isinstance(v, str) for w in v.split()}
    out: list[str] = []
    reverted: list[str] = []
    for op, a0, a1, b0, b1 in difflib.SequenceMatcher(None, tk, ck, autojunk=False).get_opcodes():
        old, new, old_keys, new_keys = tw[a0:a1], cw[b0:b1], tk[a0:a1], ck[b0:b1]
        if op == "equal" or "".join(old_keys) == "".join(new_keys):
            out += new
            continue
        if op == "delete" and not latin_language:
            continue
        if new and all(_edit_support(op == "replace", old, new, old_keys, new_keys, heard, latin_language)):
            out += new
            continue
        out += old
        reverted.append(f"{' '.join(old) or '(nothing)'} -> {' '.join(new) or '(nothing)'}")
    if not reverted:
        return target, []
    fixed = " ".join(out)
    if latin_language or _plain(fixed) == _plain(tn):
        return tn.strip(), reverted
    return fixed, reverted


def _drops_words(tn: str, target: str) -> bool:
    """True when ``target`` leaves out words of the transcript (the repair does not judge dropped words).

    A transcript word the alignment could not pair is still accounted for when the target has the same word or
    one that sounds like it ("компютър computer" -> "computer computer" pairs only one of the two).
    """
    old_keys, new_keys = [_word_key(w) for w in tn.split()], [_word_key(w) for w in target.split()]
    targets = {k for k in new_keys if k}
    for op, a0, a1, _, _ in difflib.SequenceMatcher(None, old_keys, new_keys, autojunk=False).get_opcodes():
        if op != "delete":
            continue
        for old in filter(None, old_keys[a0:a1]):
            if old not in targets and not any(sounds_like(old, new) for new in targets):
                return True
    return False


def code_switch_problem(transcript: str, target: str, witnesses: Iterable[str | None] = (), language: str = "") -> str:
    """Return why ``target`` is not a rendering of ``transcript`` at all ('' when it is).

    Reports model commentary, a target far longer than the transcript, and a whole translation into Latin script.
    A target entirely in Latin script is not a translation when it drops no word of the transcript and every
    one of its words is supported (see ``repair_code_switch``): the whole utterance was English. Single
    unsupported words are not reported here: ``repair_code_switch`` puts them back.
    """
    tn = transcript
    if not isinstance(tn, str) or not tn or not isinstance(target, str) or target.strip() == tn.strip():
        return ""
    problem = _whole_text_problem(tn, target)
    if (
        problem == _TRANSLATION
        and not _unspaced(language)
        and not _has_digit(target)
        and not _drops_words(tn, target)
        and not repair_code_switch(tn, target, witnesses, language)[1]
    ):
        return ""
    return problem
