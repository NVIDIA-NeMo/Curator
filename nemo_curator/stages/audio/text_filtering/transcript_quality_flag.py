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

"""Flag rows whose two transcripts of the same audio agree closely."""

import re
from dataclasses import dataclass, field
from typing import Any, ClassVar

from nemo_curator.stages.audio._agent._agent_ready import (
    AgentReady,
    ConditionalWrite,
    Gates,
    IOSpec,
    Role,
    StageContract,
)
from nemo_curator.stages.audio.text_filtering.scriptio_continua import is_scriptio_continua
from nemo_curator.stages.audio.text_filtering.select_best_prediction import _normalize_for_error_rate
from nemo_curator.stages.audio.text_filtering.text_metrics import (
    character_error_rate_percent,
    word_error_rate_percent,
)
from nemo_curator.stages.audio.utils import set_note
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.tasks import AudioTask

_ASCII_DIGIT = re.compile(r"[0-9]")


@dataclass
class TranscriptQualityFlagStage(AgentReady, ProcessingStage[AudioTask, AudioTask]):
    """Flag each row as high quality when two transcripts of its audio agree within an error-rate threshold.

    The stage runs after the text operations and never drops a row. Per row, in this order:

    1. A row whose ``skip_me_key`` is already set is not checked: its error rate is ``None`` and its flag ``False``.
    2. The normalized transcript at ``text_key`` must be plausible. The row is flagged (``skip_me_key`` becomes
       ``"<reason>:<name>"`` and ``notes_key`` gets the detail under ``name``) when its character rate is below
       the minimum or above ``max_char_rate``, when it starts with one of ``hallucination_prefixes``, or when it
       still holds an ASCII digit. A row flagged here also gets error rate ``None`` and flag ``False``.
    3. The error rate of ``hypothesis_text_key`` against ``reference_text_key`` goes to ``wer_key``, and
       ``high_quality_key`` is whether that rate is at most ``max_wer_pct``.

    The two label modes differ only in the keys compared. Pseudo-label (the defaults): the primary model's
    transcript is the reference and the second model's transcript the hypothesis. Human-label: set
    ``reference_text_key`` to the human transcript and ``hypothesis_text_key`` to the primary model's transcript.
    Never compare the human transcript with a selected transcript that can be a copy of it: such a row scores 0.

    ``wer_key`` is a percentage (``1.0`` is 1 %, not a fraction) rounded to two decimals and not capped at 100.
    Both texts are lowercased and stripped of punctuation, symbols and format characters first; numbers,
    spelling variants and contractions are not normalized, so they count as errors. It is the word error rate
    over whitespace tokens, or the character error rate without whitespace when ``language_key`` names a
    language written without spaces between words. It is ``None`` when the row is flagged, the reference is
    missing or blank, or the hypothesis is missing. ``high_quality_key`` is a bool derived from this row alone
    and is ``False`` whenever ``wer_key`` is ``None``.

    ``high_quality_key`` means that two transcripts agree, not that either is correct: two models that make the
    same mistake agree as well. Every row is held to the same threshold. An allowance that depends on other rows,
    such as judging the rows that inverse text normalization rewrote against the mean error rate of their
    dataset, is not applied, because this stage sees one row at a time; ``wer_key`` and the notes stay on the row
    for such a pass over the written manifest.

    Args:
        reference_text_key: Transcript the error rate is measured against. Defaults to "primary_model_prediction".
        hypothesis_text_key: Transcript compared with the reference. Defaults to "fallback_model_prediction".
        text_key: Normalized transcript the plausibility checks read, with numbers spelled out. Defaults to
            "tn_raw".
        duration_key: Clip duration in seconds, for the character rate. Defaults to "duration".
        language_key: Language code that selects the character error rate and a per-language minimum character
            rate. Defaults to "source_lang".
        wer_key: Output error rate in percent, or ``None``. Defaults to "wer_for_filtration".
        high_quality_key: Output bool flag. Defaults to "high_quality".
        max_wer_pct: Highest error rate, in percent, that still counts as high quality. Defaults to 1.0.
        min_char_rate: Lowest plausible rate of ``text_key`` in characters per second, spaces included.
            Defaults to 4.0.
        min_char_rate_by_language: Minimum character rate for the lowercase language codes listed, in place of
            ``min_char_rate``. Defaults to 1.5 for zh, ja, ko and yue, whose characters each carry a syllable
            or more.
        max_char_rate: Highest plausible rate in characters per second, spaces included. Defaults to 30.0.
        hallucination_prefixes: A transcript that starts with one of these phrases, ignoring case, is flagged.
            Defaults to ["five percent"].
        skip_me_key: Flag that other stages set and this stage sets on an implausible transcript. Defaults to
            "_skipme".
        notes_key: Mapping of per-stage notes. Defaults to "additional_notes".
    """

    reference_text_key: str = "primary_model_prediction"
    hypothesis_text_key: str = "fallback_model_prediction"
    text_key: str = "tn_raw"
    duration_key: str = "duration"
    language_key: str = "source_lang"
    wer_key: str = "wer_for_filtration"
    high_quality_key: str = "high_quality"
    max_wer_pct: float = 1.0
    min_char_rate: float = 4.0
    min_char_rate_by_language: dict[str, float] = field(
        default_factory=lambda: {"zh": 1.5, "ja": 1.5, "ko": 1.5, "yue": 1.5}
    )
    max_char_rate: float = 30.0
    hallucination_prefixes: list[str] = field(default_factory=lambda: ["five percent"])
    skip_me_key: str = "_skipme"
    notes_key: str = "additional_notes"
    name: str = "TranscriptQualityFlag"

    # No role covers a flag, a note mapping or a language code, so these chain by their literal key.
    KEY_ROLE_OVERRIDES: ClassVar[dict[str, Role]] = {
        "language_key": "unknown",
        "high_quality_key": "unknown",
        "skip_me_key": "unknown",
        "notes_key": "unknown",
    }

    def inputs(self) -> tuple[list[str], list[str]]:
        return [], self.describe().reads.data_keys

    def outputs(self) -> tuple[list[str], list[str]]:
        return [], self.describe().writes.data_keys

    def describe(self) -> StageContract:
        condition = (
            f"'{self.skip_me_key}' is unset and '{self.text_key}' fails the character-rate, "
            "hallucination-prefix or digit check"
        )
        return StageContract(
            reads=IOSpec(
                data_keys=list(
                    dict.fromkeys(
                        [self.text_key, self.duration_key, self.reference_text_key, self.hypothesis_text_key]
                    )
                )
            ),
            optional_reads=IOSpec(
                data_keys=list(dict.fromkeys([self.skip_me_key, self.language_key, self.notes_key]))
            ),
            writes=IOSpec(data_keys=[self.wer_key, self.high_quality_key]),
            conditional_writes=[
                ConditionalWrite(writes=IOSpec(data_keys=[self.skip_me_key]), condition=condition),
                ConditionalWrite(
                    writes=IOSpec(data_keys=[self.notes_key]),
                    condition=condition,
                    value_origin="augments_upstream_same_key",
                ),
            ],
            gates=Gates(per_row_independent=True),
        )

    def _implausible(self, data: dict[str, Any]) -> tuple[str, str] | None:
        """Return the reason and detail that make ``text_key`` implausible, or ``None``."""
        raw = data.get(self.text_key)
        text = raw.strip() if isinstance(raw, str) else ""
        duration = float(data.get(self.duration_key) or 0.0)
        if text and duration > 0:
            rate = len(text) / duration
            language = str(data.get(self.language_key) or "").strip().lower()
            if rate < self.min_char_rate_by_language.get(language, self.min_char_rate):
                return "Low character rate", f"{rate:.2f} chars/s"
            if rate > self.max_char_rate:
                return "High character rate", f"{rate:.2f} chars/s"
        for prefix in self.hallucination_prefixes:
            if text.lower().startswith(prefix.lower()):
                return "Hallucination", f"starts with '{prefix}'"
        if _ASCII_DIGIT.search(text):
            return "Digits in text", self.text_key
        return None

    def process(self, task: AudioTask) -> AudioTask:
        data = task.data
        # Written on every row, so a rerun never leaves an earlier value on a row that is now flagged.
        data[self.wer_key] = None
        data[self.high_quality_key] = False
        if data.get(self.skip_me_key):
            return task
        implausible = self._implausible(data)
        if implausible:
            reason, detail = implausible
            data[self.skip_me_key] = f"{reason}:{self.name}"
            set_note(data, self.name, f"{reason.lower()} ({detail})", self.notes_key)
            return task

        reference = data.get(self.reference_text_key)
        hypothesis = data.get(self.hypothesis_text_key)
        if reference is None or not str(reference).strip() or hypothesis is None:
            return task
        reference = _normalize_for_error_rate(str(reference))
        hypothesis = _normalize_for_error_rate(str(hypothesis))
        # shortcut: the shared helpers round to 0.01 %, so a rate up to 0.005 above max_wer_pct still passes
        # (first possible at 299 reference tokens); compare the unrounded ratio if that edge matters.
        if is_scriptio_continua(data.get(self.language_key)):
            # Spaces mark no word boundary in these scripts, so a difference in spacing is not an error.
            error_rate = character_error_rate_percent("".join(reference.split()), "".join(hypothesis.split()))
        else:
            error_rate = word_error_rate_percent(reference, hypothesis)
        data[self.wer_key] = error_rate
        data[self.high_quality_key] = error_rate <= self.max_wer_pct
        return task
