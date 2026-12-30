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

import ast
import os

import fasttext
import numpy as np

from nemo_curator.stages.text.filters.doc_filter import DocumentFilter

_MAX_LANG_METADATA_LENGTH = 1024
_MAX_LANG_LABEL_LENGTH = 128
_LANG_METADATA_FIELDS = 2
_MAX_LANG_PROBABILITY = 1.0001


class FastTextQualityFilter(DocumentFilter):
    def __init__(self, model_path: str | None = None, label: str = "__label__hq", alpha: float = 3, seed: int = 42):
        if model_path is None:
            msg = "Must provide a valid path to a FastText model to compute document scores with this filter"
            raise ValueError(msg)
        self._model_path = model_path
        self._label = label
        self._alpha = alpha
        self._seed = seed
        self._rng = np.random.default_rng(seed)
        self._name = "fasttext_quality_filter"

    def model_check_or_download(self) -> None:
        if not os.path.exists(self._model_path):
            msg = f"Model file {self._model_path} not found"
            raise FileNotFoundError(msg)

    def load_model(self) -> None:
        self._fasttext_quality_filter_model = fasttext.load_model(self._model_path)

    def score_document(self, text: str) -> float:
        # See setup() function in modules/filter.py
        model = self._fasttext_quality_filter_model

        text = text.replace("\n", " ").replace("__label__", " ")
        label, score = model.predict([text])
        document_score = score[0][0].item()
        if label[0][0] != self._label:
            document_score = 1 - document_score

        return document_score

    def set_batch_key(self, key: str) -> None:
        if key:  # batches without a task_id keep drawing from the current stream
            self._rng = np.random.default_rng([self._seed, *key.encode()])

    def keep_document(self, score: float) -> bool:
        """Pareto-sample a score; reproducible for the same seed, batch ``task_id`` and row order."""
        return self._rng.pareto(self._alpha) > 1 - score


class FastTextLangId(DocumentFilter):
    """Identify and optionally filter languages predicted by a FastText model.

    Language labels may be simple codes such as ``EN`` or language-script
    combinations such as ``eng_Latn``. A language-only filter matches every
    script for that language, while a language-script filter requires an exact
    match. Matching is case-insensitive.
    """

    def __init__(self, model_path: str | None = None, min_langid_score: float = 0.3, lang: str | None = None):
        if model_path is None:
            msg = "Must provide a valid path to a FastText model to identify languages with this filter"
            raise ValueError(msg)
        self._model_path = model_path
        self._lang_code = lang or None
        self._cutoff = min_langid_score
        self._name = "lang_id"

    def model_check_or_download(self) -> None:
        if not os.path.exists(self._model_path):
            msg = f"Model file {self._model_path} not found"
            raise FileNotFoundError(msg)

    def load_model(self) -> None:
        self._fasttext_langid_model = fasttext.load_model(self._model_path)

    def score_document(self, text: str) -> str:
        # See setup() function in modules/filter.py
        model = self._fasttext_langid_model

        pp = text.strip().replace("\n", " ")
        label, score = model.predict([pp], k=1)
        score = score[0][0].item()
        lang_code = label[0][0].removeprefix("__label__")

        # Need to convert it to a string to allow backend conversions
        return str([score, lang_code])

    def keep_document(self, score: float | str) -> bool:
        """Filter serialized ``[probability, language]`` metadata.

        Invalid metadata raises ValueError; non-string input raises TypeError.
        """
        if not isinstance(score, str):
            msg = "score must be a string convertible to list"
            raise TypeError(msg)
        if len(score) > _MAX_LANG_METADATA_LENGTH:
            msg = "Language metadata exceeds 1024 characters"
            raise ValueError(msg)
        try:
            score_lang = ast.literal_eval(score)
        except (ValueError, TypeError, SyntaxError, RecursionError) as exc:
            msg = "Invalid language metadata"
            raise ValueError(msg) from exc
        if (
            not isinstance(score_lang, list)
            or len(score_lang) != _LANG_METADATA_FIELDS
            or type(score_lang[0]) not in (int, float)
            # FastText probabilities may slightly exceed 1 due to its numerical approximation.
            or not 0 <= score_lang[0] <= _MAX_LANG_PROBABILITY
            or not isinstance(score_lang[1], str)
            or len(score_lang[1]) > _MAX_LANG_LABEL_LENGTH
        ):
            msg = "Expected [finite probability, language label] metadata"
            raise ValueError(msg)
        score, lang = score_lang[0], score_lang[1].casefold()
        if self._lang_code:
            lang_filter = self._lang_code.casefold()
            if "_" in lang_filter:
                language_matches = lang == lang_filter
            else:
                language_matches = lang.split("_", maxsplit=1)[0] == lang_filter
            return score >= self._cutoff and language_matches
        return score >= self._cutoff
