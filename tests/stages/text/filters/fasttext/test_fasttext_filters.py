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

import multiprocessing
import pickle
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from nemo_curator.stages.text.filters import DocumentFilter, Filter, ScoreFilter
from nemo_curator.stages.text.filters.fasttext import FastTextLangId, FastTextQualityFilter
from nemo_curator.tasks import DocumentBatch


class FakeQualityFilter(DocumentFilter):
    """Emulate ``FastTextQualityFilter`` without loading a model."""

    def __init__(self, alpha: float = 3, seed: int = 42):
        super().__init__()
        self._alpha = alpha
        self._seed = np.random.seed(seed)  # noqa: NPY002

    def load_model(self) -> None:
        pass

    def score_document(self, text: str) -> float:
        scores = {"a": 0.00, "b": 0.25, "c": 0.50, "d": 0.75}
        try:
            return scores[text]
        except KeyError:
            msg = f"Unexpected text: {text}"
            raise ValueError(msg) from None

    def keep_document(self, score: float) -> bool:
        return np.random.pareto(self._alpha) > 1 - score  # noqa: NPY002


class FakeLangId(DocumentFilter):
    """Emulate ``FastTextLangId`` without loading a model."""

    def __init__(self, min_langid_score: float = 0.3):
        super().__init__()
        self._cutoff = min_langid_score

    def load_model(self) -> None:
        pass

    def score_document(self, text: str) -> str:
        scores = {
            "a": [0.5, "EN"],
            "b": [0.7, "HI"],
            "c": [0.2, "PT"],
            "d": [0.5, "EN"],
        }
        try:
            return str(scores[text])
        except KeyError:
            msg = f"Unexpected text: {text}"
            raise ValueError(msg) from None

    def keep_document(self, score: float | str) -> bool:
        if isinstance(score, str):
            score = eval(score)  # noqa: S307

        return score[0] >= self._cutoff


_QUALITY_SCORES = [round(0.1 + 0.02 * i, 2) for i in range(40)]


def _keep_decisions_in_fresh_process(pickled_filter: bytes) -> list[bool]:
    quality_filter = pickle.loads(pickled_filter)  # noqa: S301
    return [bool(quality_filter.keep_document(score)) for score in _QUALITY_SCORES]


def _half_score(_text: str) -> float:
    return 0.5


def list_to_dataset(documents: list[str]) -> DocumentBatch:
    return DocumentBatch(data=pd.DataFrame({"text": documents}), dataset_name="test_1")


def assert_datasets_equal(expected: DocumentBatch, actual: DocumentBatch) -> None:
    pd.testing.assert_frame_equal(
        expected.to_pandas().reset_index(drop=True),
        actual.to_pandas().reset_index(drop=True),
    )
    assert actual.dataset_name == expected.dataset_name


@pytest.mark.parametrize(
    ("label", "expected_language"),
    [
        ("__label__en", "en"),
        ("__label__EN", "EN"),
        ("__label__eng_Latn", "eng_Latn"),
    ],
)
def test_score_document_preserves_complete_fasttext_label(label: str, expected_language: str) -> None:
    lang_id = FastTextLangId(model_path="model.bin")
    lang_id._fasttext_langid_model = Mock()
    lang_id._fasttext_langid_model.predict.return_value = ([[label]], [np.array([0.9])])

    metadata = lang_id.score_document("Hello, world!")
    assert metadata == str([0.9, expected_language])
    assert lang_id.keep_document(metadata)


@pytest.mark.parametrize(
    ("language_filter", "prediction", "expected"),
    [
        ("en", "en", True),
        ("en", "EN", True),
        ("EN", "en", True),
        ("eng", "eng_Latn", True),
        ("eng_Latn", "eng_Latn", True),
        ("ENG_LATN", "eng_Latn", True),
        ("eng_Cyrl", "eng_Latn", False),
        ("deu", "eng_Latn", False),
        (None, "en-US", True),
        ("en-US", "en-US", True),
        ("en-US", "de-DE", False),
    ],
)
def test_keep_document_filters_language_or_language_script(
    language_filter: str | None, prediction: str, expected: bool
) -> None:
    lang_id = FastTextLangId(model_path="model.bin", lang=language_filter)

    assert lang_id.keep_document(str([0.9, prediction])) is expected


def test_keep_document_applies_score_cutoff_with_glotlid_label() -> None:
    lang_id = FastTextLangId(model_path="model.bin", min_langid_score=0.8, lang="eng")

    assert not lang_id.keep_document(str([0.7, "eng_Latn"]))


def test_fake_quality_filter_pipeline() -> None:
    dataset = list_to_dataset(["a", "b", "c", "d"])

    filtered_data = ScoreFilter(FakeQualityFilter()).process(dataset)

    expected_data = list_to_dataset(["b", "c", "d"])
    assert_datasets_equal(expected_data, filtered_data)


def test_quality_filter_seed_reproducible_across_workers() -> None:
    global_state = np.random.get_state()  # noqa: NPY002
    pickled_filter = pickle.dumps(FastTextQualityFilter(model_path="model.bin", seed=42))
    after_state = np.random.get_state()  # noqa: NPY002
    assert global_state[0] == after_state[0]
    np.testing.assert_array_equal(global_state[1], after_state[1])

    with multiprocessing.get_context("spawn").Pool(2) as pool:
        first, second = pool.map(_keep_decisions_in_fresh_process, [pickled_filter, pickled_filter])

    assert first == second
    assert 0 < sum(first) < len(_QUALITY_SCORES)


def _quality_stage(kind: str) -> Filter | ScoreFilter:
    quality_filter = FastTextQualityFilter(model_path="model.bin", seed=42)
    quality_filter.score_document = _half_score
    if kind == "score_filter":
        return ScoreFilter(filter_obj=quality_filter)
    filter_fn = quality_filter if kind == "filter" else quality_filter.keep_document
    return Filter(filter_fn=filter_fn, filter_field="score")


def _one_row_batch() -> DocumentBatch:
    return DocumentBatch(data=pd.DataFrame({"text": ["a"], "score": [0.5]}), dataset_name="test_1")


@pytest.mark.parametrize("kind", ["filter", "bound_method", "score_filter"])
def test_quality_filter_seed_draws_differ_across_batches(kind: str) -> None:
    pickled_stage = pickle.dumps(_quality_stage(kind))

    def kept_batches() -> list[int]:
        kept = []
        for i in range(40):
            batch = _one_row_batch()
            batch._set_task_id("", i)
            # Ray Data task stages unpickle a fresh copy of the stage for every batch
            kept.append(len(pickle.loads(pickled_stage).process(batch).data))  # noqa: S301
        return kept

    first = kept_batches()
    assert first == kept_batches()
    assert 0 < sum(first) < len(first)


@pytest.mark.parametrize("kind", ["filter", "bound_method", "score_filter"])
def test_quality_filter_batches_without_task_id_draw_differently(kind: str) -> None:
    stage = _quality_stage(kind)

    kept = [len(stage.process(_one_row_batch()).data) for _ in range(40)]

    assert 0 < sum(kept) < len(kept)


def test_fake_langid_filter_pipeline() -> None:
    dataset = list_to_dataset(["a", "b", "c", "d"])

    filtered_data = ScoreFilter(FakeLangId()).process(dataset)

    expected_data = list_to_dataset(["a", "b", "d"])
    assert_datasets_equal(expected_data, filtered_data)


@pytest.mark.parametrize("score", [0, 0.3, 0.9, 1, 1.00001])
def test_keep_document_accepts_producer_metadata(score: float) -> None:
    lang_id = FastTextLangId(model_path="model.bin")
    assert lang_id.keep_document(str([score, "eng_Latn"])) is (score >= 0.3)


@pytest.mark.parametrize(
    "metadata",
    [
        "",
        "not metadata",
        "None",
        "{}",
        "[]",
        "[0.9]",
        "[0.9, 'en', 'extra']",
        "(0.9, 'en')",
        "[True, 'en']",
        "['0.9', 'en']",
        "[1j, 'en']",
        "[" + "9" * 900 + ", 'en']",
        "[-0.1, 'en']",
        "[2, 'en']",
        "[1e999, 'en']",
        "[0.9, None]",
        "[0.9, {[]: 0}]",
        "[0.9, {[]}]",
        str([0.9, "e" * 129]),
        "[" * 500 + "]" * 500,
        " " * 1025,
    ],
)
def test_keep_document_rejects_invalid_metadata(metadata: str) -> None:
    with pytest.raises(ValueError, match="metadata"):
        FastTextLangId(model_path="model.bin").keep_document(metadata)


@pytest.mark.parametrize("metadata", [None, 0.9, [0.9, "en"]])
def test_keep_document_rejects_non_string_metadata(metadata: object) -> None:
    with pytest.raises(TypeError, match="score must be a string"):
        FastTextLangId(model_path="model.bin").keep_document(metadata)


def test_keep_document_does_not_execute_metadata(tmp_path: Path) -> None:
    marker = tmp_path / "marker"
    metadata = f"[__import__('pathlib').Path({str(marker)!r}).touch(), 'en']"
    with pytest.raises(ValueError, match="metadata"):
        FastTextLangId(model_path="model.bin").keep_document(metadata)
    assert not marker.exists()


@pytest.mark.parametrize("executable", [False, True])
def test_filter_reads_serialized_language_metadata(tmp_path: Path, executable: bool) -> None:
    marker = tmp_path / "marker"
    metadata = ["[0.9, 'eng_Latn']", "[0.2, 'eng_Latn']", "[0.9, 'deu_Latn']"]
    if executable:
        metadata[1] = f"[__import__('pathlib').Path({str(marker)!r}).touch(), 'eng_Latn']"
    batch = DocumentBatch(data=pd.DataFrame({"language": metadata}), dataset_name="test")
    stage = Filter(FastTextLangId(model_path="model.bin", lang="eng"), filter_field="language")
    if executable:
        with pytest.raises(ValueError, match="metadata"):
            stage.process(batch)
    else:
        result = stage.process(batch)
        assert result.to_pandas()["language"].tolist() == metadata[:1]
    assert not marker.exists()
