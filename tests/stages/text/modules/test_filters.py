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

import os
import re
from unittest.mock import patch

import pandas as pd
import pytest

from nemo_curator.backends.base import BaseStageAdapter
from nemo_curator.stages.text.filters import DocumentFilter, Filter, Score, ScoreFilter
from nemo_curator.stages.text.filters.heuristic import (
    BoilerPlateStringFilter,
    BulletsFilter,
    CommonEnglishWordsFilter,
    EllipsisFilter,
    LongWordFilter,
    MeanWordLengthFilter,
    NonAlphaNumericFilter,
    NumbersFilter,
    ParenthesesFilter,
    PornographicUrlsFilter,
    PunctuationFilter,
    SubstringFilter,
    SymbolsToWordsFilter,
    UrlsFilter,
    WhiteSpaceFilter,
    WordCountFilter,
    WordsWithoutAlphabetsFilter,
)
from nemo_curator.stages.text.filters.heuristic.code import (
    AlphaFilter,
    GeneralCommentToCodeFilter,
    HTMLBoilerplateFilter,
    NumberOfLinesOfCodeFilter,
    PerExtensionFilter,
    PythonCommentToCodeFilter,
    XMLHeaderFilter,
)
from nemo_curator.stages.text.filters.heuristic.repetition import (
    RepeatedLinesByCharFilter,
    RepeatedLinesFilter,
    RepeatedParagraphsByCharFilter,
    RepeatedParagraphsFilter,
    RepeatingDuplicateNGramsFilter,
    RepeatingTopNGramsFilter,
)
from nemo_curator.stages.text.filters.histogram import HistogramFilter
from nemo_curator.stages.text.filters.token import TokenCountFilter
from nemo_curator.stages.text.utils.constants import regex_url
from nemo_curator.tasks import DocumentBatch


class LetterCountFilter(DocumentFilter):
    """
    Keeps documents that have at least some number of a given letter
    """

    def __init__(self, letter: str = "a", min_count: int = 5) -> None:
        super().__init__()
        self.letter = letter
        self.min_count = min_count
        self._name = "letter_count"

    def score_document(self, text: str) -> int:
        return text.count(self.letter)

    def keep_document(self, score: int) -> bool:
        return score >= self.min_count


# A simple dummy tokenizer for our tests.
class DummyTokenizer:
    def encode(self, text: str) -> list[str]:
        # Simply splits the text on whitespace.
        return text.split()


class FakeModelFilter(DocumentFilter):
    """Minimal model-backed filter used to test actor-stage detection."""

    def load_model(self) -> None:
        pass

    def score_document(self, text: str) -> float:
        return float(bool(text))

    def keep_document(self, score: float) -> bool:
        return bool(score)


def all_equal(left_dataset: DocumentBatch, right_dataset: DocumentBatch) -> bool:
    df_left = left_dataset.to_pandas().reset_index(drop=True)
    df_right = right_dataset.to_pandas().reset_index(drop=True)

    if not df_left.equals(df_right):
        print(f"DataFrames do not match: {df_left} != {df_right}")
        return False
    if left_dataset.task_id != right_dataset.task_id:
        print(f"Task IDs do not match: {left_dataset.task_id} != {right_dataset.task_id}")
        return False
    if left_dataset.dataset_name != right_dataset.dataset_name:
        print(f"Dataset names do not match: {left_dataset.dataset_name} != {right_dataset.dataset_name}")
        return False

    return True


def list_to_dataset(documents: list[str], col_name: str = "text") -> DocumentBatch:
    data = {col_name: documents}
    pdf = pd.DataFrame(data)

    return DocumentBatch(
        data=pdf,
        dataset_name="test_1",
    )


@pytest.fixture
def letter_count_data() -> DocumentBatch:
    return DocumentBatch(
        data=pd.DataFrame({"documents": ["Two aa", "a a Three a", "Five aaa aa", "aaaSeven aaaa"]}),
        dataset_name="test_1",
    )


class TestFilterModule:
    def test_score_filter(self, letter_count_data: DocumentBatch) -> None:
        letter_filter = LetterCountFilter()
        filter_step = ScoreFilter(letter_filter, text_field="documents")

        filtered_data = filter_step.process(letter_count_data)

        expected_data = DocumentBatch(
            data=pd.DataFrame({"documents": ["Five aaa aa", "aaaSeven aaaa"]}),
            dataset_name="test_1",
        )

        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    def test_verbose_logs_batch_counts(
        self, letter_count_data: DocumentBatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level("INFO"):
            ScoreFilter(LetterCountFilter(), text_field="documents", verbose=True).process(letter_count_data)
            Filter(lambda text: "Five" in text, filter_field="documents", verbose=True).process(letter_count_data)

        assert "retained 2/4 rows" in caplog.text
        assert "filter_fn batch" in caplog.text
        assert "retained 1/4 rows" in caplog.text

    def test_score_document(self, letter_count_data: DocumentBatch) -> None:
        letter_filter = LetterCountFilter()
        score_field = "a_count"
        score_step = Score(
            letter_filter.score_document,
            text_field="documents",
            score_field=score_field,
        )

        scored_data = score_step.process(letter_count_data)

        expected_scores = pd.Series([2, 3, 5, 7])
        scores = scored_data.data[score_field]
        assert all(expected_scores == scores), f"Expected {expected_scores} but got {scores}"

    def test_score(self, letter_count_data: DocumentBatch) -> None:
        letter_filter = LetterCountFilter()
        score_field = "a_count"
        score_step = Score(
            letter_filter,
            text_field="documents",
            score_field=score_field,
        )

        scored_data = score_step.process(letter_count_data)

        expected_scores = pd.Series([2, 3, 5, 7])
        scores = scored_data.data[score_field]
        assert all(expected_scores == scores), f"Expected {expected_scores} but got {scores}"

    def test_retain_score_filter(self, letter_count_data: DocumentBatch) -> None:
        letter_filter = LetterCountFilter()
        score_field = "count_a"
        filter_step = ScoreFilter(letter_filter, text_field="documents", score_field=score_field)

        filtered_data = filter_step.process(letter_count_data)

        expected_data = DocumentBatch(
            data=pd.DataFrame({"documents": ["Five aaa aa", "aaaSeven aaaa"]}),
            dataset_name="test_1",
        )
        expected_data.data[score_field] = pd.Series([5, 7])
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    def test_filter_document(self, letter_count_data: DocumentBatch) -> None:
        letter_filter = LetterCountFilter()
        score_field = "a_count"
        score_step = Score(
            letter_filter.score_document,
            text_field="documents",
            score_field=score_field,
        )

        scored_data = score_step.process(letter_count_data)

        filter_step = Filter(letter_filter.keep_document, score_field)

        filtered_data = filter_step.process(scored_data)

        expected_data = DocumentBatch(
            data=pd.DataFrame({"documents": ["Five aaa aa", "aaaSeven aaaa"]}),
            dataset_name="test_1",
        )
        expected_data.data[score_field] = pd.Series([5, 7])
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    def test_filter(self, letter_count_data: DocumentBatch) -> None:
        letter_filter = LetterCountFilter()
        score_field = "a_count"
        score_step = Score(
            letter_filter,
            text_field="documents",
            score_field=score_field,
        )

        scored_data = score_step.process(letter_count_data)

        filter_step = Filter(letter_filter, score_field)

        filtered_data = filter_step.process(scored_data)

        expected_data = DocumentBatch(
            data=pd.DataFrame({"documents": ["Five aaa aa", "aaaSeven aaaa"]}),
            dataset_name="test_1",
        )
        expected_data.data[score_field] = pd.Series([5, 7])
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    def test_invert(self, letter_count_data: DocumentBatch) -> None:
        letter_filter = LetterCountFilter()
        filter_step = ScoreFilter(letter_filter, text_field="documents", invert=True)

        filtered_data = filter_step.process(letter_count_data)

        expected_data = DocumentBatch(
            data=pd.DataFrame({"documents": ["Two aa", "a a Three a"]}),
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    @pytest.mark.parametrize(("invert", "expected"), [([False], False), ([True], True)])
    def test_one_element_invert_is_the_same_as_the_bare_value(
        self, letter_count_data: DocumentBatch, invert: list[bool], expected: bool
    ) -> None:
        """A one-element list means "the same for every filter".

        _format_field_list used to wrap the list rather than repeat its entry, so
        each filter saw [False], which is truthy, and both were inverted whatever
        the value was.
        """
        as_list = ScoreFilter(
            [LetterCountFilter(letter="a"), LetterCountFilter(letter="e", min_count=2)],
            text_field="documents",
            score_field=["a_count", "e_count"],
            invert=invert,
        )
        as_bare = ScoreFilter(
            [LetterCountFilter(letter="a"), LetterCountFilter(letter="e", min_count=2)],
            text_field="documents",
            score_field=["a_count", "e_count"],
            invert=expected,
        )

        assert as_list.invert == [expected, expected]
        assert all_equal(as_bare.process(letter_count_data), as_list.process(letter_count_data))

    def test_one_element_text_field_is_the_same_as_the_bare_value(self, letter_count_data: DocumentBatch) -> None:
        """The same broadcast, on the field name rather than the flag.

        Wrapped, each filter was handed ["documents"], and df[["documents"]] is
        a DataFrame, so the filter ran against a Series instead of a string.
        """
        as_list = ScoreFilter(
            [LetterCountFilter(letter="a"), LetterCountFilter(letter="e", min_count=2)],
            text_field=["documents"],
            score_field=["a_count", "e_count"],
        )
        as_bare = ScoreFilter(
            [LetterCountFilter(letter="a"), LetterCountFilter(letter="e", min_count=2)],
            text_field="documents",
            score_field=["a_count", "e_count"],
        )

        assert as_list.text_field == ["documents", "documents"]
        assert all_equal(as_bare.process(letter_count_data), as_list.process(letter_count_data))

    @pytest.mark.parametrize("score_field", [None, "a_count", ["a_count"], ["a_count", "e_count"]])
    def test_score_filter_chain(self, letter_count_data: DocumentBatch, score_field: list[str] | None) -> None:
        if score_field in ["a_count", ["a_count"]]:
            with pytest.raises(ValueError):  # noqa: PT011
                ScoreFilter(
                    [LetterCountFilter(letter="a"), LetterCountFilter(letter="e", min_count=2)],
                    text_field="documents",
                    score_field=score_field,
                )
            return

        filters = ScoreFilter(
            [LetterCountFilter(letter="a"), LetterCountFilter(letter="e", min_count=2)],
            text_field="documents",
            score_field=score_field,
        )

        filtered_data = filters.process(letter_count_data)

        if score_field is None:
            expected_df = pd.DataFrame({"documents": ["aaaSeven aaaa"]})
        else:
            expected_df = pd.DataFrame({"documents": ["aaaSeven aaaa"], "a_count": [7], "e_count": [2]})

        expected_data = DocumentBatch(
            data=expected_df,
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    @pytest.mark.parametrize("score_field", [None, "a_count", ["a_count"], ["a_count", "e_count"]])
    def test_score_chain(self, letter_count_data: DocumentBatch, score_field: list[str] | None) -> None:
        if score_field in [None, "a_count", ["a_count"]]:
            with pytest.raises(ValueError):  # noqa: PT011
                Score(
                    [LetterCountFilter(letter="a"), LetterCountFilter(letter="e", min_count=2)],
                    text_field="documents",
                    score_field=score_field,
                )
            return

        filters = Score(
            [LetterCountFilter(letter="a"), LetterCountFilter(letter="e", min_count=2)],
            text_field="documents",
            score_field=score_field,
        )

        filtered_data = filters.process(letter_count_data)

        expected_df = pd.DataFrame(
            {
                "documents": ["Two aa", "a a Three a", "Five aaa aa", "aaaSeven aaaa"],
                "a_count": [2, 3, 5, 7],
                "e_count": [0, 2, 1, 2],
            }
        )

        expected_data = DocumentBatch(
            data=expected_df,
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    @pytest.mark.parametrize("filter_field", [None, "a_count", ["a_count"], ["a_count", "e_count"]])
    def test_filter_chain(self, filter_field: list[str] | None) -> None:
        letter_count_data = DocumentBatch(
            data=pd.DataFrame(
                {
                    "documents": ["Two aa", "a a Three a", "Five aaa aa", "aaaSeven aaaa"],
                    "a_count": [2, 3, 5, 7],
                    "e_count": [0, 2, 1, 2],
                }
            ),
            dataset_name="test_1",
        )

        if filter_field in [None, "a_count", ["a_count"]]:
            with pytest.raises(ValueError):  # noqa: PT011
                Filter(
                    [LetterCountFilter(letter="a"), LetterCountFilter(letter="e", min_count=2)],
                    filter_field=filter_field,
                )
            return

        filters = Filter(
            [LetterCountFilter(letter="a"), LetterCountFilter(letter="e", min_count=2)],
            filter_field=filter_field,
        )

        filtered_data = filters.process(letter_count_data)

        expected_df = pd.DataFrame(
            {
                "documents": ["aaaSeven aaaa"],
                "a_count": [7],
                "e_count": [2],
            }
        )

        expected_data = DocumentBatch(
            data=expected_df,
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    def test_score_filter_all_rows(self, letter_count_data: DocumentBatch) -> None:
        # Processes out all rows
        filters = ScoreFilter(
            LetterCountFilter(letter="a", min_count=8),
            text_field="documents",
        )
        intermediate_data = filters.process(letter_count_data)

        # Applies a filter on an empty batch
        filters = ScoreFilter(
            LetterCountFilter(letter="e", min_count=2),
            text_field="documents",
        )
        filtered_data = filters.process(intermediate_data)

        # Empty DataFrame
        expected_df = pd.DataFrame({"documents": pd.Series(dtype="str")})

        expected_data = DocumentBatch(
            data=expected_df,
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    def test_score_filter_all_rows_chain(self, letter_count_data: DocumentBatch) -> None:
        # Processes out all rows on the first filter
        filters = ScoreFilter(
            [LetterCountFilter(letter="a", min_count=8), LetterCountFilter(letter="e", min_count=2)],
            text_field="documents",
        )

        filtered_data = filters.process(letter_count_data)

        expected_df = pd.DataFrame({"documents": pd.Series(dtype="str")})

        expected_data = DocumentBatch(
            data=expected_df,
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"
        assert ScoreFilter(LetterCountFilter(), text_field="documents").validate_input(filtered_data)

    def test_filter_all_rows_chain_and_drop_empty_batches(self, letter_count_data: DocumentBatch) -> None:
        data = DocumentBatch(
            "test_1",
            pd.DataFrame({"documents": ["Two aa", "aaaSeven aaaa"], "a_count": [2, 7], "e_count": [0, 2]}),
        )
        filters = Filter(
            [LetterCountFilter(letter="a", min_count=8), LetterCountFilter(letter="e", min_count=2)],
            filter_field=["a_count", "e_count"],
        )
        assert all_equal(DocumentBatch("test_1", data.to_pandas().iloc[:0]), filters.process(data))

        empty = DocumentBatch(
            "test_1",
            pd.DataFrame({"documents": pd.Series(dtype="str"), "a_count": pd.Series(dtype="int64")}),
        )
        sf = ScoreFilter(LetterCountFilter(letter="a", min_count=8), text_field="documents", drop_empty_batches=True)
        flt = Filter(LetterCountFilter(letter="a", min_count=8), filter_field="a_count", drop_empty_batches=True)
        assert sf.outputs() == (["data"], ["documents"])
        assert sf.process(letter_count_data) is None
        assert sf.process(empty) is None
        assert flt.process(data) is None
        assert flt.process(empty) is None

        task = DocumentBatch("test_1", pd.DataFrame({"documents": ["short"]}))
        task._set_task_id("", "src_0")
        task._source_id = "src_0"
        deltas: list[tuple[str, str, int]] = []
        with (
            patch("nemo_curator.backends.base.is_resumability_actor_active", return_value=True),
            patch("nemo_curator.backends.base.flush_resumability_deltas", side_effect=deltas.extend),
        ):
            assert BaseStageAdapter(sf).process_batch([task]) == []
        assert deltas == [("src_0_0", "src_0", -1)]

    def test_empty_score_column_types_and_index_reset(self) -> None:
        data = DocumentBatch(
            "test_1",
            pd.DataFrame({"documents": ["Two aa", "aaaSeven aaaa"], "a_count": [2, 7], "e_count": [0, 2]}),
        )
        partial = ScoreFilter(LetterCountFilter(letter="a", min_count=5), text_field="documents").process(data)
        assert partial is not None
        assert list(partial.to_pandas().index) == [0]

        chained = ScoreFilter(
            [LetterCountFilter(letter="a", min_count=8), NonAlphaNumericFilter()],
            text_field="documents",
            score_field=["a_score", "na_score"],
        ).process(data)
        assert chained is not None
        chained_df = chained.to_pandas()
        assert chained_df.empty
        assert chained_df.columns.tolist() == ["documents", "a_count", "e_count", "a_score", "na_score"]
        assert pd.api.types.is_integer_dtype(chained_df["a_score"].dtype)
        assert pd.api.types.is_float_dtype(chained_df["na_score"].dtype)

        empty = DocumentBatch(
            "test_1",
            pd.DataFrame({"documents": pd.Series(dtype="str"), "a_count": pd.Series(dtype="int64")}),
        )

        def str_score(text: str) -> str | None:
            return text

        def bool_score(text: str) -> bool:
            return bool(text)

        def list_score(_text: str) -> list[str]:
            return []

        scored_empty = Score(
            [LetterCountFilter(), str_score, bool_score, list_score, lambda x: x],
            text_field="documents",
            score_field=["s", "lang", "flag", "items", "explicit_str"],
            score_type=[None, None, None, None, str],
        ).process(empty)
        scored_df = scored_empty.to_pandas()
        assert pd.api.types.is_integer_dtype(scored_df["s"].dtype)
        assert pd.api.types.is_string_dtype(scored_df["lang"].dtype)
        assert pd.api.types.is_bool_dtype(scored_df["flag"].dtype)
        assert scored_df["items"].dtype == object
        assert pd.api.types.is_string_dtype(scored_df["explicit_str"].dtype)

        overwritten = Score(str_score, text_field="documents", score_field="a_count").process(empty)
        assert pd.api.types.is_string_dtype(overwritten.to_pandas()["a_count"].dtype)

        class DeclaredStringFilter(DocumentFilter):
            score_type = "str"

            def score_document(self, text: str) -> object:
                return text

            def keep_document(self, score: object) -> bool:
                return bool(score)

        declared_empty = ScoreFilter(DeclaredStringFilter(), text_field="documents", score_field="lbl").process(empty)
        assert declared_empty is not None
        assert pd.api.types.is_string_dtype(declared_empty.to_pandas()["lbl"].dtype)

        bad_filter = DeclaredStringFilter()
        bad_filter.score_type = ["not_a_dtype"]  # type: ignore[assignment]
        with pytest.raises(ValueError, match="score_type"):
            Score(str_score, text_field="documents", score_field="lang", score_type=["str", "int64"])
        with pytest.raises(TypeError, match="not understood"):
            Score(str_score, text_field="documents", score_field="lang", score_type="not_a_dtype")
        with pytest.raises(TypeError):
            ScoreFilter(bad_filter, text_field="documents", score_field="lbl")

    def test_ray_stage_spec(self) -> None:
        # Does not have load_model or load_tokenizer
        test_filter = ScoreFilter(LetterCountFilter(), text_field="documents")
        assert test_filter.ray_stage_spec() == {"is_actor_stage": False}
        test_filter = Score(LetterCountFilter(), text_field="documents", score_field="score")
        assert test_filter.ray_stage_spec() == {"is_actor_stage": False}

        # Has load_model
        test_filter = ScoreFilter(FakeModelFilter(), text_field="documents")
        assert test_filter.ray_stage_spec() == {"is_actor_stage": True}
        test_filter = Score(FakeModelFilter(), text_field="documents", score_field="score")
        assert test_filter.ray_stage_spec() == {"is_actor_stage": True}

        # Has load_tokenizer
        tokenizer = DummyTokenizer()
        test_filter = ScoreFilter(TokenCountFilter(tokenizer), text_field="documents")
        assert test_filter.ray_stage_spec() == {"is_actor_stage": True}
        test_filter = Score(TokenCountFilter(tokenizer), text_field="documents", score_field="score")
        assert test_filter.ray_stage_spec() == {"is_actor_stage": True}


class TestHeuristicFilters:
    def test_nonalpha(self) -> None:
        dataset = list_to_dataset(["", "This is a test case.", "%$^%$^%$&^$()))))", "$aaa"])
        filters = ScoreFilter(NonAlphaNumericFilter())

        filtered_data = filters.process(dataset)

        expected_data = DocumentBatch(
            data=pd.DataFrame({"text": ["This is a test case.", "$aaa"]}),
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    def test_symbolswords(self) -> None:
        dataset = list_to_dataset(
            [
                "mixed bag ... #",
                "full of words",
                "... # ... # #",
                "barely ok 3 4 5 6 7 8 9 #",
            ]
        )
        filters = ScoreFilter(SymbolsToWordsFilter())

        filtered_data = filters.process(dataset)

        expected_data = DocumentBatch(
            data=pd.DataFrame({"text": ["full of words", "barely ok 3 4 5 6 7 8 9 #"]}),
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    def test_symbolswords_zh_with_spaces(self) -> None:
        dataset = list_to_dataset(["我用 Python 写代码。", "... ... 标题"])
        filters = ScoreFilter(SymbolsToWordsFilter(lang="zh"))

        filtered_data = filters.process(dataset)

        expected_data = DocumentBatch(
            data=pd.DataFrame({"text": ["我用 Python 写代码。"]}),
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    def test_numbers(self) -> None:
        dataset = list_to_dataset(["purely letters", "34134543", "$!@$@!$!@", "abcdefghi1"])
        filters = ScoreFilter(NumbersFilter(max_number_to_text_ratio=0.1))

        filtered_data = filters.process(dataset)

        expected_data = DocumentBatch(
            data=pd.DataFrame({"text": ["purely letters", "$!@$@!$!@", "abcdefghi1"]}),
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    def test_urls(self) -> None:
        dataset = list_to_dataset(
            [
                "https://www.nvidia.com/en-us/",
                "no urls here!",
                "$!@$@!$!@",
                "bunch of other words with url afdsjafidsaofjbwreowihfdsafbdashuoiotauhiofdafdsafd fdasfdafdsafdsafdsafdsafdsafdsa https://www.nvidia.com/en-us/ something else after the url etc more and more",
                "words with url https://www.nvidia.com/en-us/",
            ]
        )
        filters = ScoreFilter(UrlsFilter())

        filtered_data = filters.process(dataset)

        expected_data = DocumentBatch(
            data=pd.DataFrame(
                {
                    "text": [
                        "no urls here!",
                        "$!@$@!$!@",
                        "bunch of other words with url afdsjafidsaofjbwreowihfdsafbdashuoiotauhiofdafdsafd fdasfdafdsafdsafdsafdsafdsafdsa https://www.nvidia.com/en-us/ something else after the url etc more and more",
                    ]
                }
            ),
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    def test_url_regex_does_not_swallow_html_tags(self) -> None:
        # Regression for #1601. The old `[$-_...]` range silently matched
        # `<`, `>`, `;`, `"`, etc., so a URL match bled past the URL into
        # surrounding HTML/punctuation.
        assert regex_url.findall("see http://x.com<bad> for details") == ["http://x.com"]
        assert regex_url.findall("click http://example.com;next") == ["http://example.com"]

    def test_url_regex_matches_path_query_and_hash(self) -> None:
        # Path `/`, query `?key=val`, and fragment `#section` were
        # previously matched only as a side effect of the broken range.
        assert regex_url.findall("http://example.com/foo/bar baz") == ["http://example.com/foo/bar"]
        assert regex_url.findall("https://x.com/path?q=foo#section here") == ["https://x.com/path?q=foo#section"]

    def test_url_regex_still_matches_allowed_characters(self) -> None:
        # Characters the original class intended to allow: letters,
        # digits, `$`, `_`, `@`, `.`, `&`, `+`, `-`, `!`, `*`, `(`, `)`,
        # `,`, `/`, and percent-encoded escapes.
        text = "ref https://A.B-C_D+E&f!*(g),h/i%2F end"

        assert regex_url.findall(text) == ["https://A.B-C_D+E&f!*(g),h/i%2F"]

    def test_urls_filter_accepts_custom_regex(self) -> None:
        # Per the discussion on #1601, the URL regex should be
        # customizable on the filter so callers can swap in a stricter or
        # looser pattern (e.g. `r"https?://[^\s]+"`).
        dataset = list_to_dataset(
            [
                "ftp://files.example.com/archive.tar.gz",
                "no urls here!",
                "https://www.nvidia.com/en-us/",
            ]
        )
        # Custom regex matches `ftp://` URLs that the default does not.
        filters = ScoreFilter(UrlsFilter(url_regex=r"ftp://[^\s]+"))

        filtered_data = filters.process(dataset)

        expected_data = DocumentBatch(
            data=pd.DataFrame({"text": ["no urls here!", "https://www.nvidia.com/en-us/"]}),
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    def test_urls_filter_accepts_compiled_pattern(self) -> None:
        # The custom regex argument should also accept a pre-compiled
        # `re.Pattern` instance, not just a string.
        compiled = re.compile(r"https?://[^\s]+")
        urls_filter = UrlsFilter(url_regex=compiled)

        # The constructor stores the same compiled object, not a re-compile.
        assert urls_filter._url_regex is compiled

    def test_bullets(self) -> None:
        dataset = list_to_dataset(
            [
                "• not good",
                "good",
                "50 \n ⦾ 50",
                "⁌ this \n⁌ should \n⁌barely \n⁌pass \n⁌5 \n⁌6 \n⁌7 \n⁌8 \n⁌9 \n done!",
            ]
        )
        filters = ScoreFilter(BulletsFilter())

        filtered_data = filters.process(dataset)

        expected_data = DocumentBatch(
            data=pd.DataFrame(
                {
                    "text": [
                        "good",
                        "50 \n ⦾ 50",
                        "⁌ this \n⁌ should \n⁌barely \n⁌pass \n⁌5 \n⁌6 \n⁌7 \n⁌8 \n⁌9 \n done!",
                    ]
                }
            ),
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    def test_whitespace(self) -> None:
        dataset = list_to_dataset(["\t\n\r", "good", "50%\n\n\n", "123\b"])
        filters = ScoreFilter(WhiteSpaceFilter())

        filtered_data = filters.process(dataset)

        expected_data = DocumentBatch(
            data=pd.DataFrame({"text": ["good", "123\b"]}),
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    @pytest.mark.parametrize("text", ["", " ", "\n\n", "\xa0"])
    @pytest.mark.parametrize(
        ("filter_cls", "expected_score"),
        [
            (SymbolsToWordsFilter, 1.0),
            (BulletsFilter, 1.0),
            (LongWordFilter, 1001),
            (MeanWordLengthFilter, 0.0),
            (PunctuationFilter, 1.0),
            (EllipsisFilter, 1.0),
            (WordsWithoutAlphabetsFilter, 0.0),
        ],
    )
    def test_empty_document(self, filter_cls: type[DocumentFilter], expected_score: float, text: str) -> None:
        doc_filter = filter_cls()
        score = doc_filter.score_document(text)
        assert score == expected_score
        assert doc_filter.keep_document(score) is False

    @pytest.mark.parametrize(
        "filter_cls",
        [
            SymbolsToWordsFilter,
            BulletsFilter,
            LongWordFilter,
            MeanWordLengthFilter,
            PunctuationFilter,
            EllipsisFilter,
            WordsWithoutAlphabetsFilter,
        ],
    )
    def test_empty_document_score_filter(self, filter_cls: type[DocumentFilter]) -> None:
        good = "This is a normal sentence with enough words to pass."
        documents = ["", good, " ", "\n\n"]
        filters = ScoreFilter(filter_cls())

        filtered_data = filters.process(list_to_dataset(documents))

        expected_data = DocumentBatch(
            data=pd.DataFrame({"text": [good]}),
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    def test_parentheses(self) -> None:
        dataset = list_to_dataset(["()", "(not good)", "this is completely absolutely fine", "123456789("])
        filters = ScoreFilter(ParenthesesFilter())

        filtered_data = filters.process(dataset)

        expected_data = DocumentBatch(
            data=pd.DataFrame({"text": ["this is completely absolutely fine", "123456789("]}),
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    def test_longword(self) -> None:
        dataset = list_to_dataset(["tiny", "large"])
        filters = ScoreFilter(LongWordFilter(max_word_length=4))

        filtered_data = filters.process(dataset)

        expected_data = DocumentBatch(
            data=pd.DataFrame({"text": ["tiny"]}),
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    def test_wordcount(self) -> None:
        dataset = list_to_dataset(["", "one", "two words", "$#@$ %$@$#@ !#@!", "one two three four five"])
        filters = ScoreFilter(WordCountFilter(min_words=2, max_words=4))

        filtered_data = filters.process(dataset)

        expected_data = DocumentBatch(
            data=pd.DataFrame({"text": ["two words", "$#@$ %$@$#@ !#@!"]}),
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    def test_wordcount_zh(self) -> None:
        dataset = list_to_dataset(["", "你好。", "我喜欢学习中文。"])
        filters = ScoreFilter(WordCountFilter(min_words=2, max_words=5, lang="zh"))

        filtered_data = filters.process(dataset)

        expected_data = DocumentBatch(
            data=pd.DataFrame({"text": ["你好。", "我喜欢学习中文。"]}),
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    def test_wordcount_zh_ignores_spaces(self) -> None:
        # 5 words: 我用 / Python / 写 / 代码 / 。, the two spaces are not words
        dataset = list_to_dataset(["我用 Python 写代码。"])
        filters = ScoreFilter(WordCountFilter(min_words=2, max_words=5, lang="zh"))

        filtered_data = filters.process(dataset)

        expected_data = DocumentBatch(
            data=pd.DataFrame({"text": ["我用 Python 写代码。"]}),
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    @pytest.mark.skip(reason="Skipping MeCab runtime error for now")
    def test_wordcount_ja(self) -> None:
        dataset = list_to_dataset(["", "猫が寝ます。", "私は日本語のテキストを分割します。"])
        filters = ScoreFilter(WordCountFilter(min_words=5, max_words=11, lang="ja"))

        filtered_data = filters.process(dataset)

        expected_data = DocumentBatch(
            data=pd.DataFrame({"text": ["猫が寝ます。", "私は日本語のテキストを分割します。"]}),
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    def test_boilerplate(self) -> None:
        dataset = list_to_dataset(
            [
                "nothing\t here",
                "1\n\n2\n\n3\n\n4\n\n5\n\n6\n\nterms of use\n\n privacy policy\n\n cookie policy\n\nuses cookies",
                "too much \n\n privacy & cookies policy",
            ]
        )
        filters = ScoreFilter(BoilerPlateStringFilter())

        filtered_data = filters.process(dataset)

        expected_data = DocumentBatch(
            data=pd.DataFrame(
                {
                    "text": [
                        "nothing\t here",
                        "1\n\n2\n\n3\n\n4\n\n5\n\n6\n\nterms of use\n\n privacy policy\n\n cookie policy\n\nuses cookies",
                    ]
                }
            ),
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    def test_meanwordlength(self) -> None:
        dataset = list_to_dataset(
            [
                "a",
                "aa",
                "superlongword short",
                "evenly balanced",
                "waytoolongforasingleword",
            ]
        )
        filters = ScoreFilter(MeanWordLengthFilter())

        filtered_data = filters.process(dataset)

        expected_data = DocumentBatch(
            data=pd.DataFrame({"text": ["superlongword short", "evenly balanced"]}),
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    def test_repeatedlines(self) -> None:
        dataset = list_to_dataset(["", "   ", "\n\n", "totally unique", "half.\nhalf."])
        filters = ScoreFilter(RepeatedLinesFilter())

        filtered_data = filters.process(dataset)

        expected_data = DocumentBatch(
            data=pd.DataFrame({"text": ["totally unique"]}),
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    def test_repeatedparagraphs(self) -> None:
        dataset = list_to_dataset(["", "   ", "\n\n", "totally unique", "half.\n\nhalf."])
        filters = ScoreFilter(RepeatedParagraphsFilter())

        filtered_data = filters.process(dataset)

        expected_data = DocumentBatch(
            data=pd.DataFrame({"text": ["totally unique"]}),
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    def test_repeatedlineschar(self) -> None:
        dataset = list_to_dataset(
            [
                "",
                "   ",
                "\n\n",
                "totally unique",
                "a.\na.\nvery very very short duplicate.",
                "half.\nhalf.",
                "super very incredibly huge long duplicate.\nsuper very incredibly huge long duplicate.\na.\nb.\nc.",
            ]
        )
        filters = ScoreFilter(RepeatedLinesByCharFilter())

        filtered_data = filters.process(dataset)

        expected_data = DocumentBatch(
            data=pd.DataFrame({"text": ["totally unique", "a.\na.\nvery very very short duplicate."]}),
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    def test_repeatedparagraphschar(self) -> None:
        dataset = list_to_dataset(
            [
                "",
                "   ",
                "\n\n",
                "totally unique",
                "a.\n\n  a.\n\n  very very very short duplicate.",
                "half.\n\nhalf.",
                "super very incredibly huge long duplicate.\n\nsuper very incredibly huge long duplicate.\n\n  a.\n\n  b.\n\n  c.",
            ]
        )
        filters = ScoreFilter(RepeatedParagraphsByCharFilter())

        filtered_data = filters.process(dataset)

        expected_data = DocumentBatch(
            data=pd.DataFrame({"text": ["totally unique", "a.\n\n  a.\n\n  very very very short duplicate."]}),
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    @pytest.mark.parametrize(
        "filter_cls",
        [
            RepeatedLinesFilter,
            RepeatedParagraphsFilter,
            RepeatedLinesByCharFilter,
            RepeatedParagraphsByCharFilter,
        ],
    )
    @pytest.mark.parametrize("empty_input", ["", "   ", "\n", "\n\n", "\t \r\n"])
    def test_repetition_filters_empty_text(self, filter_cls: type, empty_input: str) -> None:
        filt = filter_cls()
        score = filt.score_document(empty_input)
        assert score == 0.0
        assert filt.keep_document(score) is False

    def test_repeatingtopngrams(self) -> None:
        dataset = list_to_dataset(
            [
                "this is a totally fine sentence with no repeat ngrams so we are ok",
                "a b . a b",
                "a a a a a a",
                "totally fine small dupe a b a b",
            ]
        )
        filters = ScoreFilter(RepeatingTopNGramsFilter())

        filtered_data = filters.process(dataset)

        expected_data = DocumentBatch(
            data=pd.DataFrame(
                {
                    "text": [
                        "this is a totally fine sentence with no repeat ngrams so we are ok",
                        "totally fine small dupe a b a b",
                    ]
                }
            ),
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    def test_repeatingduplicatengrams(self) -> None:
        dataset = list_to_dataset(["a a b b a a b b", "totally fine", "a a a a this should be fine as well"])
        filters = ScoreFilter(RepeatingDuplicateNGramsFilter())

        filtered_data = filters.process(dataset)

        expected_data = DocumentBatch(
            data=pd.DataFrame({"text": ["totally fine", "a a a a this should be fine as well"]}),
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    def test_punctuation(self) -> None:
        dataset = list_to_dataset(["not good", "good.", "just\n barely\n fine\n ok\n yep."])
        filters = ScoreFilter(PunctuationFilter(max_num_sentences_without_endmark_ratio=0.8))

        filtered_data = filters.process(dataset)

        expected_data = DocumentBatch(
            data=pd.DataFrame({"text": ["good.", "just\n barely\n fine\n ok\n yep."]}),
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    def test_ellipsis(self) -> None:
        dataset = list_to_dataset(["not good...", "good.", "just...\n barely...\n fine...\n ok...\n yep."])
        filters = ScoreFilter(EllipsisFilter(max_num_lines_ending_with_ellipsis_ratio=0.8))

        filtered_data = filters.process(dataset)

        expected_data = DocumentBatch(
            data=pd.DataFrame({"text": ["good.", "just...\n barely...\n fine...\n ok...\n yep."]}),
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    def test_commonenglishwords(self) -> None:
        dataset = list_to_dataset(["uncommon", "the and", "the and and of to"])
        filters = ScoreFilter(CommonEnglishWordsFilter())

        filtered_data = filters.process(dataset)

        expected_data = DocumentBatch(
            data=pd.DataFrame({"text": ["the and", "the and and of to"]}),
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    def test_wordswithoutalphabets(self) -> None:
        dataset = list_to_dataset(["totally fine", "good good good good !", "@"])
        filters = ScoreFilter(WordsWithoutAlphabetsFilter())

        filtered_data = filters.process(dataset)

        expected_data = DocumentBatch(
            data=pd.DataFrame({"text": ["totally fine", "good good good good !"]}),
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    def test_pornographicurls(self) -> None:
        dataset = list_to_dataset(
            [
                "no url",
                "fine url https://www.nvidia.com/en-us/",
                "bad url https://www.pornhub.com/",
            ]
        )
        filters = ScoreFilter(PornographicUrlsFilter())

        filtered_data = filters.process(dataset)

        expected_data = DocumentBatch(
            data=pd.DataFrame({"text": ["no url", "fine url https://www.nvidia.com/en-us/"]}),
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    def test_histogram(self) -> None:
        dataset = list_to_dataset(
            [
                "This is a perfectly fine English document.",
                "But if you insist that this is written in Chinese,",
                "it's likely that something is fishy.",
                "另一方面，这是一个好的中文文档，",  # noqa: RUF001
                "但你一定要说这是英文文档，",  # noqa: RUF001
                "那很可能有些地方出了差错。",
            ]
        )
        filter1 = ScoreFilter(HistogramFilter(lang="en"))
        filter2 = ScoreFilter(HistogramFilter(lang="zh"))

        filtered_data1 = filter1.process(dataset)
        filtered_data2 = filter2.process(dataset)

        expected_data1 = DocumentBatch(
            data=pd.DataFrame(
                {
                    "text": [
                        "This is a perfectly fine English document.",
                        "But if you insist that this is written in Chinese,",
                        "it's likely that something is fishy.",
                    ]
                }
            ),
            dataset_name="test_1",
        )
        expected_data2 = DocumentBatch(
            data=pd.DataFrame(
                {
                    "text": [
                        "另一方面，这是一个好的中文文档，",  # noqa: RUF001
                        "但你一定要说这是英文文档，",  # noqa: RUF001
                        "那很可能有些地方出了差错。",
                    ]
                }
            ),
            dataset_name="test_1",
        )
        assert all_equal(expected_data1, filtered_data1), f"Expected {expected_data1} but got {filtered_data1}"
        assert all_equal(expected_data2, filtered_data2), f"Expected {expected_data2} but got {filtered_data2}"


class TestTokenCountFilter:
    def test_score_document(self) -> None:
        tokenizer = DummyTokenizer()
        token_filter = TokenCountFilter(tokenizer, min_tokens=2, max_tokens=3)
        text = "another test case"  # Should yield 3 tokens.
        score = token_filter.score_document(text)
        assert score == 3

    def test_keep_document(self) -> None:
        tokenizer = DummyTokenizer()
        token_filter = TokenCountFilter(tokenizer, min_tokens=2, max_tokens=3)
        # Check that a score of 1 (too few) and 4 (too many) are rejected,
        # while scores of 2 and 3 are accepted.
        assert token_filter.keep_document(2)
        assert token_filter.keep_document(3)
        assert not token_filter.keep_document(1)
        assert not token_filter.keep_document(4)

    def test_filter_dataset(self) -> None:
        # Create a dataset of documents with different word counts.
        docs = [
            "hello",  # 1 token
            "hello world",  # 2 tokens
            "this is a test",  # 4 tokens
            "another test case",  # 3 tokens
        ]
        dataset = list_to_dataset(docs, col_name="text")

        tokenizer = DummyTokenizer()
        token_filter = TokenCountFilter(tokenizer, min_tokens=2, max_tokens=3)
        filter_step = ScoreFilter(token_filter, text_field="text")

        filtered_dataset = filter_step.process(dataset)

        # We expect to keep only the documents with exactly 2 or 3 tokens.
        expected_dataset = DocumentBatch(
            data=pd.DataFrame({"text": ["hello world", "another test case"]}),
            dataset_name="test_1",
        )
        assert all_equal(expected_dataset, filtered_dataset)

    def test_filter_dataset_default(self) -> None:
        # Create a dataset of documents with different word counts.
        docs = [
            "hello",  # 1 token
            "hello world",  # 2 tokens
            "this is a test",  # 4 tokens
            "another test case",  # 3 tokens
        ]
        dataset = list_to_dataset(docs, col_name="text")

        tokenizer = DummyTokenizer()
        # Using default settings: min_tokens=0 and max_tokens=inf, so all documents pass.
        token_filter = TokenCountFilter(tokenizer)
        filter_step = ScoreFilter(token_filter, text_field="text")

        filtered_dataset = filter_step.process(dataset)

        # We expect to keep all documents.
        expected_dataset = DocumentBatch(
            data=pd.DataFrame({"text": docs}),
            dataset_name="test_1",
        )
        assert all_equal(expected_dataset, filtered_dataset)


class TestSubstringFilter:
    def test_invalid_position(self) -> None:
        # Creating a SubstringFilter with an invalid position should raise a ValueError.
        with pytest.raises(ValueError):  # noqa: PT011
            SubstringFilter("foo", "middle")

    def test_prefix_mode(self) -> None:
        filter_prefix = SubstringFilter("Hello", "prefix")
        # Positive example: text starts with "Hello".
        text = "Hello world"
        score = filter_prefix.score_document(text)
        assert score == 1
        assert filter_prefix.keep_document(score)
        # Negative example: text does not start with "Hello".
        text2 = "world Hello"
        score2 = filter_prefix.score_document(text2)
        assert score2 == 0
        assert not filter_prefix.keep_document(score2)

    def test_suffix_mode(self) -> None:
        filter_suffix = SubstringFilter("end", "suffix")
        # Positive example: text ends with "end".
        text = "This is the end"
        score = filter_suffix.score_document(text)
        assert score == 1
        assert filter_suffix.keep_document(score)
        # Negative example: text does not end with "end".
        text2 = "The end is near"
        score2 = filter_suffix.score_document(text2)
        assert score2 == 0
        assert not filter_suffix.keep_document(score2)

    def test_any_mode(self) -> None:
        filter_any = SubstringFilter("test", "any")
        # Positive example: text contains "test".
        text = "this is a test string"
        score = filter_any.score_document(text)
        assert score == 1
        assert filter_any.keep_document(score)
        # Negative example: text does not contain "test".
        text2 = "this is a string"
        score2 = filter_any.score_document(text2)
        assert score2 == 0
        assert not filter_any.keep_document(score2)

    def test_filter_dataset_prefix(self) -> None:
        docs = ["Hello world", "world Hello", "Hello everyone", "Not matching"]
        dataset = list_to_dataset(docs, col_name="text")
        filter_prefix = SubstringFilter("Hello", "prefix")
        filter_step = ScoreFilter(filter_prefix, text_field="text")

        filtered_dataset = filter_step.process(dataset)

        # Expect only those records where the text starts with "Hello".
        expected_dataset = DocumentBatch(
            data=pd.DataFrame({"text": ["Hello world", "Hello everyone"]}),
            dataset_name="test_1",
        )

        assert all_equal(expected_dataset, filtered_dataset)

    def test_filter_dataset_suffix(self) -> None:
        docs = [
            "This is the end",  # ends with "end"
            "end of story",  # does not end with "end"
            "ending is good",  # does not end with "end"
            "Not matching end",  # ends with "end"
            "The end",  # ends with "end"
        ]
        dataset = list_to_dataset(docs, col_name="text")
        filter_suffix = SubstringFilter("end", "suffix")
        filter_step = ScoreFilter(filter_suffix, text_field="text")

        filtered_dataset = filter_step.process(dataset)

        # Expect only those records that end with "end".
        expected_dataset = DocumentBatch(
            data=pd.DataFrame({"text": ["This is the end", "Not matching end", "The end"]}),
            dataset_name="test_1",
        )

        assert all_equal(expected_dataset, filtered_dataset)

    def test_filter_dataset_any(self) -> None:
        docs = ["test case", "This is a testcase", "no match here", "another test"]
        dataset = list_to_dataset(docs, col_name="text")
        filter_any = SubstringFilter("test", "any")
        filter_step = ScoreFilter(filter_any, text_field="text")

        filtered_dataset = filter_step.process(dataset)

        # Expect documents that contain "test" anywhere.
        expected_dataset = DocumentBatch(
            data=pd.DataFrame({"text": ["test case", "This is a testcase", "another test"]}),
            dataset_name="test_1",
        )

        assert all_equal(expected_dataset, filtered_dataset)


class TestCodeFilters:
    def test_python_comment_to_code(self) -> None:
        doc_1 = "# Good code\nprint('hello world')"
        doc_2 = "print('bad code')"
        doc_3 = "# Too many\n# comments!"
        doc_4 = "'''Good comment'''\nprint('hello world')"
        dataset = list_to_dataset([doc_1, doc_2, doc_3, doc_4])
        filters = ScoreFilter(PythonCommentToCodeFilter())
        filtered_data = filters.process(dataset)

        expected_data = DocumentBatch(
            data=pd.DataFrame({"text": [doc_1, doc_4]}),
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    def test_general_commment_to_code(self) -> None:
        doc_1 = '// Good code\nprintf("hello world\\n")'
        doc_2 = 'printf("bad code\\n")'
        doc_3 = "// Way far too many\n// comments!"
        doc_4 = '/*\nGood comment\n*/\nprintf("hello world\\n")'
        dataset = list_to_dataset([doc_1, doc_2, doc_3, doc_4])
        filters = ScoreFilter(GeneralCommentToCodeFilter("text/x-c++"))

        filtered_data = filters.process(dataset)

        expected_data = DocumentBatch(
            data=pd.DataFrame({"text": [doc_1, doc_4]}),
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    def test_number_lines_code(self) -> None:
        doc_1 = """print("too short")"""
        doc_2 = """print("just")
        print("right")"""
        doc_3 = """print("way")
        print("too")
        print("long")
        print("!")"""
        dataset = list_to_dataset([doc_1, doc_2, doc_3])
        filters = ScoreFilter(NumberOfLinesOfCodeFilter(min_lines=2, max_lines=3))

        filtered_data = filters.process(dataset)

        expected_data = DocumentBatch(
            data=pd.DataFrame({"text": [doc_2]}),
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    def test_xml_header(self) -> None:
        dataset = list_to_dataset(["no header", "<?xml version=1.0>", "slightly offset <?xml version="])
        filters = ScoreFilter(XMLHeaderFilter())

        filtered_data = filters.process(dataset)

        expected_data = DocumentBatch(
            data=pd.DataFrame({"text": ["no header"]}),
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    def test_alpha(self) -> None:
        dataset = list_to_dataset(["full of alphabet", "<>?$#@!", "mixed <>"])
        filters = ScoreFilter(AlphaFilter())

        filtered_data = filters.process(dataset)

        expected_data = DocumentBatch(
            data=pd.DataFrame({"text": ["full of alphabet", "mixed <>"]}),
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    def test_html_boilerplate(self) -> None:
        good_doc = """
        <!DOCTYPE html>
        <html>
        <head>
            <title>Sample Webpage</title>
        </head>
        <body>
            <h1>Welcome to my sample webpage</h1>
            <p>This is a very fun paragraph on my sample webpage.</p>
        </body>
        </html>
        """
        boilerplate_heavy_doc = """
        <!DOCTYPE html>
        <html>
        <head>
            <title>Boilerplate Webpage</title>
        </head>
        <body>
            <h1><span>Welcome</span> <span>to</span> <span>my</span> <span>boilerplate</span> <span>webpage</span></h1>
            <div>
                <div>
                    <div><p>hi</p></div>
                </div>
                <div>
                    <div><p>hi</p></div>
                </div>
            </div>
        </body>
        </html>
        """
        small_doc = """
            <!DOCTYPE html>
            <html><body>hello world</body></html>
        """
        dataset = list_to_dataset([good_doc, boilerplate_heavy_doc, small_doc])
        filters = ScoreFilter(HTMLBoilerplateFilter())

        filtered_data = filters.process(dataset)

        expected_data = DocumentBatch(
            data=pd.DataFrame({"text": [good_doc]}),
            dataset_name="test_1",
        )
        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    @pytest.fixture
    def per_extension_filter(self) -> PerExtensionFilter:
        metadata_file = os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "..",
                "..",
                "..",
                "..",
                "nemo_curator",
                "utils",
                "code_meta.csv",
            )
        )

        return PerExtensionFilter("c++", "cpp", metadata_file=metadata_file)

    def test_per_extension_filter(self, per_extension_filter: PerExtensionFilter) -> None:
        good_cpp = """
        #include <iostream>
        using namespace std;
        int main() {
            cout << "Hello World!" << endl;
            return 0;
        };
        """
        dataset = list_to_dataset([good_cpp])
        filters = ScoreFilter(per_extension_filter)

        filtered_data = filters.process(dataset)

        expected_data = DocumentBatch(
            data=pd.DataFrame({"text": [good_cpp]}),
            dataset_name="test_1",
        )

        assert all_equal(expected_data, filtered_data), f"Expected {expected_data} but got {filtered_data}"

    @pytest.mark.parametrize(
        "content,expected",  # noqa: PT006
        [
            ("", (0, 0.0)),
            ("\n", (0, 0.0)),
            ("abc\n", (3, 1.5)),
            ("Lorem ipsum \ndolor sit amet,", (15, 13.5)),
        ],
    )
    def test_line_statistics(
        self, per_extension_filter: PerExtensionFilter, content: str, expected: tuple[int, float]
    ) -> None:
        line_statistics = per_extension_filter._line_statistics(content)
        assert line_statistics == expected, f"Expected {expected} but got {line_statistics}"
