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

"""Unit tests for ReassemblyStage (coarse and fine modes)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from nemo_curator.stages.text.experimental.translation.stages.reassembly import (
    _INTERNAL_COLUMNS,
    ReassemblyStage,
)
from nemo_curator.stages.text.experimental.translation.stages.segmentation import SegmentationStage
from nemo_curator.stages.text.io.reader.jsonl import JsonlReaderStage
from nemo_curator.tasks import DocumentBatch, FileGroupTask

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_batch(texts: list[str], **extra_columns: list) -> DocumentBatch:
    """Build a minimal DocumentBatch from a list of text strings."""
    data = {"text": texts}
    data.update(extra_columns)
    df = pd.DataFrame(data)
    return DocumentBatch(data=df, dataset_name="test")


def _segment_and_add_translations(
    texts: list[str],
    mode: str = "coarse",
    translate_fn: Callable[[str], str] | None = None,
    extra_columns: dict | None = None,
) -> DocumentBatch:
    """Segment texts, then add a _translated column (identity or custom).

    Returns a DocumentBatch ready for ReassemblyStage.process().
    """
    data = {"text": texts}
    if extra_columns:
        data.update(extra_columns)
    df = pd.DataFrame(data)
    batch = DocumentBatch(data=df, dataset_name="test")

    seg_stage = SegmentationStage(source_lang="en", mode=mode)
    segmented = seg_stage.process(batch)
    seg_df = segmented.to_pandas()

    if translate_fn is None:
        # Identity translation: _translated == _seg_segments
        seg_df["_translated"] = seg_df["_seg_segments"]
    else:
        seg_df["_translated"] = seg_df["_seg_segments"].apply(translate_fn)

    return DocumentBatch(
        data=seg_df,
        dataset_name=segmented.dataset_name,
        _metadata=segmented._metadata,
        _stage_perf=segmented._stage_perf,
    )


# ---------------------------------------------------------------------------
# spaCy availability check for fine-mode tests
# ---------------------------------------------------------------------------

_SPACY_AVAILABLE = False
try:
    import spacy

    try:
        spacy.load("en_core_web_sm")
        _SPACY_AVAILABLE = True
    except OSError:
        pass
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Coarse reassembly tests
# ---------------------------------------------------------------------------


class TestCoarseReassembly:
    """Tests for coarse-mode reassembly."""

    def test_coarse_reassembly(self) -> None:
        """Reassemble coarse-segmented text with identity translations."""
        text = "Hello world\nThis is a test\nGoodbye"
        translated_batch = _segment_and_add_translations([text], mode="coarse")

        stage = ReassemblyStage()
        result = stage.process(translated_batch)
        df = result.to_pandas()

        assert len(df) == 1
        assert df.iloc[0]["translated_text"] == text

    def test_coarse_reassembly_with_real_translations(self) -> None:
        """Reassemble with actual different translations substituted."""
        text = "Hello world\n---\nGoodbye"
        translated_batch = _segment_and_add_translations(
            [text],
            mode="coarse",
            translate_fn=lambda s: f"[TR:{s}]",
        )

        stage = ReassemblyStage()
        result = stage.process(translated_batch)
        df = result.to_pandas()

        assert len(df) == 1
        reassembled = df.iloc[0]["translated_text"]
        # "---" is non-translatable and should be preserved verbatim
        assert "---" in reassembled
        # Translated segments should have the [TR:...] wrapper
        assert "[TR:Hello world]" in reassembled
        assert "[TR:Goodbye]" in reassembled
        # Full structure preserved
        assert reassembled == "[TR:Hello world]\n---\n[TR:Goodbye]"


# ---------------------------------------------------------------------------
# Fine reassembly tests
# ---------------------------------------------------------------------------


class TestFineReassembly:
    """Tests for fine-mode reassembly."""

    @pytest.mark.skipif(not _SPACY_AVAILABLE, reason="spaCy en_core_web_sm not available")
    def test_fine_reassembly(self) -> None:
        """Reassemble fine-segmented text with identity translations."""
        text = "Hello world. This is a test. Goodbye."
        translated_batch = _segment_and_add_translations([text], mode="fine")

        stage = ReassemblyStage()
        result = stage.process(translated_batch)
        df = result.to_pandas()

        assert len(df) == 1
        # Identity translation should reconstruct the original text
        assert df.iloc[0]["translated_text"] == text


# ---------------------------------------------------------------------------
# Round-trip tests
# ---------------------------------------------------------------------------


class TestRoundTrip:
    """Segment then reassemble with identity translation should produce original text."""

    def test_round_trip_coarse(self) -> None:
        """Coarse segment -> identity translate -> reassemble == original."""
        text = "First line\n```python\ncode here\n```\n  Indented line\n\nLast line"
        translated_batch = _segment_and_add_translations([text], mode="coarse")

        stage = ReassemblyStage()
        result = stage.process(translated_batch)
        df = result.to_pandas()

        assert len(df) == 1
        assert df.iloc[0]["translated_text"] == text

    @pytest.mark.skipif(not _SPACY_AVAILABLE, reason="spaCy en_core_web_sm not available")
    def test_round_trip_fine(self) -> None:
        """Fine segment -> identity translate -> reassemble == original."""
        text = "This is sentence one. And here is sentence two! What about three?"
        translated_batch = _segment_and_add_translations([text], mode="fine")

        stage = ReassemblyStage()
        result = stage.process(translated_batch)
        df = result.to_pandas()

        assert len(df) == 1
        assert df.iloc[0]["translated_text"] == text


# ---------------------------------------------------------------------------
# Column management tests
# ---------------------------------------------------------------------------


class TestColumnManagement:
    """Tests for column preservation and cleanup."""

    def test_preserves_original_columns(self) -> None:
        """Columns from the input batch (e.g., 'id') are preserved in output."""
        texts = ["Hello\nWorld"]
        translated_batch = _segment_and_add_translations(
            texts,
            mode="coarse",
            extra_columns={"id": [42]},
        )

        stage = ReassemblyStage()
        result = stage.process(translated_batch)
        df = result.to_pandas()

        assert "id" in df.columns
        assert df.iloc[0]["id"] == 42

    def test_drops_internal_columns(self) -> None:
        """_seg_* and _translated columns are removed from output."""
        texts = ["Hello\nWorld"]
        translated_batch = _segment_and_add_translations(texts, mode="coarse")

        stage = ReassemblyStage()
        result = stage.process(translated_batch)
        df = result.to_pandas()

        for col in _INTERNAL_COLUMNS:
            assert col not in df.columns

    def test_inputs_outputs(self) -> None:
        """inputs() and outputs() return correct column declarations."""
        stage = ReassemblyStage(output_field="tgt_text")

        resource_kind, input_cols = stage.inputs()
        assert resource_kind == ["data"]
        assert set(input_cols) == {"_translated", "_seg_metadata", "_seg_doc_id"}

        resource_kind, output_cols = stage.outputs()
        assert resource_kind == ["data"]
        assert output_cols == ["tgt_text", "translation_time", "translation_errors"]


# ---------------------------------------------------------------------------
# Edge-case tests
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Tests for edge cases and multi-document batches."""

    def test_empty_batch(self) -> None:
        """Empty DataFrame is handled gracefully."""
        df = pd.DataFrame(
            {
                "_seg_segments": pd.Series(dtype="str"),
                "_seg_metadata": pd.Series(dtype="str"),
                "_seg_doc_id": pd.Series(dtype="int"),
                "_translated": pd.Series(dtype="str"),
                "text": pd.Series(dtype="str"),
            }
        )
        batch = DocumentBatch(data=df, dataset_name="test")

        stage = ReassemblyStage()
        result = stage.process(batch)
        result_df = result.to_pandas()

        assert result_df.empty

    def test_multiple_documents(self) -> None:
        """Reassembly groups correctly by _seg_doc_id with multiple docs."""
        texts = [
            "Doc one line A\nDoc one line B",
            "Doc two single line",
            "Line X\n---\nLine Y",
        ]
        translated_batch = _segment_and_add_translations(
            texts,
            mode="coarse",
            extra_columns={"id": [10, 20, 30]},
        )

        stage = ReassemblyStage()
        result = stage.process(translated_batch)
        df = result.to_pandas()

        assert len(df) == 3

        # Each document should be reconstructed exactly (identity translation)
        assert df.iloc[0]["translated_text"] == texts[0]
        assert df.iloc[1]["translated_text"] == texts[1]
        assert df.iloc[2]["translated_text"] == texts[2]

        # Original 'id' column should be preserved
        assert list(df["id"]) == [10, 20, 30]

        # No internal columns remain
        for col in _INTERNAL_COLUMNS:
            assert col not in df.columns

    def test_wildcard_list_field_replaced_in_place(self) -> None:
        """Wildcard paths over list roots are reassembled back into the source schema."""
        df = pd.DataFrame(
            {
                "messages": [
                    [
                        {"role": "user", "content": "Hello"},
                        {"role": "assistant", "content": "Hi there"},
                    ]
                ]
            }
        )
        batch = DocumentBatch(data=df, dataset_name="test")

        segmented = SegmentationStage(
            source_lang="en",
            text_field="messages.*.content",
            mode="coarse",
        ).process(batch)
        seg_df = segmented.to_pandas()
        seg_df["_translated"] = ["Hola", "Que tal"]
        translated_batch = DocumentBatch(
            data=seg_df,
            dataset_name=segmented.dataset_name,
            _metadata=segmented._metadata,
            _stage_perf=segmented._stage_perf,
        )

        result = ReassemblyStage(
            text_field="messages.*.content",
            replace_source_fields=True,
            emit_metadata_helpers=True,
        ).process(translated_batch)
        result_df = result.to_pandas()

        assert result_df.iloc[0]["messages"][0]["content"] == "Hola"
        assert result_df.iloc[0]["messages"][1]["content"] == "Que tal"
        assert result_df.iloc[0]["translated_text"][0]["content"] == "Hola"

        translation_map = json.loads(result_df.iloc[0]["_translation_map"])
        segmented_map = json.loads(result_df.iloc[0]["_segmented_translation_map"])
        assert translation_map["content"] == ["Hola", "Que tal"]
        assert segmented_map["content"][0]["src"] == "Hello"

    def test_wildcard_field_from_jsonl_reader_round_trip(self, tmp_path: Path) -> None:
        """``messages.*.content`` is segmented and reassembled on a default JsonlReaderStage batch."""
        path = tmp_path / "chat.jsonl"
        record = {
            "id": 1,
            "messages": [
                {"role": "user", "content": "What is the capital of France?"},
                {"role": "assistant", "content": "The capital of France is Paris."},
            ],
        }
        path.write_text(json.dumps(record) + "\n")
        batch = JsonlReaderStage().process(FileGroupTask(dataset_name="test", data=[str(path)], _metadata={}))
        assert isinstance(batch.to_pandas().iloc[0]["messages"], np.ndarray)

        segmented = SegmentationStage(source_lang="en", text_field="messages.*.content", mode="coarse").process(batch)
        seg_df = segmented.to_pandas()
        assert list(seg_df["_seg_segments"]) == ["What is the capital of France?", "The capital of France is Paris."]
        seg_df["_translated"] = ["Cual es la capital de Francia?", "La capital de Francia es Paris."]

        result_df = (
            ReassemblyStage(text_field="messages.*.content", replace_source_fields=True)
            .process(DocumentBatch(data=seg_df, dataset_name="test"))
            .to_pandas()
        )
        expected = [
            {"role": "user", "content": "Cual es la capital de Francia?"},
            {"role": "assistant", "content": "La capital de Francia es Paris."},
        ]
        assert result_df.iloc[0]["messages"] == expected
        assert result_df.iloc[0]["translated_text"] == expected

    def test_faith_score_aggregation_present_and_missing(self) -> None:
        """FAITH scores, parse failures, and per-segment JSON are aggregated accurately without iterrows."""
        meta = json.dumps({"mode": "coarse", "template": [None, None], "leading_spaces": ["", ""]})
        meta_single = json.dumps({"mode": "coarse", "template": [None], "leading_spaces": [""]})
        df = pd.DataFrame(
            {
                "id": [10, 10, 20, 20, 30],
                "_seg_segments": ["a1", "a2", "b1", "b2", "c1"],
                "_seg_metadata": [meta, meta, meta, meta, meta_single],
                "_seg_doc_id": [1, 1, 2, 2, 3],
                "_translated": ["t1", "t2", "u1", "u2", "v1"],
                "_translation_time": [0.1, 0.2, 0.3, np.nan, 0.4],
                "faith_fluency": [4.0, 5.0, 0.0, None, 0.0],
                "faith_accuracy": [3.0, 4.0, 0.0, 0.0, 0.0],
                "faith_idiomaticity": [0.0, 0.0, 4.5, 3.5, 0.0],
                "faith_terminology": [5.0, 5.0, 0.0, 0.0, 0.0],
                "faith_handling_of_format": [2.0, 4.0, 0.0, 0.0, 0.0],
                "faith_parse_failed": [False, True, False, False, True],
            }
        )
        stage = ReassemblyStage(aggregate_faith_scores=True)
        res = stage.process(DocumentBatch(data=df, dataset_name="test")).to_pandas()

        assert res.loc[0, "translation_time"] == pytest.approx(0.3)
        assert res.loc[1, "translation_time"] == pytest.approx(0.3)
        assert res.loc[0, "faith_fluency"] == pytest.approx(4.5)
        assert res.loc[0, "faith_accuracy"] == pytest.approx(3.5)
        assert res.loc[0, "faith_idiomaticity"] == pytest.approx(0.0)
        assert res.loc[0, "faith_terminology"] == pytest.approx(5.0)
        assert res.loc[0, "faith_handling_of_format"] == pytest.approx(3.0)
        assert res.loc[0, "faith_avg"] == pytest.approx((4.5 + 3.5 + 5.0 + 3.0) / 4)
        assert bool(res.loc[0, "faith_parse_failed"]) is True
        assert bool(res.loc[1, "faith_parse_failed"]) is False
        assert res.loc[1, "faith_fluency"] == 0.0
        assert res.loc[2, "faith_avg"] == 0.0
        assert bool(res.loc[2, "faith_parse_failed"]) is True

        seg_scores_0 = json.loads(res.loc[0, "faith_segment_scores"])
        assert len(seg_scores_0) == 2
        assert seg_scores_0[0]["Fluency"] == 4.0
        assert seg_scores_0[1]["Accuracy"] == 4.0

        # When FAITH columns are absent, default zero/false/empty columns are emitted
        no_faith_res = stage.process(
            DocumentBatch(data=df.drop(columns=[c for c in df.columns if c.startswith("faith_")]), dataset_name="test")
        ).to_pandas()
        assert no_faith_res.loc[0, "faith_avg"] == 0.0
        assert bool(no_faith_res.loc[0, "faith_parse_failed"]) is False
        assert no_faith_res.loc[0, "faith_segment_scores"] == "[]"

    def test_skip_mode_errors_helpers_and_unsorted_index(self) -> None:
        """Skip mode, translation errors, missing optional columns, and non-monotonic indices work cleanly."""
        meta_skip = json.dumps({"mode": "skip"})
        meta_doc = json.dumps({"mode": "coarse", "template": [None, None], "leading_spaces": ["", ""]})
        df = pd.DataFrame(
            {
                "id": [2, 2, 1],
                "text": ["orig_s1", "orig_s2", "orig_skip"],
                "_seg_segments": ["s1", "s2", "skip_seg"],
                "_seg_metadata": [meta_doc, meta_doc, meta_skip],
                "_seg_doc_id": [2, 2, 1],
                "_translated": ["second_part", "first_part", "ignored"],
                "_translation_error": ["err_b", "   ", "err_a"],
            },
            index=[100, 5, 50],
        )
        stage = ReassemblyStage(replace_source_fields=True, emit_metadata_helpers=True)
        res = stage.process(DocumentBatch(data=df, dataset_name="test")).to_pandas()

        assert list(res["_seg_doc_id"]) if "_seg_doc_id" in res.columns else list(res["id"]) == [1, 2]
        assert res.loc[0, "translated_text"] == ""
        assert res.loc[0, "_translation_map"] == "{}"
        assert res.loc[0, "translation_time"] == 0.0
        assert res.loc[0, "translation_errors"] == "err_a"
        # Non-monotonic index: row at index 5 ("first_part") precedes row at index 100 ("second_part")
        assert res.loc[1, "translated_text"] == "first_part\nsecond_part"
        assert res.loc[1, "text"] == "first_part\nsecond_part"
        assert res.loc[1, "translation_errors"] == "err_b"
        assert json.loads(res.loc[1, "_translation_map"]) == {"text": "first_part\nsecond_part"}

        # All-null _seg_doc_id produces empty output with expected schema
        all_null_df = df.copy()
        all_null_df["_seg_doc_id"] = [None, None, None]
        empty_res = stage.process(DocumentBatch(data=all_null_df, dataset_name="test")).to_pandas()
        assert empty_res.empty
        assert "translated_text" in empty_res.columns

    def test_fine_mode_reassembly_without_spacy(self) -> None:
        """Fine-mode metadata reassembles translatable units and separators directly."""
        fine_meta = json.dumps(
            {
                "mode": "fine",
                "units": [
                    {"original": "Hello", "separator": " ", "translatable": True},
                    {"original": "---", "separator": " ", "translatable": False},
                    {"original": "World", "separator": "!", "translatable": True},
                ],
            }
        )
        df = pd.DataFrame(
            {
                "id": [1, 1],
                "text": ["Hello", "World"],
                "_seg_segments": ["Hello", "World"],
                "_seg_metadata": [fine_meta, fine_meta],
                "_seg_doc_id": [1, 1],
                "_translated": ["Bonjour", "Monde"],
            }
        )
        stage = ReassemblyStage(replace_source_fields=True, emit_metadata_helpers=True)
        res = stage.process(DocumentBatch(data=df, dataset_name="test")).to_pandas()
        assert res.loc[0, "translated_text"] == "Bonjour --- Monde!"
        assert res.loc[0, "text"] == "Bonjour --- Monde!"
        seg_map = json.loads(res.loc[0, "_segmented_translation_map"])
        assert seg_map == {"text": [{"src": "Hello", "tgt": "Bonjour"}, {"src": "World", "tgt": "Monde"}]}

    def test_faith_rounding_exact_parity_and_missing_source_column_replacement(self) -> None:
        """FAITH rounding matches Python round(2.675, 2) == 2.67 and replace_source_fields adds missing text col."""
        meta = json.dumps({"mode": "coarse", "template": [None, None], "leading_spaces": ["", ""]})
        df = pd.DataFrame(
            {
                "_seg_metadata": [meta, meta],
                "_seg_doc_id": [1, 1],
                "_translated": ["Part1", "Part2"],
                "faith_fluency": [2.67, 2.68],
                "faith_accuracy": [2.67, 2.68],
                "faith_idiomaticity": [2.67, 2.68],
                "faith_terminology": [2.67, 2.68],
                "faith_handling_of_format": [2.67, 2.68],
            }
        )
        stage = ReassemblyStage(replace_source_fields=True, aggregate_faith_scores=True)
        res = stage.process(DocumentBatch(data=df, dataset_name="test")).to_pandas()
        # (2.67 + 2.68) / 2 == 2.675 -> Python round(2.675, 2) is 2.67 (whereas np.round gives 2.68)
        assert res.loc[0, "faith_fluency"] == round((2.67 + 2.68) / 2, 2)
        assert res.loc[0, "faith_fluency"] < 2.675
        assert res.loc[0, "faith_avg"] == 2.67
        # Standalone batch omitted 'text'; replace_source_fields=True must still emit 'text'
        assert "text" in res.columns
        assert res.loc[0, "text"] == "Part1\nPart2"
