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

"""Reassemble translated segments back into document rows."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.text.experimental.translation.utils.field_paths import (
    is_wildcard_path,
    parse_structured_value,
    set_nested_fields,
)
from nemo_curator.tasks.document import DocumentBatch

_INTERNAL_COLUMNS = {
    "_seg_segments",
    "_seg_metadata",
    "_seg_doc_id",
    "_translated",
    "_translation_time",
    "_translation_error",
}

_FAITH_SCORE_COLUMNS = {
    "faith_fluency": "Fluency",
    "faith_accuracy": "Accuracy",
    "faith_idiomaticity": "Idiomaticity",
    "faith_terminology": "Terminology",
    "faith_handling_of_format": "Handling_of_Format",
}

_OUTPUT_COLUMN_DTYPES = {
    "translation_time": "float64",
    "faith_fluency": "float64",
    "faith_accuracy": "float64",
    "faith_idiomaticity": "float64",
    "faith_terminology": "float64",
    "faith_handling_of_format": "float64",
    "faith_avg": "float64",
    "faith_parse_failed": "bool",
}


def _compute_doc_group_bounds(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Sort segment rows stably by (_seg_doc_id asc, original index asc) and compute group bounds."""
    doc_col = df["_seg_doc_id"]
    if doc_col.hasnans:
        df = df.loc[doc_col.notna()]
        if df.empty:
            empty_idx = np.empty(0, dtype=np.intp)
            return df, empty_idx, empty_idx, empty_idx

    n = len(df)
    doc_s = df["_seg_doc_id"]
    doc_key = pd.factorize(doc_s, sort=True, use_na_sentinel=True)[0] if doc_s.hasnans else doc_s.to_numpy()

    if df.index.is_monotonic_increasing:
        index_rank = np.arange(n, dtype=np.intp)
    else:
        index_rank = np.argsort(np.argsort(df.index.to_numpy(), kind="mergesort"), kind="mergesort")

    order = np.lexsort((index_rank, doc_key))
    sorted_docs = doc_key[order]

    if n == 1:
        return df, order, np.array([0], dtype=np.intp), np.array([1], dtype=np.intp)

    changes = np.empty(n, dtype=np.bool_)
    changes[0] = True
    changes[1:] = sorted_docs[1:] != sorted_docs[:-1]
    group_starts = np.flatnonzero(changes)
    group_ends = np.empty_like(group_starts)
    group_ends[:-1] = group_starts[1:]
    group_ends[-1] = n
    return df, order, group_starts, group_ends


def _aggregate_translation_times(
    df: pd.DataFrame,
    order: np.ndarray,
    group_starts: np.ndarray,
    group_ids: np.ndarray,
) -> np.ndarray:
    """Sum ``_translation_time`` per document group in vectorized NumPy."""
    num_groups = len(group_starts)
    if "_translation_time" not in df.columns:
        return np.zeros(num_groups, dtype=np.float64)

    time_s = df["_translation_time"]
    if not time_s.hasnans:
        try:
            time_arr = time_s.to_numpy(dtype=np.float64, copy=False)
            return np.add.reduceat(time_arr[order], group_starts)
        except (TypeError, ValueError):
            pass

    sorted_times = time_s.iloc[order]
    return sorted_times.groupby(group_ids, sort=False).sum().to_numpy(dtype=np.float64)


def _aggregate_translation_errors(
    errors_col: pd.Series | None,
    order: np.ndarray,
    starts: list[int],
    ends: list[int],
) -> list[str]:
    """Aggregate non-empty translation error messages per document group."""
    num_groups = len(starts)
    if errors_col is None:
        return [""] * num_groups

    raw_list = errors_col.to_numpy()[order].tolist()
    if not any(err and str(err).strip() for err in raw_list):
        return [""] * num_groups

    out: list[str] = []
    for s, e in zip(starts, ends, strict=True):
        errs = [str(val) for val in raw_list[s:e] if val and str(val).strip()]
        out.append("; ".join(errs))
    return out


def _to_faith_float_array(series: pd.Series) -> np.ndarray:
    if not series.hasnans:
        try:
            return series.to_numpy(dtype=np.float64, copy=False)
        except (TypeError, ValueError):
            pass
    return pd.to_numeric(series, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)


def _average_positive_reduceat(values: np.ndarray, group_starts: np.ndarray) -> np.ndarray:
    """Average strictly positive values per group using Python float rounding semantics."""
    pos_vals = np.where(values > 0.0, values, 0.0)
    pos_counts = np.add.reduceat((values > 0.0).astype(np.int64), group_starts)
    pos_sums = np.add.reduceat(pos_vals, group_starts)
    raw_avgs = np.where(pos_counts > 0, pos_sums / np.maximum(pos_counts, 1), 0.0)
    return np.fromiter((round(val, 2) for val in raw_avgs.tolist()), dtype=np.float64, count=len(raw_avgs))


def _compute_faith_avg_array(dim_matrix: np.ndarray) -> np.ndarray:
    """Compute document-level ``faith_avg`` as the mean of strictly positive averaged dimensions."""
    non_zero_mask = dim_matrix > 0.0
    non_zero_counts = non_zero_mask.sum(axis=1)
    sums = np.where(non_zero_mask, dim_matrix, 0.0).sum(axis=1)
    return np.where(non_zero_counts > 0, sums / np.maximum(non_zero_counts, 1), 0.0)


def _aggregate_faith_columns(
    df: pd.DataFrame,
    order: np.ndarray,
    group_starts: np.ndarray,
    starts: list[int],
    ends: list[int],
) -> dict[str, Any]:
    """Vectorize FAITH score averaging, parse-failure flags, and per-segment JSON serialization."""
    num_groups = len(group_starts)
    if not set(_FAITH_SCORE_COLUMNS).issubset(df.columns):
        return {
            "faith_fluency": np.zeros(num_groups, dtype=np.float64),
            "faith_accuracy": np.zeros(num_groups, dtype=np.float64),
            "faith_idiomaticity": np.zeros(num_groups, dtype=np.float64),
            "faith_terminology": np.zeros(num_groups, dtype=np.float64),
            "faith_handling_of_format": np.zeros(num_groups, dtype=np.float64),
            "faith_avg": np.zeros(num_groups, dtype=np.float64),
            "faith_parse_failed": np.zeros(num_groups, dtype=np.bool_),
            "faith_segment_scores": ["[]"] * num_groups,
        }

    col_names = list(_FAITH_SCORE_COLUMNS.keys())
    faith_keys = list(_FAITH_SCORE_COLUMNS.values())
    sorted_arrays = [_to_faith_float_array(df[col])[order] for col in col_names]
    averaged_cols = [_average_positive_reduceat(arr, group_starts) for arr in sorted_arrays]
    dim_matrix = np.column_stack(averaged_cols)
    faith_avg = _compute_faith_avg_array(dim_matrix)

    if "faith_parse_failed" in df.columns:
        parse_failed_arr = (
            df["faith_parse_failed"].astype("boolean").fillna(value=False).to_numpy(dtype=np.bool_)[order]
        )
        any_parse_failed = np.logical_or.reduceat(parse_failed_arr, group_starts)
    else:
        any_parse_failed = np.zeros(num_groups, dtype=np.bool_)

    sorted_lists = [arr.tolist() for arr in sorted_arrays]
    segment_scores_json = [
        json.dumps(
            [
                {
                    faith_keys[0]: fl,
                    faith_keys[1]: ac,
                    faith_keys[2]: id_,
                    faith_keys[3]: tm,
                    faith_keys[4]: hf,
                }
                for fl, ac, id_, tm, hf in zip(
                    sorted_lists[0][s:e],
                    sorted_lists[1][s:e],
                    sorted_lists[2][s:e],
                    sorted_lists[3][s:e],
                    sorted_lists[4][s:e],
                    strict=True,
                )
            ],
            ensure_ascii=False,
        )
        for s, e in zip(starts, ends, strict=True)
    ]

    return {
        "faith_fluency": averaged_cols[0],
        "faith_accuracy": averaged_cols[1],
        "faith_idiomaticity": averaged_cols[2],
        "faith_terminology": averaged_cols[3],
        "faith_handling_of_format": averaged_cols[4],
        "faith_avg": faith_avg,
        "faith_parse_failed": any_parse_failed,
        "faith_segment_scores": segment_scores_json,
    }


def _assemble_output_frame(
    base_series: dict[str, pd.Series],
    column_overrides: dict[str, list[Any]],
    extra_columns: dict[str, Any],
) -> pd.DataFrame:
    """Build output DataFrame preserving original column order, dtypes, and in-place field updates."""
    return pd.DataFrame(
        {
            **{col: column_overrides.get(col, series.array) for col, series in base_series.items()},
            **{col: values for col, values in column_overrides.items() if col not in base_series},
            **extra_columns,
        }
    )


@dataclass(slots=True)
class _PreparedBatch:
    base_series: dict[str, pd.Series]
    translation_times: np.ndarray
    translation_errors: list[str]
    starts_list: list[int]
    ends_list: list[int]


@dataclass(slots=True)
class _GroupContext:
    base_values: dict[str, list[Any]]
    group_index: int


@dataclass(slots=True)
class _GroupBatchSlice:
    size: int
    raw_metadata: str
    translation_time: float
    translation_errors: str


@dataclass
class ReassemblyStage(ProcessingStage[DocumentBatch, DocumentBatch]):
    """Collapse segment rows back into one row per document."""

    name: str = "ReassemblyStage"
    text_field: str = "text"
    output_field: str = "translated_text"
    replace_source_fields: bool = False
    emit_metadata_helpers: bool = False
    aggregate_faith_scores: bool = False

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], ["_translated", "_seg_metadata", "_seg_doc_id"]

    def outputs(self) -> tuple[list[str], list[str]]:
        out_cols = [self.output_field, "translation_time", "translation_errors"]
        if self.emit_metadata_helpers:
            out_cols.extend(["_translation_map", "_segmented_translation_map"])
        if self.aggregate_faith_scores:
            out_cols.extend(
                [
                    "faith_fluency",
                    "faith_accuracy",
                    "faith_idiomaticity",
                    "faith_terminology",
                    "faith_handling_of_format",
                    "faith_avg",
                    "faith_parse_failed",
                    "faith_segment_scores",
                ]
            )
        return ["data"], out_cols

    def _empty_output_batch(self, df: pd.DataFrame, batch: DocumentBatch) -> DocumentBatch:
        base_cols = [col for col in df.columns if col not in _INTERNAL_COLUMNS]
        out_df = df.loc[:, base_cols].iloc[0:0].reset_index(drop=True)
        for col in self.outputs()[1]:
            if col not in out_df.columns:
                out_df[col] = pd.Series(dtype=_OUTPUT_COLUMN_DTYPES.get(col, "object"))
        return DocumentBatch(
            dataset_name=batch.dataset_name,
            data=out_df,
            _metadata=batch._metadata,
            _stage_perf=batch._stage_perf,
        )

    def _reassemble_non_empty(self, df: pd.DataFrame, batch: DocumentBatch) -> DocumentBatch:
        filtered_df, order, group_starts, group_ends = _compute_doc_group_bounds(df)
        if len(group_starts) == 0:
            return self._empty_output_batch(df, batch)

        starts_list = group_starts.tolist()
        ends_list = group_ends.tolist()
        group_ids = np.repeat(np.arange(len(group_starts), dtype=np.intp), group_ends - group_starts)

        base_cols = [col for col in filtered_df.columns if col not in _INTERNAL_COLUMNS]
        first_indices = order[group_starts]
        base_series = {col: filtered_df[col].take(first_indices) for col in base_cols}

        translation_times = _aggregate_translation_times(filtered_df, order, group_starts, group_ids)
        translation_errors = _aggregate_translation_errors(
            filtered_df["_translation_error"] if "_translation_error" in filtered_df.columns else None,
            order,
            starts_list,
            ends_list,
        )

        meta_list = filtered_df["_seg_metadata"].to_numpy()[order].tolist()
        translated_list = filtered_df["_translated"].to_numpy()[order].tolist()
        prepared = _PreparedBatch(
            base_series=base_series,
            translation_times=translation_times,
            translation_errors=translation_errors,
            starts_list=starts_list,
            ends_list=ends_list,
        )

        output_field_vals, helper_maps, column_overrides = self._reassemble_all_groups(
            prepared, meta_list, translated_list
        )

        extra_columns: dict[str, Any] = {
            "translation_time": translation_times,
            "translation_errors": translation_errors,
        }
        if self.output_field not in base_series:
            extra_columns[self.output_field] = output_field_vals
        else:
            column_overrides[self.output_field] = output_field_vals
        extra_columns.update(helper_maps)
        if self.aggregate_faith_scores:
            extra_columns.update(_aggregate_faith_columns(filtered_df, order, group_starts, starts_list, ends_list))

        out_df = _assemble_output_frame(base_series, column_overrides, extra_columns)
        return DocumentBatch(
            dataset_name=batch.dataset_name,
            data=out_df,
            _metadata=batch._metadata,
            _stage_perf=batch._stage_perf,
        )

    def _reassemble_all_groups(
        self,
        prepared: _PreparedBatch,
        meta_list: list[str],
        translated_list: list[str],
    ) -> tuple[list[Any], dict[str, list[Any]], dict[str, list[Any]]]:
        num_groups = len(prepared.starts_list)
        output_field_vals: list[Any] = [None] * num_groups
        helper_maps: dict[str, list[Any]] = {}
        if self.emit_metadata_helpers:
            helper_maps["_translation_map"] = [""] * num_groups
            helper_maps["_segmented_translation_map"] = [""] * num_groups

        base_value_lookups = {col: series.tolist() for col, series in prepared.base_series.items()}
        column_overrides: dict[str, list[Any]] = {}

        for gi, (s, e) in enumerate(zip(prepared.starts_list, prepared.ends_list, strict=True)):
            ctx = _GroupContext(base_values=base_value_lookups, group_index=gi)
            group_slice = _GroupBatchSlice(
                size=e - s,
                raw_metadata=meta_list[s],
                translation_time=float(prepared.translation_times[gi]),
                translation_errors=prepared.translation_errors[gi],
            )
            out_row, overrides = self._reassemble_group_values(ctx, group_slice, translated_list[s:e])
            output_field_vals[gi] = out_row[self.output_field]
            if self.emit_metadata_helpers:
                helper_maps["_translation_map"][gi] = out_row["_translation_map"]
                helper_maps["_segmented_translation_map"][gi] = out_row["_segmented_translation_map"]
            for key, val in overrides.items():
                if key not in column_overrides:
                    column_overrides[key] = (
                        list(base_value_lookups[key]) if key in base_value_lookups else [None] * num_groups
                    )
                column_overrides[key][gi] = val

        return output_field_vals, helper_maps, column_overrides

    def process(self, batch: DocumentBatch) -> DocumentBatch:
        """Reassemble translated segments into full documents."""
        df = batch.to_pandas()

        if df.empty:
            logger.info("ReassemblyStage: no translated segment rows to reassemble")
            return self._empty_output_batch(df, batch)

        return self._reassemble_non_empty(df, batch)

    def _reassemble_group_values(
        self,
        ctx: _GroupContext,
        group_slice: _GroupBatchSlice,
        translated_segments: list[str],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Reassemble one document group without constructing per-group DataFrames."""
        metadata: dict[str, Any] = json.loads(group_slice.raw_metadata)
        out_row: dict[str, Any] = {
            "translation_time": group_slice.translation_time,
            "translation_errors": group_slice.translation_errors,
        }
        overrides: dict[str, Any] = {}

        if metadata.get("mode") == "skip":
            out_row[self.output_field] = ""
            if self.emit_metadata_helpers:
                out_row["_translation_map"] = "{}"
                out_row["_segmented_translation_map"] = "{}"
            return out_row, overrides

        if "field_metadatas" in metadata:
            translation_map, segmented_map = self._reassemble_multi_field(
                ctx, metadata, translated_segments, out_row, overrides
            )
        else:
            translation_map, segmented_map = self._reassemble_single_field(
                metadata, translated_segments, out_row, overrides
            )

        if self.emit_metadata_helpers:
            out_row["_translation_map"] = json.dumps(translation_map, ensure_ascii=False)
            out_row["_segmented_translation_map"] = json.dumps(segmented_map, ensure_ascii=False)
        return out_row, overrides

    def _reassemble_single_field(
        self,
        metadata: dict[str, Any],
        translated_segments: list[str],
        out_row: dict[str, Any],
        overrides: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Reassemble a single translated field."""
        mode = metadata.get("mode", "coarse")
        reassembled = (
            self._reassemble_fine(metadata, translated_segments)
            if mode == "fine"
            else self._reassemble_coarse(metadata, translated_segments)
        )
        out_row[self.output_field] = reassembled
        field_path = self.text_field
        field_key = self._leaf_field_key(field_path)
        if self.replace_source_fields and not (is_wildcard_path(field_path) or "." in field_path):
            overrides[field_path] = reassembled
        return {field_key: reassembled}, {field_key: self._build_segment_pairs(metadata, translated_segments)}

    def _reassemble_multi_field(
        self,
        ctx: _GroupContext,
        metadata: dict[str, Any],
        translated_segments: list[str],
        out_row: dict[str, Any],
        overrides: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Reassemble one or more translated field paths."""
        reassembled_by_path, translation_map, segmented_map, seg_offset = self._collect_multi_field_outputs(
            metadata,
            translated_segments,
        )
        self._warn_for_unconsumed_segments(seg_offset, translated_segments)

        output_payload: Any = None
        for field_path, texts in reassembled_by_path.items():
            if is_wildcard_path(field_path) or "." in field_path:
                root_key = field_path.split(".")[0]
                raw_value = (
                    overrides[root_key] if root_key in overrides else ctx.base_values[root_key][ctx.group_index]
                )
                output_payload = self._apply_nested_field_payload(field_path, texts, raw_value, overrides)
            else:
                output_payload = self._write_one_field_payload(field_path, texts, overrides)

        if not reassembled_by_path:
            out_row[self.output_field] = ""
        elif len(reassembled_by_path) == 1 and output_payload is not None:
            out_row[self.output_field] = output_payload
        else:
            out_row[self.output_field] = translation_map
        return translation_map, segmented_map

    def _write_one_field_payload(
        self,
        field_path: str,
        texts: list[str],
        overrides: dict[str, Any],
    ) -> object:
        """Write one non-nested reassembled field."""
        reassembled_text = texts[0] if len(texts) == 1 else "\n\n".join(texts)
        if self.replace_source_fields:
            overrides[field_path] = reassembled_text
        return reassembled_text

    def _apply_nested_field_payload(
        self,
        field_path: str,
        texts: list[str],
        raw_value: object,
        overrides: dict[str, Any],
    ) -> object:
        """Write a nested or wildcard field payload using pre-fetched root values."""
        root_key = field_path.split(".")[0]
        record = parse_structured_value(raw_value)
        if record is None:
            return "\n\n".join(texts)

        updated = set_nested_fields({root_key: record}, field_path, texts)
        updated_value = (
            json.dumps(updated[root_key], ensure_ascii=False) if isinstance(raw_value, str) else updated[root_key]
        )
        if self.replace_source_fields:
            overrides[root_key] = updated_value
        return updated_value

    def _collect_multi_field_outputs(
        self,
        metadata: dict[str, Any],
        translated_segments: list[str],
    ) -> tuple[dict[str, list[str]], dict[str, Any], dict[str, Any], int]:
        """Collect per-field reassembled text and helper maps."""
        field_metadatas: list[dict[str, Any]] = metadata["field_metadatas"]

        seg_offset = 0
        reassembled_by_path: dict[str, list[str]] = {}
        translation_map: dict[str, Any] = {}
        segmented_map: dict[str, Any] = {}

        for fm in field_metadatas:
            mode = fm.get("mode", "coarse")
            field_path = fm.get("field_path", self.text_field)
            field_key = self._leaf_field_key(field_path)
            wildcard_path = is_wildcard_path(field_path)

            n_segments = self._count_segments_in_meta(fm)
            entry_segments = translated_segments[seg_offset : seg_offset + n_segments]
            seg_offset += n_segments

            if mode == "passthrough":
                reassembled = entry_segments[0] if entry_segments else ""
            elif mode == "fine":
                reassembled = self._reassemble_fine(fm, entry_segments)
            elif mode == "coarse":
                reassembled = self._reassemble_coarse(fm, entry_segments)
            else:
                reassembled = " ".join(entry_segments)

            reassembled_by_path.setdefault(field_path, []).append(reassembled)
            current_pairs = self._build_segment_pairs(fm, entry_segments)
            if wildcard_path:
                translation_map.setdefault(field_key, []).append(reassembled)
                segmented_map.setdefault(field_key, []).extend(current_pairs)
            else:
                translation_map[field_key] = reassembled
                segmented_map[field_key] = current_pairs

        return reassembled_by_path, translation_map, segmented_map, seg_offset

    @staticmethod
    def _warn_for_unconsumed_segments(seg_offset: int, translated_segments: list[str]) -> None:
        """Log when multi-field metadata did not consume all translated segments."""
        remaining_segments = translated_segments[seg_offset:]
        has_nonempty_remaining = any(str(seg).strip() for seg in remaining_segments)
        if seg_offset != len(translated_segments) and has_nonempty_remaining:
            msg = f"Multi-field reassembly: consumed {seg_offset} segments but received {len(translated_segments)}"
            logger.warning(msg)

    @staticmethod
    def _count_segments_in_meta(fm: dict[str, Any]) -> int:
        """Count the translatable segments expected by one field entry."""
        mode = fm.get("mode", "coarse")
        if mode == "passthrough":
            return 1
        elif mode == "coarse":
            template = fm.get("template", [])
            return sum(1 for entry in template if entry is None)
        elif mode == "fine":
            units = fm.get("units", [])
            return sum(1 for u in units if u.get("translatable", False))
        return 0

    @staticmethod
    def _leaf_field_key(field_path: str) -> str:
        """Return the metadata key for *field_path*."""
        return field_path.split(".")[-1]

    @staticmethod
    def _build_segment_pairs(metadata: dict[str, Any], translated_segments: list[str]) -> list[dict[str, str]]:
        """Build ``[{src, tgt}, ...]`` pairs for one field entry."""
        mode = metadata.get("mode", "coarse")
        if mode == "passthrough":
            original_text = metadata.get("original_text", "")
            translated_text = translated_segments[0] if translated_segments else ""
            return [{"src": original_text, "tgt": translated_text}]
        if mode == "coarse":
            original_lines = metadata.get("original_stripped_lines", [])
            return [{"src": src, "tgt": tgt} for src, tgt in zip(original_lines, translated_segments, strict=False)]
        if mode == "fine":
            pairs: list[dict[str, str]] = []
            units = metadata.get("units", [])
            trans_idx = 0
            for unit in units:
                if not unit.get("translatable", False):
                    continue
                tgt = translated_segments[trans_idx] if trans_idx < len(translated_segments) else ""
                pairs.append({"src": unit.get("original", ""), "tgt": tgt})
                trans_idx += 1
            return pairs
        return []

    @staticmethod
    def _reassemble_coarse(metadata: dict[str, Any], translated_segments: list[str]) -> str:
        """Reconstruct a document from coarse-mode metadata."""
        template: list[str | None] = metadata["template"]
        leading_spaces: list[str] = metadata["leading_spaces"]

        expected_segments = sum(1 for entry in template if entry is None)
        trans_idx = 0
        output_lines: list[str] = []

        for entry in template:
            if entry is None:
                if trans_idx < len(translated_segments):
                    leading = leading_spaces[trans_idx] if trans_idx < len(leading_spaces) else ""
                    output_lines.append(leading + translated_segments[trans_idx])
                    trans_idx += 1
                else:
                    logger.warning("Coarse reassembly: ran out of translated segments")
                    output_lines.append("")
            else:
                output_lines.append(entry)

        if expected_segments != len(translated_segments):
            logger.warning(
                "Coarse reassembly: segment count mismatch: metadata expected {} segments but pipeline processed {}",
                expected_segments,
                len(translated_segments),
            )

        return "\n".join(output_lines)

    @staticmethod
    def _reassemble_fine(metadata: dict[str, Any], translated_segments: list[str]) -> str:
        """Reconstruct a document from fine-mode metadata."""
        units: list[dict[str, Any]] = metadata["units"]

        expected_segments = sum(1 for u in units if u.get("translatable", False))
        trans_idx = 0
        parts: list[str] = []

        for unit in units:
            if unit["translatable"]:
                if trans_idx < len(translated_segments):
                    parts.append(translated_segments[trans_idx] + unit["separator"])
                    trans_idx += 1
                else:
                    logger.warning(
                        "Fine reassembly: ran out of translated segments at unit {!r}",
                        unit["original"],
                    )
                    parts.append(unit["original"] + unit["separator"])
            else:
                parts.append(unit["original"] + unit["separator"])

        if expected_segments != len(translated_segments):
            logger.warning(
                "Fine reassembly: segment count mismatch: metadata expected {} segments but pipeline processed {}",
                expected_segments,
                len(translated_segments),
            )

        return "".join(parts)
