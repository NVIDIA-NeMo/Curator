# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

from dataclasses import dataclass

import numpy as np
import pandas as pd

from nemo_curator.stages.base import ProcessingStage
from nemo_curator.tasks import DocumentBatch


def _factorize_na_last(series: pd.Series) -> np.ndarray:
    """Factorize series with missing values placed strictly last (matching sort_values na_position='last')."""
    codes = pd.factorize(series, sort=True, use_na_sentinel=True)[0]
    return np.where(codes < 0, len(codes), codes)


def _series_sort_key(series: pd.Series) -> np.ndarray:
    """Return sort key preserving pandas sort_values order (including categoricals and NaNs last)."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        codes = series.cat.codes.to_numpy()
        if series.hasnans:
            return np.where(codes < 0, len(series.cat.categories), codes)
        return codes
    if series.hasnans:
        return _factorize_na_last(series)
    return series.to_numpy()


def _compute_sorted_order(df: pd.DataFrame, doc_col: str, seg_col: str) -> np.ndarray:
    """Return row permutation sorted stably by (doc_col, seg_col)."""
    seg_s = df[seg_col]
    doc_s = df[doc_col]
    try:
        return np.lexsort((_series_sort_key(seg_s), _series_sort_key(doc_s)))
    except TypeError:
        return np.lexsort((_factorize_na_last(seg_s), _factorize_na_last(doc_s)))


def _group_bounds(sorted_doc_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute contiguous [start, end) slice bounds for each document group."""
    n = len(sorted_doc_ids)
    if n == 1:
        return np.array([0], dtype=np.intp), np.array([1], dtype=np.intp)

    changes = np.empty(n, dtype=np.bool_)
    changes[0] = True
    changes[1:] = sorted_doc_ids[1:] != sorted_doc_ids[:-1]
    starts = np.flatnonzero(changes)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n
    return starts, ends


def _first_non_null_per_group(series: pd.Series, order: np.ndarray, starts: list[int], ends: list[int]) -> pd.Series:
    """Return the first non-null value per group, preserving the column's pandas dtype."""
    not_null = series.notna().to_numpy()[order]
    values = series.to_numpy()[order]
    out = [None] * len(starts)
    for gi, (s, e) in enumerate(zip(starts, ends, strict=True)):
        for idx in range(s, e):
            if not_null[idx]:
                out[gi] = values[idx]
                break
    dtype = series.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        return pd.Series(pd.Categorical(out, dtype=dtype))
    return pd.Series(out, dtype=dtype)


def _join_unbounded_texts(
    texts_list: list,
    bounds: list[tuple[int, int]],
    sep: str,
    has_nulls: bool,
) -> list:
    if has_nulls:
        return [sep.join(str(v) for v in texts_list[s:e] if not pd.isna(v)) for s, e in bounds]
    try:
        return [
            texts_list[s] if (e - s == 1 and isinstance(v := texts_list[s], str)) else sep.join(texts_list[s:e])
            for s, e in bounds
        ]
    except TypeError:
        return [str(texts_list[s]) if e - s == 1 else sep.join(str(v) for v in texts_list[s:e]) for s, e in bounds]


@dataclass
class DocumentJoiner(ProcessingStage[DocumentBatch, DocumentBatch]):
    """
    Joins documents that have a common id back into a single document.
    The order of the documents is dictated by an additional segment_id column.
    A maximum length can be specified to limit the size of the joined documents.

    The joined documents are joined by a separator.

    This stage performs the inverse operation of DocumentSplitter, allowing you
    to reconstruct documents from their segments.

    Important:
        This stage assumes that all segments belonging to the same document are
        contained within a single DocumentBatch. Segments from the same document
        split across multiple batches will NOT be joined together. Ensure your
        batching logic keeps all segments of a document together.

    Example:
        If you have segments with document_id=1, segment_id=[0,1] and text=["Hello", "World"],
        they will be joined into a single row with document_id=1 and text="Hello\\n\\nWorld"
        (assuming separator="\\n\\n").

    Args:
        separator (str): The separator to join the documents on.
        text_field (str): The name of the column containing the text to join.
            Defaults to "text".
        segment_id_field (str): The name of the column containing the segment id.
            Defaults to "segment_id".
        document_id_field (str): The name of the column containing the document id.
            Defaults to "id".
        drop_segment_id_field (bool): Whether to drop the segment_id_field after joining.
            Defaults to True.
        max_length (int, optional): The maximum length of the joined documents.
            Both max_length and length_field must be specified or neither can be specified.
        length_field (str, optional): The name of the column containing the length of the documents.
            Both max_length and length_field must be specified or neither can be specified.
    """

    separator: str = "\n\n"
    text_field: str = "text"
    segment_id_field: str = "segment_id"
    document_id_field: str = "id"
    drop_segment_id_field: bool = True
    max_length: int | None = None
    length_field: str | None = None
    name: str = "document_joiner"

    def __post_init__(self):
        if self.max_length is not None and self.length_field is None:
            msg = "max_length is specified but length_field is not"
            raise ValueError(msg)
        if self.max_length is None and self.length_field is not None:
            msg = "length_field is specified but max_length is not"
            raise ValueError(msg)

    def inputs(self) -> tuple[list[str], list[str]]:
        """Define stage input requirements."""
        required_cols = [self.text_field, self.segment_id_field, self.document_id_field]
        if self.length_field is not None:
            required_cols.append(self.length_field)
        return ["data"], required_cols

    def outputs(self) -> tuple[list[str], list[str]]:
        """Define stage output specification."""
        output_cols = [self.text_field, self.document_id_field]
        if not self.drop_segment_id_field:
            output_cols.append(self.segment_id_field)
        if self.length_field is not None:
            output_cols.append(self.length_field)
        return ["data"], output_cols

    def _join_unbounded(
        self,
        df: pd.DataFrame,
        order: np.ndarray,
        group_starts: np.ndarray,
        group_ends: np.ndarray,
    ) -> pd.DataFrame:
        text_series = df[self.text_field]
        has_nulls = text_series.hasnans
        is_string_col = pd.api.types.is_string_dtype(text_series)

        if len(group_starts) == len(df):
            if is_string_col and not has_nulls:
                return df.take(order)
            out_src_indices = order[group_starts]
            bounds = list(zip(group_starts.tolist(), group_ends.tolist(), strict=True))
            texts_list = text_series.to_numpy()[order].tolist()
            joined_texts = _join_unbounded_texts(texts_list, bounds, self.separator, has_nulls)
            columns = {}
            for col in df.columns:
                if col == self.text_field:
                    columns[col] = joined_texts
                else:
                    columns[col] = df[col].array.take(out_src_indices)
            return pd.DataFrame(columns)

        out_src_indices = order[group_starts]
        bounds = list(zip(group_starts.tolist(), group_ends.tolist(), strict=True))
        texts_list = text_series.to_numpy()[order].tolist()
        joined_texts = _join_unbounded_texts(texts_list, bounds, self.separator, has_nulls)

        columns = {}
        for col in df.columns:
            if col == self.text_field:
                columns[col] = joined_texts
            elif df[col].hasnans:
                columns[col] = _first_non_null_per_group(df[col], order, starts_list, ends_list).array
            else:
                columns[col] = df[col].array.take(out_src_indices)
        return pd.DataFrame(columns)

    def _join_with_max_length(
        self,
        df: pd.DataFrame,
        order: np.ndarray,
        starts: list[int],
        ends: list[int],
        length_col: str,
    ) -> pd.DataFrame:
        sep = self.separator
        sep_len = len(sep)
        max_length = self.max_length

        texts_list = df[self.text_field].to_numpy()[order].tolist()
        lengths_list = df[length_col].to_numpy()[order].tolist()

        out_src_pos: list[int] = []
        out_texts: list = []
        out_lengths: list = []
        out_seg_ids: list[int] = []

        for s, e in zip(starts, ends, strict=True):
            if e - s == 1:
                out_src_pos.append(s)
                out_texts.append(texts_list[s])
                out_lengths.append(lengths_list[s])
                out_seg_ids.append(0)
                continue

            acc_pos = s
            parts = [texts_list[s]]
            acc_len = lengths_list[s]
            seg_id = 0
            for idx in range(s + 1, e):
                proposed_len = acc_len + lengths_list[idx] + sep_len
                if proposed_len <= max_length:
                    parts.append(texts_list[idx])
                    acc_len = proposed_len
                else:
                    out_src_pos.append(acc_pos)
                    out_texts.append(parts[0] if len(parts) == 1 else sep.join(parts))
                    out_lengths.append(acc_len)
                    out_seg_ids.append(seg_id)
                    seg_id += 1
                    acc_pos = idx
                    parts = [texts_list[idx]]
                    acc_len = lengths_list[idx]

            out_src_pos.append(acc_pos)
            out_texts.append(parts[0] if len(parts) == 1 else sep.join(parts))
            out_lengths.append(acc_len)
            out_seg_ids.append(seg_id)

        out_src_indices = order[np.asarray(out_src_pos, dtype=np.intp)]
        columns = {}
        for col in df.columns:
            if col == self.text_field:
                columns[col] = out_texts
            elif col == length_col:
                columns[col] = pd.Series(out_lengths).array
            elif col == self.segment_id_field:
                columns[col] = pd.Series(out_seg_ids, dtype="int64").array
            else:
                columns[col] = df[col].array.take(out_src_indices)
        return pd.DataFrame(columns)

    def process(self, batch: DocumentBatch) -> DocumentBatch:
        """
        Joins the documents back into a single document while preserving all the original fields.

        Args:
            batch (DocumentBatch): Input batch to process

        Returns:
            DocumentBatch: Batch with documents joined by document_id
        """
        df = batch.to_pandas()

        if df.empty:
            return batch

        doc_series = df[self.document_id_field]
        if doc_series.hasnans:
            df = df.loc[doc_series.notna()]
            if df.empty:
                cols = [c for c in df.columns if not (self.drop_segment_id_field and c == self.segment_id_field)]
                return DocumentBatch(
                    dataset_name=batch.dataset_name,
                    data=pd.DataFrame(columns=cols),
                    _metadata=batch._metadata,
                    _stage_perf=batch._stage_perf,
                )

        order = _compute_sorted_order(df, self.document_id_field, self.segment_id_field)
        sorted_doc_ids = df[self.document_id_field].to_numpy()[order]
        group_starts, group_ends = _group_bounds(sorted_doc_ids)

        if self.max_length is None or self.length_field is None:
            joined = self._join_unbounded(df, order, group_starts, group_ends)
        else:
            joined = self._join_with_max_length(
                df, order, group_starts.tolist(), group_ends.tolist(), self.length_field
            )

        if self.drop_segment_id_field and self.segment_id_field in joined.columns:
            joined = joined.drop(columns=self.segment_id_field)

        return DocumentBatch(
            dataset_name=batch.dataset_name,
            data=joined,
            _metadata=batch._metadata,
            _stage_perf=batch._stage_perf,
        )
