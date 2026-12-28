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
from typing import Any, Literal

os.environ["RAPIDS_NO_INITIALIZE"] = "1"
import pandas as pd
import pyarrow as pa
import torch

INPUT_ID_FIELD = "input_ids"
ATTENTION_MASK_FIELD = "attention_mask"
SEQ_ORDER_FIELD = "_curator_seq_order"
TOKEN_LENGTH_FIELD = "_curator_token_length"  # noqa: S105

# Dtypes for columns of an empty batch. An empty object column becomes Arrow null, so
# these keep empty batches on the same Arrow schema as non-empty ones.
STRING_DTYPE = "string"
INT_LIST_DTYPE = pd.ArrowDtype(pa.list_(pa.int64()))
FLOAT_LIST_DTYPE = pd.ArrowDtype(pa.list_(pa.float64()))


def format_name_with_suffix(model_identifier: str, suffix: str = "_classifier") -> str:
    return model_identifier.split("/")[-1].replace("-", "_").lower() + suffix


def assign_empty_columns(df: pd.DataFrame, dtypes: dict[str, Any]) -> pd.DataFrame:
    """Give the columns of an empty DataFrame the given dtypes. Columns not in ``df`` are skipped."""
    columns = {col: pd.Series([], dtype=dtype, index=df.index) for col, dtype in dtypes.items() if col in df.columns}
    return df.assign(**columns)


def clip_tokens(token_o: dict, padding_side: Literal["left", "right"] = "right") -> dict[str, torch.Tensor]:
    """
    Clip the tokens to the smallest size possible.

    Args:
        token_o: The dictionary containing the input tokens (input_ids, attention_mask).
        padding_side: The side to pad the input tokens. Defaults to "right".

    Returns:
        The clipped tokens (input_ids, attention_mask).

    """
    clip_len = token_o[ATTENTION_MASK_FIELD].sum(axis=1).max()

    if padding_side == "right":
        token_o[INPUT_ID_FIELD] = token_o[INPUT_ID_FIELD][:, :clip_len]
        token_o[ATTENTION_MASK_FIELD] = token_o[ATTENTION_MASK_FIELD][:, :clip_len]
    else:
        token_o[INPUT_ID_FIELD] = token_o[INPUT_ID_FIELD][:, -clip_len:]
        token_o[ATTENTION_MASK_FIELD] = token_o[ATTENTION_MASK_FIELD][:, -clip_len:]

    token_o.pop("metadata", None)

    return token_o
