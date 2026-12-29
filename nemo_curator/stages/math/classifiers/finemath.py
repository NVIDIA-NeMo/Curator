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

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification

from nemo_curator.stages.base import CompositeStage, ProcessingStage
from nemo_curator.stages.text.classifiers.utils import (
    DEBERTA_TOKENIZER_PADDING_SIDE,
)
from nemo_curator.stages.text.models.model import ModelStage
from nemo_curator.stages.text.models.tokenizer import TokenizerStage
from nemo_curator.stages.text.models.utils import (
    ATTENTION_MASK_FIELD,
    INPUT_ID_FIELD,
    format_name_with_suffix,
)
from nemo_curator.tasks import DocumentBatch

FINEMATH_MODEL_ID = "HuggingFaceTB/finemath-classifier"
MAX_SEQ_LENGTH = 512
# Column that holds the center-cropped text fed to the tokenizer; dropped from the output
CENTER_CROPPED_TEXT_FIELD = "_finemath_center_cropped_text"


class CenterCropTextStage(ProcessingStage[DocumentBatch, DocumentBatch]):
    """
    Pre-tokenization stage that center-crops the text field to a fixed number
    of characters to keep central context.

    The cropped text is written to ``output_field``, which defaults to ``text_field``.
    If ``output_field`` differs from ``text_field``, it must not already exist in the input,
    and it is always created (with the uncropped text when ``center_crop_chars`` is 0).
    """

    def __init__(self, text_field: str = "text", center_crop_chars: int = 10_000, output_field: str | None = None):
        self.text_field = text_field
        self.output_field = output_field if output_field is not None else text_field
        self.center_crop_chars = max(0, int(center_crop_chars))
        self.name = format_name_with_suffix(FINEMATH_MODEL_ID, suffix="_center_crop")

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], [self.text_field]

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], [self.output_field]

    @staticmethod
    def _mid_slice(s: str, n: int) -> str:
        m = len(s) // 2
        b, e = max(0, m - n), min(m + n, len(s))
        return s[b:e]

    def process(self, batch: DocumentBatch) -> DocumentBatch:
        # Shallow copy: to_pandas() returns pandas-backed batch data by reference
        df = batch.to_pandas().copy(deep=False)
        if self.text_field in df.columns:
            if self.output_field != self.text_field and self.output_field in df.columns:
                msg = f"Column '{self.output_field}' already exists in the input; refusing to overwrite it."
                raise ValueError(msg)
            if self.center_crop_chars > 0:
                df[self.output_field] = (
                    df[self.text_field].astype(str).map(lambda t: self._mid_slice(t, self.center_crop_chars))
                )
            elif self.output_field != self.text_field:
                df[self.output_field] = df[self.text_field]

        return DocumentBatch(
            dataset_name=batch.dataset_name,
            data=df,
            _metadata=batch._metadata,
            _stage_perf=batch._stage_perf,
        )


class FineMathModelStage(ModelStage):
    """
    Hugging Face sequence classification model stage for FineMath.

    Outputs columns:
    - finemath_scores (float list)
    - finemath_int_scores (int list)
    """

    def __init__(  # noqa: PLR0913
        self,
        model_identifier: str,
        cache_dir: str | None = None,
        float_score_column: str = "finemath_scores",
        int_score_column: str = "finemath_int_scores",
        model_inference_batch_size: int = 256,
        has_seq_order: bool = True,
        autocast: bool = True,
        drop_columns: list[str] | None = None,
    ):
        super().__init__(
            model_identifier=model_identifier,
            cache_dir=cache_dir,
            has_seq_order=has_seq_order,
            model_inference_batch_size=model_inference_batch_size,
            padding_side=DEBERTA_TOKENIZER_PADDING_SIDE,
            unpack_inference_batch=True,
        )
        self.float_score_column = float_score_column
        self.int_score_column = int_score_column
        self.autocast = autocast
        # Extra temporary columns created upstream by this classifier, removed from the output
        self.drop_columns = list(drop_columns or [])

    def outputs(self) -> tuple[list[str], list[str]]:
        return (
            ["data"],
            [self.float_score_column, self.int_score_column],
        )

    @staticmethod
    def _configure_forward(model: torch.nn.Module) -> torch.nn.Module:
        original_forward = model.forward

        @torch.no_grad()
        def custom_forward(*args, **kwargs) -> torch.Tensor:
            # autocast is handled by parent ModelStage.process()
            output = original_forward(*args, **kwargs)
            return output.logits.squeeze(-1).float()

        model.forward = custom_forward
        return model

    def _setup(self, local_files_only: bool = True) -> None:
        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_identifier,
            cache_dir=self.cache_dir,
            local_files_only=local_files_only,
        ).cuda()
        self.model = self._configure_forward(model)

    def process_model_output(
        self, outputs: torch.Tensor, _: dict[str, torch.Tensor] | None = None
    ) -> dict[str, np.ndarray]:
        logits = outputs.cpu().numpy()
        float_scores = np.clip(logits, 0.0, 5.0)
        int_scores = np.round(float_scores).astype(int)
        return {
            self.float_score_column: float_scores,
            self.int_score_column: int_scores,
        }

    def create_output_dataframe(self, df_cpu: pd.DataFrame, collected_output: dict[str, np.ndarray]) -> pd.DataFrame:
        extra_drop_cols = [col for col in self.drop_columns if col in df_cpu.columns]
        df_cpu = df_cpu.drop(columns=[INPUT_ID_FIELD, ATTENTION_MASK_FIELD, *extra_drop_cols])
        df_cpu[self.float_score_column] = collected_output[self.float_score_column]
        df_cpu[self.int_score_column] = collected_output[self.int_score_column]
        return df_cpu


@dataclass(kw_only=True)
class FineMathClassifier(CompositeStage[DocumentBatch, DocumentBatch]):
    """
    FineMath composite: TokenizerStage -> FineMathModelStage.
    """

    cache_dir: str | None = None
    float_score_column: str = "finemath_scores"
    int_score_column: str = "finemath_int_scores"
    text_field: str = "text"
    max_chars: int | None = None
    max_seq_length: int = MAX_SEQ_LENGTH
    sort_by_length: bool = False
    model_inference_batch_size: int = 1024
    autocast: bool = True
    center_crop_chars: int | None = 10_000

    def __post_init__(self) -> None:
        super().__init__()
        stages: list[ProcessingStage] = []

        tokenizer_text_field = self.text_field
        temporary_columns: list[str] = []
        if self.center_crop_chars is not None and self.center_crop_chars > 0:
            if self.text_field == CENTER_CROPPED_TEXT_FIELD:
                msg = f"text_field '{CENTER_CROPPED_TEXT_FIELD}' is reserved for the center-cropped text."
                raise ValueError(msg)
            # Crop into a separate column so the output keeps the full document text
            tokenizer_text_field = CENTER_CROPPED_TEXT_FIELD
            temporary_columns.append(CENTER_CROPPED_TEXT_FIELD)
            stages.append(
                CenterCropTextStage(
                    text_field=self.text_field,
                    center_crop_chars=self.center_crop_chars,
                    output_field=tokenizer_text_field,
                )
            )

        stages.extend(
            [
                TokenizerStage(
                    model_identifier=FINEMATH_MODEL_ID,
                    cache_dir=self.cache_dir,
                    text_field=tokenizer_text_field,
                    max_chars=self.max_chars,
                    max_seq_length=self.max_seq_length,
                    padding_side=DEBERTA_TOKENIZER_PADDING_SIDE,
                    sort_by_length=self.sort_by_length,
                ),
                FineMathModelStage(
                    model_identifier=FINEMATH_MODEL_ID,
                    cache_dir=self.cache_dir,
                    float_score_column=self.float_score_column,
                    int_score_column=self.int_score_column,
                    model_inference_batch_size=self.model_inference_batch_size,
                    has_seq_order=self.sort_by_length,
                    autocast=self.autocast,
                    drop_columns=temporary_columns,
                ),
            ]
        )
        self.stages = stages
        self.name = format_name_with_suffix(FINEMATH_MODEL_ID)

    def decompose(self) -> list[ProcessingStage]:
        return self.stages
