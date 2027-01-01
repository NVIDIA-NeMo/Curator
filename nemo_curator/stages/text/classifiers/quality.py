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

os.environ["RAPIDS_NO_INITIALIZE"] = "1"

from nemo_curator.stages.text.models.utils import format_name_with_suffix

from .base import DistributedDataClassifier
from .utils import DEBERTA_TOKENIZER_PADDING_SIDE

QUALITY_CLASSIFIER_MODEL_IDENTIFIER = "nvidia/quality-classifier-deberta"
MAX_SEQ_LENGTH = 1024


class QualityClassifier(DistributedDataClassifier):
    """
    QualityClassifier is a specialized classifier designed for quality assessment tasks,
    utilizing the NemoCurator Quality Classifier DeBERTa model (https://huggingface.co/nvidia/quality-classifier-deberta).
    This classifier is optimized for running on multi-node, multi-GPU setups to enable fast and efficient inference on large datasets.

    Attributes:
        cache_dir: The Hugging Face cache directory. Defaults to None.
        label_field: The name of the prediction column. Defaults to "quality_pred".
        score_field: The name of the probability column. Defaults to None.
        text_field: The name of the text field in the input data. Defaults to "text".
        filter_by: For categorical classifiers, the list of labels to filter the data by. Defaults to None.
        max_chars: Limits the total number of characters that can be fed to the tokenizer.
            If None, text will not be truncated. Defaults to 6000.
        sort_by_length: Whether to sort the input data by the length of the input tokens.
            Sorting is encouraged to improve the performance of the inference model. Defaults to True.
        model_inference_batch_size: The size of the batch for model inference. Defaults to 256.
        autocast: Whether to use autocast. When True, we trade off minor accuracy for faster inference.
            Defaults to True.
        keep_tokens: Whether to keep the input tokens in the output dataframe. Defaults to False.
        use_existing_tokens: Whether to use the existing tokens from the input dataframe.
            If True, assume the relevant token fields are ["input_ids", "attention_mask"] and skip tokenization.
            Defaults to False.
        prefetch_batches: Number of token batches to asynchronously prefetch to GPU. Set to 0 for
            synchronous loading. Defaults to 2.

    """

    def __init__(  # noqa: PLR0913
        self,
        cache_dir: str | None = None,
        label_field: str = "quality_pred",
        score_field: str | None = None,
        text_field: str = "text",
        filter_by: list[str] | None = None,
        max_chars: int = 6000,
        sort_by_length: bool = True,
        model_inference_batch_size: int = 256,
        autocast: bool = True,
        keep_tokens: bool = False,
        use_existing_tokens: bool = False,
        prefetch_batches: int = 2,
    ):
        super().__init__(
            model_identifier=QUALITY_CLASSIFIER_MODEL_IDENTIFIER,
            cache_dir=cache_dir,
            label_field=label_field,
            score_field=score_field,
            text_field=text_field,
            filter_by=filter_by,
            max_chars=max_chars,
            max_seq_length=MAX_SEQ_LENGTH,
            padding_side=DEBERTA_TOKENIZER_PADDING_SIDE,
            sort_by_length=sort_by_length,
            model_inference_batch_size=model_inference_batch_size,
            autocast=autocast,
            keep_tokens=keep_tokens,
            use_existing_tokens=use_existing_tokens,
            prefetch_batches=prefetch_batches,
        )

        self.name = format_name_with_suffix(QUALITY_CLASSIFIER_MODEL_IDENTIFIER)
