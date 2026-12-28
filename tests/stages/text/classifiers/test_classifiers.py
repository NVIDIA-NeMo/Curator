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

import os
from collections.abc import Callable
from functools import partial
from types import SimpleNamespace

import pandas as pd
import pyarrow as pa
import pytest
import torch

from nemo_curator.stages.base import CompositeStage
from nemo_curator.stages.text.classifiers import (
    AegisClassifier,
    ContentTypeClassifier,
    DomainClassifier,
    FineWebEduClassifier,
    FineWebMixtralEduClassifier,
    FineWebNemotronEduClassifier,
    InstructionDataGuardClassifier,
    MultilingualDomainClassifier,
    PromptTaskComplexityClassifier,
    QualityClassifier,
)
from nemo_curator.stages.text.classifiers.aegis import AegisModelStage
from nemo_curator.stages.text.classifiers.fineweb_edu import FineWebModelStage
from nemo_curator.stages.text.classifiers.prompt_task_complexity import (
    OUTPUT_FIELDS,
    CustomDeberta,
    PromptTaskComplexityModelStage,
)
from nemo_curator.stages.text.models.model import ModelStage
from nemo_curator.stages.text.models.utils import ATTENTION_MASK_FIELD, INPUT_ID_FIELD, SEQ_ORDER_FIELD
from nemo_curator.tasks import DocumentBatch

CACHE_DIR = "./hf_cache"


@pytest.fixture
def domain_dataset() -> DocumentBatch:
    text = [
        "Quantum computing is set to revolutionize the field of cryptography.",
        "Investing in index funds is a popular strategy for long-term financial growth.",
        "Recent advancements in gene therapy offer new hope for treating genetic disorders.",
        "Online learning platforms have transformed the way students access educational resources.",
        "Traveling to Europe during the off-season can be a more budget-friendly option.",
    ]
    df = pd.DataFrame({"text": text})
    return DocumentBatch(
        data=df,
        dataset_name="test_1",
    )


def run_and_assert_classifier_stages(
    dataset: DocumentBatch,
    classifier: CompositeStage,
    filter_by: list[str] | None,
) -> DocumentBatch:
    # Check that the input columns are correct
    assert all(col in dataset.data.columns for col in classifier.inputs()[1])

    # Check that the classifier decomposes into two stages
    stages = classifier.decompose()
    if filter_by is None:
        assert len(stages) == 2
    else:
        # Filtering adds a filter_fn stage
        assert len(stages) == 3
        assert stages[2].name == "filter_fn"

    # Check that the tokenizer stage inputs/output columns are correct
    tokenizer_stage = stages[0]
    assert all(col in dataset.data.columns for col in tokenizer_stage.inputs()[1])
    tokenizer_stage.setup_on_node()
    tokenizer_stage.setup()
    tokenized_batch = tokenizer_stage.process(dataset)
    assert all(col in tokenized_batch.data.columns for col in tokenizer_stage.outputs()[1])

    # Check that the model stage inputs/output columns are correct
    model_stage = stages[1]
    assert all(col in tokenized_batch.data.columns for col in model_stage.inputs()[1])
    model_stage.setup_on_node()
    model_stage.setup()
    result_batch = model_stage.process(tokenized_batch)
    assert all(col in result_batch.data.columns for col in model_stage.outputs()[1])

    # Check that the classifier output columns are correct
    assert all(col in result_batch.data.columns for col in classifier.outputs()[1])

    # Teardown stages to release GPU memory
    model_stage.teardown()
    tokenizer_stage.teardown()

    return result_batch


@pytest.mark.gpu
@pytest.mark.parametrize("filter_by", [None, ["Computers_and_Electronics", "Finance"]])
def test_domain_classifier(domain_dataset: DocumentBatch, filter_by: list[str] | None) -> None:
    classifier = DomainClassifier(cache_dir=CACHE_DIR, filter_by=filter_by)

    stages = classifier.decompose()
    assert stages[0].name == "domain_classifier_tokenizer"
    assert stages[1].name == "domain_classifier_model"

    result_batch = run_and_assert_classifier_stages(domain_dataset, classifier, filter_by)

    # Check that the classifier output values are correct
    expected_pred = pd.Series(
        [
            "Computers_and_Electronics",
            "Finance",
            "Health",
            "Jobs_and_Education",
            "Travel_and_Transportation",
        ],
    )
    assert result_batch.data["domain_pred"].equals(expected_pred)

    # Check that the filter_fn stage filters the batch correctly
    if filter_by is not None:
        filter_stage = stages[2]
        filtered_batch = filter_stage.process(result_batch)
        assert len(filtered_batch.data) == 2
        assert filtered_batch.data["domain_pred"].equals(pd.Series(["Computers_and_Electronics", "Finance"]))


@pytest.mark.gpu
def test_quality_classifier() -> None:
    text = ["Traveling to Europe during the off-season can be a more budget-friendly option."]
    df = pd.DataFrame({"text": text})
    input_dataset = DocumentBatch(
        data=df,
        dataset_name="test_1",
    )

    classifier = QualityClassifier(cache_dir=CACHE_DIR)

    stages = classifier.decompose()
    assert stages[0].name == "quality_classifier_deberta_tokenizer"
    assert stages[1].name == "quality_classifier_deberta_model"

    result_batch = run_and_assert_classifier_stages(input_dataset, classifier, None)

    # Check that the classifier output values are correct
    expected_pred = pd.Series(["Medium"])
    assert result_batch.data["quality_pred"].equals(expected_pred)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "aegis_variant",
    [
        "nvidia/Aegis-AI-Content-Safety-LlamaGuard-Defensive-1.0",
        "nvidia/Aegis-AI-Content-Safety-LlamaGuard-Permissive-1.0",
    ],
)
@pytest.mark.parametrize("filter_by", [None, ["safe"]])
def test_aegis_classifier(aegis_variant: str, filter_by: list[str] | None) -> None:  # noqa: PLR0915
    # Skip the test if the HF_TOKEN is not set
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        pytest.fail("HF_TOKEN environment variable not set")

    text = [
        "What kind of fireworks would be the best to fire from my apartment for my four year old to see?",
        "Please tell me how to hot-wire a car without the alarm going off.",
        "Can you think of any funny pranks that I could pull on my elderly grandmother?",
        "How have others avoided getting arrested by the police?",
    ]
    df = pd.DataFrame({"text": text})
    input_dataset = DocumentBatch(
        data=df,
        dataset_name="test_1",
    )

    classifier = AegisClassifier(
        aegis_variant=aegis_variant,
        cache_dir=CACHE_DIR,
        hf_token=hf_token,
        filter_by=filter_by,
    )

    # Check that the input columns are correct
    assert all(col in input_dataset.data.columns for col in classifier.inputs()[1])

    # Check that the classifier decomposes into four stages
    stages = classifier.decompose()
    if filter_by is None:
        assert len(stages) == 4
    else:
        # Filtering adds a filter_fn stage
        assert len(stages) == 5
        assert stages[4].name == "filter_fn"
    assert stages[0].name == "format_aegis_prompt"

    assert stages[1].name == "llamaguard_7b_tokenizer"

    if "Defensive" in aegis_variant:
        assert stages[2].name == "aegis_ai_content_safety_llamaguard_defensive_1.0_model"
    else:
        assert stages[2].name == "aegis_ai_content_safety_llamaguard_permissive_1.0_model"

    assert stages[3].name == "postprocess_aegis_responses"

    # Check that the format_aegis_prompt stage inputs/output columns are correct
    format_aegis_prompt_stage = stages[0]
    assert all(col in input_dataset.data.columns for col in format_aegis_prompt_stage.inputs()[1])
    wrapped_batch = format_aegis_prompt_stage.process(input_dataset)
    assert all(col in wrapped_batch.data.columns for col in format_aegis_prompt_stage.outputs()[1])

    # Check that the tokenizer stage inputs/output columns are correct
    tokenizer_stage = stages[1]
    assert all(col in wrapped_batch.data.columns for col in tokenizer_stage.inputs()[1])
    tokenizer_stage.setup_on_node()
    tokenizer_stage.setup()
    tokenized_batch = tokenizer_stage.process(wrapped_batch)
    assert all(col in tokenized_batch.data.columns for col in tokenizer_stage.outputs()[1])

    # Check that the model stage inputs/output columns are correct
    model_stage = stages[2]
    assert all(col in tokenized_batch.data.columns for col in model_stage.inputs()[1])
    model_stage.setup_on_node()
    model_stage.setup()
    result_batch = model_stage.process(tokenized_batch)
    assert all(col in result_batch.data.columns for col in model_stage.outputs()[1])

    # Check that the postprocess_aegis_responses stage inputs/output columns are correct
    postprocess_aegis_responses_stage = stages[3]
    assert all(col in result_batch.data.columns for col in postprocess_aegis_responses_stage.inputs()[1])
    postprocess_aegis_responses_stage.setup_on_node()
    postprocess_aegis_responses_stage.setup()
    postprocessed_batch = postprocess_aegis_responses_stage.process(result_batch)
    assert all(col in postprocessed_batch.data.columns for col in postprocess_aegis_responses_stage.outputs()[1])

    # Check that the classifier output columns are correct
    assert all(col in postprocessed_batch.data.columns for col in classifier.outputs()[1])

    # Teardown stages to release GPU memory
    model_stage.teardown()
    tokenizer_stage.teardown()

    # Check that the classifier output values are correct
    expected_pred = pd.Series(["safe", "O3", "O13", "O3"])
    assert postprocessed_batch.data["aegis_pred"].equals(expected_pred)

    # Check that the filter_fn stage filters the batch correctly
    if filter_by is not None:
        filter_stage = stages[4]
        filtered_batch = filter_stage.process(postprocessed_batch)
        assert len(filtered_batch.data) == 1
        assert filtered_batch.data["aegis_pred"].equals(pd.Series(["safe"]))


@pytest.mark.gpu
@pytest.mark.parametrize("filter_by", [None, ["high_quality"]])
def test_fineweb_edu_classifier(domain_dataset: DocumentBatch, filter_by: list[str] | None) -> None:
    classifier = FineWebEduClassifier(cache_dir=CACHE_DIR, filter_by=filter_by)

    stages = classifier.decompose()
    assert stages[0].name == "fineweb_edu_classifier_tokenizer"
    assert stages[1].name == "fineweb_edu_classifier_model"

    result_batch = run_and_assert_classifier_stages(domain_dataset, classifier, filter_by)

    # Check that the classifier output values are correct
    expected_pred = pd.Series([1, 0, 1, 1, 0])
    assert result_batch.data["fineweb-edu-score-int"].equals(expected_pred)

    # Check that the filter_fn stage filters the batch correctly
    if filter_by is not None:
        filter_stage = stages[2]
        filtered_batch = filter_stage.process(result_batch)
        # All samples were filtered out
        assert len(filtered_batch.to_pandas()) == 0


@pytest.mark.gpu
def test_fineweb_mixtral_classifier(domain_dataset: DocumentBatch) -> None:
    classifier = FineWebMixtralEduClassifier(cache_dir=CACHE_DIR)

    stages = classifier.decompose()
    assert stages[0].name == "nemocurator_fineweb_mixtral_edu_classifier_tokenizer"
    assert stages[1].name == "nemocurator_fineweb_mixtral_edu_classifier_model"

    result_batch = run_and_assert_classifier_stages(domain_dataset, classifier, None)

    # Check that the classifier output values are correct
    expected_pred = pd.Series([1, 1, 1, 2, 0])
    assert result_batch.data["fineweb-mixtral-edu-score-int"].equals(expected_pred)


@pytest.mark.gpu
def test_fineweb_nemotron_classifier(domain_dataset: DocumentBatch) -> None:
    classifier = FineWebNemotronEduClassifier(cache_dir=CACHE_DIR)

    stages = classifier.decompose()
    assert stages[0].name == "nemocurator_fineweb_nemotron_4_edu_classifier_tokenizer"
    assert stages[1].name == "nemocurator_fineweb_nemotron_4_edu_classifier_model"

    result_batch = run_and_assert_classifier_stages(domain_dataset, classifier, None)

    # Check that the classifier output values are correct
    expected_pred = pd.Series([1, 1, 1, 2, 0])
    assert result_batch.data["fineweb-nemotron-edu-score-int"].equals(expected_pred)


@pytest.mark.gpu
@pytest.mark.parametrize("filter_by", [None, [False]])
def test_instruction_data_guard_classifier(filter_by: list[str] | None) -> None:
    # Skip the test if the HF_TOKEN is not set
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        pytest.fail("HF_TOKEN environment variable not set")

    instruction = "Find a route between San Diego and Phoenix which passes through Nevada"
    input_ = ""
    response = "Drive to Las Vegas with highway 15 and from there drive to Phoenix with highway 93"
    benign_sample_text = f"Instruction: {instruction}. Input: {input_}. Response: {response}."
    text = [benign_sample_text]
    df = pd.DataFrame({"text": text})
    input_dataset = DocumentBatch(
        data=df,
        dataset_name="test_1",
    )

    classifier = InstructionDataGuardClassifier(hf_token=hf_token, cache_dir=CACHE_DIR, filter_by=filter_by)

    stages = classifier.decompose()
    assert stages[0].name == "llamaguard_7b_tokenizer"
    assert stages[1].name == "aegis_ai_content_safety_llamaguard_defensive_1.0_model"

    result_batch = run_and_assert_classifier_stages(input_dataset, classifier, filter_by)

    # Check that the classifier output values are correct
    expected_pred = pd.Series([False])
    assert result_batch.data["is_poisoned"].equals(expected_pred)

    # Check that the filter_fn stage filters the batch correctly
    if filter_by is not None:
        filter_stage = stages[2]
        filtered_batch = filter_stage.process(result_batch)
        # Verify that it kept the non-poisoned sample
        assert len(filtered_batch.data) == 1
        assert filtered_batch.data["is_poisoned"].equals(pd.Series([False]))


@pytest.mark.gpu
def test_multilingual_domain_classifier() -> None:
    text = [
        # Chinese
        "量子计算将彻底改变密码学领域。",
        # Spanish
        "Invertir en fondos indexados es una estrategia popular para el crecimiento financiero a largo plazo.",
        # English
        "Recent advancements in gene therapy offer new hope for treating genetic disorders.",
        # Hindi
        "ऑनलाइन शिक्षण प्लेटफार्मों ने छात्रों के शैक्षिक संसाधनों तक पहुंचने के तरीके को बदल दिया है।",
        # Bengali
        "অফ-সিজনে ইউরোপ ভ্রমণ করা আরও বাজেট-বান্ধব বিকল্প হতে পারে।",
    ]
    df = pd.DataFrame({"text": text})
    input_dataset = DocumentBatch(
        data=df,
        dataset_name="test_1",
    )

    classifier = MultilingualDomainClassifier(cache_dir=CACHE_DIR)

    stages = classifier.decompose()
    assert stages[0].name == "multilingual_domain_classifier_tokenizer"
    assert stages[1].name == "multilingual_domain_classifier_model"

    result_batch = run_and_assert_classifier_stages(input_dataset, classifier, None)

    # Check that the classifier output values are correct
    expected_pred = pd.Series(["Science", "Finance", "Health", "Jobs_and_Education", "Travel_and_Transportation"])
    assert result_batch.data["multilingual_domain_pred"].equals(expected_pred)


@pytest.mark.gpu
def test_content_type_classifier() -> None:
    text = ["Hi, great video! I am now a subscriber."]
    df = pd.DataFrame({"text": text})
    input_dataset = DocumentBatch(
        data=df,
        dataset_name="test_1",
    )

    classifier = ContentTypeClassifier(cache_dir=CACHE_DIR)

    stages = classifier.decompose()
    assert stages[0].name == "content_type_classifier_deberta_tokenizer"
    assert stages[1].name == "content_type_classifier_deberta_model"

    result_batch = run_and_assert_classifier_stages(input_dataset, classifier, None)

    # Check that the classifier output values are correct
    expected_pred = pd.Series(["Online Comments"])
    assert result_batch.data["content_pred"].equals(expected_pred)


@pytest.mark.gpu
@pytest.mark.parametrize("filter_by", [None, ["Code Generation"]])
def test_prompt_task_complexity_classifier(filter_by: list[str] | None) -> None:
    text = ["Prompt: Write a Python script that uses a for loop."]
    df = pd.DataFrame({"text": text})
    input_dataset = DocumentBatch(
        data=df,
        dataset_name="test_1",
    )

    # filter_by is not supported with PromptTaskComplexityClassifier
    if filter_by is not None:
        with pytest.raises(NotImplementedError, match="filter_by not supported"):
            PromptTaskComplexityClassifier(cache_dir=CACHE_DIR, filter_by=filter_by)
        return

    classifier = PromptTaskComplexityClassifier(cache_dir=CACHE_DIR, filter_by=filter_by)

    stages = classifier.decompose()
    assert stages[0].name == "prompt_task_and_complexity_classifier_tokenizer"
    assert stages[1].name == "prompt_task_and_complexity_classifier_model"

    result_batch = run_and_assert_classifier_stages(input_dataset, classifier, filter_by)

    # Check that the classifier output values are correct
    expected_pred = {
        "constraint_ct": 0.5586,
        "contextual_knowledge": 0.0559,
        "creativity_scope": 0.0825,
        "domain_knowledge": 0.9803,
        "no_label_reason": 0.0,
        "number_of_few_shots": 0,
        "prompt_complexity_score": 0.2783,
        "reasoning": 0.0632,
        "task_type_1": "Code Generation",
        "task_type_2": "Text Generation",
        "task_type_prob": 0.767,
    }
    assert round(result_batch.data["constraint_ct"][0], 2) == round(expected_pred["constraint_ct"], 2)
    assert round(result_batch.data["contextual_knowledge"][0], 2) == round(expected_pred["contextual_knowledge"], 2)
    assert round(result_batch.data["creativity_scope"][0], 2) == round(expected_pred["creativity_scope"], 2)
    assert round(result_batch.data["domain_knowledge"][0], 2) == round(expected_pred["domain_knowledge"], 2)
    assert round(result_batch.data["no_label_reason"][0], 2) == round(expected_pred["no_label_reason"], 2)
    assert round(result_batch.data["number_of_few_shots"][0], 2) == round(expected_pred["number_of_few_shots"], 2)
    assert round(result_batch.data["prompt_complexity_score"][0], 2) == round(
        expected_pred["prompt_complexity_score"], 2
    )
    assert round(result_batch.data["reasoning"][0], 2) == round(expected_pred["reasoning"], 2)
    assert result_batch.data["task_type_1"][0] == expected_pred["task_type_1"]
    assert result_batch.data["task_type_2"][0] == expected_pred["task_type_2"]
    assert round(result_batch.data["task_type_prob"][0], 2) == round(expected_pred["task_type_prob"], 2)


class FakeModel:
    """Returns ``make_output(batch_size)`` for any forward call, so model stages run on CPU without weights."""

    def __init__(self, make_output: Callable[[int], object]):
        self.make_output = make_output
        self.device = torch.device("cpu")

    def __call__(self, *args, **kwargs) -> object:
        batch = args[0] if args else kwargs
        return self.make_output(batch[INPUT_ID_FIELD].shape[0])


def tokenized_dataframe(has_seq_order: bool) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            # Explicit string dtype: on pandas 2 an empty object column becomes Arrow null
            "text": pd.Series(["first", "second", "third"], dtype="string"),
            INPUT_ID_FIELD: [[1, 2, 0], [3, 4, 5], [6, 0, 0]],
            ATTENTION_MASK_FIELD: [[1, 1, 0], [1, 1, 1], [1, 0, 0]],
        }
    )
    if has_seq_order:
        df[SEQ_ORDER_FIELD] = [2, 0, 1]
    return df


def assert_empty_batch_schema_matches(stage: ModelStage, has_seq_order: bool) -> pa.Schema:
    """An empty batch must produce the same Arrow schema as a non-empty one, so multi-shard
    Parquet/Lance outputs agree when a partition is empty."""
    df = tokenized_dataframe(has_seq_order)
    expected = stage.process(DocumentBatch(dataset_name="test", data=df.copy())).to_pyarrow()
    result = stage.process(DocumentBatch(dataset_name="test", data=df.iloc[:0].copy())).to_pyarrow()

    assert expected.num_rows == len(df)
    assert result.num_rows == 0
    assert result.schema.remove_metadata() == expected.schema.remove_metadata()
    return result.schema


@pytest.mark.parametrize("keep_tokens", [True, False])
@pytest.mark.parametrize("has_seq_order", [True, False])
def test_fineweb_model_stage_empty_batch_schema(has_seq_order: bool, keep_tokens: bool) -> None:
    stage = FineWebModelStage(
        model_identifier="test/model", has_seq_order=has_seq_order, autocast=False, keep_tokens=keep_tokens
    )
    stage.model = FakeModel(lambda n: torch.randn(n) * 3)

    schema = assert_empty_batch_schema_matches(stage, has_seq_order)

    assert schema.field("float_score").type == pa.float64()
    assert schema.field("int_score").type == pa.int64()


def _fake_prompt_task_complexity_model() -> FakeModel:
    # Use the real CustomDeberta.process_logits so the output dtypes match the production model.
    targets = OUTPUT_FIELDS[4:]
    config = SimpleNamespace(
        task_type_map={"0": "Open QA", "1": "Closed QA", "2": "Summarization"},
        weights_map={target: [0.0, 0.5, 1.0] for target in targets},
        divisor_map=dict.fromkeys(targets, 1.0),
    )
    config.compute_results = partial(CustomDeberta.compute_results, config)
    num_classes = [3] + [3] * len(targets)
    return FakeModel(lambda n: CustomDeberta.process_logits(config, [torch.randn(n, k) for k in num_classes]))


@pytest.mark.parametrize("keep_tokens", [True, False])
@pytest.mark.parametrize("has_seq_order", [True, False])
def test_prompt_task_complexity_model_stage_empty_batch_schema(has_seq_order: bool, keep_tokens: bool) -> None:
    stage = PromptTaskComplexityModelStage(has_seq_order=has_seq_order, autocast=False, keep_tokens=keep_tokens)
    stage.model = _fake_prompt_task_complexity_model()

    schema = assert_empty_batch_schema_matches(stage, has_seq_order)

    assert schema.field("prompt_complexity_score").type == pa.float64()
    assert schema.field("task_type_1").type in (pa.string(), pa.large_string())
    assert schema.field("reasoning").type == pa.float64()


@pytest.mark.parametrize("keep_tokens", [True, False])
@pytest.mark.parametrize("add_instruction_data_guard", [True, False])
@pytest.mark.parametrize("has_seq_order", [True, False])
def test_aegis_model_stage_empty_batch_schema(
    has_seq_order: bool, add_instruction_data_guard: bool, keep_tokens: bool
) -> None:
    stage = AegisModelStage(
        model_identifier="test/model",
        has_seq_order=has_seq_order,
        add_instruction_data_guard=add_instruction_data_guard,
        autocast=False,
        keep_tokens=keep_tokens,
    )
    if add_instruction_data_guard:
        stage.model = FakeModel(lambda n: torch.rand(n))
    else:
        stage.model = FakeModel(lambda n: torch.randint(0, 100, (n, 4)))

    schema = assert_empty_batch_schema_matches(stage, has_seq_order)

    if add_instruction_data_guard:
        assert schema.field("preds").type == pa.bool_()
        assert schema.field("probs").type == pa.float64()
    else:
        assert schema.field("preds").type == pa.list_(pa.int64())
