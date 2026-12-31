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

from unittest import mock

import numpy as np
import pandas as pd
import pytest
import torch

from nemo_curator.stages.math.classifiers.finemath import (
    CENTER_CROPPED_TEXT_FIELD,
    FINEMATH_MODEL_ID,
    MAX_SEQ_LENGTH,
    CenterCropTextStage,
    FineMathClassifier,
    FineMathModelStage,
)
from nemo_curator.stages.text.models.tokenizer import TokenizerStage
from nemo_curator.tasks import DocumentBatch


class TestCenterCropTextStage:
    """Test the CenterCropTextStage class."""

    def test_mid_slice_function(self) -> None:
        """Test the _mid_slice static method."""
        # Test with short string (no cropping needed — crop window exceeds length)
        short_text = "Hello World"  # 11 characters, mid=5
        result = CenterCropTextStage._mid_slice(short_text, 100)
        # m=5, b=max(0, 5-100)=0, e=min(5+100, 11)=11
        assert result == "Hello World"  # s[0:11]

        # Test with long string (cropping needed)
        long_text = "0123456789" * 10  # 100 characters, mid=50
        result = CenterCropTextStage._mid_slice(long_text, 10)
        # m=50, b=max(0, 50-10)=40, e=min(50+10, 100-1)=60
        assert len(result) == 20  # s[40:60]
        expected = long_text[40:60]  # Get the actual slice from the long text
        assert result == expected

        # Test edge case with empty string
        result = CenterCropTextStage._mid_slice("", 10)
        assert result == ""

    def test_process_with_cropping(self) -> None:
        """Test process method with text that needs cropping."""
        stage = CenterCropTextStage(center_crop_chars=5)

        # Create test data with long text
        long_text = "0123456789ABCDEFGHIJ"  # 20 characters, mid=10
        df = pd.DataFrame({"text": [long_text, "short"]})
        batch = DocumentBatch(data=df, dataset_name="test")

        result = stage.process(batch)

        # Long text: m=10, b=max(0, 10-5)=5, e=min(10+5, 20)=15
        # Should get s[5:15] = "56789ABCDE"
        cropped_text = result.data["text"].iloc[0]
        assert len(cropped_text) == 10
        assert cropped_text == "56789ABCDE"

        # Short text: "short" has 5 chars, mid=2, b=max(0, 2-5)=0, e=min(2+5, 5)=5
        # Should get s[0:5] = "short"
        assert result.data["text"].iloc[1] == "short"

    def test_process_no_cropping_needed(self) -> None:
        """Test process method when no cropping is needed."""
        stage = CenterCropTextStage(center_crop_chars=100)

        df = pd.DataFrame({"text": ["Short text", "Another short text"]})
        batch = DocumentBatch(data=df, dataset_name="test")

        result = stage.process(batch)

        # With large crop_chars, text should not be cropped
        # "Short text" (10 chars): m=5, b=0, e=min(5+100, 10)=10, so s[0:10]="Short text"
        assert result.data["text"].iloc[0] == "Short text"
        # "Another short text" (18 chars): m=9, b=0, e=min(9+100, 18)=18, so s[0:18]
        assert result.data["text"].iloc[1] == "Another short text"

    def test_process_zero_crop_chars(self) -> None:
        """Test process method with zero crop characters."""
        stage = CenterCropTextStage(center_crop_chars=0)

        df = pd.DataFrame({"text": ["Any text here"]})
        batch = DocumentBatch(data=df, dataset_name="test")

        result = stage.process(batch)

        # Should remain unchanged when crop_chars is 0
        assert result.data["text"].iloc[0] == "Any text here"

    def test_process_zero_crop_chars_with_output_field(self) -> None:
        """With cropping disabled, a separate output_field still gets the original text."""
        stage = CenterCropTextStage(center_crop_chars=0, output_field="cropped")

        batch = DocumentBatch(data=pd.DataFrame({"text": ["Any text here"]}), dataset_name="test")
        result = stage.process(batch)

        assert result.data["cropped"].tolist() == ["Any text here"]
        assert result.data["text"].tolist() == ["Any text here"]

    def test_process_existing_output_field_raises(self) -> None:
        """An existing input column named like output_field is not overwritten."""
        stage = CenterCropTextStage(center_crop_chars=5, output_field="cropped")

        batch = DocumentBatch(
            data=pd.DataFrame({"text": ["0123456789ABCDEFGHIJ"], "cropped": ["keep"]}), dataset_name="test"
        )
        with pytest.raises(ValueError, match="already exists"):
            stage.process(batch)

    def test_process_twice_on_same_batch(self) -> None:
        """process() does not add the output column to the input batch, so it can be called again."""
        stage = CenterCropTextStage(center_crop_chars=5, output_field="cropped")

        batch = DocumentBatch(data=pd.DataFrame({"text": ["0123456789ABCDEFGHIJ"]}), dataset_name="test")
        first = stage.process(batch)
        second = stage.process(batch)

        assert batch.data.columns.tolist() == ["text"]
        assert first.data["cropped"].tolist() == ["56789ABCDE"]
        assert second.data["cropped"].tolist() == ["56789ABCDE"]

    def test_process_does_not_mutate_input_text(self) -> None:
        """In-place cropping (output_field == text_field) leaves the input batch untouched."""
        stage = CenterCropTextStage(center_crop_chars=5)

        batch = DocumentBatch(data=pd.DataFrame({"text": ["0123456789ABCDEFGHIJ"]}), dataset_name="test")
        result = stage.process(batch)

        assert result.data["text"].tolist() == ["56789ABCDE"]
        assert batch.data["text"].tolist() == ["0123456789ABCDEFGHIJ"]

    def test_process_missing_text_field(self) -> None:
        """Test process method when text field is missing."""
        stage = CenterCropTextStage(text_field="missing_field")

        df = pd.DataFrame({"other_field": ["Some text"]})
        batch = DocumentBatch(data=df, dataset_name="test")

        result = stage.process(batch)

        # Should return unchanged when field is missing
        assert "other_field" in result.data.columns
        assert "missing_field" not in result.data.columns


class TestFineMathModelStage:
    """Test the FineMathModelStage class."""

    def test_configure_forward(self) -> None:
        """Test _configure_forward method modifies model forward function."""
        # Create a mock model
        mock_model = mock.Mock()
        mock_logits = mock.Mock()
        mock_logits.squeeze.return_value.float.return_value = torch.tensor([1.5, 2.5, 3.5])
        mock_output = mock.Mock()
        mock_output.logits = mock_logits
        mock_model.forward.return_value = mock_output

        # Configure the forward function
        configured_model = FineMathModelStage._configure_forward(mock_model)

        # Test that the forward function was modified
        assert configured_model is mock_model

        # Test calling the modified forward function
        with mock.patch("torch.no_grad"):
            configured_model.forward(input_ids=torch.tensor([1, 2, 3]))

        # Verify the result is processed correctly
        mock_logits.squeeze.assert_called_once_with(-1)
        mock_logits.squeeze.return_value.float.assert_called_once()

    def test_configure_forward_logits_processing(self) -> None:
        """Test _configure_forward correctly processes logits (squeeze + float)."""
        mock_model = mock.Mock()
        mock_logits = mock.Mock()
        mock_logits.squeeze.return_value.float.return_value = torch.tensor([1.5])
        mock_output = mock.Mock()
        mock_output.logits = mock_logits
        mock_model.forward.return_value = mock_output

        # Autocast is now handled by parent ModelStage.process(), not _configure_forward
        configured_model = FineMathModelStage._configure_forward(mock_model)

        # Test calling the modified forward function
        with mock.patch("torch.no_grad"):
            configured_model.forward(input_ids=torch.tensor([1]))

        # Verify logits are squeezed and converted to float
        mock_logits.squeeze.assert_called_once_with(-1)
        mock_logits.squeeze.return_value.float.assert_called_once()

    def test_process_model_output(self) -> None:
        """Test process_model_output method."""
        stage = FineMathModelStage(model_identifier="test-model")

        # Create mock tensor output
        mock_tensor = mock.Mock()
        mock_tensor.cpu.return_value.numpy.return_value = np.array([1.2, 3.8, 5.5, -0.5, 2.0])

        result = stage.process_model_output(mock_tensor)

        # Check that scores are clamped to [0, 5] range
        expected_float_scores = np.array([1.2, 3.8, 5.0, 0.0, 2.0])  # Clamped to [0, 5]
        expected_int_scores = np.array([1, 4, 5, 0, 2])  # round(clip(score, 0, 5))

        np.testing.assert_array_almost_equal(result["finemath_scores"], expected_float_scores)
        np.testing.assert_array_equal(result["finemath_int_scores"], expected_int_scores)

    def test_process_model_output_custom_columns(self) -> None:
        """Test process_model_output with custom column names."""
        stage = FineMathModelStage(
            model_identifier="test-model", float_score_column="custom_float", int_score_column="custom_int"
        )

        mock_tensor = mock.Mock()
        mock_tensor.cpu.return_value.numpy.return_value = np.array([2.5])

        result = stage.process_model_output(mock_tensor)

        assert "custom_float" in result
        assert "custom_int" in result
        np.testing.assert_array_almost_equal(result["custom_float"], [2.5])
        np.testing.assert_array_equal(result["custom_int"], [2])

    def test_create_output_dataframe(self) -> None:
        """Test create_output_dataframe method."""
        stage = FineMathModelStage(model_identifier="test-model")

        # Create input DataFrame with tokenizer columns
        input_df = pd.DataFrame(
            {
                "text": ["Sample text 1", "Sample text 2"],
                "input_ids": [[1, 2, 3], [4, 5, 6]],
                "attention_mask": [[1, 1, 1], [1, 1, 0]],
                "other_column": ["value1", "value2"],
            }
        )

        # Create collected output
        collected_output = {"finemath_scores": [2.5, 3.8], "finemath_int_scores": [3, 4]}

        result_df = stage.create_output_dataframe(input_df, collected_output)

        # Check that tokenizer columns are dropped
        assert "input_ids" not in result_df.columns
        assert "attention_mask" not in result_df.columns

        # Check that other columns are preserved
        assert "text" in result_df.columns
        assert "other_column" in result_df.columns

        # Check that score columns are added
        assert "finemath_scores" in result_df.columns
        assert "finemath_int_scores" in result_df.columns

        # Verify values
        assert result_df["finemath_scores"].tolist() == [2.5, 3.8]
        assert result_df["finemath_int_scores"].tolist() == [3, 4]

    def test_create_output_dataframe_missing_drop_column(self) -> None:
        """A drop column absent from the input is skipped instead of raising KeyError."""
        stage = FineMathModelStage(model_identifier="test-model", drop_columns=[CENTER_CROPPED_TEXT_FIELD])

        input_df = pd.DataFrame({"text": ["a"], "input_ids": [[1]], "attention_mask": [[1]]})
        result_df = stage.create_output_dataframe(
            input_df, {"finemath_scores": np.array([1.0]), "finemath_int_scores": np.array([1])}
        )

        assert result_df.columns.tolist() == ["text", "finemath_scores", "finemath_int_scores"]


class TestFineMathClassifier:
    """Test the FineMathClassifier composite stage."""

    def test_post_init_creates_stages(self) -> None:
        """Test that __post_init__ creates the correct stages."""
        classifier = FineMathClassifier()

        # Should have 3 stages: CenterCropTextStage, TokenizerStage and FineMathModelStage
        assert len(classifier.stages) == 3

        # Check center crop stage
        center_crop_stage = classifier.stages[0]
        assert isinstance(center_crop_stage, CenterCropTextStage)
        assert center_crop_stage.text_field == "text"
        assert center_crop_stage.center_crop_chars == 10_000

        # Check tokenizer stage
        tokenizer_stage = classifier.stages[1]
        assert tokenizer_stage.model_identifier == FINEMATH_MODEL_ID
        assert tokenizer_stage.text_field == CENTER_CROPPED_TEXT_FIELD
        assert tokenizer_stage.max_seq_length == MAX_SEQ_LENGTH

        # Check model stage
        model_stage = classifier.stages[2]
        assert isinstance(model_stage, FineMathModelStage)
        assert model_stage.model_identifier == FINEMATH_MODEL_ID
        assert model_stage.float_score_column == "finemath_scores"
        assert model_stage.int_score_column == "finemath_int_scores"

    def test_reserved_text_field_raises(self) -> None:
        """The temporary crop column name cannot be used as text_field when cropping is on."""
        with pytest.raises(ValueError, match="reserved"):
            FineMathClassifier(text_field=CENTER_CROPPED_TEXT_FIELD)

        # Without cropping there is no temporary column, so the name is allowed
        FineMathClassifier(text_field=CENTER_CROPPED_TEXT_FIELD, center_crop_chars=None)

    def test_name_generation(self) -> None:
        """Test that the classifier name is generated correctly."""
        classifier = FineMathClassifier()

        # Name should be based on the model identifier with format_name_with_suffix
        # "HuggingFaceTB/finemath-classifier" -> "finemath_classifier_classifier"
        expected_name = "finemath_classifier_classifier"
        assert classifier.name == expected_name

    @pytest.fixture
    def math_dataset(self) -> DocumentBatch:
        """Create a sample dataset with mathematical content."""
        text = [
            "The quadratic formula is x = (-b ± √(b² - 4ac)) / 2a",
            "In calculus, the derivative of x² is 2x",
            "The Pythagorean theorem states that a² + b² = c²",
            "Linear algebra deals with vector spaces and matrices",
            "This is just regular text without mathematical content",
        ]
        df = pd.DataFrame({"text": text})
        return DocumentBatch(
            data=df,
            dataset_name="math_test_1",
        )

    def test_classifier_structure_with_math_dataset(self, math_dataset: DocumentBatch) -> None:
        """Test classifier structure with mathematical dataset."""
        classifier = FineMathClassifier()

        # Check that input columns match dataset
        input_columns = classifier.inputs()[1]
        assert all(col in math_dataset.data.columns for col in input_columns)

        # Check decomposition
        stages = classifier.decompose()
        assert len(stages) == 3

        # Verify stage types
        assert isinstance(stages[0], CenterCropTextStage)
        assert isinstance(stages[1], TokenizerStage)
        assert isinstance(stages[2], FineMathModelStage)

    def test_classifier_with_different_text_field(self) -> None:
        """Test classifier with different text field name."""
        classifier = FineMathClassifier(text_field="content")

        # Create dataset with different text field
        df = pd.DataFrame({"content": ["Mathematical equation: E = mc²"]})
        dataset = DocumentBatch(data=df, dataset_name="test")

        # Check that input columns match
        input_columns = classifier.inputs()[1]
        assert "content" in input_columns
        assert all(col in dataset.data.columns for col in input_columns)

    def test_edge_case_empty_dataset(self) -> None:
        """Test classifier behavior with empty dataset."""
        classifier = FineMathClassifier()

        # Create empty dataset
        df = pd.DataFrame({"text": []})
        empty_dataset = DocumentBatch(data=df, dataset_name="empty")

        # Should still have correct input/output structure
        input_columns = classifier.inputs()[1]
        assert all(col in empty_dataset.data.columns for col in input_columns)

        output_columns = classifier.outputs()[1]
        expected_outputs = ["finemath_scores", "finemath_int_scores"]
        assert output_columns == expected_outputs

    def test_score_clamping_edge_cases(self) -> None:
        """Test score processing with edge case values."""
        stage = FineMathModelStage(model_identifier="test-model")

        # Test extreme values
        mock_tensor = mock.Mock()
        extreme_values = np.array([10.0, -5.0, 0.0, 5.0, 2.5, 4.9, 5.1])
        mock_tensor.cpu.return_value.numpy.return_value = extreme_values

        result = stage.process_model_output(mock_tensor)

        # Float scores should be clamped to [0, 5]
        expected_float = np.array([5.0, 0.0, 0.0, 5.0, 2.5, 4.9, 5.0])
        np.testing.assert_array_almost_equal(result["finemath_scores"], expected_float)

        # Int scores should be clamped then rounded: round(clip(score, 0, 5))
        # [10.0, -5.0, 0.0, 5.0, 2.5, 4.9, 5.1] -> [5, 0, 0, 5, 2, 5, 5]
        expected_int = np.array([5, 0, 0, 5, 2, 5, 5])
        np.testing.assert_array_equal(result["finemath_int_scores"], expected_int)

    def test_center_crop_keeps_full_text_in_output(self) -> None:
        """Only the tokenizer input is center-cropped; the output keeps the original text."""
        classifier = FineMathClassifier(center_crop_chars=5, sort_by_length=False)
        crop_stage, tokenizer_stage, model_stage = classifier.decompose()

        tokenized_texts = []

        def batch_encode_plus(texts: list[str], **_kwargs) -> mock.Mock:
            tokenized_texts.extend(texts)
            return mock.Mock(
                input_ids=np.ones((len(texts), 4), dtype=int), attention_mask=np.ones((len(texts), 4), dtype=int)
            )

        tokenizer_stage.tokenizer = mock.Mock(batch_encode_plus=batch_encode_plus)

        long_text = "0123456789ABCDEFGHIJ"
        batch = DocumentBatch(data=pd.DataFrame({"text": [long_text, "short"]}), dataset_name="test")
        df = tokenizer_stage.process(crop_stage.process(batch)).to_pandas()
        result = model_stage.create_output_dataframe(
            df, {"finemath_scores": np.array([1.0, 2.0]), "finemath_int_scores": np.array([1, 2])}
        )

        assert tokenized_texts == ["56789ABCDE", "short"]
        assert batch.data.columns.tolist() == ["text"]
        assert result["text"].tolist() == [long_text, "short"]
        assert CENTER_CROPPED_TEXT_FIELD not in result.columns

    def test_no_crop_keeps_column_named_like_crop_field(self) -> None:
        """Without cropping, an input column named like the temporary crop column is kept."""
        classifier = FineMathClassifier(center_crop_chars=None)
        _, model_stage = classifier.decompose()

        df = pd.DataFrame(
            {
                "text": ["a", "b"],
                CENTER_CROPPED_TEXT_FIELD: ["user", "data"],
                "input_ids": [[1], [2]],
                "attention_mask": [[1], [1]],
            }
        )
        result = model_stage.create_output_dataframe(
            df, {"finemath_scores": np.array([1.0, 2.0]), "finemath_int_scores": np.array([1, 2])}
        )

        assert result[CENTER_CROPPED_TEXT_FIELD].tolist() == ["user", "data"]

    @pytest.mark.gpu
    def test_classify_math_documents(self, math_dataset: DocumentBatch) -> None:
        """Classify math documents with the real tokenizer and GPU model."""
        classifier = FineMathClassifier(model_inference_batch_size=2)
        stages = classifier.decompose()
        result = math_dataset

        try:
            for stage in stages:
                stage.setup_on_node()
                stage.setup()
                result = stage.process(result)
        finally:
            for stage in reversed(stages):
                stage.teardown()

        assert result.data["text"].tolist() == math_dataset.data["text"].tolist()
        assert result.data["finemath_scores"].between(0.0, 5.0).all()
        np.testing.assert_array_equal(
            result.data["finemath_int_scores"].to_numpy(),
            result.data["finemath_scores"].round().to_numpy(),
        )
