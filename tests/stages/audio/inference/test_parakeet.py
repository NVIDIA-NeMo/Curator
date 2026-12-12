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

"""CPU-only tests for Parakeet run through ``ASRStage`` configuration."""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np

from nemo_curator.models.audio.asr.base import ASRResult
from nemo_curator.models.audio.asr.indic_parakeet_rnnt_tensorrt import (
    TensorRTParakeetRNNTAdapter,
)
from nemo_curator.models.audio.asr.nemo_asr import PARAKEET_TDT_0_6B_V3_LANGS, NeMoASRAdapter
from nemo_curator.stages.audio.inference.asr.stage import ASRStage
from nemo_curator.tasks import AudioTask

_SAMPLE_RATE = 16_000
_NEMO_TARGET = "nemo_curator.models.audio.asr.nemo_asr.NeMoASRAdapter"
_TENSORRT_TARGET = "nemo_curator.models.audio.asr.indic_parakeet_rnnt_tensorrt.TensorRTParakeetRNNTAdapter"


def _stage(**overrides: Any) -> ASRStage:  # noqa: ANN401
    """Parakeet in-memory ASR, configured as the Indic tutorial configures it."""
    config: dict[str, Any] = {
        "adapter_target": _NEMO_TARGET,
        "model_id": "nvidia/parakeet-tdt-0.6b-v3",
        "adapter_kwargs": {"empty_audio_marks_skip": False, "use_cuda_graph_decoder": False},
        "supported_language_codes": sorted(PARAKEET_TDT_0_6B_V3_LANGS),
        "missing_language_is_unsupported": True,
        "unsupported_language_marks_skip": False,
        "input_residency": "waveform",
        "audio_filepath_key": "",
        "pred_text_key": "asr_prediction",
        "language_key": "asr_language",
        "fail_on_audio_error": True,
        "batch_size": 16,
        "max_audio_sec_per_actor": 2400.0,
    }
    config.update(overrides)
    return ASRStage(**config)


def _task(language: str) -> AudioTask:
    return AudioTask(
        data={
            "waveform": np.zeros(800, dtype=np.float32),
            "sampling_rate": _SAMPLE_RATE,
            "source_lang": language,
        }
    )


def test_parakeet_config_exposes_in_memory_contract() -> None:
    stage = _stage(num_workers_override=2)

    assert stage.inputs() == ([], ["waveform", "sampling_rate"])
    assert stage.outputs() == (
        [],
        ["asr_prediction", "_skipme", "additional_notes", "asr_language"],
    )
    assert set(stage.supported_language_codes) == set(PARAKEET_TDT_0_6B_V3_LANGS)
    assert stage.num_workers() == 2


def test_parakeet_config_builds_nemo_adapter_from_adapter_kwargs() -> None:
    stage = _stage(model_id="/models/indic-parakeet.nemo", supported_language_codes=["hi", "ta"], batch_size=7)

    adapter = stage._create_adapter()

    assert isinstance(adapter, NeMoASRAdapter)
    assert adapter.model_id == "/models/indic-parakeet.nemo"
    assert adapter.empty_audio_marks_skip is False
    assert adapter.use_cuda_graph_decoder is False
    assert stage.batch_size == 7


def test_parakeet_config_builds_tensorrt_adapter_without_an_adapter_batch_size() -> None:
    stage = _stage(
        adapter_target=_TENSORRT_TARGET,
        model_id="/engines/indic-rnnt",
        adapter_kwargs={"chunking_mode": "none", "empty_audio_marks_skip": False},
        supported_language_codes=["hi", "ta"],
        batch_size=12,
    )

    adapter = stage._create_adapter()

    assert isinstance(adapter, TensorRTParakeetRNNTAdapter)
    assert adapter.model_id == str(Path("/engines/indic-rnnt/model.nemo"))
    assert adapter.engine_dir == Path("/engines/indic-rnnt")
    assert adapter.chunking_mode == "none"
    assert adapter.empty_audio_marks_skip is False
    assert not hasattr(adapter, "batch_size")
    assert not hasattr(adapter, "inference_batch_size")
    assert stage.batch_size == 12


def test_language_filter_only_sends_supported_rows_to_adapter() -> None:
    stage = _stage(supported_language_codes=["en"], keep_waveform=True)
    adapter = MagicMock()
    adapter.transcribe_batch.return_value = [ASRResult(text="hello", extras={"language_code": "en"})]
    stage._adapter = adapter

    results = stage.process_batch([_task("hi"), _task("en")])

    assert [task.data["asr_prediction"] for task in results] == ["", "hello"]
    assert [task.data["asr_language"] for task in results] == ["", "en"]
    assert "_skipme" not in results[0].data
    assert results[0].data["additional_notes"]["asr_prediction"] == "lang_not_supported:hi"
    inferred = adapter.transcribe_batch.call_args.args[0]
    assert len(inferred) == 1
    assert inferred[0]["language_code"] == "en"
    assert "waveform" in results[0].data
