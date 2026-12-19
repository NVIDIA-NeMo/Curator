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

"""CPU-only tests for IndicConformer run through ``ASRStage`` configuration."""

from typing import Any
from unittest.mock import MagicMock

import numpy as np

from nemo_curator.models.audio.asr.base import ASRResult
from nemo_curator.models.audio.indic_conformer_hybrid import INDIC_CONFORMER_HYBRID_LANGS, IndicConformerHybridASR
from nemo_curator.stages.audio.inference.asr.stage import ASRStage
from nemo_curator.tasks import AudioTask

_SAMPLE_RATE = 16_000


def _stage(**overrides: Any) -> ASRStage:  # noqa: ANN401
    """IndicConformer hybrid in-memory ASR: fp32 RNNT, every hybrid language, a missing language is unsupported."""
    config: dict[str, Any] = {
        "adapter_target": "nemo_curator.models.audio.indic_conformer_hybrid.IndicConformerHybridASR",
        "model_id": "ai4bharat/test-checkpoint",
        "adapter_kwargs": {"decode_mode": "rnnt", "rnnt_precision": "fp32", "empty_audio_marks_skip": False},
        "supported_language_codes": sorted(INDIC_CONFORMER_HYBRID_LANGS),
        "missing_language_is_unsupported": True,
        "unsupported_language_marks_skip": False,
        "input_residency": "waveform",
        "audio_filepath_key": "",
        "pred_text_key": "asr_prediction",
        "language_key": "asr_language",
        "fail_on_audio_error": True,
        "batch_size": 128,
        "max_audio_sec_per_actor": 2400.0,
    }
    config.update(overrides)
    return ASRStage(**config)


def _task(language: str | None = "hi") -> AudioTask:
    data: dict[str, object] = {
        "waveform": np.zeros(800, dtype=np.float32),
        "sampling_rate": _SAMPLE_RATE,
    }
    if language is not None:
        data["source_lang"] = language
    return AudioTask(data=data)


def test_indic_conformer_config_exposes_in_memory_contract() -> None:
    stage = _stage(num_workers_override=3)

    assert stage.inputs() == ([], ["waveform", "sampling_rate"])
    assert stage.outputs() == (
        [],
        ["asr_prediction", "_skipme", "additional_notes", "asr_language"],
    )
    assert stage.num_workers() == 3
    assert set(stage.supported_language_codes) == set(INDIC_CONFORMER_HYBRID_LANGS)


def test_indic_conformer_config_builds_adapter_from_adapter_kwargs() -> None:
    stage = _stage(adapter_kwargs={"decode_mode": "ctc", "rnnt_precision": "bf16", "empty_audio_marks_skip": False})

    adapter = stage._create_adapter()

    assert isinstance(adapter, IndicConformerHybridASR)
    assert adapter.model_id == "ai4bharat/test-checkpoint"
    assert adapter.decode_mode == "ctc"
    assert adapter.rnnt_precision == "bf16"
    assert adapter.empty_audio_marks_skip is False
    assert adapter.tensorrt_engine_dir is None
    assert not hasattr(adapter, "inference_batch_size")


def test_indic_conformer_config_passes_tensorrt_engine_dir() -> None:
    stage = _stage(
        adapter_kwargs={"tensorrt_engine_dir": "/engines/indic-conformer", "empty_audio_marks_skip": False},
        batch_size=7,
    )

    adapter = stage._create_adapter()

    assert adapter.tensorrt_engine_dir == "/engines/indic-conformer"
    assert not hasattr(adapter, "inference_batch_size")
    assert stage.batch_size == 7


def test_supported_batch_preserves_order_and_writes_language() -> None:
    stage = _stage()
    adapter = MagicMock()
    adapter.transcribe_batch.return_value = [
        ASRResult(text="namaste", extras={"language_code": "hi"}),
        ASRResult(text="vanakkam", extras={"language_code": "ta"}),
    ]
    stage._adapter = adapter

    results = stage.process_batch([_task("hi"), _task("ta")])

    assert [task.data["asr_prediction"] for task in results] == ["namaste", "vanakkam"]
    assert [task.data["asr_language"] for task in results] == ["hi", "ta"]
    assert all("waveform" not in task.data for task in results)
    inferred = adapter.transcribe_batch.call_args.args[0]
    assert [item["language_code"] for item in inferred] == ["hi", "ta"]
    assert all(item["sample_rate"] == _SAMPLE_RATE for item in inferred)


def test_unsupported_language_is_not_marked_for_global_skip() -> None:
    stage = _stage()
    stage._adapter = MagicMock()

    result = stage.process_batch([_task("zz")])[0]

    assert result.data["asr_prediction"] == ""
    assert result.data["asr_language"] == ""
    assert "_skipme" not in result.data
    assert result.data["additional_notes"] == {
        stage.name: "skipped (unsupported language: zz)",
        "asr_prediction": "lang_not_supported:zz",
    }
    stage._adapter.transcribe_batch.assert_not_called()
