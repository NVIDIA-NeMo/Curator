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

"""CPU-only tests for Indic Transcribe run through ``ASRStage`` configuration."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from nemo_curator.models.audio.asr.base import ASRResult
from nemo_curator.models.audio.asr.indic_transcribe import IndicTranscribeTRTLLMASR
from nemo_curator.stages.audio.inference.asr.stage import ASRStage
from nemo_curator.tasks import AudioTask

_SAMPLE_RATE = 16_000
_REQUIRED_ENGINE_FILES = (
    "encoder/encoder.plan",
    "encoder/config.json",
    "decoder/config.json",
    "decoder/rank0.engine",
    "decoder/vocab.json",
    "preprocessor/config.json",
    "preprocessor/mel_basis.pt",
)


def _stage(**overrides: Any) -> ASRStage:  # noqa: ANN401
    """Indic Transcribe in-memory ASR, configured as the Indic tutorial configures it."""
    config: dict[str, Any] = {
        "adapter_target": "nemo_curator.models.audio.asr.indic_transcribe.IndicTranscribeTRTLLMASR",
        "model_id": "/models/indic-transcribe",
        "input_residency": "waveform",
        "audio_filepath_key": "",
        "pred_text_key": "asr_prediction",
        "language_key": "asr_language",
        "unsupported_language_skip_reason": "lang_not_supported:{stage_name}",
        "preserve_existing_skip": True,
        "fail_on_audio_error": True,
        "batch_size": 64,
        "max_audio_sec_per_actor": 2400.0,
    }
    config.update(overrides)
    return ASRStage(**config)


def _task(language: str, *, samples: int = 800, existing_skip: str | None = None) -> AudioTask:
    data: dict[str, object] = {
        "waveform": np.zeros(samples, dtype=np.float32),
        "sampling_rate": _SAMPLE_RATE,
        "source_lang": language,
    }
    if existing_skip is not None:
        data["_skipme"] = existing_skip
    return AudioTask(data=data)


def _write_engine_files(engine_dir: Path) -> None:
    for relative_path in _REQUIRED_ENGINE_FILES:
        path = engine_dir / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture")


def test_indic_transcribe_config_exposes_in_memory_contract() -> None:
    stage = _stage(num_workers_override=4)

    assert stage.inputs() == ([], ["waveform", "sampling_rate"])
    assert stage.outputs() == (
        [],
        ["asr_prediction", "_skipme", "additional_notes", "asr_language"],
    )
    assert stage.num_workers() == 4


def test_adapter_takes_the_engine_directory_from_model_id_and_options_from_adapter_kwargs() -> None:
    stage = _stage(
        adapter_kwargs={
            "num_beams": 2,
            "max_new_tokens": 99,
            "pnc": True,
            "max_duration_sec": 30.0,
            "min_duration_sec": 1.0,
            "kv_cache_free_gpu_memory_fraction": 0.15,
            "cross_kv_cache_fraction": 0.25,
        }
    )

    adapter = stage._create_adapter()

    assert isinstance(adapter, IndicTranscribeTRTLLMASR)
    assert adapter.model_id == "/models/indic-transcribe"
    assert adapter.num_beams == 2
    assert adapter.max_new_tokens == 99
    assert adapter.pnc is True
    assert adapter.max_duration_sec == 30.0
    assert adapter.min_duration_sec == 1.0
    assert adapter.kv_cache_free_gpu_memory_fraction == 0.15
    assert adapter.cross_kv_cache_fraction == 0.25


def test_unsupported_language_writes_notes_and_skip_reason() -> None:
    stage = _stage()
    adapter = MagicMock()
    adapter.transcribe_batch.return_value = [
        ASRResult(text="namaste", extras={"language_code": "hi", "audio_duration_sec": 0.05}),
        ASRResult(
            text="",
            skipped=True,
            skip_reason="language_not_supported",
            unsupported_language="zz",
            extras={"language_code": "zz", "language_unsupported": True},
        ),
    ]
    stage._adapter = adapter

    supported, unsupported = stage.process_batch([_task("hi"), _task("zz")])

    assert supported.data["asr_prediction"] == "namaste"
    assert supported.data["asr_language"] == "hi"
    assert unsupported.data["asr_prediction"] == ""
    assert unsupported.data["asr_language"] == ""
    assert unsupported.data["_skipme"] == f"lang_not_supported:{stage.name}"
    assert unsupported.data["additional_notes"] == {
        stage.name: "skipped (unsupported language: zz)",
        "asr_prediction": "lang_not_supported:zz",
    }


def test_row_without_language_is_marked_unsupported() -> None:
    stage = _stage()
    adapter = IndicTranscribeTRTLLMASR("/models/indic-transcribe")
    # A runtime that knows only Hindi; it has no process_batch, so reaching the engine would fail.
    adapter._model = SimpleNamespace(tokenizer=SimpleNamespace(langs=["hi"]))
    stage._adapter = adapter

    task = _task("")
    task.data["asr_language"] = "hi"

    result = stage.process_batch([task])[0]

    assert result.data["asr_prediction"] == ""
    assert result.data["asr_language"] == ""
    assert result.data["_skipme"] == f"lang_not_supported:{stage.name}"
    assert result.data["additional_notes"] == {
        stage.name: "skipped (unsupported language: )",
        "asr_prediction": "lang_not_supported:",
    }
    assert list(result.data)[-3:] == ["asr_prediction", "additional_notes", "_skipme"]


def test_unsupported_language_preserves_existing_skip() -> None:
    stage = _stage(keep_waveform=True)
    adapter = MagicMock()
    adapter.transcribe_batch.return_value = [
        ASRResult(
            text="",
            skipped=True,
            skip_reason="language_not_supported",
            unsupported_language="zz",
            extras={"language_code": "zz", "language_unsupported": True},
        )
    ]
    stage._adapter = adapter

    result = stage.process_batch([_task("zz", existing_skip="upstream_reason")])[0]

    assert result.data["_skipme"] == "upstream_reason"
    assert "waveform" in result.data


def test_truncated_result_adds_encoder_window_note() -> None:
    stage = _stage()
    adapter = MagicMock()
    adapter.transcribe_batch.return_value = [
        ASRResult(
            text="partial",
            extras={"language_code": "hi", "truncated": True, "audio_duration_sec": 45.0, "max_duration_sec": 40.0},
        )
    ]
    stage._adapter = adapter

    result = stage.process_batch([_task("hi")])[0]

    assert "45.00s exceeds 40s encoder window" in result.data["additional_notes"][stage.name]


def test_exact_encoder_window_is_not_marked_truncated() -> None:
    stage = _stage()
    adapter = MagicMock()
    adapter.transcribe_batch.return_value = [
        ASRResult(
            text="complete",
            extras={"language_code": "hi", "truncated": False, "audio_duration_sec": 40.0, "max_duration_sec": 40.0},
        )
    ]
    stage._adapter = adapter

    result = stage.process_batch([_task("hi")])[0]

    # Only the model note (its engine directory), no truncation note.
    assert result.data["additional_notes"] == {stage.name: "/models/indic-transcribe"}


def test_setup_on_node_only_validates_engine_artifacts(tmp_path: Path) -> None:
    _write_engine_files(tmp_path)
    stage = _stage(model_id=str(tmp_path))

    stage.setup_on_node()

    assert stage._adapter is None


def test_missing_engine_directory_is_rejected_during_prefetch() -> None:
    stage = _stage(model_id="")

    with pytest.raises(RuntimeError, match="download_weights_on_node failed") as exc_info:
        stage.setup_on_node()

    assert isinstance(exc_info.value.__cause__, ValueError)
