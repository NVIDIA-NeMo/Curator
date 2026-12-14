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

"""Importing a stage module must not load the heavy model stack it only needs at setup time."""

import subprocess
import sys
from collections.abc import Callable

import pytest

from nemo_curator.stages.audio.filtering.sigmos_filter_module.third_party.sigmos.sigmos import SigMOS, _audio_module
from nemo_curator.stages.audio.inference.speaker_diarization.pyannote import _load_pyannote_pipeline
from nemo_curator.stages.audio.inference.vad.whisperx_vad import WhisperXVADModel
from nemo_curator.stages.audio.metrics.wer import ComputeWERStage, word_error_rate_detail
from nemo_curator.stages.audio.tagging.inference.nemo_asr_align import NeMoASRAlignerStage

# "pyannote" rather than "pyannote.audio": the diarization module must import with the whole namespace absent.
HEAVY = ("whisperx", "pyannote", "nemo.collections.asr", "nemo_text_processing", "onnxruntime", "librosa")


@pytest.mark.parametrize(
    "module",
    [
        "nemo_curator.stages.audio.filtering",
        "nemo_curator.stages.audio.filtering.sigmos",
        "nemo_curator.stages.audio.inference.vad.whisperx_vad",
        "nemo_curator.stages.audio.inference.speaker_diarization.pyannote",
        "nemo_curator.stages.audio.metrics.wer",
        "nemo_curator.stages.audio.tagging.inference.nemo_asr_align",
        "nemo_curator.stages.audio.tagging.split",
    ],
)
def test_stage_module_import_is_light(module: str) -> None:
    code = f"import sys, {module}; print(','.join(m for m in {HEAVY!r} if m in sys.modules))"
    loaded = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()  # noqa: S603
    assert loaded == ""


@pytest.mark.parametrize(
    ("blocked", "call", "extra"),
    [
        ("whisperx", lambda: WhisperXVADModel(device="cpu"), "--extra audio_common"),
        ("pyannote", lambda: _load_pyannote_pipeline("m", None), "--extra audio_common"),
        ("nemo", lambda: word_error_rate_detail(["a"], ["a"]), "--extra audio_common"),
        ("nemo_text_processing", lambda: ComputeWERStage().setup(), "--extra audio_common"),
        ("nemo", lambda: NeMoASRAlignerStage().load_model(), "--extra audio_common"),
        ("onnxruntime", lambda: _audio_module("onnxruntime"), "--extra audio_cpu"),
        ("librosa", lambda: SigMOS(model_dir="."), "--extra audio_cpu"),
    ],
)
def test_missing_model_package_names_its_extra(
    blocked: str, call: Callable[[], object], extra: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # In this process so coverage counts the branch. None in sys.modules fails an import, loaded submodules included.
    for name in [blocked, *(m for m in sys.modules if m.startswith(blocked + "."))]:
        monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(ImportError, match=extra):
        call()
