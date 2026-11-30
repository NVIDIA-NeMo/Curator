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

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import hydra
import numpy as np
import pytest

from nemo_curator.config.run import create_pipeline_from_yaml
from nemo_curator.models.asr.base import OUTPUT_TRUNCATED_SKIP_REASON
from nemo_curator.tasks import AudioTask

AUDIO_DIR = Path(__file__).resolve().parents[3] / "tutorials/audio"
V2, V3 = "granary_v2", "granary_v3_indic"
# (tree, ASR YAML): every ASR group, each run between its tree's metadata and text YAMLs.
ASR_GROUPS = [
    (V2, "asr_pipeline/en_qwen_omni_qwen_asr/pipeline"),
    (V2, "asr_pipeline/european_qwen_omni_qwen_asr/pipeline"),
    (V2, "asr_pipeline/european_parakeet_v3_whisper/pipeline"),
    (V2, "asr_pipeline/european_whisper_parakeet_v3/pipeline"),
    (V2, "asr_pipeline/th_fa_qwen_asr_whisper/pipeline"),
    (V2, "asr_pipeline/ms_tl_whisper_qwen_asr/pipeline"),
    (V3, "asr_pipeline/pipeline"),
]


@pytest.fixture(scope="session")
def shared_ray_cluster() -> None:
    """Configuration tests do not start a Ray cluster."""


@pytest.fixture(autouse=True)
def h100_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a GPU the memory lookup falls back to 24 GB, too small for the Indic Transcribe slices."""
    monkeypatch.setattr("nemo_curator.stages.resources._get_gpu_memory_gb", lambda: 80.0)


@pytest.fixture(autouse=True)
def checkout_root(monkeypatch: pytest.MonkeyPatch) -> None:
    """The prompts search path, regex rules and hallucination phrases are paths from the checkout root."""
    monkeypatch.chdir(AUDIO_DIR.parents[1])


def _compose(config: str, *overrides: str):  # noqa: ANN202
    """Compose ``<tree>/<folder>/<name>.yaml`` given as ``<tree>/<folder>/<name>``."""
    folder, name = config.rsplit("/", 1)
    with hydra.initialize_config_dir(version_base=None, config_dir=str(AUDIO_DIR / folder)):
        return hydra.compose(
            config_name=name,
            overrides=["model_dir=/models", "output_dir=/out", *overrides],
        )


def _stages(config: str, *overrides: str) -> list:
    return create_pipeline_from_yaml(_compose(config, *overrides), log_config=False).stages


@pytest.mark.parametrize(
    ("tree", "asr", "overrides"),
    [
        *((tree, asr, ()) for tree, asr in ASR_GROUPS),
        (V3, ASR_GROUPS[-1][1], ("pnc_prompt=indic",)),
        (V3, ASR_GROUPS[-1][1], ("language_id_split.fasttext=[hi]", "language_id_split.indiclid=[mni]")),
        (V3, ASR_GROUPS[-1][1], ("ignore_skip_me=true",)),
    ],
)
def test_each_asr_group_chains_metadata_asr_and_text(tree: str, asr: str, overrides: tuple[str, ...]) -> None:
    """Each stage YAML builds, and each reads the manifest the previous one writes; the options are the text YAML's."""
    metadata = _stages(f"{tree}/metadata/pipeline", "manifest_path=/data/in.jsonl")
    asr_cfg = _compose(f"{tree}/{asr}")
    asr_stages = create_pipeline_from_yaml(asr_cfg, log_config=False).stages
    text = _stages(
        f"{tree}/text_pipeline/pipeline",
        f"manifest_path={asr_cfg.output_path}",
        "output_path=/out/final.jsonl",
        "endpoint=http://inference-host:8000/v1",
        *overrides,
    )

    hydra.utils.instantiate(_compose(f"{tree}/text_pipeline/pipeline", "cache_root=/cache").inference_server)
    for stages in (metadata, asr_stages, text):
        assert len({stage.name for stage in stages}) == len(stages)
    assert metadata[-1].output_path == asr_stages[0].manifest_path == "/out/metadata.jsonl"
    assert asr_stages[-1].output_path == text[0].manifest_path == asr_cfg.output_path
    # Each text operation reads a key the ASR YAML or an earlier operation writes; a missing key reads as empty text.
    written = {asr_stages[-2].output_text_key}
    for stage in text[1:-1]:
        for operation in stage.operation_stages() if hasattr(stage, "operation_stages") else [stage]:
            assert operation.text_key in written, operation.name
            written.add(operation.output_text_key)


@pytest.mark.parametrize(
    ("recovered", "source", "skip"),
    [("so we went to the market", "fallback", ""), ("", "primary", OUTPUT_TRUNCATED_SKIP_REASON)],
)
def test_an_omni_transcript_stopped_at_the_cap_yields_to_the_recovery(recovered: str, source: str, skip: str) -> None:
    # The truncation flag carries the Hallucination: prefix, so a clean recovery clears it.
    stages = {stage.name: stage for stage in _stages(f"{V2}/asr_pipeline/en_qwen_omni_qwen_asr/pipeline")}
    omni = stages["QwenOmni_primary"]
    omni._adapter = omni._create_adapter()
    omni._adapter._run_inference = MagicMock(return_value=(["so we went to the"], set(), {0}))
    recovery = stages["QwenASR_recovery"]
    recovery._adapter = recovery._create_adapter()
    recovery._adapter._model = MagicMock()
    recovery._adapter._model.transcribe.return_value = [SimpleNamespace(text=recovered, language="")]
    data = {"source_lang": "en", "duration": 3.0, "sample_rate": 16000, "waveform": np.zeros(48000, dtype=np.float32)}

    tasks = omni.process_batch([AudioTask(data={**data, "_skipme": ""})])
    stages["WhisperHallucination_primary"].setup()
    tasks = recovery.process_batch(stages["WhisperHallucination_primary"].process_batch(tasks))
    for name in ("WhisperHallucination_asr", "SelectBestPrediction"):
        stages[name].setup()
        tasks = stages[name].process_batch(tasks)

    assert tasks[0].data["primary_model_prediction"] == ""
    assert (tasks[0].data["best_prediction"], tasks[0].data["best_prediction_source"]) == (recovered, source)
    assert tasks[0].data["_skipme"] == skip
