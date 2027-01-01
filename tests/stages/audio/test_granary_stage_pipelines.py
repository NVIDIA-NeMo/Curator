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

import dataclasses
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import hydra
import numpy as np
import pytest

from nemo_curator.config.run import create_pipeline_from_yaml
from nemo_curator.models.audio.asr.base import OUTPUT_TRUNCATED_SKIP_REASON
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
# The stages the Indic text YAML defines without listing: LLM text normalization, captioning, ITN, disfluency removal.
INDIC_OPTIONAL_TEXT = (
    "stages=[${shared.manifest_reader},${shared.pn_c_restoration_indic},${shared.text_normalization},"
    "${shared.captioning},${shared.i_t_n_restoration_indic},${shared.disfluency_removal},"
    "${shared.manifest_writer_stage}]"
)
# Two more it defines without listing: text normalization with per-language examples, and romanization.
INDIC_PER_LANGUAGE_TEXT = (
    "stages=[${shared.manifest_reader},${shared.pn_c_restoration_indic},${shared.text_normalization_indic},"
    "${shared.fused_text_l_l_m},${shared.romanization},${shared.manifest_writer_stage}]"
)
# Entity recovery, which the English and European text YAML defines without listing; PnC then reads its output.
V2_ENTITY_RECOVERY = (
    "stages=[${shared.manifest_reader},${shared.entity_recovery},${shared.pn_c_restoration},"
    "${shared.manifest_writer_stage}]",
    "text_key=entity_recovered_text",
)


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
        (V3, ASR_GROUPS[-1][1], ("pnc_prompt=generic",)),
        (V3, ASR_GROUPS[-1][1], ("language_id_split.fasttext=[]", "language_id_split.indiclid=[]")),
        (V3, ASR_GROUPS[-1][1], ("ignore_skip_me=true",)),
        (V3, ASR_GROUPS[-1][1], (INDIC_OPTIONAL_TEXT,)),
        (V3, ASR_GROUPS[-1][1], (INDIC_PER_LANGUAGE_TEXT,)),
        (V2, ASR_GROUPS[0][1], V2_ENTITY_RECOVERY),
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
    # Segmentation and the clip writer name a clip's recording, start and end as NeMo manifests do.
    assert (metadata[3].original_file_key, metadata[3].start_sec_key, metadata[3].end_sec_key) == (
        "original_audio_filepath",
        "original_offset",
        "original_end",
    )
    assert metadata[-2].original_file_key == "original_audio_filepath"
    # The resampler records the recording's own sample rate and channel count, lost in the conversion to 16 kHz mono.
    assert (metadata[1].original_sampling_rate_key, metadata[1].original_channels_key) == (
        "original_sampling_rate",
        "original_channels",
    )
    # Each text operation reads a key the ASR YAML or an earlier operation writes; a missing key reads as empty text.
    written = {asr_stages[-2].output_text_key}
    for stage in text[1:-1]:
        for operation in stage.operation_stages() if hasattr(stage, "operation_stages") else [stage]:
            assert operation.text_key in written, operation.name
            written.add(operation.output_text_key)


@pytest.mark.parametrize("tree", [V2, V3])
def test_the_sharded_metadata_yaml_runs_the_metadata_stages_between_the_shard_reader_and_writer(tree: str) -> None:
    plain = _stages(f"{tree}/metadata/pipeline", "manifest_path=/data/in.jsonl")
    sharded = _stages(f"{tree}/metadata/pipeline_sharded", "input_cfg_path=/data/input_cfg.yaml")

    ends = [type(stage).__name__ for stage in (sharded[0], sharded[-1])]
    assert ends == ["NeMoSpeechAudioReader", "NeMoSpeechWriterStage"]
    # The reader hands over decoded waveforms, so the resampler reads those and not the files.
    assert (sharded[1].input_residency, sharded[1].write_to_disk) == ("waveform", False)
    # The resampler records the source format; after the shard reader's downmix only the rate is still the source's.
    assert (plain[1].original_sampling_rate_key, plain[1].original_channels_key) == (
        "original_sampling_rate",
        "original_channels",
    )
    assert (sharded[1].original_sampling_rate_key, sharded[1].original_channels_key) == (
        "original_sampling_rate",
        None,
    )
    # Only the shard writer keeps read_error rows, so only the sharded YAML lets segmentation emit them.
    assert (plain[3].fail_on_audio_error, sharded[3].fail_on_audio_error) == (True, False)
    # pipeline.yaml names the provenance columns on the stages that write them (the chain test checks them); the
    # shard writer names its own.
    assert (sharded[3].original_file_key, sharded[3].start_sec_key, sharded[3].end_sec_key) == (
        "original_file",
        None,
        None,
    )
    assert [stage.name for stage in sharded[2:-1]] == [stage.name for stage in plain[2:-2]]


def test_the_sharded_english_asr_yaml_runs_the_english_stages_between_the_shard_reader_and_writer() -> None:
    group = f"{V2}/asr_pipeline/en_qwen_omni_qwen_asr"
    plain = _stages(f"{group}/pipeline")
    sharded = _stages(f"{group}/pipeline_sharded", "input_cfg_path=/data/input_cfg.yaml")

    assert [type(stage).__name__ for stage in sharded[::9]] == ["NeMoSpeechAudioReader", "NeMoSpeechWriterStage"]
    # One manifest row per clip; the clip files stay where the metadata stage wrote them.
    assert sharded[-1].save_audio is False
    # The reader hands over decoded waveforms, so the resampler reads those and not the files.
    assert (sharded[1].input_residency, sharded[1].keep_waveform_in_task) == ("waveform", True)
    # Every stage of pipeline.yaml after its reader and row filter runs here, in the same order.
    assert [type(stage).__name__ for stage in plain[:2]] == ["ManifestReader", "PreserveByValueStage"]
    assert [stage.name for stage in sharded[1:-1]] == [stage.name for stage in plain[2:-1]]
    # A shard is complete only when each of its rows reaches the writer, so the row filter of pipeline.yaml becomes
    # a language rule on the model stages; nothing else about them differs.
    routing = {"default_language", "supported_language_codes", "unsupported_language_marks_skip"}
    for plain_stage, sharded_stage in zip(plain[3:6:2], sharded[2:5:2], strict=True):
        same = [field.name for field in dataclasses.fields(plain_stage) if field.init and field.name not in routing]
        assert [getattr(sharded_stage, name) for name in same] == [getattr(plain_stage, name) for name in same]
        assert (sharded_stage.default_language, list(sharded_stage.supported_language_codes)) == (None, ["en"])
    assert (plain[3].unsupported_language_marks_skip, sharded[2].unsupported_language_marks_skip) == (False, True)


@pytest.mark.parametrize(("tree", "asr"), ASR_GROUPS[1:])
def test_each_other_sharded_asr_yaml_runs_its_group_between_the_shard_reader_and_writer(tree: str, asr: str) -> None:
    plain = _stages(f"{tree}/{asr}")
    sharded = _stages(f"{tree}/{asr}_sharded", "input_cfg_path=/data/input_cfg.yaml")

    ends = [type(stage).__name__ for stage in (sharded[0], sharded[-1])]
    assert ends == ["NeMoSpeechAudioReader", "NeMoSpeechWriterStage"]
    assert sharded[-1].save_audio is False
    assert (sharded[1].input_residency, sharded[1].keep_waveform_in_task) == ("waveform", True)
    # Every stage of pipeline.yaml after its reader and row filter runs here, in the same order.
    assert [type(stage).__name__ for stage in plain[:2]] == ["ManifestReader", "PreserveByValueConditionsStage"]
    assert [stage.name for stage in sharded[1:-1]] == [stage.name for stage in plain[2:-1]]
    # The languages the row filter of pipeline.yaml keeps are the ones the primary transcribes; the other rows stay,
    # flagged. Nothing else about the model stages differs.
    primary = sharded[2]
    assert sorted(primary.supported_language_codes) == sorted(row["target_value"] for row in plain[1].conditions)
    assert (primary.default_language, primary.unsupported_language_marks_skip) == (None, True)
    for plain_stage, sharded_stage in zip(plain[3:-1], sharded[2:-1], strict=True):
        if type(plain_stage).__name__ != "ASRStage":
            continue
        same = [field.name for field in dataclasses.fields(plain_stage) if field.init]
        if sharded_stage is primary:
            same.remove("supported_language_codes")
        assert [getattr(sharded_stage, name) for name in same] == [getattr(plain_stage, name) for name in same]


@pytest.mark.parametrize("tree", [V2, V3])
def test_the_sharded_text_yaml_runs_the_text_stages_between_the_shard_reader_and_writer(tree: str) -> None:
    endpoint = "endpoint=http://inference-host:8000/v1"
    plain = _stages(
        f"{tree}/text_pipeline/pipeline", "manifest_path=/out/asr.jsonl", "output_path=/out/final.jsonl", endpoint
    )
    sharded = _stages(f"{tree}/text_pipeline/pipeline_sharded", "input_cfg_path=/data/input_cfg.yaml", endpoint)

    ends = [type(stage).__name__ for stage in (sharded[0], sharded[-1])]
    assert ends == ["NeMoSpeechAudioReader", "NeMoSpeechWriterStage"]
    # The text operations need no audio: the reader drops each decoded waveform and the writer copies no clip.
    assert (sharded[0].keep_waveform, sharded[-1].save_audio) == (False, False)
    # Every text stage of pipeline.yaml runs here unchanged, in the same order.
    for plain_stage, sharded_stage in zip(plain[1:-1], sharded[1:-1], strict=True):
        names = [field.name for field in dataclasses.fields(plain_stage) if field.init]
        assert [getattr(sharded_stage, name) for name in names] == [getattr(plain_stage, name) for name in names]


def test_the_text_yaml_runs_the_quality_flag_only_when_it_is_listed() -> None:
    config = f"{V2}/text_pipeline/pipeline"
    run = ("manifest_path=/out/asr.jsonl", "output_path=/out/final.jsonl", "endpoint=http://inference-host:8000/v1")
    listed = _stages(
        config,
        *run,
        "stages=[${shared.manifest_reader},${shared.disfluency_removal},${shared.transcript_quality_flag},"
        "${shared.manifest_writer_stage}]",
    )

    assert "TranscriptQualityFlag" not in [stage.name for stage in _stages(config, *run)]
    # As listed it compares the two model transcripts (pseudo-labels) and flags at 1 % with the YAML's language key.
    flag = listed[2]
    assert (flag.name, flag.language_key, flag.max_wer_pct) == ("TranscriptQualityFlag", "source_lang", 1.0)
    assert (flag.reference_text_key, flag.hypothesis_text_key, flag.high_quality_key) == (
        "primary_model_prediction",
        "fallback_model_prediction",
        "high_quality",
    )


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


@pytest.mark.parametrize(
    ("truncated", "best", "source"),
    [(set(), "um so we went to the market", "primary"), ({0}, "so we went to the market", "reference")],
)
def test_the_human_transcripts_yaml_has_omni_revise_each_transcript_and_falls_back_to_it(
    truncated: set[int], best: str, source: str
) -> None:
    config = f"{V2}/asr_pipeline/en_qwen_omni_qwen_asr/pipeline_human_transcripts"
    stages = _stages(config, "manifest_path=/data/in.jsonl")
    # No language filter and no recovery model: every row of the manifest is revised by Qwen3-Omni alone.
    assert [type(stage).__name__ for stage in stages] == [
        "ManifestReader",
        "ResampleAudioStage",
        "ASRStage",
        "ASRHallucinationStage",
        "SelectBestPredictionStage",
        "RegexSubstitutionStage",
        "AbbreviationConcatStage",
        "ManifestWriterStage",
    ]
    omni, check, select = stages[2:5]
    omni._adapter = omni._create_adapter()
    omni._adapter._run_inference = MagicMock(return_value=(["um so we went to the market"], set(), truncated))
    waveform = np.zeros(48000, dtype=np.float32)
    data = {"text": "so we went to the market", "duration": 3.0, "sample_rate": 16000, "waveform": waveform}

    tasks = omni.process_batch([AudioTask(data={**data, "_skipme": ""})])
    for stage in (check, select):
        stage.setup()
        tasks = stage.process_batch(tasks)

    # Both prompts take the row's transcript, which the stage hands to the adapter. No source_lang counts as English.
    assert "{transcript}" in omni._adapter.en_prompt_text
    assert "{transcript}" in omni._adapter.prompt_text
    assert omni._adapter._run_inference.call_args.args[1:] == (["English"], ["so we went to the market"])
    # A revision that stops at the token cap is flagged like a hallucination, and the human transcript replaces it.
    row = tasks[0].data
    assert (row["best_prediction"], row["best_prediction_source"], row["_skipme"]) == (best, source, "")
    assert "waveform" not in row


def test_the_second_turn_yaml_adds_a_guarded_second_omni_turn_to_the_english_stages() -> None:
    group = f"{V2}/asr_pipeline/en_qwen_omni_qwen_asr"
    plain = _stages(f"{group}/pipeline")
    variant = _stages(f"{group}/pipeline_second_turn")
    # pipeline.yaml's stages and output file, plus the two stages that turn the second reply into columns.
    assert [stage.name for stage in variant[:4] + variant[6:]] == [stage.name for stage in plain]
    assert variant[-1].output_path == plain[-1].output_path
    omni, copy, guard = variant[3:6]
    omni._adapter = omni._create_adapter()
    assert omni._adapter.followup_prompt.startswith("Now listen to the audio again")
    omni._adapter._run_inference = MagicMock(return_value=(["so we went to the market", "yes"], set(), set()))
    omni._adapter._run_followup = MagicMock(return_value={0: "um so we went to the market", 1: "no it was not that"})
    data = {"source_lang": "en", "duration": 3.0, "sample_rate": 16000}

    tasks = [AudioTask(data={**data, "waveform": np.zeros(48000, dtype=np.float32)}) for _ in range(2)]
    for stage in (omni, copy, guard):
        tasks = stage.process_batch(tasks)

    kept, replaced = (task.data for task in tasks)
    assert kept["primary_model_prediction"] == "so we went to the market"
    assert (kept["primary_model_prediction_s2"], kept["disfluency_wer"]) == ("um so we went to the market", 16.67)
    # The second reply is not the first transcript with its fillers, so the first transcript stands in for it.
    assert replaced["primary_model_prediction_s2"] == replaced["primary_model_prediction"] == "yes"
    assert replaced["disfluency_wer"] > 50.0


@pytest.mark.parametrize(
    ("config", "inputs", "reader", "writer"),
    [
        (
            "pipeline",
            ("manifest_path=/out/asr.jsonl", "output_path=/out/final.jsonl"),
            "manifest_reader",
            "manifest_writer_stage",
        ),
        (
            "pipeline_sharded",
            ("input_cfg_path=/data/input_cfg.yaml",),
            "nemo_speech_audio_reader",
            "nemo_speech_writer_stage",
        ),
    ],
)
def test_the_contextual_asr_stages_run_only_when_listed_after_the_text_stages(
    config: str, inputs: tuple[str, ...], reader: str, writer: str
) -> None:
    overrides = (*inputs, "endpoint=http://inference-host:8000/v1")
    default = _stages(f"{V2}/text_pipeline/{config}", *overrides)
    text = "pn_c_restoration,language_id,text_normalization,fused_text_l_l_m,i_t_n_restoration,disfluency_removal"
    names = [reader, *text.split(","), "contextual_asr_extraction", "contextual_asr_prompt_variant", writer]
    listed = _stages(
        f"{V2}/text_pipeline/{config}",
        *overrides,
        "stages=[" + ",".join(f"${{shared.{name}}}" for name in names) + "]",
    )

    # Neither YAML lists the two stages; listed, they follow the default stages and precede the writer.
    assert not any("ContextualASR" in stage.name for stage in default)
    assert [stage.name for stage in listed[:-3]] == [stage.name for stage in default[:-1]]
    extraction, variants = listed[-3:-1]
    assert (extraction.name, variants.name) == ("ContextualASRExtraction", "ContextualASRPromptVariant")
    # The request reads the PnC transcript and a failed one leaves no reply; the next stage parses that reply.
    assert (extraction.text_key, extraction.output_text_key, extraction.generation_error_text) == (
        "pnc_text",
        "context_asr_raw",
        "",
    )
    assert "{text}" in extraction.prompt
    assert "{language}" in extraction.prompt
    assert (variants.reply_key, variants.language_key) == (extraction.output_text_key, extraction.language_key)
    # Rows draw templates by position, so the size of each list is part of the output.
    assert {pool: len(templates) for pool, templates in variants.templates.items()} == {
        "coarse": 15,
        "coarse_language": 7,
        "fine": 15,
        "fine_language": 7,
    }
    assert len(variants.domain_pool) == 30
    reply = '{"coarse_context_terms": ["Cardiology"], "fine_context_terms": ["stent"]}'
    row = AudioTask(data={"context_asr_raw": reply, "audio_filepath": "/out/clip.opus", "source_lang": "en"})
    context = variants.process(row).data["context_asr"]
    assert "Cardiology" in context["coarse_context_prompt"]
    assert "stent" in context["fine_context_prompt"]


def test_the_text_yaml_runs_the_instruction_packer_only_when_it_is_listed() -> None:
    text = (
        f"{V2}/text_pipeline/pipeline",
        "manifest_path=/out/asr.jsonl",
        "output_path=/out/final.jsonl",
        "endpoint=http://inference-host:8000/v1",
    )
    default = _stages(*text)
    listed = _stages(
        *text,
        "stages=[${shared.manifest_reader},${shared.pn_c_restoration},${shared.language_id},"
        "${shared.text_normalization},${shared.fused_text_l_l_m},${shared.i_t_n_restoration},"
        "${shared.disfluency_removal},${shared.instruction_packer},${shared.manifest_writer_stage}]",
    )

    names = [stage.name for stage in default]
    assert [stage.name for stage in listed] == [*names[:-1], "InstructionPacker", names[-1]]
    packer = listed[-2]
    assert set(packer.prompt_pools) == {
        "transcription",
        "tn-pnc",
        "tn",
        "itn",
        "itn_no-disfluencies",
        "captioning",
        "code_switched",
        "translation",
    }
    # The packer's defaults name the columns and the PnC note the text stages of the YAML write.
    operations = [operation for stage in listed[1:-2] for operation in stage.operation_stages()]
    assert {operation.output_text_key for operation in operations} >= {
        packer.pnc_key,
        packer.tn_key,
        packer.itn_key,
        packer.itn_no_disfluencies_key,
        packer.captioning_key,
        packer.code_switched_key,
        packer.speech_qa_key,
    }
    assert packer.pnc_stage_name in {operation.name for operation in operations}
    assert packer.language_key == listed[1].language_key
