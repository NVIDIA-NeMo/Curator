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

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "benchmarking"))

from nemo_curator_benchmarking.config import build_benchmark_config_plan
from runner.utils import merge_config_files

_CONFIG_DIR = Path(__file__).resolve().parents[3] / "benchmarking"


def _entries(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {entry["name"]: entry for entry in config["entries"]}


def _requirement(entry: dict[str, Any], metric: str) -> dict[str, Any]:
    return next(requirement for requirement in entry["requirements"] if requirement["metric"] == metric)


def test_benchmarks_yaml_is_complete_default_8xh100_config() -> None:
    config = merge_config_files([_CONFIG_DIR / "benchmarks.yaml"])
    entries = _entries(config)

    assert config["ray"] == {"num_cpus": 128, "num_gpus": 8, "enable_object_spilling": False}
    slack_sink = next(sink for sink in config["sinks"] if sink["name"] == "slack")
    assert slack_sink["enabled"] is False
    assert slack_sink["ping_users_on_failure"] is False
    assert config["object_store_size"] == 536870912000
    assert config["max_timeout_s"] == 14340
    assert "audio_tagging_tts_xenna_repeat" not in entries
    for entry_name in ("audio_tagging_tts_xenna", "audio_tagging_tts_raydata"):
        assert "--gpu-stage-num-workers" not in entries[entry_name]["args"]
    replica_8_arg = '--autoscaling-config=\'{"min_replicas": 8, "max_replicas": 8}\''
    assert replica_8_arg in entries["ndd_dynamo"]["args"]
    for entry_name in ("exact_dedup_identification", "fuzzy_dedup_identification"):
        assert "environment" not in entries[entry_name]


def test_4xgb200_64cpu_override_updates_resources_and_caps_timeouts() -> None:
    config = merge_config_files([_CONFIG_DIR / "benchmarks.yaml", _CONFIG_DIR / "4xGB200-64CPU.yaml"])
    entries = _entries(config)

    assert config["ray"] == {"num_cpus": 64, "num_gpus": 4, "enable_object_spilling": False}
    assert config["object_store_size"] == 429496729600
    assert config["default_timeout_s"] == 14340
    assert config["max_timeout_s"] == 14340
    assert all(
        entry.get("timeout_s", config["default_timeout_s"]) <= config["max_timeout_s"] for entry in entries.values()
    )

    assert "audio_tagging_tts_xenna_repeat" not in entries
    for entry_name in ("audio_tagging_tts_xenna", "audio_tagging_tts_raydata"):
        assert "--gpu-stage-num-workers" not in entries[entry_name]["args"]
        assert entries[entry_name]["timeout_s"] == 7200

    for entry_name in ("ndd_dynamo", "ndd_ray_serve"):
        replica_4_arg = '--autoscaling-config=\'{"min_replicas": 4, "max_replicas": 4}\''
        assert replica_4_arg in entries[entry_name]["args"]
        assert entries[entry_name]["ray"]["num_cpus"] == 16

    for entry_name in ("exact_dedup_identification", "fuzzy_dedup_identification"):
        assert entries[entry_name]["environment"] == {"UCX_TLS": "all", "CONTAINER_ENVS": "UCX_TLS"}


def test_4xgb200_64cpu_override_sets_known_video_performance_baselines() -> None:
    config = merge_config_files([_CONFIG_DIR / "benchmarks.yaml", _CONFIG_DIR / "4xGB200-64CPU.yaml"])
    entries = _entries(config)

    expected_min_values = {
        "video_embedding_xenna": 4.0,
        "video_embedding_raydata": 2.0,
        "video_transcoding_xenna": 5.0,
        "video_transcoding_raydata": 3.0,
        "video_captioning_xenna": 0.25,
        "video_captioning_raydata": 0.25,
        "video_transnetv2_motion_aesthetic_filter_embeddings_xenna": 0.25,
        "video_transnetv2_motion_aesthetic_filter_embeddings_raydata": 0.1,
    }

    for entry_name, min_value in expected_min_values.items():
        requirement = _requirement(entries[entry_name], "throughput_clips_per_sec")
        assert requirement["min_value"] == min_value

    # Correctness/count requirements remain inherited from benchmarks.yaml.
    assert _requirement(entries["video_embedding_xenna"], "num_clips_generated")["exact_value"] == 7600
    assert _requirement(entries["video_captioning_xenna"], "num_clips_generated")["exact_value"] == 1013


def test_audio_cpu_override_runs_alm_entries_without_gpus() -> None:
    config = merge_config_files([_CONFIG_DIR / "benchmarks.yaml", _CONFIG_DIR / "audio-cpu.yaml"])
    entries = _entries(config)

    assert config["ray"]["num_gpus"] == 0
    assert config["gpu_stats_recorder"]["interval_s"] == 0
    for entry_name in ("alm_pipeline_xenna", "alm_pipeline_ray_data"):
        assert entries[entry_name]["ray"]["num_gpus"] == 0
    assert {entry.name for entry in build_benchmark_config_plan(config).entries} == {
        "alm_pipeline_xenna",
        "alm_pipeline_ray_data",
        "audio_whisper_hallucination_raydata",
    }


def test_every_audio_benchmark_script_has_an_entry() -> None:
    config = merge_config_files([_CONFIG_DIR / "benchmarks.yaml"])
    registered = {entry["script"] for entry in config["entries"]}
    audio_scripts = {path.name for path in (_CONFIG_DIR / "scripts").glob("audio_*_benchmark.py")}
    # The Granary stage scripts are run by hand in their tutorial images (README "Granary Stage Benchmarks").
    run_by_hand = {
        "audio_granary_metadata_benchmark.py",
        "audio_qwen_omni_asr_benchmark.py",
        "audio_text_llm_benchmark.py",
    }

    assert audio_scripts
    assert audio_scripts - run_by_hand <= registered


def test_audio_tensorrt_override_enables_tensorrt_entries() -> None:
    base = _entries(merge_config_files([_CONFIG_DIR / "benchmarks.yaml"]))

    tensorrt_entries = {
        "audio_model_stages_pytorch_xenna",
        "audio_model_stages_tensorrt_xenna",
    }
    config = merge_config_files([_CONFIG_DIR / "benchmarks.yaml", _CONFIG_DIR / "audio-tensorrt.yaml"])
    merged = _entries(config)

    assert all(base[entry_name]["enabled"] is False for entry_name in tensorrt_entries)
    assert all(merged[entry_name]["enabled"] is True for entry_name in tensorrt_entries)
    assert {entry.name for entry in build_benchmark_config_plan(config).entries} == tensorrt_entries


def test_nightly_data_setup_stub_still_merges() -> None:
    config = merge_config_files([_CONFIG_DIR / "benchmarks.yaml", _CONFIG_DIR / "nightly-data-setup.yaml"])

    assert config == merge_config_files([_CONFIG_DIR / "benchmarks.yaml"])
