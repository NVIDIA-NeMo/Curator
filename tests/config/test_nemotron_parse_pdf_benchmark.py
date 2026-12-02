# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate benchmark serving selection without allocating GPUs or starting Ray."""

import importlib
import shlex
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

ROOT = Path(__file__).parents[2]


@pytest.fixture
def benchmark(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple:
    monkeypatch.syspath_prepend(str(ROOT / "benchmarking/scripts"))
    monkeypatch.syspath_prepend(str(ROOT / "tutorials/interleaved/nemotron_parse_pdf"))
    module = importlib.import_module("nemotron_parse_pdf_benchmark")
    manifest = tmp_path / "input.jsonl"
    manifest.touch()
    args = module.create_benchmark_argparser().parse_args(
        [
            "--manifest",
            str(manifest),
            "--pdf-dir",
            ".",
            "--output-dir",
            str(tmp_path),
            "--benchmark-results-path",
            str(tmp_path / "results"),
            "--executor",
            "ray_data",
            "--num-replicas",
            "1",
        ]
    )
    pipeline = Mock()
    pipeline.run.return_value = []
    build = Mock(return_value=pipeline)
    server = Mock()
    server.models = [Mock(engine_kwargs={})]
    server.endpoint = "http://managed/v1"
    factory = Mock(return_value=server)
    probe = Mock(return_value=1)
    monkeypatch.setattr(module, "setup_executor", Mock())
    monkeypatch.setattr(module, "create_nemotron_parse_pdf_pipeline", build)
    monkeypatch.setattr(module, "create_nemotron_parse_inference_server", factory)
    monkeypatch.setattr(module, "_available_gpu_count", probe)
    return module, args, pipeline, build, server, factory, probe


def test_default_benchmark_routes_parse35_to_managed_dynamo(benchmark: tuple, tmp_path: Path):
    module, args, pipeline, build, server, factory, _ = benchmark
    args.nemotron_parse_path = str(tmp_path / "parse35")
    result = module.run_nemotron_parse_pdf_benchmark(args)
    assert factory.call_args.kwargs["backend"] == "dynamo"
    assert factory.call_args.kwargs["nemotron_parse_path"] == args.nemotron_parse_path
    assert factory.call_args.kwargs["model_path"] == "nvidia/Nemotron-3.5-Parse"
    assert build.call_args.args[0].parse_mode == "single"
    assert build.call_args.kwargs["inference_server_endpoint"] == server.endpoint
    assert result["params"]["parse_mode"] == "single"
    pipeline.run.assert_called_once()
    server.start.assert_called_once()
    server.stop.assert_called_once()


@pytest.mark.parametrize("manifest_is_directory", [False, True])
def test_invalid_manifest_fails_before_managed_startup(benchmark: tuple, tmp_path: Path, manifest_is_directory: bool):
    module, args, pipeline, build, server, factory, probe = benchmark
    args.manifest = str(tmp_path / "invalid.jsonl")
    if manifest_is_directory:
        Path(args.manifest).mkdir()
    args.nemotron_parse_path = str(tmp_path / "parse35")
    result = module.run_nemotron_parse_pdf_benchmark(args)
    assert not result["metrics"]["is_success"]
    probe.assert_not_called()
    factory.assert_not_called()
    server.start.assert_not_called()
    build.assert_not_called()
    pipeline.run.assert_not_called()


def test_parse35_benchmark_requires_serving_configuration_before_gpu_probe(benchmark: tuple):
    module, args, _, build, _, factory, probe = benchmark
    result = module.run_nemotron_parse_pdf_benchmark(args)
    assert not result["metrics"]["is_success"]
    build.assert_not_called()
    factory.assert_not_called()
    probe.assert_not_called()


@pytest.mark.parametrize("server_type", [None, "dynamo", "ray-serve"])
def test_managed_repetition_detection_is_rejected_before_startup(benchmark: tuple, server_type: str | None):
    module, args, pipeline, _, server, factory, probe = benchmark
    args.repetition_detection = [128, 200]
    args.nemotron_parse_path = "parse-model"
    args.inference_server_type = server_type
    with pytest.raises(ValueError, match="external vLLM --inference-server-endpoint"):
        module._benchmark_server_type(args)
    assert not module.run_nemotron_parse_pdf_benchmark(args)["metrics"]["is_success"]
    probe.assert_not_called()
    factory.assert_not_called()
    server.start.assert_not_called()
    pipeline.run.assert_not_called()


def test_external_endpoint_does_not_launch_or_stop_a_server(benchmark: tuple):
    module, args, pipeline, build, server, factory, probe = benchmark
    args.inference_server_endpoint = "http://native/v1"
    args.inference_server_model_name = "served-name"
    args.inference_server_num_gpus = 1
    result = module.run_nemotron_parse_pdf_benchmark(args)
    assert build.call_args.kwargs["inference_server_endpoint"] == "http://native/v1"
    assert build.call_args.kwargs["inference_server_model_name"] == "served-name"
    assert build.call_args.kwargs["inference_server_client_num_workers"] == 4
    assert result["params"]["inference_server_endpoint"] == "http://native/v1"
    assert result["params"]["repetition_detection"] is None
    pipeline.run.assert_called_once()
    factory.assert_not_called()
    probe.assert_not_called()
    server.stop.assert_not_called()

    for limits in ([128, 200], [128, 200, 8]):
        args.repetition_detection = limits
        assert module.run_nemotron_parse_pdf_benchmark(args)["params"]["repetition_detection"] == limits


@pytest.mark.parametrize(("replicas", "gpus"), [(None, 1), (1, None), (0, 1), (1, 0), (1, -1)])
def test_external_topology_is_explicit_and_validated_without_local_gpu_discovery(
    benchmark: tuple, replicas: int | None, gpus: int | None
):
    module, args, _, build, _, factory, probe = benchmark
    args.inference_server_endpoint = "http://remote/v1"
    args.num_replicas = replicas
    args.inference_server_num_gpus = gpus
    module.run_nemotron_parse_pdf_benchmark(args)
    build.assert_not_called()
    factory.assert_not_called()
    probe.assert_not_called()


@pytest.mark.parametrize("client_gpus", [0, 8])
@pytest.mark.parametrize("overlap_rendering", [False, True])
def test_remote_replicas_and_gpu_denominator_are_independent_of_client_hardware(
    benchmark: tuple, monkeypatch: pytest.MonkeyPatch, client_gpus: int, overlap_rendering: bool
):
    module, args, pipeline, build, _, factory, probe = benchmark
    args.inference_server_endpoint = "http://remote/v1"
    args.num_replicas = 2
    args.inference_server_num_gpus = 1
    args.overlap_rendering = overlap_rendering
    args.stream_page_tasks = overlap_rendering
    probe.return_value = client_gpus
    pipeline.run.return_value = [Mock()]
    monkeypatch.setattr(module, "_count_unique_pdfs", lambda _tasks: 1)
    monkeypatch.setattr(
        module.TaskPerfUtils,
        "aggregate_task_metrics",
        lambda *_a, **_k: {
            "task_nemotron_parse_inference_custom.num_valid_pages_sum": 10.0,
            "task_nemotron_parse_inference_custom.total_output_tokens_sum": 20.0,
            "task_nemotron_parse_inference_process_time_sum": 16.0,
        },
    )
    result = module.run_nemotron_parse_pdf_benchmark(args)
    assert result["metrics"]["is_success"]
    assert result["params"]["num_replicas"] == 2
    assert result["params"]["stream_page_tasks"] is overlap_rendering
    assert result["params"]["num_inference_gpus"] == 1
    assert build.call_args.kwargs["inference_server_client_num_workers"] == 8
    inference_rate = "inference_stage_pages_per_sec_per_gpu"
    if overlap_rendering:
        assert inference_rate not in result["metrics"]
    else:
        assert result["metrics"][inference_rate] == 5.0
    assert result["metrics"]["throughput_pages_per_sec_per_gpu"] == result["metrics"]["throughput_pages_per_sec"]
    factory.assert_not_called()
    probe.assert_not_called()


def test_explicit_legacy_benchmark_retains_inprocess_path(benchmark: tuple):
    module, args, pipeline, build, _, factory, probe = benchmark
    args.parse_mode = None
    args.model_path = "nvidia/NVIDIA-Nemotron-Parse-v1.2"
    module.run_nemotron_parse_pdf_benchmark(args)
    assert build.call_args.kwargs == {"inprocess_backend": "vllm"}
    pipeline.run.assert_called_once()
    factory.assert_not_called()
    probe.assert_called_once()


def test_pinned_legacy_regressions_explicitly_select_their_original_mode(benchmark: tuple):
    module, *_ = benchmark
    config = yaml.safe_load((ROOT / "benchmarking/benchmarks.yaml").read_text())
    entries = [e for e in config["entries"] if e["script"] == "nemotron_parse_pdf_benchmark.py"]
    assert len(entries) == 4
    for entry in entries:
        args, _ = module.create_nemotron_parse_pdf_argparser().parse_known_args(shlex.split(entry["args"]))
        assert args.parse_mode is None
        assert args.model_path == "{dataset:nemotron_parse_pdf_model,files}"


def test_unwritable_output_fails_before_managed_startup(benchmark: tuple, monkeypatch: pytest.MonkeyPatch):
    module, args, pipeline, build, server, factory, probe = benchmark
    import pipeline_utils

    monkeypatch.setattr(
        pipeline_utils, "make_named_temporary_file", Mock(side_effect=PermissionError("output denied"))
    )
    with pytest.raises(PermissionError, match="output denied"):
        module.run_nemotron_parse_pdf_benchmark(args)
    probe.assert_not_called()
    factory.assert_not_called()
    server.start.assert_not_called()
    build.assert_not_called()
    pipeline.run.assert_not_called()
