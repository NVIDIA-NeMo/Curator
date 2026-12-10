# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate benchmark serving selection without allocating GPUs or starting Ray."""

import shlex
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import NemotronParseHTTPClientStage
from tests.utils.nemotron_parse_pdf_helpers import REPO_ROOT, completed_pdf, load_benchmark, pdf_args


@pytest.fixture
def benchmark(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple:
    module = load_benchmark(monkeypatch)
    manifest = tmp_path / "input.jsonl"
    manifest.touch()
    args = module.create_benchmark_argparser().parse_args(
        pdf_args(
            tmp_path,
            manifest=manifest,
            benchmark_results_path=tmp_path / "results",
            executor="ray_data",
            num_replicas=1,
        )
    )
    pipeline = Mock(stages=[], **{"run.return_value": []})
    build = Mock(return_value=pipeline)
    server = Mock(endpoint="http://managed/v1", models=[Mock(engine_kwargs={})])
    factory = Mock(return_value=server)
    probe = Mock(return_value=1)
    monkeypatch.setattr(module, "setup_executor", Mock())
    monkeypatch.setattr(module, "create_nemotron_parse_pdf_pipeline", build)
    monkeypatch.setattr(module, "create_nemotron_parse_inference_server", factory)
    monkeypatch.setattr(module, "_available_gpu_count", probe)
    return module, args, pipeline, build, server, factory, probe


@pytest.mark.parametrize("workers", [None, 3])
def test_default_benchmark_routes_parse35_to_managed_dynamo(benchmark: tuple, tmp_path: Path, workers: int | None):
    module, args, pipeline, build, server, factory, _ = benchmark
    args.nemotron_parse_path = str(tmp_path / "parse35")
    args.client_num_workers = workers
    result = module.run_nemotron_parse_pdf_benchmark(args)
    assert factory.call_args.kwargs["backend"] == "dynamo"
    assert factory.call_args.kwargs["nemotron_parse_path"] == args.nemotron_parse_path
    assert factory.call_args.kwargs["model_path"] == "nvidia/Nemotron-3.5-Parse"
    assert factory.call_args.kwargs["engine_kwargs"]["max_num_seqs"] == 64
    assert build.call_args.args[0].parse_mode == "single"
    assert build.call_args.kwargs["inference_server_endpoint"] == server.endpoint
    assert build.call_args.kwargs["inference_server_client_num_workers"] == (workers or 4)
    assert result["params"]["parse_mode"] == "single"
    assert result["params"]["inference_server_client_num_workers"] == (workers or 4)
    pipeline.run.assert_called_once()
    server.start.assert_called_once()
    server.stop.assert_called_once()


@pytest.mark.parametrize(("engine_kwargs", "expected"), [(None, 17), ('{"max_num_seqs": 23}', 23)])
def test_managed_benchmark_forwards_sequence_limit(
    benchmark: tuple, tmp_path: Path, engine_kwargs: str | None, expected: int
):
    module, args, _, _, _, factory, _ = benchmark
    args.nemotron_parse_path = str(tmp_path / "parse35")
    args.max_num_seqs = 17
    args.engine_kwargs = engine_kwargs

    module.run_nemotron_parse_pdf_benchmark(args)

    assert factory.call_args.kwargs["engine_kwargs"]["max_num_seqs"] == expected


@pytest.mark.parametrize(("limits", "workers"), [(None, None), ([128, 200], None), ([128, 200, 8], 3)])
def test_external_endpoint_does_not_launch_or_stop_a_server(
    benchmark: tuple, limits: list[int] | None, workers: int | None
):
    module, args, pipeline, build, server, factory, probe = benchmark
    args.inference_server_endpoint = "http://native/v1"
    args.inference_server_model_name = "served-name"
    args.inference_server_num_gpus = 1
    args.repetition_detection = limits
    args.client_num_workers = workers
    result = module.run_nemotron_parse_pdf_benchmark(args)
    assert build.call_args.kwargs["inference_server_endpoint"] == "http://native/v1"
    assert build.call_args.kwargs["inference_server_model_name"] == "served-name"
    assert build.call_args.kwargs["inference_server_client_num_workers"] == (workers or 4)
    assert result["params"]["inference_server_endpoint"] == "http://native/v1"
    assert result["params"]["inference_server_client_num_workers"] == (workers or 4)
    assert result["params"]["repetition_detection"] == limits
    pipeline.run.assert_called_once()
    factory.assert_not_called()
    probe.assert_not_called()
    server.stop.assert_not_called()


def managed_guard(backend: str | None) -> dict:
    return {"nemotron_parse_path": "parse-model", "repetition_detection": [128, 200], "inference_server_type": backend}


def remote_capacity(replicas: int | None, gpus: int | None) -> dict:
    return {
        "inference_server_endpoint": "http://remote/v1",
        "num_replicas": replicas,
        "inference_server_num_gpus": gpus,
    }


@pytest.mark.parametrize(
    "settings",
    [
        pytest.param({}, id="missing-model"),
        pytest.param(
            {"executor": "xenna", "pages_per_task": 64, "nemotron_parse_path": "parse-model"},
            id="page-budget-on-xenna",
        ),
        pytest.param(managed_guard(None), id="automatic-guard"),
        pytest.param(managed_guard("dynamo"), id="dynamo-guard"),
        pytest.param(remote_capacity(None, 1), id="missing-replicas"),
        pytest.param(remote_capacity(1, None), id="missing-gpus"),
        pytest.param(remote_capacity(0, 1), id="zero-replicas"),
        pytest.param(remote_capacity(1, 0), id="zero-gpus"),
        pytest.param(remote_capacity(1, -1), id="negative-gpus"),
        pytest.param({**remote_capacity(1, 1), "client_num_workers": 0}, id="external-zero-client-workers"),
        pytest.param(
            {"nemotron_parse_path": "parse-model", "num_replicas": None, "client_num_workers": -1},
            id="managed-negative-client-workers",
        ),
        pytest.param(
            {
                "nemotron_parse_path": "parse-model",
                "num_replicas": None,
                "inference_server_client_workers_per_replica": 0,
            },
            id="managed-zero-workers-per-replica",
        ),
    ],
)
def test_invalid_serving_configuration_never_probes_or_launches(benchmark: tuple, settings: dict):
    module, args, pipeline, build, server, factory, probe = benchmark
    vars(args).update(settings)
    if args.repetition_detection:
        with pytest.raises(ValueError, match="external vLLM --inference-server-endpoint"):
            module._validate_benchmark_inputs(args, Path(args.output_dir))
    assert not module.run_nemotron_parse_pdf_benchmark(args)["metrics"]["is_success"]
    for action in (probe, factory, server.start, build, pipeline.run):
        action.assert_not_called()


@pytest.mark.parametrize("client_gpus", [0, 8])
@pytest.mark.parametrize("concurrent_ranges", [1, 4])
def test_remote_replicas_and_gpu_denominator_are_independent_of_client_hardware(
    benchmark: tuple, client_gpus: int, concurrent_ranges: int
):
    module, args, pipeline, build, _, factory, probe = benchmark
    vars(args).update(remote_capacity(2, 1))
    args.overlap_rendering = True
    args.stream_page_tasks = True
    probe.return_value = client_gpus
    pipeline.stages = [
        NemotronParseHTTPClientStage(
            endpoint=args.inference_server_endpoint, model_name="served", concurrent_ranges=concurrent_ranges
        )
    ]
    pipeline.run.return_value = [
        completed_pdf("output.parquet", process_time=16, num_valid_pages=10, total_output_tokens=20)
    ]
    result = module.run_nemotron_parse_pdf_benchmark(args)
    assert result["metrics"]["is_success"]
    assert result["params"]["num_replicas"] == 2
    assert result["params"]["stream_page_tasks"] is True
    assert result["params"]["num_inference_gpus"] == 1
    assert build.call_args.kwargs["inference_server_client_num_workers"] == 8
    metrics = result["metrics"]
    if concurrent_ranges > 1:
        assert not any(key.startswith("inference_stage_") for key in metrics)
    else:
        assert metrics["inference_stage_pages_per_sec_per_gpu"] == 5.0
    assert metrics["throughput_pages_per_sec_per_gpu"] == metrics["throughput_pages_per_sec"] > 0
    factory.assert_not_called()
    probe.assert_not_called()


def test_registered_parse35_benchmark_and_gb200_override_agree(benchmark: tuple):
    module, *_ = benchmark
    config = yaml.safe_load((REPO_ROOT / "benchmarking/benchmarks.yaml").read_text())
    profile = yaml.safe_load((REPO_ROOT / "benchmarking/4xGB200-64CPU.yaml").read_text())
    (entry,) = [e for e in config["entries"] if e.get("script") == "nemotron_parse_pdf_benchmark.py"]
    (override,) = [e for e in profile["entries"] if "nemotron_parse" in e["name"]]
    assert override["name"] == entry["name"]
    assert entry["enabled"] is False
    assert "requirements" not in entry
    args = module.create_benchmark_argparser().parse_args(shlex.split(entry["args"]))
    model = "{dataset:nemotron_parse_35_model,files}"
    assert (args.parse_mode, args.inference_server_type) == ("single", "dynamo")
    assert (args.model_path, args.nemotron_parse_path) == (model, model)
    assert any(dataset["name"] == "nemotron_parse_35_model" for dataset in config["datasets"])


@pytest.mark.parametrize("flags", [("--legacy-parse",), ("--inference-server-type", "ray-serve")])
def test_benchmark_rejects_retired_serving_options(benchmark: tuple, tmp_path: Path, flags: tuple[str, ...]):
    module, *_ = benchmark
    with pytest.raises(SystemExit, match="2"):
        module.create_benchmark_argparser().parse_args(
            pdf_args(tmp_path, *flags, benchmark_results_path=tmp_path / "results")
        )


def test_count_versioned_documents_from_final_validation(benchmark: tuple):
    module, *_ = benchmark
    tasks = [completed_pdf("first.parquet"), completed_pdf("second.parquet")]
    for task in tasks:
        task._metadata["pdf_page_budget_validation"] = {"documents": 2}
    assert module._count_unique_pdfs(tasks) == 2
