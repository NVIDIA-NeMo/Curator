# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate benchmark serving selection without allocating GPUs or starting Ray."""

import shlex
from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import NemotronParseHTTPClientStage
from tests.utils.nemotron_parse_pdf_helpers import REPO_ROOT, completed_pdf, load_benchmark, pdf_args, write_manifest


@pytest.fixture
def module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    return load_benchmark(monkeypatch)


@pytest.fixture
def bench(module: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    manifest = write_manifest(tmp_path, [{"file_name": "sample.pdf", "num_pages": 2}])
    argv = pdf_args(
        tmp_path, manifest=manifest, benchmark_results_path=tmp_path / "results", executor="ray_data", num_replicas=1
    )
    args = module.create_benchmark_argparser().parse_args(argv)
    bench = SimpleNamespace(args=args, run=partial(module.run_nemotron_parse_pdf_benchmark, args))
    bench.pipeline = Mock(stages=[])
    bench.pipeline.run.return_value = [completed_pdf("sample.parquet", num_valid_pages=2)]
    bench.server = Mock(endpoint="http://managed/v1", models=[Mock(engine_kwargs={})])
    bench.build = Mock(return_value=bench.pipeline)
    bench.factory = Mock(return_value=bench.server)
    bench.probe = Mock(return_value=1)
    monkeypatch.setattr(module, "setup_executor", Mock())
    monkeypatch.setattr(module, "create_nemotron_parse_pdf_pipeline", bench.build)
    monkeypatch.setattr(module, "create_nemotron_parse_inference_server", bench.factory)
    monkeypatch.setattr(module, "_available_gpu_count", bench.probe)
    return bench


@pytest.mark.parametrize(
    ("settings", "workers", "max_seqs"),
    [
        pytest.param({"client_num_workers": None}, 4, 64, id="defaults"),
        pytest.param({"client_num_workers": 3}, 3, 64, id="workers"),
        pytest.param({"max_num_seqs": 17, "engine_kwargs": None}, 4, 17, id="sequence-limit"),
        pytest.param({"max_num_seqs": 17, "engine_kwargs": '{"max_num_seqs": 23}'}, 4, 23, id="engine-override"),
    ],
)
def test_managed_dynamo_benchmark(bench: SimpleNamespace, tmp_path: Path, settings: dict, workers: int, max_seqs: int):
    bench.args.nemotron_parse_path = str(tmp_path / "parse35")
    vars(bench.args).update(settings)
    result = bench.run()
    assert result["metrics"]["is_success"]
    server = bench.factory.call_args.kwargs
    assert server["backend"] == "dynamo"
    assert server["nemotron_parse_path"] == bench.args.nemotron_parse_path
    assert server["model_path"] == "nvidia/Nemotron-3.5-Parse"
    assert server["engine_kwargs"]["max_num_seqs"] == max_seqs
    assert bench.build.call_args.args[0].parse_mode == "single"
    assert bench.build.call_args.kwargs["inference_server_endpoint"] == bench.server.endpoint
    assert bench.build.call_args.kwargs["inference_server_client_num_workers"] == workers
    assert result["params"]["parse_mode"] == "single"
    assert result["params"]["inference_server_client_num_workers"] == workers
    bench.pipeline.run.assert_called_once()
    bench.server.start.assert_called_once()
    bench.server.stop.assert_called_once()


@pytest.mark.parametrize(("limits", "workers"), [(None, None), ([128, 200], None), ([128, 200, 8], 3)])
def test_external_endpoint_does_not_launch_or_stop_a_server(
    bench: SimpleNamespace, limits: list[int] | None, workers: int | None
):
    bench.args.inference_server_endpoint = "http://native/v1"
    bench.args.inference_server_model_name = "served-name"
    bench.args.inference_server_num_gpus = 1
    bench.args.repetition_detection = limits
    bench.args.client_num_workers = workers
    result = bench.run()
    assert result["metrics"]["is_success"]
    assert bench.build.call_args.kwargs["inference_server_endpoint"] == "http://native/v1"
    assert bench.build.call_args.kwargs["inference_server_model_name"] == "served-name"
    assert bench.build.call_args.kwargs["inference_server_client_num_workers"] == (workers or 4)
    assert result["params"]["inference_server_endpoint"] == "http://native/v1"
    assert result["params"]["inference_server_client_num_workers"] == (workers or 4)
    assert result["params"]["repetition_detection"] == limits
    bench.pipeline.run.assert_called_once()
    bench.factory.assert_not_called()
    bench.probe.assert_not_called()
    bench.server.stop.assert_not_called()


def test_benchmark_rejects_empty_output(bench: SimpleNamespace):
    bench.args.nemotron_parse_path = "parse-model"
    bench.pipeline.run.return_value = []
    assert not bench.run()["metrics"]["is_success"]
    bench.pipeline.run.assert_called_once()
    bench.server.stop.assert_called_once()


def managed(**options) -> dict:
    return {"nemotron_parse_path": "parse-model", **options}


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
        pytest.param(managed(executor="xenna", pages_per_task=64), id="page-budget-on-xenna"),
        pytest.param(managed(repetition_detection=[128, 200], inference_server_type=None), id="automatic-guard"),
        pytest.param(managed(repetition_detection=[128, 200], inference_server_type="dynamo"), id="dynamo-guard"),
        pytest.param(remote_capacity(None, 1), id="missing-replicas"),
        pytest.param(remote_capacity(1, None), id="missing-gpus"),
        pytest.param(remote_capacity(0, 1), id="zero-replicas"),
        pytest.param(remote_capacity(1, 0), id="zero-gpus"),
        pytest.param(remote_capacity(1, -1), id="negative-gpus"),
        pytest.param({**remote_capacity(1, 1), "client_num_workers": 0}, id="external-zero-client-workers"),
        pytest.param(managed(num_replicas=None, client_num_workers=-1), id="managed-negative-client-workers"),
        pytest.param(
            managed(num_replicas=None, inference_server_client_workers_per_replica=0),
            id="managed-zero-workers-per-replica",
        ),
    ],
)
def test_invalid_serving_configuration_never_probes_or_launches(
    module: ModuleType, bench: SimpleNamespace, settings: dict
):
    vars(bench.args).update(settings)
    if bench.args.repetition_detection:
        with pytest.raises(ValueError, match="external vLLM --inference-server-endpoint"):
            module._validate_benchmark_inputs(bench.args, Path(bench.args.output_dir))
    assert not bench.run()["metrics"]["is_success"]
    for action in (bench.probe, bench.factory, bench.server.start, bench.build, bench.pipeline.run):
        action.assert_not_called()


@pytest.mark.parametrize("client_gpus", [0, 8])
@pytest.mark.parametrize("concurrent_ranges", [1, 4])
def test_remote_replicas_and_gpu_denominator_are_independent_of_client_hardware(
    bench: SimpleNamespace, client_gpus: int, concurrent_ranges: int
):
    vars(bench.args).update(remote_capacity(2, 1))
    bench.args.overlap_rendering = True
    bench.args.stream_page_tasks = True
    bench.probe.return_value = client_gpus
    bench.pipeline.stages = [
        NemotronParseHTTPClientStage(
            endpoint=bench.args.inference_server_endpoint, model_name="served", concurrent_ranges=concurrent_ranges
        )
    ]
    bench.pipeline.run.return_value = [
        completed_pdf("output.parquet", process_time=16, num_valid_pages=10, total_output_tokens=20)
    ]
    result = bench.run()
    assert result["metrics"]["is_success"]
    assert result["params"]["num_replicas"] == 2
    assert result["params"]["stream_page_tasks"] is True
    assert result["params"]["num_inference_gpus"] == 1
    assert bench.build.call_args.kwargs["inference_server_client_num_workers"] == 8
    metrics = result["metrics"]
    if concurrent_ranges > 1:
        assert not any(key.startswith("inference_stage_") for key in metrics)
    else:
        assert metrics["inference_stage_pages_per_sec_per_gpu"] == 5.0
    assert metrics["throughput_pages_per_sec_per_gpu"] == metrics["throughput_pages_per_sec"] > 0
    bench.factory.assert_not_called()
    bench.probe.assert_not_called()


def test_registered_parse35_benchmark_and_gb200_override_agree(module: ModuleType):
    config = yaml.safe_load((REPO_ROOT / "benchmarking/benchmarks.yaml").read_text())
    profile = yaml.safe_load((REPO_ROOT / "benchmarking/4xGB200-64CPU.yaml").read_text())
    (entry,) = [e for e in config["entries"] if e.get("script") == "nemotron_parse_pdf_benchmark.py"]
    (override,) = [e for e in profile["entries"] if "nemotron_parse" in e["name"]]
    assert override["name"] == entry["name"]
    assert entry["enabled"] is True
    assert "requirements" not in entry
    args = module.create_benchmark_argparser().parse_args(shlex.split(entry["args"]))
    model = "{dataset:nemotron_parse_35_model,files}"
    assert (args.parse_mode, args.inference_server_type) == ("single", "dynamo")
    assert (args.model_path, args.nemotron_parse_path) == (model, model)
    assert any(dataset["name"] == "nemotron_parse_35_model" for dataset in config["datasets"])


@pytest.mark.parametrize("flags", [("--legacy-parse",), ("--inference-server-type", "ray-serve")])
def test_benchmark_rejects_retired_serving_options(module: ModuleType, tmp_path: Path, flags: tuple[str, ...]):
    with pytest.raises(SystemExit, match="2"):
        module.create_benchmark_argparser().parse_args(
            pdf_args(tmp_path, *flags, benchmark_results_path=tmp_path / "results")
        )


def test_count_versioned_documents_from_final_validation(module: ModuleType):
    tasks = [completed_pdf("first.parquet"), completed_pdf("second.parquet")]
    for task in tasks:
        task._metadata["pdf_page_budget_validation"] = {"documents": 2}
    assert module._count_unique_pdfs(tasks) == 2
