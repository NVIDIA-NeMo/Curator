# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

"""Exercise external endpoint tutorial wiring without starting serving or Ray."""

import argparse
import re
import tomllib
from collections.abc import Callable
from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from nemo_curator.stages.interleaved.pdf.nemotron_parse.writer import PDFMergeAndWriteStage
from tests.utils.nemotron_parse_pdf_helpers import invoke_pdf, load_tutorial, pdf_args


@pytest.fixture
def pipeline_utils(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    return load_tutorial(monkeypatch, "pipeline_utils")


@pytest.fixture
def parse_args(pipeline_utils: ModuleType, tmp_path: Path):
    parser = pipeline_utils.create_nemotron_parse_pdf_argparser()

    def parse(*options: str, output: Path = tmp_path) -> argparse.Namespace:
        return parser.parse_args(pdf_args(output, *options))

    return parse


@pytest.fixture
def served_pipeline(pipeline_utils: ModuleType) -> Callable:
    return partial(pipeline_utils.create_nemotron_parse_pdf_pipeline, inference_server_endpoint="http://served/v1")


@pytest.fixture
def served_main(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[ModuleType, Callable]:
    main = load_tutorial(monkeypatch, "main")
    server = MagicMock(endpoint="http://managed/v1")
    monkeypatch.setattr(main, "get_available_cpu_gpu_resources", Mock(return_value=(14, 2)))
    monkeypatch.setattr(main, "create_nemotron_parse_inference_server", Mock(return_value=server))
    monkeypatch.setattr(main, "_run_pipeline", Mock())
    manifest = tmp_path / "input.jsonl"
    manifest.touch()
    return main, partial(invoke_pdf, main, monkeypatch, manifest=manifest)


def test_external_endpoint_does_not_start_managed_serving(tmp_path: Path, served_main: tuple):
    main, invoke = served_main
    invoke(
        tmp_path,
        parse_mode="triple",
        triple_regions="detector",
        inference_server_endpoint="http://served/v1",
        inference_server_model_name="served-name",
        model_path="nvidia/Nemotron-3.5-Parse",
        client_num_workers=8,
        executor="xenna",
    )
    main.get_available_cpu_gpu_resources.assert_not_called()
    main.create_nemotron_parse_inference_server.assert_not_called()
    args, endpoint, model, workers = main._run_pipeline.call_args.args
    assert (endpoint, model, workers) == ("http://served/v1", "served-name", 8)
    assert (args.parse_mode, args.triple_regions) == ("triple", "detector")
    assert args.executor == "xenna"


@pytest.mark.parametrize("parse_mode", ["single", "double", "triple"])
def test_each_parse_mode_rejects_a_run_with_no_valid_pages(monkeypatch: pytest.MonkeyPatch, parse_mode: str):
    main = load_tutorial(monkeypatch, "main")
    pipeline = SimpleNamespace(run=Mock(return_value=[]))
    monkeypatch.setattr(main, "create_nemotron_parse_pdf_pipeline", Mock(return_value=pipeline))
    monkeypatch.setattr(main, "RayDataExecutor", Mock())
    args = SimpleNamespace(executor="ray-data", parse_mode=parse_mode)
    with pytest.raises(RuntimeError, match="no valid pages"):
        main._run_pipeline(args, "http://served/v1", "model", 4)


def test_tutorial_uses_parse35_by_default(served_pipeline: Callable, parse_args: Callable):
    args = parse_args()
    pipeline = served_pipeline(args)
    assert pipeline.stages[-1].on_materialize_error == "warn"
    assert args.parse_mode == pipeline.stages[0]._inference.parse_mode == "single"
    assert args.model_path == pipeline.stages[0].model_path == "nvidia/Nemotron-3.5-Parse"


@pytest.mark.parametrize("stream", [False, True])
def test_stream_page_tasks_switches_only_the_requested_pipeline(
    served_pipeline: Callable, parse_args: Callable, page_task_flags: list[str], tmp_path: Path, stream: bool
):
    options = ["--overlap-rendering", "--stream-page-tasks"] if stream else ["--overlap-rendering"]
    args = parse_args(*page_task_flags, *options, output=tmp_path / "output")
    pipeline = served_pipeline(args)
    pipeline.build()
    if stream:
        source, client, _, sink, validator = pipeline.stages
        assert isinstance(sink, PDFMergeAndWriteStage)
        merge, writer = sink.merger, sink.writer
    else:
        source, client, _, merge, writer, validator = pipeline.stages
    assert source._prefer_driver_as_source is stream
    assert client.stream_page_tasks is stream
    assert (merge.manifest_path is not None) is stream
    assert writer.schema is not None
    assert writer.mode == "error"
    assert validator.stream_page_tasks is stream

    args.stream_page_tasks, args.overlap_rendering = True, False
    with pytest.raises(ValueError, match="requires overlap_rendering"):
        served_pipeline(args)


def test_repetition_detection_flag_reaches_the_http_stage(
    served_pipeline: Callable, parse_args: Callable, page_task_flags: list[str], tmp_path: Path
):
    def guard(name: str, *flags: str) -> tuple[int, ...] | None:
        args = parse_args(*flags, output=tmp_path / name)
        return served_pipeline(args).stages[0]._inference.repetition_detection

    assert guard("unset", *page_task_flags) is None
    assert guard("set", *page_task_flags, "--repetition-detection", "128", "200") == (128, 200)
    assert guard("minimum", *page_task_flags, "--repetition-detection", "128", "200", "8") == (128, 200, 8)
    for refused in (("128", "1"), ("128",), ("128", "200", "8", "1")):
        with pytest.raises(ValueError, match="repetition_detection must be"):
            guard("refused", *page_task_flags, "--repetition-detection", *refused)
    with pytest.raises(ValueError, match="Repetition detection requires served Parse"):
        guard("unrecorded", "--repetition-detection", "128", "200")


@pytest.mark.parametrize("flags", [("--legacy-parse",), ("--backend", "hf")])
def test_tutorial_rejects_retired_legacy_options(parse_args: Callable, flags: tuple[str, ...]):
    with pytest.raises(SystemExit, match="2"):
        parse_args(*flags)


@pytest.mark.parametrize(
    "case",
    [
        (["--parse-mode", "single"], "requires --inference-server-endpoint or --nemotron-parse-path"),
        (
            ["--inference-server-endpoint", "http://served/v1", "--client-num-workers", "0"],
            "--client-num-workers must be at least 1",
        ),
        (
            ["--nemotron-parse-path", "parse-model", "--client-num-workers", "-1"],
            "--client-num-workers must be at least 1",
        ),
        (
            ["--nemotron-parse-path", "parse-model", "--repetition-detection", "128", "200"],
            "external vLLM --inference-server-endpoint",
        ),
        (
            ["--nemotron-parse-path", "parse-model", "--pages-per-task", "64", "--executor", "xenna"],
            "--pages-per-task requires the Ray Data executor",
        ),
    ],
)
def test_invalid_serving_config_fails_before_gpu_discovery(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], served_main: tuple, case: tuple[list[str], str]
):
    main, invoke = served_main
    flags, message = case
    with pytest.raises(SystemExit, match="2"):
        invoke(tmp_path / "out", *flags, manifest="missing.jsonl")
    assert message in capsys.readouterr().err
    main.get_available_cpu_gpu_resources.assert_not_called()
    if any(flag in flags for flag in ("--repetition-detection", "--pages-per-task", "--client-num-workers")):
        assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("available_gpus", [1, 2, 12])
def test_managed_parse_mode_starts_one_replica_per_ray_gpu(tmp_path: Path, served_main: tuple, available_gpus: int):
    main, invoke = served_main
    main.get_available_cpu_gpu_resources.return_value = (14, available_gpus)
    model_path = str(tmp_path / "parse35")
    invoke(
        tmp_path,
        parse_mode="single",
        model_path=model_path,
        nemotron_parse_path=model_path,
        max_num_seqs=128,
    )

    main.create_nemotron_parse_inference_server.assert_called_once_with(
        model_path=model_path,
        model_name=model_path,
        backend="dynamo",
        num_replicas=available_gpus,
        engine_kwargs={"max_num_seqs": 128},
        nemotron_parse_path=model_path,
    )
    _, endpoint, model, workers = main._run_pipeline.call_args.args
    assert (endpoint, model, workers) == ("http://managed/v1", model_path, 4 * available_gpus)


@pytest.mark.parametrize(
    ("path", "section_marker"),
    [
        ("tutorials/interleaved/nemotron_parse_pdf/README.md", "## Served Nemotron Parse 3.5"),
        ("fern/versions/main/pages/curate-text/load-data/nemotron-parse-pdf.mdx", "## Served Nemotron Parse 3.5"),
        ("nemo_curator/stages/interleaved/pdf/nemotron_parse/inference.py", "_PARSE_INSTALL_HINT = ("),
    ],
)
def test_served_install_declares_pdf_renderer(path: str, section_marker: str):
    root = Path(__file__).parents[2]
    section = (root / path).read_text().split(section_marker, 1)[1]
    command = re.search(r"nemo-curator\[([^]]+)\]", section)
    assert command is not None
    optional = tomllib.loads((root / "pyproject.toml").read_text())["project"]["optional-dependencies"]
    dependencies = [requirement for extra in command[1].split(",") for requirement in optional[extra]]
    assert any(re.match(r"^pypdfium2(?:$|[<>=!~;])", requirement) for requirement in dependencies)


@pytest.mark.parametrize("enabled", [True, False], ids=["requested", "older-namespace-without-option"])
def test_tutorial_encoded_image_reuse(served_pipeline: Callable, parse_args: Callable, enabled: bool):
    flags = ["--parse-mode", "single", "--reuse-encoded-images"] if enabled else []
    args = parse_args(*flags)
    if not enabled:
        del args.reuse_encoded_images
    reader = served_pipeline(args).stages[0]
    assert reader._preprocessor.reuse_encoded_images is enabled
    assert reader._inference.reuse_encoded_images is enabled


@pytest.mark.parametrize("parse_mode", ["double", "triple"])
def test_tutorial_pipeline_rejects_encoded_image_reuse_outside_single_mode(
    served_pipeline: Callable, parse_args: Callable, parse_mode: str
):
    args = parse_args("--reuse-encoded-images", "--parse-mode", parse_mode)
    with pytest.raises(ValueError, match=r"Encoded image reuse requires served Parse 3\.5 single mode"):
        served_pipeline(args)


def test_previous_tutorial_path_accepts_the_served_recipe(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, served_main: tuple
):
    main, _ = served_main
    launcher = load_tutorial(monkeypatch, "inprocess")
    manifest = tmp_path / "input.jsonl"
    manifest.touch()
    invoke_pdf(
        launcher, monkeypatch, tmp_path / "out", manifest=manifest, inference_server_endpoint="http://served/v1"
    )
    args, endpoint, model, _ = main._run_pipeline.call_args.args
    assert (args.parse_mode, endpoint, model) == ("single", "http://served/v1", "nvidia/Nemotron-3.5-Parse")
    main.get_available_cpu_gpu_resources.assert_not_called()
    main.create_nemotron_parse_inference_server.assert_not_called()


def test_output_write_probe_preserves_existing_files(pipeline_utils: ModuleType, tmp_path: Path):
    existing = tmp_path / "existing.parquet"
    existing.write_bytes(b"untouched output")
    pipeline_utils.validate_output_directory(tmp_path)
    assert list(tmp_path.iterdir()) == [existing]
    assert existing.read_bytes() == b"untouched output"


def test_output_write_probe_preserves_fresh_destination(pipeline_utils: ModuleType, tmp_path: Path):
    output = tmp_path / "new-parent" / "output"
    pipeline_utils.validate_output_directory(output)
    assert not output.exists()
    assert output.parent.is_dir()
    assert list(output.parent.iterdir()) == []
