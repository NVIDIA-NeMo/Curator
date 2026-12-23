# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarking"))

import run as benchmark_run
from runner.session import Session


@pytest.mark.parametrize("profile", [None, "4xGB200-64CPU.yaml"])
@pytest.mark.parametrize(
    ("pdfs", "input_pages", "expected_success"),
    [
        (1278, 5794, True),
        (1277, 5794, False),
        (1279, 5794, False),
        (1278, 5793, False),
        (1278, 5795, False),
        (1278, None, False),
    ],
)
def test_parse35_requires_full_input_coverage_without_rejecting_generation_errors(
    profile: str | None, pdfs: int, input_pages: int | None, expected_success: bool
) -> None:
    config_dir = Path(__file__).resolve().parents[2] / "benchmarking"
    config_paths = [config_dir / "benchmarks.yaml"]
    if profile:
        config_paths.append(config_dir / profile)
    config = benchmark_run.merge_config_files(config_paths)
    entry = benchmark_run.Entry.from_dict(
        next(e for e in config["entries"] if e["name"] == "nemotron_parse_35_pdf_inference_server_dynamo")
    )
    metrics = {
        "num_pdfs_processed": pdfs,
        "num_pages_processed": 5746,
        "task_nemotron_parse_inference_custom.num_error_pages_sum": 48,
    }
    if input_pages is not None:
        metrics["task_nemotron_parse_inference_custom.num_input_pages_sum"] = input_pages
    result = {"metrics": metrics}
    assert benchmark_run.check_requirements_update_results(result, entry.requirements) is expected_success


def test_run_entry_forwards_only_resolved_configured_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CURATOR_BENCHMARK_PATH_MODE", "host")
    monkeypatch.setenv("UNCONFIGURED_PARENT_MARKER", "parent")
    monkeypatch.setenv("RAY_DATA_LOG_LEVEL", "WARNING")
    monkeypatch.delenv("NEMO_CURATOR_RAY_DATA_DIAGNOSTICS", raising=False)
    session = Session.from_dict(
        {
            "paths": [{"name": "results_path", "host_path": str(tmp_path)}],
            "environment": {"SHARED": "session"},
            "entries": [
                {
                    "name": "test_entry",
                    "script": "benchmark.py",
                    "environment": {
                        "SHARED": "entry",
                        "UCX_TLS": "all",
                        "HF_HOME": "{session_entry_dir}/scratch/hf_cache",
                    },
                }
            ],
        }
    )
    setup = Mock(side_effect=RuntimeError("stop before cluster startup"))
    monkeypatch.setattr(benchmark_run, "setup_ray_cluster_and_env", setup)
    monkeypatch.setattr(benchmark_run, "teardown_ray_cluster_and_env", Mock())
    entry_path = tmp_path / "test_entry"

    with pytest.raises(RuntimeError, match="stop before cluster startup"):
        benchmark_run.run_entry(session.entries[0], session.path_resolver, session.dataset_resolver, entry_path, {})

    setup.assert_called_once()
    assert setup.call_args.kwargs["environment"] == {
        "SHARED": "entry",
        "UCX_TLS": "all",
        "HF_HOME": str(entry_path / "scratch" / "hf_cache"),
    }
    assert setup.call_args.kwargs["ray_data_log_level"] == "WARNING"


@pytest.mark.parametrize("exit_code", [0, 1, 124])
def test_entry_setup_finishes_before_ray_and_records_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exit_code: int
) -> None:
    monkeypatch.setenv("CURATOR_BENCHMARK_PATH_MODE", "host")
    setup_script = tmp_path / "setup.py"
    marker = tmp_path / "prepared model"
    setup_script.write_text(
        f"import pathlib, sys\npathlib.Path(sys.argv[1]).write_text('prepared')\nsys.exit({exit_code})\n"
    )
    session = Session.from_dict(
        {
            "paths": [{"name": "results_path", "host_path": str(tmp_path)}],
            "save_tasks": True,
            "datasets": [{"name": "model", "formats": [{"type": "files", "path": str(marker)}]}],
            "entries": [
                {
                    "name": "test_entry",
                    "script": "benchmark.py",
                    "setup_script": str(setup_script),
                    "setup_args": '"{dataset:model,files}"',
                }
            ],
        }
    )

    def start_ray(**_kwargs) -> None:
        assert marker.read_text() == "prepared"
        msg = "setup passed before Ray startup"
        raise RuntimeError(msg)

    start = Mock(side_effect=start_ray)
    monkeypatch.setattr(benchmark_run, "setup_ray_cluster_and_env", start)
    monkeypatch.setattr(benchmark_run, "teardown_ray_cluster_and_env", Mock())
    result = {}
    entry_path = tmp_path / "test_entry"
    if exit_code == 0:
        with pytest.raises(RuntimeError, match="setup passed before Ray startup"):
            benchmark_run.run_entry(
                session.entries[0], session.path_resolver, session.dataset_resolver, entry_path, result
            )
        start.assert_called_once()
    else:
        assert not benchmark_run.run_entry(
            session.entries[0], session.path_resolver, session.dataset_resolver, entry_path, result
        )
        start.assert_not_called()
        saved = json.loads((entry_path / "results.json").read_text())
        assert saved["exit_code"] == exit_code
        assert saved["success"] is False
    assert result["setup"]["returncode"] == exit_code
    assert (entry_path / "logs/setup.log").is_file()
