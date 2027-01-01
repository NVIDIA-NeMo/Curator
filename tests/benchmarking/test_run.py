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

from benchmarking.scripts.utils import write_benchmark_results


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


@pytest.mark.parametrize("returncode", [0, 1])
def test_run_entry_persists_params_without_changing_json_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, returncode: int
) -> None:
    monkeypatch.setenv("CURATOR_BENCHMARK_PATH_MODE", "host")
    session = Session.from_dict(
        {
            "paths": [{"name": "results_path", "host_path": str(tmp_path)}],
            "entries": [{"name": "serialization", "script": "local-stub.py", "ray": {"num_gpus": 0}}],
        }
    )
    entry_path = tmp_path / "serialization"
    script_params = {
        "limit": None,
        "files_per_partition": None,
        "comparison_config": {"files_per_partition": None, "overrides": None},
        "resolved_pipeline": [{"model": {"optional": None, "blank": ""}}],
        "literal_null": "null",
    }

    def local_workload(**_kwargs) -> dict:
        write_benchmark_results(
            {"params": script_params, "metrics": {"is_success": returncode == 0}},
            entry_path,
            save_tasks=False,
        )
        return {"returncode": returncode, "timed_out": False}

    monkeypatch.setattr(benchmark_run, "setup_ray_cluster_and_env", Mock(return_value=(None, None)))
    monkeypatch.setattr(benchmark_run, "teardown_ray_cluster_and_env", Mock())
    monkeypatch.setattr(benchmark_run, "get_ray_cluster_data", dict)
    monkeypatch.setattr(benchmark_run, "get_gpu_stats", dict)
    monkeypatch.setattr(benchmark_run, "run_command_with_timeout", local_workload)
    outcome = benchmark_run.run_entry(
        session.entries[0],
        session.path_resolver,
        session.dataset_resolver,
        entry_path,
        {},
        gpu_stats_recorder_interval_s=0,
    )
    standalone = json.loads((entry_path / "params.json").read_text())
    persisted = json.loads((entry_path / "results.json").read_text())
    assert persisted["params"] == standalone
    assert standalone["comparison_config"] == {"files_per_partition": None, "overrides": None}
    assert standalone["resolved_pipeline"] == [{"model": {"optional": None, "blank": ""}}]
    assert standalone["literal_null"] == "null"
    assert script_params["limit"] is None
    assert persisted["logs_dir"] == str(entry_path / "logs")
    assert persisted["success"] is outcome is (returncode == 0)
