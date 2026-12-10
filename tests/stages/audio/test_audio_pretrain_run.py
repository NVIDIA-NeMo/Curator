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

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

_REPO_ROOT = Path(__file__).parents[3]


def _load_run() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "audio_pretrain_run", _REPO_ROOT / "tutorials/audio/audio_pretrain/run.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_main(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, written_count: int | None, dry_run: bool = False
) -> None:
    run = _load_run()
    metrics = tmp_path / "metrics.json"
    argv = [
        "run.py",
        "--input-manifest",
        str(tmp_path / "in.jsonl"),
        "--audio-dir",
        str(tmp_path),
        "--output-dir",
        str(tmp_path),
        "--output-manifest",
        str(tmp_path / "out.jsonl"),
        "--output-audio-tar-path",
        str(tmp_path / "out.tar"),
        "--metrics-path",
        str(metrics),
        "--max-duration-sec",
        "30",
        "--tokenizer-path",
        "tok",
        "--backend",
        "ray_data",
    ]
    if dry_run:
        argv.append("--dry-run")
    monkeypatch.setattr(sys, "argv", argv)

    class _Pipeline:
        def describe(self) -> str:
            return "pipeline"

        def run(self, _executor: object) -> None:
            return None

    def _finalize(*_a: object, **_k: object) -> None:
        if written_count is not None:
            metrics.write_text(json.dumps({"num_output_snippets": written_count}))

    monkeypatch.setattr(run, "build_audio_pretrain_pipeline", lambda **_k: _Pipeline())
    monkeypatch.setattr(run, "_create_executor", lambda *_a, **_k: object())
    monkeypatch.setattr(run, "prepare_audio_pretrain_outputs", lambda *_a, **_k: None)
    monkeypatch.setattr(run, "finalize_audio_pretrain_outputs", _finalize)
    run.main()


def test_main_exits_1_when_no_snippets(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        _run_main(monkeypatch, tmp_path, 0)
    assert exc.value.code == 1


def test_main_exits_1_when_metrics_not_refreshed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "metrics.json").write_text(json.dumps({"num_output_snippets": 5}))
    with pytest.raises(SystemExit) as exc:
        _run_main(monkeypatch, tmp_path, None)
    assert exc.value.code == 1


@pytest.mark.parametrize("dry_run", [False, True])
def test_main_completes_with_snippets(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, dry_run: bool) -> None:
    _run_main(monkeypatch, tmp_path, 3, dry_run=dry_run)
