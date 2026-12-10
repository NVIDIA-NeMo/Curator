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
from unittest import mock

import pandas as pd

_TUTORIAL_DIR = Path(__file__).parents[3] / "tutorials" / "text" / "nemotron-climb-data-curation"


def _load_module(name: str, filename: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, _TUTORIAL_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_predict_module() -> ModuleType:
    with mock.patch.dict(sys.modules, {"lightgbm": mock.MagicMock()}):
        _load_module("utils", "utils.py")
        return _load_module("climb_predict", "8_predict.py")


def test_load_benchmark_results_builds_rows(tmp_path: Path) -> None:
    predict = _load_predict_module()
    results = tmp_path / "results"
    model_dir = results / "n1" / "model"
    model_dir.mkdir(parents=True)
    (model_dir / "results_1.json").write_text(
        json.dumps(
            {
                "results": {
                    "arc_easy": {"acc,none": 0.5},
                    "piqa": {"acc_norm,none": 0.6},
                    "hellaswag": {"acc_norm,none": 0.7},
                }
            }
        )
    )
    mixtures = tmp_path / "mixtures"
    mixtures.mkdir()
    (mixtures / "n1.sh").write_text("# header\n0.25 /data/domain_a\n")
    out = tmp_path / "out"
    out.mkdir()

    df = predict.load_benchmark_results([str(results)], ["domain_a", "domain_b"], [str(mixtures)], str(out))

    assert len(df) == 1
    assert df.loc[0, "model_benchmark_path"] == results / "n1"
    assert df.loc[0, "arc_easy_acc"] == 50.0
    assert df.loc[0, "domain_a"] == 0.25
    assert df.loc[0, "domain_b"] == 0
    assert len(pd.read_csv(out / "lm_harness_results.csv")) == 1
