# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "benchmarking"))

from runner.utils import get_obj_for_json


def test_json_round_trip_preserves_nested_primitives_and_supported_containers() -> None:
    original = {
        "limit": None,
        "blank": "",
        "comparison_config": {"files_per_partition": None, "overrides": None},
        "resolved_pipeline": [{"model": {"optional": None, "blank": ""}}],
        "literal_null": "null",
        "literal_space": " ",
        "scalars": [False, True, 0, 2.5],
        "tuple": (None, "", Path("model.bin")),
        "set": {"a", "b"},
        Path("path-key"): Path("data"),
    }
    persisted = json.loads(json.dumps(get_obj_for_json(original)))
    assert sorted(persisted.pop("set")) == ["a", "b"]
    assert persisted == {
        "limit": None,
        "blank": "",
        "comparison_config": {"files_per_partition": None, "overrides": None},
        "resolved_pipeline": [{"model": {"optional": None, "blank": ""}}],
        "literal_null": "null",
        "literal_space": " ",
        "scalars": [False, True, 0, 2.5],
        "tuple": [None, "", "model.bin"],
        "path-key": "data",
    }
    assert original["limit"] is None
    assert original["resolved_pipeline"][0]["model"] == {"optional": None, "blank": ""}
    assert isinstance(original["tuple"], tuple)
    assert isinstance(original["set"], set)
