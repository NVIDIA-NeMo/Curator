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

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from nemo_curator.core import utils
from nemo_curator.core.utils import ignore_ray_head_node


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, False),
        ("", False),
        ("0", False),
        ("false", False),
        ("no", False),
        *[(v, True) for v in ("1", "true", "TRUE", "yes", " 1 ")],
    ],
)
def test_ignore_ray_head_node_env_parsing(monkeypatch: pytest.MonkeyPatch, value: str | None, expected: bool) -> None:
    if value is None:
        monkeypatch.delenv("CURATOR_IGNORE_RAY_HEAD_NODE", raising=False)
    else:
        monkeypatch.setenv("CURATOR_IGNORE_RAY_HEAD_NODE", value)
    assert ignore_ray_head_node() is expected


@pytest.fixture(scope="session")
def shared_ray_cluster() -> None:
    """These command-contract tests do not start Ray."""


@pytest.mark.parametrize("num_gpus", [None, 0, 4])
@pytest.mark.parametrize("spilling", [False, True])
def test_init_cluster_respects_explicit_resources(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, num_gpus: int | None, spilling: bool
) -> None:
    launch = Mock()
    monkeypatch.setattr(utils.subprocess, "Popen", launch)
    monkeypatch.setattr(utils, "get_free_port", lambda port: port)
    monkeypatch.setattr(utils, "_ray_serve_haproxy_source", lambda: None)
    utils.init_cluster(
        6300,
        str(tmp_path / "ray"),
        6301,
        6302,
        6303,
        "localhost",
        num_gpus=num_gpus,
        enable_object_spilling=spilling,
        ip_address="127.0.0.1",
    )
    command = launch.call_args.args[0]
    if num_gpus is None:
        assert "--num-gpus" not in command
    else:
        assert command[command.index("--num-gpus") + 1] == str(num_gpus)
    config = json.loads(command[command.index("--system-config") + 1])
    assert config["automatic_object_spilling_enabled"] is spilling
    if spilling:
        assert json.loads(config["object_spilling_config"])["type"] == "filesystem"
    else:
        assert "object_spilling_config" not in config
