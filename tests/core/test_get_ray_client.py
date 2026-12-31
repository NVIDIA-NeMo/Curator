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

# ruff: noqa: ARG001

import os
import subprocess
import sys
import tempfile
import time

import psutil
import pytest
import ray

from nemo_curator.core.client import RayClient


def _assert_ray_cluster_started(client: RayClient, timeout: int = 30) -> None:
    fn = os.path.join(client.ray_temp_dir, "ray_current_cluster")
    t_start = time.perf_counter()
    while True:
        if os.path.exists(fn):
            # Cluster is up and running
            break
        elif time.perf_counter() - t_start > timeout:
            msg = f"Ray cluster didn't start after {timeout} seconds"
            raise AssertionError(msg)
        else:
            time.sleep(1)

    with open(fn) as f:
        content = f.read()
        assert content.split(":")[1].strip() == str(client.ray_port)


def _assert_ray_stdouterr_output(stdouterr_capture_file: str) -> None:
    """Assert that the expected output is in capture file."""
    # stdout/stderr output may not always appear immediately, hence the loop.
    timeout = 30
    elapsed = 0
    while elapsed < timeout:
        if os.path.exists(stdouterr_capture_file):
            with open(stdouterr_capture_file) as f:
                if "Ray runtime started." in f.read():
                    break
        time.sleep(1)
        elapsed += 1
    if elapsed >= timeout:
        msg = f"Expected output not found in {stdouterr_capture_file} after {timeout} seconds"
        raise AssertionError(msg)


@pytest.fixture(scope="module")
def clean_env():
    initial_address = os.environ.pop("RAY_ADDRESS", None)
    yield
    if initial_address:
        os.environ["RAY_ADDRESS"] = initial_address
    else:
        os.environ.pop("RAY_ADDRESS", None)


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------


def test_get_ray_client_single_start(clean_env: pytest.fixture):
    client = None
    try:
        with tempfile.TemporaryDirectory(prefix="ray_test_single_") as ray_tmp:
            client = RayClient(ray_temp_dir=ray_tmp)
            client.start()
            _assert_ray_cluster_started(client)

    finally:
        if client:
            client.stop()


def test_get_ray_client_multiple_start(clean_env: pytest.fixture):
    client1 = None
    client2 = None
    try:
        with (
            tempfile.TemporaryDirectory(prefix="ray_test_first_") as ray_tmp1,
            tempfile.TemporaryDirectory(prefix="ray_test_second_") as ray_tmp2,
        ):
            client1 = RayClient(ray_temp_dir=ray_tmp1)
            client1.start()
            _assert_ray_cluster_started(client1)
            # Clear the environment variable RAY_ADDRESS
            os.environ.pop("RAY_ADDRESS", None)
            client2 = RayClient(ray_temp_dir=ray_tmp2)
            client2.start()
            _assert_ray_cluster_started(client2)
    finally:
        if client1:
            client1.stop()
        if client2:
            client2.stop()


def test_ray_client_context_manager(clean_env: pytest.fixture):
    with tempfile.TemporaryDirectory(prefix="ray_test_ctx_manager_") as ray_tmp:
        with RayClient(ray_temp_dir=ray_tmp) as client:
            _assert_ray_cluster_started(client)

        assert client.ray_process is None


def test_get_ray_client_single_start_with_stdouterr_capture(clean_env: pytest.fixture):
    client = None
    try:
        with tempfile.TemporaryDirectory(prefix="ray_test_single_") as ray_tmp:
            # Check that stdout/stderr is captured after calling start()
            stdouterr_capture_file = os.path.join(ray_tmp, "ray_stdouterr.log")
            client = RayClient(ray_temp_dir=ray_tmp, ray_stdouterr_capture_file=stdouterr_capture_file)
            client.start()
            _assert_ray_cluster_started(client)
            _assert_ray_stdouterr_output(stdouterr_capture_file)
            client.stop()
            os.environ.pop("RAY_ADDRESS", None)

            # Check that an error is raised if the capture file already exists
            with pytest.raises(FileExistsError):
                RayClient(ray_temp_dir=ray_tmp, ray_stdouterr_capture_file=stdouterr_capture_file)

        with tempfile.TemporaryDirectory(prefix="ray_test_single_") as ray_tmp:
            # Check that stdout/stderr is captured if the client is used with a context manager
            stdouterr_capture_file = os.path.join(ray_tmp, "ray_stdouterr.log")
            with RayClient(ray_temp_dir=ray_tmp, ray_stdouterr_capture_file=stdouterr_capture_file) as client:
                _assert_ray_cluster_started(client)
                _assert_ray_stdouterr_output(stdouterr_capture_file)

    finally:
        if client:
            client.stop()


_PIPELINE_DRIVER = """
from nemo_curator.backends.xenna import XennaExecutor
from nemo_curator.pipeline import Pipeline
from nemo_curator.stages.base import ProcessingStage, Resources
from nemo_curator.tasks import EmptyTask

class Noop(ProcessingStage[EmptyTask, EmptyTask]):
    name = "noop"
    resources = Resources(cpus=0.5)

    def process(self, task):
        return task

print(len(Pipeline(name="stop_probe", stages=[Noop()]).run(XennaExecutor(), initial_tasks=[EmptyTask()])))
"""


def _live_session_pids(sid: int) -> list[int]:
    pids = []
    for proc in psutil.process_iter():
        try:
            if os.getsid(proc.pid) == sid and proc.status() != psutil.STATUS_ZOMBIE:
                pids.append(proc.pid)
        except (psutil.Error, OSError):
            continue
    return pids


def test_ray_client_stop_terminates_actor_workers(clean_env: pytest.fixture):
    """stop() leaves no pipeline actor worker alive in the session led by the ``ray start`` it launched."""
    with tempfile.TemporaryDirectory(prefix="ray_test_stop_") as ray_tmp:
        client = RayClient(ray_temp_dir=ray_tmp, include_dashboard=False, num_cpus=2)
        client.start()
        sid = client.ray_process.pid
        try:
            _assert_ray_cluster_started(client)
            out = subprocess.run(  # noqa: S603
                [sys.executable, "-c", _PIPELINE_DRIVER],
                capture_output=True,
                text=True,
                check=True,
                timeout=300,
            )
            assert out.stdout.strip().splitlines()[-1] == "1"
        finally:
            client.stop()

        deadline = time.monotonic() + 15
        while _live_session_pids(sid) and time.monotonic() < deadline:
            time.sleep(1)
        assert _live_session_pids(sid) == []


_STOP_WITH_DRIVER = """
import sys

import ray

from nemo_curator.core.client import RayClient

client = RayClient(ray_temp_dir=sys.argv[1], include_dashboard=False, num_cpus=1)
client.start()
print(ray.get(ray.remote(lambda x: x).remote(1)))
client.stop()
"""


def test_ray_client_stop_with_connected_driver_exits_cleanly(clean_env: pytest.fixture):
    """A script that ran a Ray task and called stop() exits with status 0."""
    with tempfile.TemporaryDirectory(prefix="ray_test_driver_") as ray_tmp:
        out = subprocess.run(  # noqa: S603
            [sys.executable, "-c", _STOP_WITH_DRIVER, ray_tmp],
            capture_output=True,
            text=True,
            check=False,
            timeout=300,
        )
    assert out.returncode == 0, f"rc={out.returncode}\nstdout:\n{out.stdout}\nstderr:\n{out.stderr}"
    assert out.stdout.strip().splitlines()[-1] == "1"


def test_ray_client_stop_keeps_driver_of_another_cluster(clean_env: pytest.fixture):
    """stop() leaves a driver connected to another client's cluster usable."""
    with (
        tempfile.TemporaryDirectory(prefix="ray_test_stopped_") as ray_tmp1,
        tempfile.TemporaryDirectory(prefix="ray_test_kept_") as ray_tmp2,
    ):
        client1 = RayClient(ray_temp_dir=ray_tmp1, include_dashboard=False, num_cpus=1)
        client2 = RayClient(ray_temp_dir=ray_tmp2, include_dashboard=False, num_cpus=1)
        try:
            client1.start()
            os.environ.pop("RAY_ADDRESS", None)
            client2.start()
            ray.init(address=os.environ["RAY_ADDRESS"])

            class Echo:
                def ping(self) -> int:
                    return 1

            actor = ray.remote(Echo).remote()
            ref = ray.put(1)
            client1.stop()
            assert ray.is_initialized()
            assert ray.get(ref, timeout=60) == 1
            assert ray.get(actor.ping.remote(), timeout=60) == 1
        finally:
            ray.shutdown()
            client1.stop()
            client2.stop()
