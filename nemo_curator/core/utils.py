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
import os
import socket
import subprocess
import time
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.compute as pc
import ray
from loguru import logger

from nemo_curator.core.constants import (
    DEFAULT_RAY_AUTOSCALER_METRIC_PORT,
    DEFAULT_RAY_DASHBOARD_METRIC_PORT,
    DEFAULT_RAY_MAX_WORKER_PORT,
    DEFAULT_RAY_MIN_WORKER_PORT,
    DEFAULT_RAY_SERVE_HAPROXY_METRICS_PORT,
    DEFAULT_RAY_SERVE_HAPROXY_STATS_PORT,
    RAY_CLUSTER_START_VERIFICATION_TIMEOUT,
)

if TYPE_CHECKING:
    import loguru


def ignore_ray_head_node() -> bool:
    """Return True if ``CURATOR_IGNORE_RAY_HEAD_NODE`` is set to a truthy value.

    Used by both the pipeline executors (to skip the head node when scheduling
    stage actors) and the inference-server backends (to emit a worker-only
    bundle-label selector on placement groups).
    """
    return os.environ.get("CURATOR_IGNORE_RAY_HEAD_NODE", "").strip().lower() in ("1", "true", "yes")


def check_ray_responsive(timeout_s: int = RAY_CLUSTER_START_VERIFICATION_TIMEOUT) -> bool:
    # Assume the env var RAY_ADDRESS is set to the correct value by code starting the Ray cluster
    logger.debug(f"Verifying Ray cluster is responsive, using RAY_ADDRESS={os.environ.get('RAY_ADDRESS')}")

    responsive = False
    timer = 0
    t0 = time.time()
    while not responsive and (timer < timeout_s):
        try:
            logger.debug("running 'ray status' command")
            result = subprocess.run(
                ["ray", "status"],  # noqa: S607
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=10,
            )

            # Clean stdout to remove any new lines and carriage returns
            result.stdout = result.stdout.replace("\n", "").replace("\r", "")
            if "No cluster status" in result.stdout or "Error" in result.stdout:
                logger.debug("Ray cluster is not responsive ('No cluster status' returned or Error in output)")
            elif "Found multiple active Ray instances" in result.stdout:
                logger.warning(
                    "Found multiple active Ray instances. Pleae set RAY_ADDRESS environment variable to the correct value."
                )
                responsive = False
                break
            else:
                logger.debug("Ray cluster IS responsive")
                responsive = True

        except subprocess.CalledProcessError:
            logger.debug("Ray cluster is not responsive ('ray status' command failed)")

        except subprocess.TimeoutExpired:
            logger.debug("Ray cluster is not responsive ('ray status' command timed out)")

        timer = time.time() - t0
        time.sleep(0.5)

    if not responsive and timer >= timeout_s:
        logger.debug("Ray cluster did not become responsive in time...")

    return responsive


def get_free_port(start_port: int, get_next_free_port: bool = True, bind_host: str = "localhost") -> int:
    """Checks if start_port is free.
    If not, it will get the next free port starting from start_port if get_next_free_port is True.
    Else, it will raise an error if the free port is not equal to start_port.
    bind_host controls the interface used for the probe.
    """
    for port in range(start_port, 65536):
        if port >= DEFAULT_RAY_MIN_WORKER_PORT and port <= DEFAULT_RAY_MAX_WORKER_PORT:
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            # SO_REUSEADDR to avoid TIME_WAIT issues on some OSes
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((bind_host, port))
                # If bind succeeds, port is free
                return port  # noqa: TRY300
            except OSError:
                if not get_next_free_port and port == start_port:
                    msg = f"Port {start_port} is already in use. Please provide a different port."
                    raise RuntimeError(msg)  # noqa: B904
                continue
    msg = f"No free port found between {start_port} and 65535"
    raise RuntimeError(msg)


def _logger_custom_serializer(
    _: "loguru.Logger",
) -> None:
    return None


def _logger_custom_deserializer(
    _: None,
) -> "loguru.Logger":
    # Initialize a default logger
    return logger


def init_cluster(  # noqa: PLR0913
    ray_port: int,
    ray_temp_dir: str,
    ray_dashboard_port: int,
    ray_metrics_port: int,
    ray_client_server_port: int,
    ray_dashboard_host: str,
    num_gpus: int | None = None,
    num_cpus: int | None = None,
    object_store_memory: int | None = None,
    enable_object_spilling: bool = False,
    block: bool = True,
    ip_address: str | None = None,
    stdouterr_capture_file: str | None = None,
) -> subprocess.Popen:
    """Initialize a new local Ray cluster or connects to an existing one."""
    # Turn off serization for loguru. This is needed as loguru is not serializable in general.
    ray.util.register_serializer(
        logger.__class__,
        serializer=_logger_custom_serializer,
        deserializer=_logger_custom_deserializer,
    )

    ip_address = ip_address or socket.gethostbyname(socket.gethostname())
    ray_command = ["ray", "start", "--head"]
    ray_command.extend(["--node-ip-address", ip_address])
    ray_command.extend(["--port", str(ray_port)])
    ray_command.extend(["--metrics-export-port", str(ray_metrics_port)])
    ray_command.extend(["--dashboard-host", ray_dashboard_host])
    ray_command.extend(["--dashboard-port", str(ray_dashboard_port)])
    ray_command.extend(["--ray-client-server-port", str(ray_client_server_port)])
    ray_command.extend(["--temp-dir", ray_temp_dir])
    if object_store_memory is not None:
        ray_command.extend(["--object-store-memory", str(object_store_memory)])
    ray_command.extend(["--disable-usage-stats"])
    system_config = {"automatic_object_spilling_enabled": enable_object_spilling}
    if enable_object_spilling:
        system_config.update(
            local_fs_capacity_threshold=0.95,
            object_spilling_config=json.dumps(
                {"type": "filesystem", "params": {"directory_path": "/tmp/ray_spill", "buffer_size": 1000000}}  # noqa: S108
            ),
        )
    ray_command.extend(["--system-config", json.dumps(system_config)])
    if num_gpus is not None:
        ray_command.extend(["--num-gpus", str(num_gpus)])
    if num_cpus:
        ray_command.extend(["--num-cpus", str(num_cpus)])
    if block:
        ray_command.extend(["--block"])

    # We need to set these env vars to ensure that metrics of ray dashboard and autoscaler are available for various different clusters.
    os.environ["DASHBOARD_METRIC_PORT"] = str(get_free_port(DEFAULT_RAY_DASHBOARD_METRIC_PORT))
    os.environ["AUTOSCALER_METRIC_PORT"] = str(get_free_port(DEFAULT_RAY_AUTOSCALER_METRIC_PORT))

    # We set some env vars for Xenna here. This is only used for Xenna clusters.
    os.environ["XENNA_RAY_METRICS_PORT"] = str(ray_metrics_port)

    haproxy_source = _ray_serve_haproxy_source()
    if haproxy_source is not None:
        haproxy_metrics_port = get_free_port(
            DEFAULT_RAY_SERVE_HAPROXY_METRICS_PORT,
            bind_host="0.0.0.0",  # noqa: S104
        )
        haproxy_stats_port = get_free_port(
            DEFAULT_RAY_SERVE_HAPROXY_STATS_PORT,
            bind_host="0.0.0.0",  # noqa: S104
        )
        os.environ["RAY_SERVE_ENABLE_HA_PROXY"] = "1"
        os.environ["RAY_SERVE_HAPROXY_METRICS_PORT"] = str(haproxy_metrics_port)
        os.environ["RAY_SERVE_HAPROXY_STATS_PORT"] = str(haproxy_stats_port)
        logger.info(
            f"Ray Serve HAProxy ingress enabled via {haproxy_source} "
            f"(metrics port {haproxy_metrics_port}, stats port {haproxy_stats_port})."
        )
    else:
        logger.debug(
            "ray-haproxy package or explicit RAY_SERVE_HAPROXY_BINARY_PATH not found; "
            "Ray Serve will use the default Python proxy."
        )
    if stdouterr_capture_file:
        with open(stdouterr_capture_file, "w") as f:
            proc = subprocess.Popen(  # noqa: S603
                ray_command, shell=False, stdout=f, stderr=subprocess.STDOUT, start_new_session=True
            )
    else:
        proc = subprocess.Popen(ray_command, shell=False, start_new_session=True)  # noqa: S603
    logger.info(f"Ray start command: {' '.join(ray_command)}")

    return proc


def _ray_serve_haproxy_source() -> str | None:
    """Return the configured Ray Serve HAProxy source, if available."""
    if importlib.util.find_spec("ray_haproxy") is not None:
        return "ray-haproxy package"
    if os.environ.get("RAY_SERVE_HAPROXY_BINARY_PATH"):
        return "RAY_SERVE_HAPROXY_BINARY_PATH"
    return None


def split_table_by_group(
    table: pa.Table,
    group_column: str,
    *,
    max_batch_bytes: int | None = None,
    max_batch_rows: int | None = None,
) -> list[pa.Table]:
    """Split an Arrow table without reordering or splitting consecutive groups.

    Rows for each group must be consecutive. If a single group exceeds a batch
    limit, it is still emitted as one chunk.
    """
    for name, value in (("max_batch_bytes", max_batch_bytes), ("max_batch_rows", max_batch_rows)):
        if value is not None and value <= 0:
            msg = f"{name} must be > 0, got {value}"
            raise ValueError(msg)

    if group_column not in table.column_names:
        msg = f"Group column '{group_column}' not found in table"
        raise ValueError(msg)
    if table.num_rows == 0:
        return [table]

    chunked = table[group_column]
    groups = chunked.combine_chunks() if len(chunked.chunks) > 1 else chunked.chunks[0]
    if pc.any(pc.is_null(groups)).as_py():
        msg = f"Group column '{group_column}' contains null values"
        raise ValueError(msg)
    if max_batch_bytes is None and max_batch_rows is None:
        return [table]

    num_rows = table.num_rows
    group_change = pc.not_equal(groups.slice(1), groups.slice(0, num_rows - 1))
    group_ends = [*(point + 1 for point in pc.indices_nonzero(group_change).to_pylist()), num_rows]

    split_points: list[int] = []
    chunk_start = 0
    chunk_bytes = 0.0
    chunk_rows = 0
    avg_bytes_per_row = table.nbytes / num_rows
    for group_end in group_ends:
        group_start = chunk_start + chunk_rows
        group_rows = group_end - group_start
        group_bytes = group_rows * avg_bytes_per_row
        exceeds_batch_limit = chunk_rows > 0 and (
            (max_batch_bytes is not None and chunk_bytes + group_bytes > max_batch_bytes)
            or (max_batch_rows is not None and chunk_rows + group_rows > max_batch_rows)
        )
        if exceeds_batch_limit:
            split_points.append(group_start)
            chunk_start = group_start
            chunk_bytes = 0.0
            chunk_rows = 0

        chunk_bytes += group_bytes
        chunk_rows += group_rows

    starts = [0, *split_points]
    ends = [*split_points, num_rows]
    return [table.slice(start, end - start) for start, end in zip(starts, ends, strict=True)]
