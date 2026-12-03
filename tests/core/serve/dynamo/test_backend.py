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

"""Tests for ``DynamoBackend`` entry points: teardown ordering, validators,
router-mode resolution, and ``_launch_frontend`` router-flag wiring. Worker
CLI-arg construction lives in ``test_vllm.py``; pure helpers in ``test_infra.py``."""

from __future__ import annotations

import contextlib
from functools import partial
from typing import Any
from unittest import mock

import psutil
import pytest
import ray

import nemo_curator.core.serve.dynamo.backend as dynamo_backend
from nemo_curator.core.serve import DynamoServerConfig, DynamoVLLMModelConfig, InferenceServer, subprocess_mgr
from nemo_curator.core.serve.dynamo.backend import DynamoBackend
from nemo_curator.core.serve.dynamo.config import DynamoRoleConfig, DynamoRouterConfig
from nemo_curator.core.serve.dynamo.constants import NEMO_CURATOR_DYNAMO_NAMESPACE

# ---------------------------------------------------------------------------
# Backend-level validators
# ---------------------------------------------------------------------------


class TestDynamoBackendValidateGpuRequirementsDisagg:
    def test_fractional_and_full_gpu_models_share_capacity_accounting(self) -> None:
        models = [
            DynamoVLLMModelConfig(model_identifier="shared", num_replicas=8, gpu_fraction=0.5),
            DynamoVLLMModelConfig(model_identifier="tp", engine_kwargs={"tensor_parallel_size": 2}),
        ]
        with mock.patch.object(dynamo_backend, "check_total_gpu_capacity") as capacity:
            DynamoBackend._validate_gpu_requirements(models, topology=[{"num_gpus": 6}])
        assert capacity.call_args.args == (6.0,)

    @pytest.mark.parametrize(
        ("reservations", "exceeds_capacity"),
        [
            ([(1, 0.2), (1, 0.4), (1, 0.3), (1, 0.1)], False),
            ([(1, 0.1), (1, 0.2), (1, 0.7)], False),
            ([(7, 0.1), (3, 0.1)], False),
            ([(9, 0.1), (1, 0.1001)], True),
            ([(9, 0.1), (1, 0.11)], True),
        ],
    )
    def test_fractional_reservations_on_one_gpu(
        self, monkeypatch: pytest.MonkeyPatch, reservations: list[tuple[int, float]], exceeds_capacity: bool
    ) -> None:
        monkeypatch.setattr("nemo_curator.backends.utils.get_available_cpu_gpu_resources", lambda **_: (1.0, 1.0))
        models = [
            DynamoVLLMModelConfig(model_identifier=f"model-{index}", num_replicas=count, gpu_fraction=fraction)
            for index, (count, fraction) in enumerate(reservations)
        ]
        with (
            pytest.raises(RuntimeError, match=r"cluster has 1\.0 available")
            if exceeds_capacity
            else contextlib.nullcontext()
        ):
            DynamoBackend._validate_gpu_requirements(models, topology=[{"num_gpus": 1}])

    def test_rejects_disagg_tp_larger_than_node(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("nemo_curator.core.serve.dynamo.backend.check_total_gpu_capacity", lambda *_, **__: None)
        server = InferenceServer(
            models=[
                DynamoVLLMModelConfig(
                    model_identifier="Qwen/Qwen3-0.6B",
                    mode="disagg",
                    prefill=DynamoRoleConfig(num_replicas=1, engine_kwargs={"tensor_parallel_size": 4}),
                    decode=DynamoRoleConfig(num_replicas=1, engine_kwargs={"tensor_parallel_size": 1}),
                ),
            ],
            backend=DynamoServerConfig(),
        )
        topology = [{"num_gpus": 2}, {"num_gpus": 2}]
        with pytest.raises(ValueError, match="does not support multi-node TP"):
            DynamoBackend._validate_gpu_requirements(server.models, topology=topology)

    def test_accepts_disagg_within_node_fit(self, monkeypatch: pytest.MonkeyPatch) -> None:
        recorded: list[int] = []
        monkeypatch.setattr(
            "nemo_curator.core.serve.dynamo.backend.check_total_gpu_capacity",
            lambda n, **__: recorded.append(n),
        )
        server = InferenceServer(
            models=[
                DynamoVLLMModelConfig(
                    model_identifier="Qwen/Qwen3-0.6B",
                    mode="disagg",
                    prefill=DynamoRoleConfig(num_replicas=2, engine_kwargs={"tensor_parallel_size": 2}),
                    decode=DynamoRoleConfig(num_replicas=1, engine_kwargs={"tensor_parallel_size": 2}),
                ),
            ],
            backend=DynamoServerConfig(),
        )
        topology = [{"num_gpus": 4}, {"num_gpus": 4}]
        DynamoBackend._validate_gpu_requirements(server.models, topology=topology)
        # 2 prefill workers * TP=2 + 1 decode worker * TP=2 = 6 GPUs.
        assert recorded == [6]


class TestDynamoBackendValidateUniqueModelNames:
    def test_accepts_distinct_names(self) -> None:
        models = [
            DynamoVLLMModelConfig(model_identifier="Qwen/Qwen3-0.6B"),
            DynamoVLLMModelConfig(model_identifier="meta-llama/Llama-3.1-8B"),
        ]
        DynamoBackend._validate_unique_model_names(models)

    def test_rejects_duplicate_names(self) -> None:
        models = [
            DynamoVLLMModelConfig(model_identifier="Qwen/Qwen3-0.6B"),
            DynamoVLLMModelConfig(model_identifier="Qwen/Qwen3-0.6B"),
        ]
        with pytest.raises(ValueError, match="Duplicate model name"):
            DynamoBackend._validate_unique_model_names(models)

    def test_rejects_component_slug_collision(self) -> None:
        # 'Qwen.3' and 'Qwen-3' both sanitize to 'qwen_3'
        models = [
            DynamoVLLMModelConfig(model_identifier="org/m1", model_name="Qwen.3"),
            DynamoVLLMModelConfig(model_identifier="org/m2", model_name="Qwen-3"),
        ]
        with pytest.raises(ValueError, match="sanitize to component"):
            DynamoBackend._validate_unique_model_names(models)


class TestResolveEffectiveRouter:
    @staticmethod
    def _disagg_models() -> list[DynamoVLLMModelConfig]:
        return [
            DynamoVLLMModelConfig(
                model_identifier="m",
                mode="disagg",
                prefill=DynamoRoleConfig(num_replicas=1),
                decode=DynamoRoleConfig(num_replicas=1),
            ),
        ]

    def test_explicit_mode_is_honored(self) -> None:
        # Even with a disagg model present, explicit router.mode wins and
        # router.kv_events is passed through untouched (no auto-enable).
        router = DynamoRouterConfig(mode="round_robin")
        mode, kv_events = DynamoBackend._resolve_effective_router(self._disagg_models(), router)
        assert mode == "round_robin"
        assert kv_events is False

    def test_auto_picks_kv_and_auto_enables_kv_events_for_disagg(self) -> None:
        # router.mode=None + any disagg model → auto-pick "kv" AND
        # auto-enable kv_events so the frontend consumes what prefill
        # workers publish.
        router = DynamoRouterConfig()  # mode=None, kv_events=False defaults
        mode, kv_events = DynamoBackend._resolve_effective_router(self._disagg_models(), router)
        assert mode == "kv"
        assert kv_events is True

    def test_auto_disagg_uses_approximate_kv_routing_when_hma_is_explicit(self) -> None:
        models = [
            DynamoVLLMModelConfig(
                model_identifier="m",
                mode="disagg",
                engine_kwargs={"disable_hybrid_kv_cache_manager": False},
                prefill=DynamoRoleConfig(num_replicas=1),
                decode=DynamoRoleConfig(num_replicas=1),
            ),
        ]
        router = DynamoRouterConfig()

        mode, kv_events = DynamoBackend._resolve_effective_router(models, router)

        assert mode == "kv"
        assert kv_events is False

    def test_auto_disagg_with_explicit_kv_events_rejects_hma_publishers(self) -> None:
        models = [
            DynamoVLLMModelConfig(
                model_identifier="m",
                mode="disagg",
                engine_kwargs={"disable_hybrid_kv_cache_manager": False},
                prefill=DynamoRoleConfig(num_replicas=1),
                decode=DynamoRoleConfig(num_replicas=1),
            ),
        ]
        router = DynamoRouterConfig(kv_events=True)

        with pytest.raises(ValueError, match="Hybrid KV cache manager"):
            DynamoBackend._resolve_effective_router(models, router)

    def test_explicit_event_backed_kv_routing_rejects_hma_publishers(self) -> None:
        models = [
            DynamoVLLMModelConfig(
                model_identifier="m",
                engine_kwargs={"disable_hybrid_kv_cache_manager": False},
            ),
        ]
        router = DynamoRouterConfig(mode="kv", kv_events=True)

        with pytest.raises(ValueError, match="Hybrid KV cache manager"):
            DynamoBackend._resolve_effective_router(models, router)

    def test_explicit_kv_with_kv_events_false_is_honored(self) -> None:
        # User set mode="kv" themselves and left kv_events=False (approx
        # tree-based routing). We must NOT auto-flip kv_events just because
        # a disagg model is also present — respect the explicit choice.
        router = DynamoRouterConfig(mode="kv", kv_events=False)
        mode, kv_events = DynamoBackend._resolve_effective_router(self._disagg_models(), router)
        assert mode == "kv"
        assert kv_events is False

    def test_aggregated_only_leaves_mode_unset(self) -> None:
        models = [DynamoVLLMModelConfig(model_identifier="m")]
        router = DynamoRouterConfig()
        mode, kv_events = DynamoBackend._resolve_effective_router(models, router)
        assert mode is None
        assert kv_events is False

    def test_aggregated_without_kv_mode_ignores_kv_events_for_hma_guard(self) -> None:
        models = [
            DynamoVLLMModelConfig(
                model_identifier="m",
                engine_kwargs={"disable_hybrid_kv_cache_manager": False},
            )
        ]
        router = DynamoRouterConfig(kv_events=True)
        mode, kv_events = DynamoBackend._resolve_effective_router(models, router)
        assert mode is None
        assert kv_events is False


# ---------------------------------------------------------------------------
# Backend startup and teardown ordering (locked in by eb6416d8 — the
# killpg-only subprocess_mgr rewrite depends on this order).
# ---------------------------------------------------------------------------


class TestDynamoBackendStart:
    def test_sweeps_orphan_actors_before_removing_placement_groups(self) -> None:
        """``remove_named_pgs_with_prefix`` force-kills actors scheduled into
        the reaped PGs; sweeping named actors first lets ``graceful_stop_actors``
        ``killpg`` each process group cleanly. Also asserts the override
        fan-out runs *before* any worker-spawning step — the actor venv
        install on each worker reads the file from the local filesystem,
        so it must exist by the time the first actor lands."""
        server = InferenceServer(
            models=[DynamoVLLMModelConfig(model_identifier="m")],
            backend=DynamoServerConfig(
                etcd_endpoint="http://127.0.0.1:2379",
                nats_url="nats://127.0.0.1:4222",
            ),
        )
        backend = DynamoBackend(server)
        order: list[str] = []

        mock_ctx = mock.Mock()
        mock_ctx.get_temp_dir.return_value = "/tmp"  # noqa: S108
        mock_ctx.get_session_name.return_value = "session_test"

        with (
            mock.patch.object(dynamo_backend.ray, "init", return_value=contextlib.nullcontext()),
            mock.patch.object(dynamo_backend.ray, "get_runtime_context", return_value=mock_ctx),
            mock.patch.object(dynamo_backend.os, "makedirs"),
            mock.patch.object(
                dynamo_backend,
                "ensure_actor_overrides_on_all_nodes",
                side_effect=lambda **_kw: order.append("overrides"),
            ),
            mock.patch.object(
                dynamo_backend, "sweep_orphan_actors_by_prefix", side_effect=lambda **_: order.append("actors")
            ),
            mock.patch.object(
                dynamo_backend,
                "remove_named_pgs_with_prefix",
                side_effect=lambda _prefix: order.append("pgs"),
            ),
            mock.patch.object(backend, "_deploy_and_healthcheck", side_effect=lambda *_a: order.append("deploy")),
        ):
            backend.start()
            assert order == ["overrides", "deploy"]
            backend.stop()

        assert order == ["overrides", "deploy", "actors", "pgs"]


class TestDynamoBackendDeploy:
    def test_subprocess_env_is_merged_into_deploy_base_env(self) -> None:
        backend_cfg = DynamoServerConfig(
            etcd_endpoint="http://system-etcd:2379",
            nats_url="nats://system-nats:4222",
            subprocess_env={
                "DYN_TCP_REQUEST_TIMEOUT": "180",
                "ETCD_ENDPOINTS": "user-etcd-should-not-win",
                "NATS_SERVER": "user-nats-should-not-win",
            },
        )
        server = InferenceServer(
            models=[DynamoVLLMModelConfig(model_identifier="Qwen/Qwen3-0.6B")],
            backend=backend_cfg,
        )
        backend = DynamoBackend(server)
        backend._runtime_dir = "/tmp/rt"  # noqa: S108
        backend._actor_name_prefix = "prefix"

        captured: dict[str, dict[str, str]] = {}

        def fake_launch_replicas(  # noqa: PLR0913
            _model_config: DynamoVLLMModelConfig,
            *,
            base_env: dict[str, str],
            namespace: str,  # noqa: ARG001
            request_plane: str,  # noqa: ARG001
            event_plane: str,  # noqa: ARG001
            runtime_dir: str,  # noqa: ARG001
            actor_name_prefix: str,  # noqa: ARG001
            router_mode: str | None,  # noqa: ARG001
            router_kv_events: bool,  # noqa: ARG001
            topology: list[dict[str, object]],  # noqa: ARG001
        ) -> tuple[list[object], list[object], list[dict[str, object]]]:
            captured["worker"] = base_env
            return [], [], []

        def fake_launch_frontend(
            _port: int,
            base_env: dict[str, str],
            *,
            backend_cfg: DynamoServerConfig,  # noqa: ARG001
            effective_router_mode: str | None = None,  # noqa: ARG001
            effective_router_kv_events: bool = False,  # noqa: ARG001
            runtime_env: dict[str, object] | None = None,  # noqa: ARG001
        ) -> object:
            captured["frontend"] = base_env
            return object()

        with (
            mock.patch.object(backend, "_validate_unique_model_names"),
            mock.patch.object(backend, "_validate_gpu_requirements"),
            mock.patch.object(dynamo_backend, "_get_gpu_topology", return_value=[{"num_gpus": 1}]),
            mock.patch.object(dynamo_backend, "build_infra_pg", return_value=object()),
            mock.patch.object(dynamo_backend, "get_bundle_node_ip", return_value="10.0.0.5"),
            mock.patch.object(dynamo_backend, "get_free_port_in_bundle", return_value=9999),
            mock.patch.object(dynamo_backend, "launch_replicas", side_effect=fake_launch_replicas),
            mock.patch.object(backend, "_launch_frontend", side_effect=fake_launch_frontend),
            mock.patch.object(backend, "_wait_for_models"),
            mock.patch.object(backend, "_write_manifest"),
        ):
            backend._deploy_and_healthcheck(server, backend_cfg)

        expected = {
            "DYN_TCP_REQUEST_TIMEOUT": "180",
            "ETCD_ENDPOINTS": "http://system-etcd:2379",
            "NATS_SERVER": "nats://system-nats:4222",
        }
        assert captured == {"worker": expected, "frontend": expected}


# ---------------------------------------------------------------------------
# Frontend CLI-arg wiring (router mode + router_kwargs translation)
# ---------------------------------------------------------------------------


class TestDynamoBackendLaunchFrontend:
    @staticmethod
    def _make_backend(backend_cfg: DynamoServerConfig) -> DynamoBackend:
        server = InferenceServer(
            models=[DynamoVLLMModelConfig(model_identifier="Qwen/Qwen3-0.6B")],
            backend=backend_cfg,
        )
        backend = DynamoBackend(server)
        backend._runtime_dir = "/tmp/rt"  # noqa: S108
        backend._actor_name_prefix = "prefix"
        backend._infra_pg = object()
        return backend

    @staticmethod
    def _make_multimodal_backend(backend_cfg: DynamoServerConfig) -> DynamoBackend:
        server = InferenceServer(
            models=[
                DynamoVLLMModelConfig(
                    model_identifier="nvidia/NVIDIA-Nemotron-Parse-v1.2",
                    dynamo_kwargs={"enable_multimodal": True},
                )
            ],
            backend=backend_cfg,
        )
        backend = DynamoBackend(server)
        backend._runtime_dir = "/tmp/rt"  # noqa: S108
        backend._actor_name_prefix = "prefix"
        backend._infra_pg = object()
        return backend

    def test_multimodal_without_explicit_processor_uses_native(self, captured_spawn: list[dict[str, Any]]) -> None:
        """router_kwargs are passed through verbatim — no auto-injection for multimodal models."""
        backend_cfg = DynamoServerConfig()
        backend = self._make_multimodal_backend(backend_cfg)

        backend._launch_frontend(port=9999, base_env={}, backend_cfg=backend_cfg)

        assert "--dyn-chat-processor" not in captured_spawn[0]["python_args"]

    def test_explicit_vllm_chat_processor_is_forwarded(self, captured_spawn: list[dict[str, Any]]) -> None:
        """When dyn_chat_processor is set explicitly it flows through as a CLI flag."""
        backend_cfg = DynamoServerConfig(
            router=DynamoRouterConfig(
                router_kwargs={
                    "dyn_chat_processor": "vllm",
                }
            ),
        )
        backend = self._make_multimodal_backend(backend_cfg)

        backend._launch_frontend(port=9999, base_env={}, backend_cfg=backend_cfg)

        python_args = captured_spawn[0]["python_args"]
        assert python_args[python_args.index("--dyn-chat-processor") + 1] == "vllm"

    def test_supported_false_router_kwargs_emit_no_flags(self, captured_spawn: list[dict[str, Any]]) -> None:
        backend_cfg = DynamoServerConfig(
            router=DynamoRouterConfig(router_kwargs={"exclude_tools_when_tool_choice_none": False}),
        )
        backend = self._make_backend(backend_cfg)

        backend._launch_frontend(port=9999, base_env={}, backend_cfg=backend_cfg)

        python_args = captured_spawn[0]["python_args"]
        assert "--no-exclude-tools-when-tool-choice-none" in python_args

    def test_text_only_model_keeps_native_chat_processor(self, captured_spawn: list[dict[str, Any]]) -> None:
        backend_cfg = DynamoServerConfig()
        backend = self._make_backend(backend_cfg)

        backend._launch_frontend(port=9999, base_env={}, backend_cfg=backend_cfg)

        assert "--dyn-chat-processor" not in captured_spawn[0]["python_args"]

    def test_router_flags_and_router_kwargs_passthrough(self, captured_spawn: list[dict[str, Any]]) -> None:
        """``PYTHONHASHSEED=0`` is pinned when ``router-mode`` is set: Dynamo KV
        routing relies on a stable prefix-hash across frontend + worker processes."""
        backend_cfg = DynamoServerConfig(
            router=DynamoRouterConfig(
                mode="kv",
                router_kwargs={"router_temperature": 0.1, "router_ttl_secs": 60},
            ),
        )
        backend = self._make_backend(backend_cfg)

        backend._launch_frontend(port=9999, base_env={"ETCD_ENDPOINTS": "e"}, backend_cfg=backend_cfg)

        assert captured_spawn[0]["python_args"] == [
            "-m",
            "dynamo.frontend",
            "--http-port",
            "9999",
            "--namespace",
            "curator",
            "--discovery-backend",
            "etcd",
            "--request-plane",
            "nats",
            "--event-plane",
            "nats",
            "--router-mode",
            "kv",
            "--no-router-kv-events",
            "--router-temperature",
            "0.1",
            "--router-ttl-secs",
            "60",
        ]
        assert captured_spawn[0]["subprocess_env"] == {"ETCD_ENDPOINTS": "e", "PYTHONHASHSEED": "0"}

    def test_no_router_mode_omits_flag_and_hashseed(self, captured_spawn: list[dict[str, Any]]) -> None:
        backend_cfg = DynamoServerConfig()
        backend = self._make_backend(backend_cfg)

        backend._launch_frontend(port=9999, base_env={}, backend_cfg=backend_cfg)

        assert captured_spawn[0]["python_args"] == [
            "-m",
            "dynamo.frontend",
            "--http-port",
            "9999",
            "--namespace",
            "curator",
            "--discovery-backend",
            "etcd",
            "--request-plane",
            "nats",
            "--event-plane",
            "nats",
        ]
        assert captured_spawn[0]["subprocess_env"] == {}

    def test_tcp_request_plane_and_timeout_env_passthrough(self, captured_spawn: list[dict[str, Any]]) -> None:
        backend_cfg = DynamoServerConfig(request_plane="tcp")
        backend = self._make_backend(backend_cfg)

        backend._launch_frontend(
            port=9999,
            base_env={"ETCD_ENDPOINTS": "e", "DYN_TCP_REQUEST_TIMEOUT": "180"},
            backend_cfg=backend_cfg,
        )

        python_args = captured_spawn[0]["python_args"]
        assert python_args[python_args.index("--request-plane") + 1] == "tcp"
        assert captured_spawn[0]["subprocess_env"] == {
            "ETCD_ENDPOINTS": "e",
            "DYN_TCP_REQUEST_TIMEOUT": "180",
        }

    def test_kv_mode_without_events_emits_no_router_kv_events(self, captured_spawn: list[dict[str, Any]]) -> None:
        backend_cfg = DynamoServerConfig(router=DynamoRouterConfig(mode="kv", kv_events=False))
        backend = self._make_backend(backend_cfg)

        backend._launch_frontend(port=9999, base_env={}, backend_cfg=backend_cfg)

        python_args = captured_spawn[0]["python_args"]
        assert "--no-router-kv-events" in python_args
        assert "--router-kv-events" not in python_args

    def test_kv_mode_with_events_emits_router_kv_events(self, captured_spawn: list[dict[str, Any]]) -> None:
        backend_cfg = DynamoServerConfig(router=DynamoRouterConfig(mode="kv", kv_events=True))
        backend = self._make_backend(backend_cfg)

        backend._launch_frontend(port=9999, base_env={}, backend_cfg=backend_cfg)

        python_args = captured_spawn[0]["python_args"]
        assert "--router-kv-events" in python_args
        assert "--no-router-kv-events" not in python_args

    def test_round_robin_mode_omits_kv_events_flag(self, captured_spawn: list[dict[str, Any]]) -> None:
        backend_cfg = DynamoServerConfig(router=DynamoRouterConfig(mode="round_robin"))
        backend = self._make_backend(backend_cfg)

        backend._launch_frontend(port=9999, base_env={}, backend_cfg=backend_cfg)

        python_args = captured_spawn[0]["python_args"]
        assert "--router-mode" in python_args
        assert "--router-kv-events" not in python_args
        assert "--no-router-kv-events" not in python_args

    def test_effective_router_overrides_are_honored(self, captured_spawn: list[dict[str, Any]]) -> None:
        """Auto-resolve path: ``_deploy_and_healthcheck`` passes both resolved
        values in. The CLI must use them, regardless of what ``router.mode``
        / ``router.kv_events`` were in the config (typical case: config says
        ``mode=None, kv_events=False`` defaults and the resolver picked
        ``"kv"`` + ``True`` because a disagg model is present).
        """
        backend_cfg = DynamoServerConfig(router=DynamoRouterConfig(mode=None, kv_events=False))
        backend = self._make_backend(backend_cfg)

        backend._launch_frontend(
            port=9999,
            base_env={},
            backend_cfg=backend_cfg,
            effective_router_mode="kv",
            effective_router_kv_events=True,
        )

        python_args = captured_spawn[0]["python_args"]
        assert python_args[python_args.index("--router-mode") + 1] == "kv"
        assert "--router-kv-events" in python_args
        assert "--no-router-kv-events" not in python_args


def _backend_with_external_infra() -> DynamoBackend:
    config = DynamoServerConfig(etcd_endpoint="http://etcd:2379", nats_url="nats://nats:4222")
    return DynamoBackend(InferenceServer(models=[DynamoVLLMModelConfig(model_identifier="m")], backend=config))


@pytest.mark.parametrize("ambient_namespace", ["anonymous-driver-job", "existing-user-namespace"])
def test_failed_dynamo_deploy_stops_children_before_removing_pg(
    shared_ray_cluster: str, ambient_namespace: str
) -> None:
    backend = DynamoBackend(
        InferenceServer(models=[DynamoVLLMModelConfig(model_identifier="m")], backend=DynamoServerConfig())
    )
    children: list[psutil.Process] = []
    live_at_removal = []
    remove_pg = ray.util.remove_placement_group
    start_service = backend._start_infra_service
    failure = TypeError("worker runtime serialization failed before model load")

    def observe_removal(pg: object) -> None:
        live_at_removal.append([child.is_running() for child in children])
        remove_pg(pg)

    def start_test_child(*, label: str, **options) -> subprocess_mgr.ManagedSubprocess:
        options["command"] = ["sleep", "600"]
        proc = start_service(label=label, **options)
        child = psutil.Process(proc.pid())
        children.append(child)
        assert child.is_running()
        name = f"{backend._actor_name_prefix}_{label}"
        assert ray.get_actor(name, namespace=NEMO_CURATOR_DYNAMO_NAMESPACE) == proc.actor
        return proc

    try:
        with (
            ray.init(address=shared_ray_cluster, namespace=ambient_namespace),
            mock.patch.object(dynamo_backend, "_check_binary"),
            mock.patch.object(dynamo_backend, "_wait_for_port"),
            mock.patch.object(backend, "_validate_gpu_requirements"),
            mock.patch.object(backend, "_start_infra_service", side_effect=start_test_child),
            mock.patch.object(dynamo_backend, "launch_replicas", side_effect=failure),
            mock.patch.object(
                subprocess_mgr, "_dispatch_actor_stop", wraps=subprocess_mgr._dispatch_actor_stop
            ) as stop,
            mock.patch.object(ray.util, "remove_placement_group", side_effect=observe_removal),
        ):
            assert ray.get_runtime_context().namespace == ambient_namespace
            with pytest.raises(TypeError, match="worker runtime serialization"):
                backend.start()
            assert live_at_removal
            assert all(live == [False, False] for live in live_at_removal)
            assert {"Dynamo_ETCD", "Dynamo_NATS"} <= {call.args[0] for call in stop.call_args_list}
    finally:
        for child in children:
            with contextlib.suppress(psutil.NoSuchProcess):
                child.kill()


@pytest.mark.usefixtures("shared_ray_client")
@pytest.mark.parametrize("interrupted", [False, True], ids=["single-deployment", "interrupted-second-deployment"])
def test_dynamo_deployments_preserve_the_caller_session_and_isolate_cleanup(interrupted: bool) -> None:
    first, second = _backend_with_external_infra(), _backend_with_external_infra()
    driver_job = ray.get_runtime_context().get_job_id()
    resources = {"actors": set(), "pgs": set()}
    cleanup: list[tuple[str, str]] = []

    def create(backend: DynamoBackend, *_: object) -> None:
        resources["actors"].add(f"{backend._actor_name_prefix}_Dynamo_Frontend")
        resources["pgs"].add(f"{backend._actor_name_prefix}_pg_infra")
        if backend is second:
            msg = "second deployment interrupted"
            raise KeyboardInterrupt(msg)

    def release(kind: str, prefix: str, **scope: str) -> None:
        assert scope == ({"namespace": NEMO_CURATOR_DYNAMO_NAMESPACE} if kind == "actors" else {})
        cleanup.append((kind, prefix))
        resources[kind] = {name for name in resources[kind] if not name.startswith(prefix)}

    with (
        mock.patch.object(dynamo_backend, "ensure_actor_overrides_on_all_nodes"),
        mock.patch.object(dynamo_backend, "sweep_orphan_actors_by_prefix", side_effect=partial(release, "actors")),
        mock.patch.object(dynamo_backend, "remove_named_pgs_with_prefix", side_effect=partial(release, "pgs")),
        mock.patch.object(DynamoBackend, "_deploy_and_healthcheck", create),
    ):
        first.start()
        assert not cleanup
        assert ray.is_initialized()
        assert ray.get_runtime_context().get_job_id() == driver_job
        first_prefix = f"{first._actor_name_prefix}_"
        if interrupted:
            with pytest.raises(KeyboardInterrupt, match="second deployment interrupted"):
                second.start()
            second_prefix = f"{second._actor_name_prefix}_"
            assert first_prefix != second_prefix
            for prefix in (first_prefix, second_prefix):
                assert prefix.endswith("_default_")
                assert len(prefix.split("_")[1]) == 32
            assert cleanup == [("actors", second_prefix), ("pgs", second_prefix)]
        assert resources == {"actors": {f"{first_prefix}Dynamo_Frontend"}, "pgs": {f"{first_prefix}pg_infra"}}
        first.stop()
        assert ray.is_initialized()
        assert ray.get_runtime_context().get_job_id() == driver_job
        assert resources == {"actors": set(), "pgs": set()}
        assert cleanup[-2:] == [("actors", first_prefix), ("pgs", first_prefix)]


@pytest.mark.parametrize("cleanup_raises", [False, True])
def test_infrastructure_readiness_failure_stops_unreturned_child(cleanup_raises: bool):
    backend = _backend_with_external_infra()
    pg = backend._infra_pg = mock.Mock()
    backend._infra_ip = "127.0.0.1"
    lifecycle = mock.Mock()
    if cleanup_raises:
        lifecycle.proc.stop.side_effect = RuntimeError("cleanup error must not mask the readiness timeout")
    with (
        mock.patch.object(dynamo_backend.ManagedSubprocess, "spawn", return_value=lifecycle.proc),
        mock.patch.object(dynamo_backend, "_wait_for_port", side_effect=TimeoutError("infra readiness failed")),
        mock.patch.object(dynamo_backend, "reacquire_detached_actor_handles", side_effect=lambda procs, **_: procs),
        mock.patch.object(dynamo_backend.ManagedSubprocess, "stop_many"),
        mock.patch.object(dynamo_backend.ray.util, "remove_placement_group", lifecycle.remove_pg),
    ):
        with pytest.raises(TimeoutError, match="infra readiness failed"):
            backend._etcd_actor = backend._start_infra_service(
                label="Dynamo_ETCD", bundle_index=0, port=12345, command=["unused"]
            )
        backend._teardown_actors_and_pgs()
    assert lifecycle.mock_calls == [mock.call.proc.stop(), mock.call.remove_pg(pg)]
