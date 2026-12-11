# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Workload configuration and observations from actual benchmark workers."""

import functools
import inspect
import json
import os
import time
import uuid
from contextlib import suppress
from importlib import metadata
from pathlib import Path

from loguru import logger

from nemo_curator.utils import benchmark_evidence as runtime

_active = None
# Volumes are normalized by measured bytes/documents. Output locations are not inputs.
_DIAGNOSTIC_ARGUMENTS = {"output_path", "benchmark_results_path", "work", "dataset_size_gb", "limit", "save_tasks"}


def imported_library() -> dict:
    try:
        return {"installed_distribution_version": metadata.version("nemo-curator")}
    except metadata.PackageNotFoundError:
        import nemo_curator

        return {
            "installed_distribution_version": None,
            "imported_module_path": getattr(nemo_curator, "__file__", None),
        }


def workload_identity(record: dict) -> dict:
    arguments = {k: v for k, v in record["arguments"].items() if k not in _DIAGNOSTIC_ARGUMENTS}
    # Only the YAML path is installation-relative; dataset/model paths are kept verbatim.
    config = arguments.get("yaml_config")
    if config:
        with suppress(ValueError):
            arguments["yaml_config"] = str(Path(config).resolve().relative_to(Path(__file__).resolve().parents[2]))
    return {"basis": "configured-paths-and-arguments-v1", "benchmark": record["function"], "arguments": arguments}


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


class Capture:
    def __init__(self, output: Path):
        self.output = output
        self.directory = output / "evidence" / uuid.uuid4().hex
        self.directory.mkdir(parents=True)
        self.records = []
        started = time.perf_counter()
        self.source = imported_library()
        self.driver = runtime.observe_process()
        self.preparation_seconds = time.perf_counter() - started

    def finish(self, result: dict) -> None:
        import ray

        started = time.perf_counter()
        primary = next(
            (r for r in reversed(self.records) if r["function"] == "run_removal_benchmark"), self.records[-1]
        )
        scope = primary["scope"]
        workers = []
        for path in sorted(self.directory.glob("worker-*.json")):
            value = json.loads(path.read_text())
            if value.get("scope") == scope:
                workers.append(value)
        connected = False
        try:
            if not ray.is_initialized() and os.getenv("RAY_ADDRESS"):
                ray.init(address=os.environ["RAY_ADDRESS"], ignore_reinit_error=True)
                connected = True
            after = runtime.observe_process()
        finally:
            if connected:
                ray.shutdown()
        resources = {
            "capture_schema_version": 1,
            "driver": self.driver,
            "ray_resources": after["ray_resources"],
            "ray_system_config": {"automatic_object_spilling_enabled": after["automatic_object_spilling_enabled"]},
            "workers": workers,
            "sampling": "first completed workload batch per process/stage; not actor census",
        }
        boundary = result.get("params", {}).get("timing_boundary", primary["params"].get("timing_boundary"))
        entry = {
            # The outer sample's configured source replaces its generated temporary paths.
            "workload_identity": workload_identity(self.records[-1]),
            "metric_identity": {
                "version": 1,
                "time_unit": "seconds",
                "documents": "registry allocated input ranges"
                if "identification" in primary["function"]
                else "explicit per-batch counts",
                "text_volume": "unmeasured"
                if "identification" in primary["function"]
                else "strict UTF-8 payload bytes",
            },
            "timer_identity": {
                "version": 4,
                "primary_boundary": boundary,
                "evidence_included": "actual worker resource observations and receipts inside primary wall timer; no subtraction",
                "evidence_excluded": "driver metadata/resource observation and finalization outside primary timer",
            },
        }
        provenance = dict(
            self.source,
            capture_schema_version=1,
            provenance_basis="installed-package-metadata; CI build/revision is CI-owned and unverified here",
            library_revision=None,
            benchmark_revision=None,
            nemo_ci_revision=None,
            image=None,
            image_digest=None,
        )
        write_json(self.output / "resources.json", resources)
        write_json(self.output / "provenance.json", provenance)
        write_json(self.output / "entry.json", entry)
        write_json(
            self.directory / "identity.json",
            {
                "scope": scope,
                "preparation_seconds_excluded": self.preparation_seconds,
                "finalization_seconds_before_final_write_excluded": time.perf_counter() - started,
                "worker_observation_seconds_sum_not_wall_time": sum(
                    w.get("observation_seconds", 0) for w in {(w["hostname"], w["pid"]): w for w in workers}.values()
                ),
                "limitations": [
                    "dataset/model/config paths are assumed stable; contents and resolved defaults are not verified",
                    "volume scaling does not normalize input difficulty, document lengths or duplicate prevalence",
                    "actual sampled stages only; never a whole-cluster inventory",
                    "installed version is informational; no Git/source/model/ID verification",
                    "worker observation and receipt writes add cost inside the primary timer; not subtracted",
                ],
            },
        )


def capture_benchmark(function: object) -> object:
    signature = inspect.signature(function)

    @functools.wraps(function)
    def wrapped(*args, **kwargs) -> dict:
        global _active  # noqa: PLW0603
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        arguments = dict(bound.arguments)
        arguments.update(arguments.pop("kwargs", {}))
        owner = _active is None
        if owner:
            output = None
            try:
                output = Path(
                    os.getenv("CURATOR_BENCHMARK_EVIDENCE_DIR")
                    or arguments.get("benchmark_results_path")
                    or arguments.get("work")
                    or arguments.get("output_path")
                )
                output.mkdir(parents=True, exist_ok=True)
                for name in ("entry.json", "resources.json", "provenance.json", "evidence-error.json"):
                    (output / name).unlink(missing_ok=True)
                _active = Capture(output)
            except Exception as error:
                logger.warning(f"Benchmark evidence unavailable: {type(error).__name__}: {error}")
                if output is not None:
                    with suppress(OSError):
                        write_json(output / "evidence-error.json", {"error": f"{type(error).__name__}: {error}"})
                return function(*args, **kwargs)
        capture = _active
        previous = runtime.active_capture
        scope = uuid.uuid4().hex
        runtime.active_capture = {"directory": str(capture.directory), "scope": scope}
        result = None
        try:
            result = function(*args, **kwargs)
            capture.records.append(
                {
                    "scope": scope,
                    "function": function.__name__,
                    "arguments": json.loads(json.dumps(arguments, default=str)),
                    "params": result.get("params", {}),
                }
            )
            return result
        finally:
            runtime.active_capture = previous
            if owner:
                try:
                    if result is not None:
                        capture.finish(result)
                except Exception as error:
                    logger.warning(f"Benchmark evidence unavailable: {type(error).__name__}: {error}")
                    with suppress(OSError):
                        write_json(
                            capture.output / "evidence-error.json", {"error": f"{type(error).__name__}: {error}"}
                        )
                finally:
                    _active = None

    return wrapped
