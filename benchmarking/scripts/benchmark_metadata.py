# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Workload configuration and observations from actual benchmark workers."""

import functools
import inspect
import json
import os
import time
import uuid
from collections.abc import Callable
from contextlib import suppress
from contextvars import ContextVar
from importlib import metadata
from pathlib import Path

from loguru import logger

from nemo_curator.tasks.utils import TaskPerfUtils
from nemo_curator.utils import worker_metadata as runtime

_active: ContextVar = ContextVar("benchmark_capture", default=None)


def measurement_contract(  # noqa: PLR0913
    operation: str,
    *,
    version: int,
    timing: str,
    comparison_keys: tuple[str, ...],
    dataset_keys: tuple[str, ...] = ("input_path",),
    identification: bool = False,
) -> dict:
    """Declare an interface, not proof of scaling or runtime behavior."""
    metrics = {
        "time_taken_s": {"unit": "seconds", "semantics": "primary elapsed wall time"},
        "num_input_documents": {
            "unit": "documents",
            "semantics": "registry allocated input ranges" if identification else "explicit per-batch counts",
        },
    }
    if identification:
        metrics["num_duplicates"] = {"unit": "document_ids", "semantics": "identified duplicate IDs"}
    else:
        metrics.update(
            {
                "num_output_documents": {"unit": "documents", "semantics": "explicit per-batch counts"},
                "input_text_bytes": {"unit": "utf8_bytes", "semantics": "input strict UTF-8 text payload"},
                "output_text_bytes": {"unit": "utf8_bytes", "semantics": "output strict UTF-8 text payload"},
            }
        )
    return {
        "id": operation,
        "version": version,
        "metrics": metrics,
        "timing": {
            "boundary": timing,
            "included": "worker observations and task metadata transport inside primary timer; no subtraction",
            "excluded": "driver metadata/resources and capture finalization outside primary timer",
        },
        "dataset_keys": list(dataset_keys),
        "comparison_keys": list(comparison_keys),
    }


def imported_library() -> dict:
    try:
        return {"installed_distribution_version": metadata.version("nemo-curator")}
    except metadata.PackageNotFoundError:
        import nemo_curator

        return {
            "installed_distribution_version": None,
            "imported_module_path": getattr(nemo_curator, "__file__", None),
        }


def measurement_metadata(contract: dict, arguments: dict) -> dict:
    values = dict(arguments)
    for key in (*contract["dataset_keys"], *contract["comparison_keys"]):
        value = values.get(key)
        if (
            (key in contract["dataset_keys"] or key.endswith("_path"))
            and isinstance(value, (str, Path))
            and str(value)
            and "://" not in str(value)
        ):
            values[key] = str(Path(value).absolute())
    config = {key: values[key] for key in contract["comparison_keys"] if key in values}
    if config.get("yaml_config"):
        with suppress(ValueError):
            config["yaml_config"] = str(
                Path(config["yaml_config"]).resolve().relative_to(Path(__file__).resolve().parents[2])
            )
    return json.loads(
        json.dumps(
            {
                "measurement_contract": contract,
                "dataset_identity": {key: values.get(key) for key in contract["dataset_keys"]},
                "comparison_config": config,
            },
            default=str,
        )
    )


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
        try:
            self.driver = runtime.observe_process()
        except Exception as error:
            self.driver = {"error": f"{type(error).__name__}: {error}"}
        self.preparation_seconds = time.perf_counter() - started

    def record(self, function: str, result: dict, scope: str) -> None:
        workers = []
        try:
            samples = TaskPerfUtils.collect_worker_metadata(result.get("tasks"), scope)
            workers = [
                dict(
                    value["observations"] or {},
                    **{key: item for key, item in value.items() if key != "observations"},
                    scope=scope,
                )
                for value in samples
            ]
        except Exception as error:
            logger.warning(f"Worker metadata export unavailable: {type(error).__name__}: {error}")
            with suppress(OSError):
                write_json(self.output / "evidence-error.json", {"error": f"{type(error).__name__}: {error}"})
        self.records.append({"scope": scope, "function": function, "workers": workers})

    def finish(self, timed_function: str | None) -> None:
        import ray

        started = time.perf_counter()
        primary = (
            next(r for r in reversed(self.records) if r["function"] == timed_function)
            if timed_function
            else self.records[-1]
        )
        scope = primary["scope"]
        workers = primary["workers"]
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
            "sampling": "cached worker observations on surviving output tasks; not actor census",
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
        write_json(
            self.directory / "identity.json",
            {
                "scope": scope,
                "preparation_seconds_excluded": self.preparation_seconds,
                "finalization_seconds_before_final_write_excluded": time.perf_counter() - started,
                "worker_observation_seconds_sum_not_wall_time": sum(
                    w.get("observation_seconds", 0)
                    for w in {
                        (w.get("hostname"), w.get("pid"), w["stage_class"], w["stage"]): w for w in workers
                    }.values()
                ),
                "limitations": [
                    "dataset/model/config paths are assumed stable; contents and resolved defaults are not verified",
                    "volume scaling does not normalize input difficulty, document lengths or duplicate prevalence",
                    "surviving task metadata only; dropped/replaced tasks and empty outputs may lose observations",
                    "cached per worker metadata object; never a whole-cluster inventory",
                    "installed version is informational; no Git/source/model/ID verification",
                    "worker observation and task metadata transport add cost inside the primary timer; not subtracted",
                ],
            },
        )


def capture_benchmark(contract: dict, *, variant: str | None = None, timed_function: str | None = None) -> Callable:
    def decorate(function: object) -> object:
        signature = inspect.signature(function)

        @functools.wraps(function)
        def wrapped(*args, **kwargs) -> dict:
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            arguments = dict(bound.arguments)
            arguments.update(arguments.pop("kwargs", {}))
            declared = contract[arguments[variant]] if variant else contract
            metadata_record = measurement_metadata(declared, arguments)
            capture = _active.get()
            owner = capture is None
            if owner:
                output = None
                try:
                    output = Path(arguments["benchmark_results_path"]).absolute()
                    output.mkdir(parents=True, exist_ok=True)
                    for name in ("entry.json", "resources.json", "provenance.json", "evidence-error.json"):
                        (output / name).unlink(missing_ok=True)
                    write_json(output / "entry.json", metadata_record)
                    capture = Capture(output)
                except Exception as error:
                    logger.warning(f"Benchmark evidence unavailable: {type(error).__name__}: {error}")
                    if output is not None:
                        with suppress(OSError):
                            write_json(output / "evidence-error.json", {"error": f"{type(error).__name__}: {error}"})
                    result = function(*args, **kwargs)
                    result.setdefault("params", {}).update(metadata_record)
                    return result
            token = _active.set(capture)
            result = None
            try:
                with runtime.collect_worker_metadata() as scope:
                    result = function(*args, **kwargs)
                capture.record(function.__name__, result, scope)
                result.setdefault("params", {}).update(metadata_record)
                return result
            finally:
                _active.reset(token)
                if owner:
                    try:
                        if result is not None:
                            capture.finish(timed_function)
                    except Exception as error:
                        logger.warning(f"Benchmark evidence unavailable: {type(error).__name__}: {error}")
                        with suppress(OSError):
                            write_json(
                                capture.output / "evidence-error.json", {"error": f"{type(error).__name__}: {error}"}
                            )

        return wrapped

    return decorate
