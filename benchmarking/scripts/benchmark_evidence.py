# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded evidence capture for the selected workflow benchmarks, enabled by environment."""

import functools
import inspect
import json
import os
import subprocess
import time
import uuid
from importlib import metadata
from pathlib import Path

from nemo_curator.utils import benchmark_evidence as runtime

_active = None
_MAX_MODEL_BYTES = 1024**3
_WORKFLOW_PIPELINES = {
    "run_exact_duplicate_identification_benchmark": 2,
    "run_duplicate_identification_benchmark": 3,
    "run_removal_benchmark": 1,
}


def git_output(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True, timeout=30).strip()  # noqa: S603, S607


def verify_library(root: Path, imported: Path) -> dict:
    revision = git_output(root, "rev-parse", "HEAD")
    tracked = git_output(root, "ls-files", "nemo_curator").splitlines()
    paths = [Path(p) for p in tracked if p.endswith(".py")]
    dirty = git_output(root, "status", "--porcelain", "--untracked-files=all", "--", "nemo_curator", "benchmarking")
    expected_names = {str(p.relative_to("nemo_curator")) for p in paths}
    actual_names = {str(p.relative_to(imported)) for p in imported.rglob("*.py")}
    verified = bool(paths) and not dirty and expected_names == actual_names
    source = {}
    for path in paths:
        expected = runtime.file_digest(root / path)
        actual_path = imported / path.relative_to("nemo_curator")
        actual = runtime.file_digest(actual_path) if actual_path.is_file() else None
        source[str(path)] = {"expected": expected, "imported": actual}
        verified = verified and actual == expected
    benchmark_files = {
        p: runtime.file_digest(root / p)
        for p in git_output(root, "ls-files", "benchmarking/scripts").splitlines()
        if p.endswith(".py")
    }
    return {
        "benchmark_source_files": benchmark_files,
        "library_revision": revision if verified else None,
        "benchmark_revision": revision if not dirty else None,
        "imported_library_root": str(imported),
        "source_verified": verified,
        "source_tree_sha256": runtime.digest(source),
        "source_files": source,
        "benchmark_root": str(root),
        "verification": "exact imported Python file inventory and content match clean checkout",
        "unexpected_imported_files": sorted(actual_names - expected_names),
        "missing_imported_files": sorted(expected_names - actual_names),
    }


def normalize(value: object, roots: dict[str, str]) -> object:
    if isinstance(value, Path):
        value = str(value)
    if isinstance(value, dict):
        return {str(k): normalize(v, roots) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [normalize(v, roots) for v in value]
    if isinstance(value, str):
        for label, root in sorted(roots.items(), key=lambda item: len(item[1]), reverse=True):
            if value == root or value.startswith(root.rstrip("/") + "/"):
                return f"<{label}>" + value[len(root) :]
    return value


def selection_identity(receipts: list[dict], input_root: str) -> tuple[str | None, dict]:
    root = Path(input_root).absolute()
    manifests = []
    for receipt in receipts:
        groups = []
        for group in receipt["groups"]:
            selected = []
            for name, size in group:
                try:
                    relative = Path(name).absolute().relative_to(root)
                except ValueError:
                    continue
                if not isinstance(size, int) or size < 0:
                    return None, {"limitation": "Unknown selected file size"}
                selected.append([str(relative), size])
            if selected:
                groups.append(selected)
        if groups:
            manifests.append(groups)
    # Different source stages must agree, not silently form a larger invented input.
    unique = {runtime.digest(groups): groups for groups in manifests}
    if len(unique) != 1:
        return None, {"limitation": "Missing or conflicting actual input selections", "selection_count": len(unique)}
    key, groups = next(iter(unique.items()))
    return key, {
        "groups": groups,
        "coverage": "actual selected relative paths, listing sizes and grouping; no corpus content hashes",
    }


def model_paths(params: dict) -> list[str]:
    found = []

    def visit(value: object) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if key == "model_path" and isinstance(item, str):
                    found.append(item)
                else:
                    visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(params.get("resolved_pipeline", {}).get("stages", []))
    return sorted(set(found))


def workflow_identity(receipts: list[dict], roots: dict, function: str) -> dict | None:
    if any(r["kind"] == "attestation-error" for r in receipts):
        return None
    configs = [r for r in receipts if r["kind"] == "configuration"]
    workflows = {runtime.digest(r["workflow"]): r["workflow"] for r in configs if "workflow" in r}
    pipelines = {}
    for record in configs:
        if "pipeline" in record:
            name, stages = record["pipeline"], record["stages"]
            if name in pipelines and pipelines[name] != stages:
                return None
            pipelines[name] = stages
    minimum = _WORKFLOW_PIPELINES[function]
    if len(workflows) != 1 or len(pipelines) < minimum:
        return None
    return normalize({"workflow": next(iter(workflows.values())), "pipelines": pipelines}, roots)


def removal_identity(record: dict, receipts: list[dict], selection: str | None, coverage: dict) -> str:  # noqa: C901, PLR0912
    if selection is None or any(r["kind"] == "attestation-error" for r in receipts):
        message = "Missing selection or failed/bounded attestation"
        raise ValueError(message)
    root = Path(record["arguments"]["input_path"]).absolute()

    def group(files: list[str]) -> str:
        return runtime.digest([str(Path(path).absolute().relative_to(root)) for path in files])

    expected = {runtime.digest([path for path, _ in files]) for files in coverage["groups"]}
    readers, removals = {}, {}
    for receipt in receipts:
        kind = receipt["kind"]
        if kind not in ("reader-ids", "removal-ids"):
            continue
        origin = receipt if kind == "reader-ids" else receipt["origin"]
        value = {k: origin[k] for k in ("files", "input_ids", "id_field", "mode", "range")}
        if kind == "removal-ids":
            value.update({k: receipt[k] for k in ("selected_ids", "duplicate_id_field", "filter_range")})
        target = readers if kind == "reader-ids" else removals
        key = group(origin["files"])
        if key in target and target[key] != value:
            message = "Conflicting completed ID receipts"
            raise ValueError(message)
        target[key] = value
    if set(readers) != expected or set(removals) != expected:
        message = "Incomplete selected reader/removal ID receipt coverage"
        raise ValueError(message)
    registries = {r["registry_sha256"] for r in receipts if r["kind"] == "registry"}
    proofs = []
    for key in sorted(expected):
        reader, removed = readers[key], removals[key]
        if any(removed[k] != v for k, v in reader.items()):
            message = "Reader/removal receipt conflict"
            raise ValueError(message)
        value = dict(removed)
        value["files"] = [str(Path(path).absolute().relative_to(root)) for path in reader["files"]]
        if reader["mode"] == "registry":
            matches = [r for r in receipts if r["kind"] == "lookup" and r["files"] == reader["files"]]
            lookups = {(r["key"], r["registry_sha256"], tuple(r["range"])) for r in matches}
            if len(lookups) != 1 or len(registries) != 1:
                message = "Missing/conflicting actual registry/lookup proof"
                raise ValueError(message)
            _actual_key, registry, assigned_range = next(iter(lookups))
            if not registry or registry not in registries or list(assigned_range) != reader["range"]:
                message = "Lookup registry differs from loaded registry"
                raise ValueError(message)
            # Compare the observed selected mapping, never rewrite opaque registry keys.
            value["registry_selected_range"] = reader["range"]
        elif reader["mode"] != "preexisting" or reader["range"] is not None:
            message = "Unknown ID assignment mode"
            raise ValueError(message)
        proofs.append(value)
    if sum(r["input_ids"]["rows"] for r in readers.values()) != record["metrics"]["num_input_documents"]:
        message = "ID receipt rows differ from measured input documents"
        raise ValueError(message)
    coverage["removal_attestation"] = {
        "groups": len(proofs),
        "registry_evidence": [
            {"raw_key": r["key"], "registry_sha256": r["registry_sha256"]} for r in receipts if r["kind"] == "lookup"
        ],
        "coverage": "actual ordered input/filtered ID sequences and loaded registry/lookups; raw registry keys unchanged",
        "observation_seconds_sum_not_wall_time": sum(r.get("observation_seconds", 0) for r in receipts),
    }
    return runtime.digest({"selection": selection, "groups": proofs})


def build_identity(
    record: dict, selections: list[dict], source: dict, receipts: list[dict] | None = None
) -> tuple[dict, dict]:
    args, params = record["arguments"], record["params"]
    root = str(params.get("input_path", args.get("input_path", "")))
    data_hash, coverage = selection_identity(selections, root) if root else (None, {"limitation": "No input root"})
    roots = {
        key: str(value)
        for key, value in {**args, **params}.items()
        if (key.endswith("_path") or key in ("source", "work")) and isinstance(value, (str, Path))
    }
    receipts = receipts or []
    resolved = params.get("resolved_pipeline", params.get("modifier_recipe"))
    if record["function"] in _WORKFLOW_PIPELINES:
        resolved = workflow_identity(receipts, roots, record["function"])
    recipe = {
        "function": record["function"],
        "semantic_version": 1,
        "arguments": normalize(args, roots),
        "resolved_recipe": normalize(resolved, roots),
    }
    # Remove diagnostic/output-only fields, not workload settings.
    recipe["arguments"].pop("benchmark_results_path", None)
    if not resolved:
        coverage["recipe_limitation"] = "Workflow defaults not fully resolved; semantic recipe identity unknown"
    coverage["semantic_scope"] = (
        "Declared configuration/operation semantics v1, not implementation equivalence; "
        "bump semantic version for changed operation/metric meaning. Source hashes remain provenance."
    )
    models = []
    for path in model_paths(params):
        p = Path(path)
        if not p.is_file() or p.stat().st_size > _MAX_MODEL_BYTES:
            return {"dataset_sha256": data_hash, "recipe_sha256": None, "model_sha256": None}, dict(
                coverage, limitation="Missing or over-1GiB model file"
            )
        before = p.stat()
        models.append(runtime.file_digest(p))
        after = p.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            return {"dataset_sha256": data_hash, "recipe_sha256": None, "model_sha256": None}, dict(
                coverage, limitation="Model changed while hashing"
            )
    if args.get("ids_to_remove_path"):
        try:
            data_hash = removal_identity(record, receipts, data_hash, coverage)
        except (KeyError, TypeError, ValueError) as error:
            data_hash = None
            coverage["limitation"] = f"Removal ID/registry identity unavailable: {error}"
    return {
        "dataset_sha256": data_hash,
        "recipe_sha256": runtime.digest(recipe) if source.get("source_verified") and resolved else None,
        "model_sha256": models,
    }, dict(coverage, recipe=recipe, model_files=model_paths(params))


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


class Capture:
    def __init__(self, output: Path, function: object):
        import nemo_curator

        self.output = output
        self.directory = output / "evidence" / uuid.uuid4().hex
        self.directory.mkdir(parents=True)
        self.records = []
        self.scope = None
        self.started = time.perf_counter()
        self.source = verify_library(
            Path(inspect.getmodule(function).__file__).resolve().parents[2],
            Path(nemo_curator.__file__).resolve().parent,
        )
        self.driver = runtime.observe_process()
        try:
            self.source["installed_distribution_version"] = metadata.version("nemo-curator")
        except metadata.PackageNotFoundError:
            self.source["installed_distribution_version"] = None
        self.preparation_seconds = time.perf_counter() - self.started

    def finish(self, result: dict) -> None:  # noqa: C901, PLR0915
        import ray

        started = time.perf_counter()
        refreshed = verify_library(Path(self.source["benchmark_root"]), Path(self.source["imported_library_root"]))
        if (
            not refreshed["source_verified"]
            or refreshed["source_tree_sha256"] != self.source["source_tree_sha256"]
            or refreshed["benchmark_revision"] != self.source["benchmark_revision"]
            or refreshed["benchmark_source_files"] != self.source["benchmark_source_files"]
        ):
            self.source.update(
                source_verified=False,
                library_revision=None,
                benchmark_revision=None,
                source_changed_during_capture=True,
            )
        primary = next(
            (r for r in reversed(self.records) if r["function"] == "run_removal_benchmark"), self.records[-1]
        )
        scope = primary["scope"]
        workers, selections, receipts = [], [], []
        for path in sorted(self.directory.glob("*.json")):
            value = json.loads(path.read_text())
            if value.get("scope") != scope:
                continue
            kind = path.stem.rsplit("-", 1)[0]
            if kind == "worker":
                workers.append(value)
            elif kind == "selection":
                selections.append(value)
            else:
                receipts.append(dict(value, kind=kind))
        connected = False
        try:
            if not ray.is_initialized() and os.getenv("RAY_ADDRESS"):
                ray.init(address=os.environ["RAY_ADDRESS"], ignore_reinit_error=True)
                connected = True
            after = runtime.observe_process()
        finally:
            if connected:
                ray.shutdown()
        for worker in workers:
            actual = Path(worker["stage_source"])
            try:
                relative = actual.relative_to(self.source["imported_library_root"])
                expected = self.source["source_files"].get("nemo_curator/" + str(relative), {}).get("expected")
            except ValueError:
                try:
                    relative = actual.relative_to(self.source["benchmark_root"])
                    expected = self.source["benchmark_source_files"].get(str(relative))
                except ValueError:
                    expected = None
            worker["source_verified"] = expected is not None and expected == worker["stage_source_sha256"]
        resources = {
            "capture_schema_version": 1,
            "worker_source_verified": bool(workers) and all(w["source_verified"] for w in workers),
            "driver": self.driver,
            "ray_resources": after["ray_resources"],
            "ray_system_config": {"automatic_object_spilling_enabled": after["automatic_object_spilling_enabled"]},
            "workers": workers,
            "sampling": "first completed workload batch per process/stage; not actor census",
        }
        identity, coverage = build_identity(primary, selections, self.source, receipts)
        params = result.get("params", {})
        boundary = params.get("timing_boundary", primary["params"].get("timing_boundary"))
        workflow_capture = primary["function"] in _WORKFLOW_PIPELINES
        entry = {
            "workload_identity": identity,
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
                "version": 3 if workflow_capture else 2,
                "primary_boundary": boundary,
                "evidence_included": (
                    "worker/configuration/selection receipts and bounded actual ID/registry attestation inside workflow wall elapsed; no parallel-time subtraction"
                    if workflow_capture
                    else "worker receipts and partition selection inside pipeline wall elapsed; no parallel-time subtraction"
                ),
                "evidence_excluded": "driver/source/model hashing and finalization outside primary function timer",
            },
        }
        provenance = {k: v for k, v in self.source.items() if k not in {"source_files", "benchmark_source_files"}}
        provenance.update(
            capture_schema_version=1,
            nemo_ci_revision=None,
            image=None,
            image_digest=None,
            software_versions={
                dist.metadata["Name"]: dist.version for dist in metadata.distributions() if dist.metadata["Name"]
            },
        )
        write_json(self.output / "resources.json", resources)
        write_json(self.output / "provenance.json", provenance)
        write_json(self.output / "entry.json", entry)
        write_json(
            self.directory / "identity.json",
            {
                "scope": scope,
                "coverage": coverage,
                "source": self.source,
                "preparation_seconds_excluded": self.preparation_seconds,
                "finalization_seconds_before_final_write_excluded": time.perf_counter() - started,
                "worker_observation_seconds_sum_not_wall_time": sum(
                    w.get("observation_seconds", 0) for w in {(w["hostname"], w["pid"]): w for w in workers}.values()
                ),
                "attestation_observation_seconds_sum_not_wall_time": sum(
                    r.get("observation_seconds", 0) for r in receipts
                ),
                "attestation_cost_scope": "includes hashing/encoding through pre-write timestamp; receipt write and serialization also inside primary timer, not subtracted",
                "limitations": [
                    "selection sizes do not prove full corpus contents",
                    "hashing model after run does not prove bytes immutable throughout execution",
                    "actual sampled stages only; never a whole-cluster inventory",
                    "CI must attest image and NeMo-CI source; never inferred from environment labels",
                ],
            },
        )


def capture_benchmark(function: object) -> object:  # noqa: C901
    signature = inspect.signature(function)

    @functools.wraps(function)
    def wrapped(*args, **kwargs) -> dict:
        global _active  # noqa: PLW0603
        if os.getenv("CURATOR_BENCHMARK_CAPTURE_EVIDENCE") != "1":
            return function(*args, **kwargs)
        owner = _active is None
        if owner:
            directory = os.environ["CURATOR_BENCHMARK_EVIDENCE_DIR"]
            output = Path(directory)
            output.mkdir(parents=True, exist_ok=True)
            for name in ("entry.json", "resources.json", "provenance.json", "evidence-error.json"):
                (output / name).unlink(missing_ok=True)
            try:
                _active = Capture(output, function)
            except Exception as error:
                write_json(output / "evidence-error.json", {"error": f"{type(error).__name__}: {error}"})
                return function(*args, **kwargs)
        capture = _active
        previous = runtime.active_capture
        scope = uuid.uuid4().hex
        runtime.active_capture = {"directory": str(capture.directory), "scope": scope}
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        arguments = dict(bound.arguments)
        arguments.update(arguments.pop("kwargs", {}))
        if function.__name__ in _WORKFLOW_PIPELINES:
            runtime.active_capture["workflow_evidence"] = True
        if function.__name__ == "run_removal_benchmark":
            runtime.active_capture["removal_id_field"] = arguments["id_field"]
        result = None
        try:
            result = function(*args, **kwargs)
            capture.records.append(
                {
                    "scope": scope,
                    "function": function.__name__,
                    "source_sha256": runtime.file_digest(inspect.getmodule(function).__file__),
                    "arguments": json.loads(json.dumps(arguments, default=str)),
                    "params": result.get("params", {}),
                    "metrics": result.get("metrics", {}),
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
                    write_json(capture.output / "evidence-error.json", {"error": f"{type(error).__name__}: {error}"})
                finally:
                    _active = None

    return wrapped
