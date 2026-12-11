# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Collect staged local benchmark artifacts and render an estimated workflow report.

Adapted from NeMo-CI's file-only collector. Run selection, transport, scheduler
observations, execution pins and publishing remain the caller's responsibility.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ARTIFACTS = {"results.json", "params.json", "metrics.json", "resources.json", "provenance.json"}
ENTRY_FIELDS = {
    "resources",
    "provenance",
    "workload_identity",
    "metric_identity",
    "timer_identity",
    "log_uri",
    "measurement_contract",
    "dataset_identity",
    "comparison_config",
}


def read_json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    # Also rejects overflow such as 1e999, not just literal NaN/Infinity.
    json.dumps(data, allow_nan=False)
    return data


def unique_strings(values: list, label: str) -> set[str]:
    if not isinstance(values, list) or not values or any(not isinstance(v, str) or not v for v in values):
        message = f"{label} must be a nonempty string list"
        raise ValueError(message)
    if len(set(values)) != len(values):
        message = f"Duplicate {label}"
        raise ValueError(message)
    return set(values)


def collect(manifest_path: Path) -> dict:  # noqa: C901, PLR0912, PLR0915
    manifest = read_json(manifest_path)
    if manifest["schema_version"] != 1:
        message = "Unsupported staging manifest schema_version"
        raise ValueError(message)
    campaign = manifest["campaign"]
    platforms = unique_strings(campaign["expected_platforms"], "platforms")
    expected = unique_strings(campaign["expected_entries"], "entries")
    if not campaign.get("scenario") or not isinstance(campaign.get("comparison_policy"), dict):
        message = "Explicit scenario and comparison_policy are required"
        raise ValueError(message)
    diagnostics = list(manifest.get("diagnostics", []))
    runs = []
    identities = set()
    current = set()
    incomplete_current = False
    for binding in manifest["runs"]:
        if binding.get("ci_provenance"):
            message = "Stage CI-completed provenance as an artifact before collection"
            raise ValueError(message)
        metadata_path = manifest_path.parent / binding["metadata_path"]
        if not metadata_path.is_file():
            diagnostics.append(f"Missing run metadata: {binding['metadata_path']}")
            continue
        run = read_json(metadata_path)
        run_diagnostics_start = len(diagnostics)
        identity = (run["run_key"], run["attempt_id"])
        if identity in identities:
            message = "Duplicate run_key/attempt_id"
            raise ValueError(message)
        identities.add(identity)
        if run["platform_id"] not in platforms or run["role"] not in {"current", "history"}:
            message = "Unexpected platform or run role"
            raise ValueError(message)
        if run["role"] == "current":
            if run["platform_id"] in current:
                message = "Select exactly one current attempt per platform"
                raise ValueError(message)
            current.add(run["platform_id"])
            if run.get("terminal") is not True or not run.get("terminal_evidence"):
                diagnostics.append(f"Current run not confirmed terminal: {run['run_key']}")
        run["entries"] = []
        if set(binding["entries"]) - expected:
            message = "Unexpected entry in selected run"
            raise ValueError(message)
        for name in sorted(expected):
            entry = {"name": name, "artifacts": {}, "sources": {}}
            for filename, relative_path in binding.get("retained_evidence", {}).get(name, {}).items():
                path = manifest_path.parent / relative_path
                read_json(path)
                entry["sources"][filename] = {
                    "path": relative_path,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            entry_path = binding.get("entry_metadata", {}).get(name)
            if entry_path:
                path = manifest_path.parent / entry_path
                if path.is_file():
                    raw = path.read_bytes()
                    metadata = json.loads(raw)
                    json.dumps(metadata, allow_nan=False)
                    if set(metadata) - ENTRY_FIELDS:
                        message = "Unexpected entry metadata field"
                        raise ValueError(message)
                    entry.update(metadata)
                    entry["sources"]["entry.json"] = {
                        "path": entry_path,
                        "sha256": hashlib.sha256(raw).hexdigest(),
                    }
                else:
                    diagnostics.append(f"Missing entry metadata: {run['run_key']}/{name}")
            sources = binding["entries"].get(name, {})
            if set(sources) - ARTIFACTS:
                message = "Only compact allowlisted JSON artifacts may be embedded"
                raise ValueError(message)
            for filename, relative_path in sources.items():
                path = manifest_path.parent / relative_path
                if path.is_file():
                    raw = path.read_bytes()
                    parsed = json.loads(raw)
                    json.dumps(parsed, allow_nan=False)
                    if not isinstance(parsed, dict):
                        message = f"Expected JSON object: {relative_path}"
                        raise ValueError(message)
                    entry["artifacts"][filename] = parsed
                    entry["sources"][filename] = {
                        "path": relative_path,
                        "sha256": hashlib.sha256(raw).hexdigest(),
                    }
                else:
                    diagnostics.append(f"Missing artifact: {run['run_key']}/{name}/{filename}")
            result = entry["artifacts"].get("results.json", {})
            if not result:
                diagnostics.append(f"Unavailable results.json: {run['run_key']}/{name}")
            for field in ("params", "metrics"):
                if f"{field}.json" not in entry["artifacts"] and not isinstance(result.get(field), dict):
                    diagnostics.append(f"Unavailable {field}: {run['run_key']}/{name}")
            run["entries"].append(entry)
        if run["role"] == "current" and len(diagnostics) > run_diagnostics_start:
            incomplete_current = True
        runs.append(run)
    for platform in sorted(platforms - current):
        diagnostics.append(f"Missing current platform: {platform}")
    return {
        "schema_version": 1,
        "campaign": campaign,
        "collected_at": datetime.now(UTC).isoformat(),
        "collection": {
            "status": "incomplete" if incomplete_current or platforms - current else "complete",
            "diagnostics": diagnostics,
        },
        "runs": runs,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--collect-only", action="store_true")
    parser.add_argument("--wait-seconds", type=int, default=0)
    parser.add_argument("--poll-seconds", type=int, default=30)
    args = parser.parse_args(argv)
    if args.wait_seconds < 0 or args.poll_seconds < 1:
        parser.error("Use nonnegative wait and positive poll seconds")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    input_path = output / "input.json"
    if any((output / name).exists() for name in ("input.json", "report.html", "analysis.json")):
        parser.error("Use a new artifact directory; prior evidence must not be overwritten")
    started = time.monotonic()
    deadline = started + args.wait_seconds
    while True:
        bundle = collect(args.manifest.resolve())
        if bundle["collection"]["status"] == "complete" or time.monotonic() >= deadline:
            break
        time.sleep(min(args.poll_seconds, max(0, deadline - time.monotonic())))
    bundle["collection"].update(wait_limit_seconds=args.wait_seconds, waited_seconds=time.monotonic() - started)
    input_path.write_text(json.dumps(bundle, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if not args.collect_only:
        subprocess.run(  # noqa: S603
            [
                sys.executable,
                str(Path(__file__).with_name("estimated_workflow.py")),
                "--input",
                str(input_path),
                "--output-dir",
                str(output),
            ],
            check=True,
        )
    print(f"{bundle['collection']['status']}: {input_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
