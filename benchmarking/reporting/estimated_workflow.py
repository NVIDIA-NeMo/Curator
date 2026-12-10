# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build an offline, curation-only scenario report from a versioned CI evidence bundle.

Arithmetic and presentation adapted from work-ops build_cc_cross_sku_report.py
and build_nmcur519_progress.py. No collection, launch, or notification side effects.
"""

import argparse
import json
import math
import re
import statistics
from datetime import UTC, datetime, timedelta
from html import escape
from pathlib import Path

ENTRIES = (
    ("modifier_xenna", "Normalize text", "normalization"),
    ("fasttext_language_xenna", "Language selection", "language"),
    ("score_filter_xenna", "Heuristic filtering", "heuristic"),
    ("exact_dedup_identification", "Exact duplicate identification", None),
    ("exact_dedup_removal_sample_xenna", "Exact duplicate removal", "exact"),
    ("fuzzy_dedup_identification", "Fuzzy duplicate identification", None),
    ("dedup_removal_xenna", "Fuzzy removal and write", "fuzzy"),
    ("fasttext_quality_xenna", "Quality filtering", "quality"),
)
PERFORMANCE_REQUIREMENTS = {"throughput_docs_per_sec", "io_percentage"}
IDENTITIES = ("workload_identity", "metric_identity", "timer_identity")
SHA = re.compile(r"[0-9a-f]{40}")
HISTORY_MAXIMUM = 5
DIGEST = re.compile(r"sha256:[0-9a-f]{64}")


def positive(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def nonnegative(value: object) -> bool:
    return (value == 0 and type(value) in (int, float)) or positive(value)


def utc(value: object) -> datetime:
    if not isinstance(value, str):
        message = "Expected a UTC timestamp"
        raise TypeError(message)
    stamp = datetime.fromisoformat(value)
    if stamp.utcoffset() != UTC.utcoffset(stamp):
        message = "Expected a UTC timestamp"
        raise ValueError(message)
    return stamp


def known(value: object) -> bool:
    if isinstance(value, dict):
        return bool(value) and all(known(v) for v in value.values())
    if isinstance(value, list):
        return all(known(v) for v in value)
    return value is not None and value not in ("", "null")


def scenario_targets(scenario: dict) -> list[dict]:
    if scenario.get("snapshot") != "CC-MAIN-2024-18":
        message = "Scenario must identify CC-MAIN-2024-18"
        raise ValueError(message)
    for key in ("published_pages", "extracted_documents_per_page", "extracted_utf8_bytes_per_document"):
        if not positive(scenario.get(key)):
            message = f"Invalid scenario {key}"
            raise ValueError(message)
    docs = scenario["published_pages"] * scenario["extracted_documents_per_page"]
    text = docs * scenario["extracted_utf8_bytes_per_document"]
    targets = []
    for name, label, retention in ENTRIES:
        out_docs, out_text = docs, text
        if retention:
            byte_retention = scenario.get(f"{retention}_byte_retention")
            doc_retention = 1 if retention == "normalization" else scenario.get(f"{retention}_document_retention")
            if not all(positive(v) and v <= 1 for v in (doc_retention, byte_retention)):
                message = f"Invalid {retention} retention"
                raise ValueError(message)
            out_docs, out_text = docs * doc_retention, text * byte_retention
        if not all(positive(v) for v in (docs, text, out_docs, out_text)):
            message = "Scenario volumes overflow or underflow"
            raise ValueError(message)
        targets.append(
            {
                "entry": name,
                "stage": label,
                "input_documents": docs,
                "input_text_bytes": text,
                "output_documents": out_docs,
                "output_text_bytes": out_text,
                "scale_metric": "num_input_documents" if retention is None else "input_text_bytes",
            }
        )
        docs, text = out_docs, out_text
    return targets


def validate_bundle(source: dict) -> list[dict]:  # noqa: C901, PLR0912, PLR0915
    # Serialization also rejects NaN/Infinity passed through the Python API.
    json.dumps(source, allow_nan=False)
    if type(source.get("schema_version")) is not int or source["schema_version"] != 1:
        message = "Unsupported schema_version"
        raise ValueError(message)
    campaign = source["campaign"]
    if not campaign.get("id") or not SHA.fullmatch(campaign.get("curator_revision", "")):
        message = "Campaign needs id and full pinned curator_revision"
        raise ValueError(message)
    for key in ("expected_platforms", "expected_entries"):
        values = campaign[key]
        if not isinstance(values, list) or not values or any(not isinstance(v, str) or not v for v in values):
            message = f"Invalid {key}"
            raise ValueError(message)
        if len(values) != len(set(values)):
            message = f"Duplicate {key}"
            raise ValueError(message)
    if set(campaign["expected_entries"]) != {e[0] for e in ENTRIES}:
        message = "expected_entries must contain the eight curation entries"
        raise ValueError(message)
    policy = campaign["comparison_policy"]
    for key in ("max_age_seconds", "history_min_samples", "regression_threshold_fraction"):
        value = policy[key]
        if value is not None and not (
            nonnegative(value) if key == "regression_threshold_fraction" else positive(value)
        ):
            message = f"Invalid comparison policy {key}"
            raise ValueError(message)
    if policy["history_min_samples"] is not None and type(policy["history_min_samples"]) is not int:
        message = "history_min_samples must be an integer or null"
        raise ValueError(message)
    utc(source["collected_at"])
    if source["collection"]["status"] not in ("complete", "incomplete"):
        message = "Invalid collection status"
        raise ValueError(message)
    executions, selected = set(), set()
    for run in source["runs"]:
        identity = (run["run_key"], run["attempt_id"])
        if not all(isinstance(v, str) and v for v in identity) or identity in executions:
            message = "Duplicate or invalid run/attempt identity"
            raise ValueError(message)
        executions.add(identity)
        if run["role"] not in ("current", "history") or run["platform_id"] not in campaign["expected_platforms"]:
            message = "Unexpected run role/platform"
            raise ValueError(message)
        for key in ("campaign_id", "campaign_kind"):
            if run.get(key) is not None and (not isinstance(run[key], str) or not run[key]):
                message = f"Invalid run {key}"
                raise ValueError(message)
        if type(run["terminal"]) is not bool:
            message = "terminal must be boolean"
            raise ValueError(message)
        if run["role"] == "current":
            if run["platform_id"] in selected:
                message = "Multiple current attempts require explicit selection"
                raise ValueError(message)
            selected.add(run["platform_id"])
        names = [entry["name"] for entry in run["entries"]]
        if len(names) != len(set(names)):
            message = "Duplicate entries in a run"
            raise ValueError(message)
    return scenario_targets(campaign["scenario"])


def merged_artifact(entry: dict, result: dict, filename: str, key: str) -> dict:
    embedded = result.get(key)
    separate = entry["artifacts"].get(filename)
    if separate is not None and embedded is not None and separate != embedded:
        message = f"Conflicting {filename}"
        raise ValueError(message)
    value = separate if separate is not None else embedded
    if not isinstance(value, dict):
        message = f"Missing {filename}"
        raise TypeError(message)
    return value


def resource_profile(resources: dict, params: dict) -> dict:
    driver, ray = resources["driver"], resources["ray_resources"]
    affinity = driver["affinity"]
    workers = resources["workers"]
    cpus, gpus, store = ray["CPU"], ray.get("GPU", 0), ray["object_store_memory"]
    spill = resources["ray_system_config"]["automatic_object_spilling_enabled"]
    if (
        not isinstance(affinity, list)
        or not affinity
        or any(type(v) is not int or v < 0 for v in affinity)
        or len(set(affinity)) != len(affinity)
        or not isinstance(workers, list)
        or not workers
        or not positive(cpus)
        or cpus > len(affinity)
        or not nonnegative(gpus)
        or not positive(store)
        or type(driver["cuda_device_count"]) is not int
        or driver["cuda_device_count"] < gpus
        or type(spill) is not bool
    ):
        message = "Invalid effective driver/Ray resources"
        raise ValueError(message)
    if (
        params["ray_num_cpus"] != cpus
        or params["ray_num_gpus"] != gpus
        or params["object_store_size_bytes"] != store
        or params["ray_enable_object_spilling"] is not spill
    ):
        message = "Configured and observed Ray resources disagree"
        raise ValueError(message)
    env = "1" if spill else "0"
    captured = resources.get("capture_schema_version") == 1
    if (
        captured
        and gpus > 0
        and not any(positive(w.get("requested_gpus")) and positive(w.get("cuda_device_count")) for w in workers)
    ):
        message = "No observed actual GPU workload worker"
        raise ValueError(message)
    if captured and resources.get("worker_source_verified") is not True:
        message = "Actual sampled worker source not verified"
        raise ValueError(message)
    if driver["automatic_object_spilling_enabled_env"] != env and not (
        captured and driver["automatic_object_spilling_enabled_env"] is None
    ):
        message = "Driver spilling policy disagrees"
        raise ValueError(message)
    shapes = []
    for worker in workers:
        wa, devices = worker["affinity"], worker["cuda_device_count"]
        if (
            not isinstance(wa, list)
            or not wa
            or any(type(v) is not int for v in wa)
            or len(set(wa)) != len(wa)
            or not set(wa) <= set(affinity)
            or type(devices) is not int
            or devices < 0
            or devices > driver["cuda_device_count"]
            or (gpus == 0 and devices != 0)
            or (
                worker["automatic_object_spilling_enabled_env"] != env
                and not (captured and worker["automatic_object_spilling_enabled_env"] is None)
            )
            or (captured and worker.get("automatic_object_spilling_enabled") is not spill)
            or (
                captured
                and (not nonnegative(worker.get("requested_gpus")) or not nonnegative(worker.get("requested_cpus")))
            )
            or (captured and worker["requested_gpus"] > devices)
        ):
            message = "Invalid effective worker resources"
            raise ValueError(message)
        if captured:
            shapes.append(
                (
                    worker["pipeline"],
                    worker["stage"],
                    worker["stage_class"],
                    len(wa),
                    devices,
                    worker["requested_cpus"],
                    worker["requested_gpus"],
                )
            )
        else:
            shapes.append((len(wa), devices))
    return {
        "driver_cpus": len(affinity),
        "visible_gpus": driver["cuda_device_count"],
        "ray_cpus": cpus,
        "ray_gpus": gpus,
        "object_store_bytes": store,
        "spilling": spill,
        "workers": sorted(set(shapes)) if captured else sorted(shapes),
        "worker_profile_basis": "observed stage shapes; multiplicity is sampling only"
        if captured
        else "legacy worker inventory",
    }


def metric_value(metrics: dict, key: str, alias: str | None = None) -> object:
    value = metrics.get(key, metrics.get(alias) if alias else None)
    if alias and key in metrics and alias in metrics and metrics[key] != metrics[alias]:
        message = f"Conflicting {key}/{alias}"
        raise ValueError(message)
    return value


def evaluate(run: dict, entry: dict | None, target: dict, source: dict) -> dict:
    record = {
        "status": "ineligible",
        "reasons": [],
        "warnings": [],
        "estimated_seconds": None,
        "run_key": run["run_key"],
        "attempt_id": run["attempt_id"],
        "finished_at": run.get("finished_at"),
        "started_at": run.get("started_at"),
        "campaign_id": run.get("campaign_id"),
        "campaign_kind": run.get("campaign_kind"),
        "platform_controls": run.get("platform_controls"),
        "results_uri": run.get("results_uri"),
        "evidence": entry,
    }
    try:
        populate_record(run, entry, target, source, record)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        record["reasons"].append(str(exc))
    return record


def populate_record(run: dict, entry: dict | None, target: dict, source: dict, record: dict) -> None:  # noqa: C901, PLR0912, PLR0915
    if entry is None:
        message = "Missing current entry"
        raise ValueError(message)
    if not run["terminal"] or not known(run.get("terminal_evidence")):
        message = "Run lacks confirmed terminal evidence"
        raise ValueError(message)
    started, finished, observed = (
        utc(run.get("started_at")),
        utc(run.get("finished_at")),
        utc(source["collected_at"]),
    )
    if not started <= finished <= observed:
        message = "Invalid measurement/collection timestamp order"
        raise ValueError(message)
    age_limit = source["campaign"]["comparison_policy"]["max_age_seconds"]
    if run["role"] == "current" and age_limit is not None and (observed - finished).total_seconds() > age_limit:
        message = "Stale measurement"
        raise ValueError(message)
    for key in ("resources", "provenance"):
        artifact = entry["artifacts"].get(f"{key}.json")
        combined = entry.get(key)
        fills_only_missing_provenance = (
            key == "provenance"
            and isinstance(artifact, dict)
            and artifact.get("capture_schema_version") == 1
            and isinstance(combined, dict)
            and all(combined.get(k) == v for k, v in artifact.items() if v is not None)
            and all(
                combined.get(k) is None
                for k, v in artifact.items()
                if v is None and k not in {"nemo_ci_revision", "image", "image_digest"}
            )
            and all(k in artifact or k in {"image_attestation", "image_index_digest"} for k in combined)
        )
        if artifact is not None and key in entry and artifact != combined and not fills_only_missing_provenance:
            message = f"Conflicting {key}.json"
            raise ValueError(message)
    provenance = entry.get("provenance", entry["artifacts"].get("provenance.json", run.get("provenance", {})))
    if not isinstance(provenance, dict):
        message = "Missing provenance"
        raise TypeError(message)
    record["provenance"] = provenance
    for key in ("library_revision", "benchmark_revision", "nemo_ci_revision"):
        if not SHA.fullmatch(provenance.get(key) or ""):
            message = f"Missing/invalid provenance {key}"
            raise ValueError(message)
    if provenance.get("capture_schema_version") == 1 and provenance.get("source_verified") is not True:
        message = "Imported library source not verified"
        raise ValueError(message)
    if not provenance.get("image"):
        message = "Missing image provenance"
        raise ValueError(message)
    if run["role"] == "current" and any(
        provenance[key] != source["campaign"]["curator_revision"] for key in ("library_revision", "benchmark_revision")
    ):
        message = "Current library/benchmark does not match pinned candidate"
        raise ValueError(message)
    artifacts = entry["artifacts"]
    result = artifacts["results.json"]
    metrics = merged_artifact(entry, result, "metrics.json", "metrics")
    params = merged_artifact(entry, result, "params.json", "params")
    record.update(metrics=metrics, params=params)
    failures = result.get("requirements_not_met")
    if not isinstance(failures, dict):
        message = "Missing original requirement outcomes"
        raise TypeError(message)
    if (
        type(result.get("exit_code")) is not int
        or result["exit_code"] != 0
        or result.get("timed_out") is not False
        or metrics.get("is_success") is not True
    ):
        message = "Execution or functional failure/unknown"
        raise ValueError(message)
    if set(failures) - PERFORMANCE_REQUIREMENTS:
        message = "Correctness or unclassified requirement failure"
        raise ValueError(message)
    if result.get("success") is not True and not (result.get("success") is False and failures):
        message = "Unclassified runner failure/unknown"
        raise ValueError(message)
    if failures:
        record["warnings"].append("Original performance requirements unmet: " + ", ".join(sorted(failures)))
    resources = entry.get("resources", artifacts.get("resources.json", run.get("resources")))
    record["resources"] = resources
    record["resource_profile"] = resource_profile(resources, params)
    for key in IDENTITIES:
        record[key] = entry.get(key, run.get(key))
    seconds = metrics.get("time_taken_s")
    docs = metric_value(metrics, "num_input_documents", "num_documents_processed")
    if not positive(seconds) or not positive(docs) or int(docs) != docs:
        message = "Missing/invalid processing time or input document count"
        raise ValueError(message)
    if target["scale_metric"] == "num_input_documents":
        duplicates = metrics.get("num_duplicates")
        if not nonnegative(duplicates) or duplicates > docs or int(duplicates) != duplicates:
            message = "Missing/invalid duplicate ID count"
            raise ValueError(message)
        measured, target_input = docs, target["input_documents"]
    else:
        out_docs, in_bytes, out_bytes = (
            metrics.get(k) for k in ("num_output_documents", "input_text_bytes", "output_text_bytes")
        )
        if (
            not positive(in_bytes)
            or not nonnegative(out_bytes)
            or out_bytes > in_bytes
            or not nonnegative(out_docs)
            or out_docs > docs
            or any(int(v) != v for v in (out_docs, in_bytes, out_bytes))
        ):
            message = "Missing/invalid input/output document or UTF-8 volume"
            raise ValueError(message)
        if target["entry"] == "modifier_xenna" and out_docs != docs:
            message = "Normalization did not preserve documents"
            raise ValueError(message)
        if (
            target["entry"] == "exact_dedup_removal_sample_xenna"
            and metrics.get("output_correctness_verified") is not True
        ):
            message = "Exact fixture output correctness not verified"
            raise ValueError(message)
        measured, target_input = in_bytes, target["input_text_bytes"]
    factor = target_input / measured
    estimate = seconds * factor
    if not positive(estimate) or not positive(factor):
        message = "Scaling overflow/underflow"
        raise ValueError(message)
    record.update(
        status="performance_warning" if failures else "eligible",
        seconds=seconds,
        measured_input=measured,
        target_input=target_input,
        scale_metric=target["scale_metric"],
        scale_factor=factor,
        estimated_seconds=estimate,
        formula=f"{seconds} s * ({target_input} / {measured}) = {estimate} s",
    )


def valid_workload(identity: object) -> bool:
    if not isinstance(identity, dict):
        return False
    models = identity.get("model_sha256")
    hashes = [identity.get("dataset_sha256"), identity.get("recipe_sha256")]
    return isinstance(models, list) and all(
        isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v) for v in [*hashes, *models]
    )


def compatibility(left: dict, right: dict, history: bool = False) -> list[str]:  # noqa: C901, PLR0912
    reasons = []
    if any(r["estimated_seconds"] is None for r in (left, right)):
        return ["Ineligible measurement", *left.get("reasons", []), *right.get("reasons", [])]
    for key in IDENTITIES:
        if (
            not isinstance(left.get(key), dict)
            or not known(left[key])
            or not known(right.get(key))
            or left[key] != right[key]
        ):
            reasons.append(f"Unknown or different {key}")
    if left["resource_profile"] != right["resource_profile"]:
        reasons.append("Different effective resources")
    for record in (left, right):
        if not DIGEST.fullmatch(record["provenance"].get("image_digest") or ""):
            reasons.append("Missing immutable image digest")
    if left["measured_input"] != right["measured_input"]:
        reasons.append("Different measured input volume")
    if not valid_workload(left.get("workload_identity")) or not valid_workload(right.get("workload_identity")):
        reasons.append("Missing dataset/recipe/model digest identity")
    if history:
        for record in (left, right):
            controls = record.get("platform_controls")
            if not isinstance(controls, dict) or not all(
                known(controls.get(key))
                for key in ("cpu_model", "gpu_model", "memory_bytes", "storage", "cache_policy")
            ):
                reasons.append("Unknown same-platform hardware/storage/cache controls")
                break
        if left.get("platform_controls") != right.get("platform_controls"):
            reasons.append("Different same-platform controls")
        versions = []
        for record in (left, right):
            packages = record["provenance"].get("software_versions")
            versions.append(
                {
                    k.lower().replace("_", "-"): v
                    for k, v in packages.items()
                    if k.lower().replace("_", "-") != "nemo-curator"
                }
                if isinstance(packages, dict)
                else None
            )
        if not all(known(v) for v in versions) or versions[0] != versions[1]:
            reasons.append("Unknown or different non-Curator software versions")
        if not left.get("campaign_id") or not right.get("campaign_id"):
            reasons.append("Missing scheduled campaign identity")
        elif left["campaign_id"] == right["campaign_id"]:
            reasons.append("Same campaign as current measurement")
        if left.get("campaign_kind") != "nightly" or right.get("campaign_kind") != "nightly":
            reasons.append("Not an attested scheduled nightly campaign (ad hoc/replay/synthetic excluded)")
        if utc(right["finished_at"]) >= utc(left["started_at"]):
            reasons.append("Historical execution overlaps or is not earlier than current execution")
        if utc(right["finished_at"]) < utc(left["started_at"]) - timedelta(days=14):
            reasons.append("Historical sample outside 14-day lookback")
    return reasons


def historical(current: dict, samples: list[dict], policy: dict) -> dict:
    accepted, rejected = [], []
    candidates = []
    for sample in samples:
        reasons = compatibility(current, sample, history=True)
        identity = {key: sample[key] for key in ("run_key", "attempt_id", "finished_at", "campaign_id")}
        if reasons:
            rejected.append(dict(identity, reasons=reasons))
        else:
            candidates.append(dict(identity, seconds=sample["seconds"]))
    campaigns = set()
    for sample in sorted(
        candidates, key=lambda s: (utc(s["finished_at"]), s["run_key"], s["attempt_id"]), reverse=True
    ):
        reason = None
        if sample["campaign_id"] in campaigns:
            reason = "Newer compatible execution already selected for campaign"
        elif len(accepted) >= HISTORY_MAXIMUM:
            reason = "Outside latest five compatible campaigns"
        if reason:
            rejected.append(dict(sample, reasons=[reason]))
        else:
            accepted.append(sample)
            campaigns.add(sample["campaign_id"])
    minimum = policy["history_min_samples"] if policy["history_min_samples"] is not None else 3
    threshold = policy["regression_threshold_fraction"]
    threshold = threshold if threshold is not None else 0.10
    result = {
        "sample_count": len(accepted),
        "samples": accepted,
        "rejected": rejected,
        "status": "insufficient_comparable_history",
        "reason": f"Need {minimum} compatible prior nightly campaigns; found {len(accepted)}",
        "policy": {
            "version": "rolling-nightly-v1",
            "maximum_samples": HISTORY_MAXIMUM,
            "lookback_days": 14,
            "minimum_samples": minimum,
            "regression_threshold_fraction": threshold,
            "blocking": False,
        },
        "median_seconds": None,
        "relative_change": None,
    }
    if len(accepted) >= minimum:
        median = statistics.median(sample["seconds"] for sample in accepted)
        change = current["seconds"] / median - 1
        result.update(
            median_seconds=median,
            relative_change=change,
            reason="Nonblocking runtime screen; not statistical significance or causal attribution",
            status="regression" if current["seconds"] - median > median * threshold else "within_policy",
        )
    return result


def calculate(source: dict) -> dict:  # noqa: C901
    targets = validate_bundle(source)
    campaign = source["campaign"]
    current = {r["platform_id"]: r for r in source["runs"] if r["role"] == "current"}
    rows = []
    for target in targets:
        row = dict(target, platforms={}, comparisons=[])
        for platform in campaign["expected_platforms"]:
            run = current.get(platform)
            if run is None:
                row["platforms"][platform] = {
                    "status": "missing_platform",
                    "reasons": ["No current platform run"],
                    "estimated_seconds": None,
                    "history": {"sample_count": 0, "status": "no_current_measurement"},
                }
                continue
            entry = next((e for e in run["entries"] if e["name"] == target["entry"]), None)
            record = evaluate(run, entry, target, source)
            samples = []
            for past in source["runs"]:
                if past["role"] == "history" and past["platform_id"] == platform:
                    old = next((e for e in past["entries"] if e["name"] == target["entry"]), None)
                    samples.append(evaluate(past, old, target, source))
            record["history"] = historical(record, samples, campaign["comparison_policy"])
            row["platforms"][platform] = record
        reference = campaign["expected_platforms"][0]
        for platform in campaign["expected_platforms"][1:]:
            left, right = row["platforms"][reference], row["platforms"][platform]
            reasons = compatibility(left, right)
            row["comparisons"].append(
                {
                    "reference": reference,
                    "platform": platform,
                    "reasons": reasons,
                    "relative_change": None if reasons else right["estimated_seconds"] / left["estimated_seconds"] - 1,
                }
            )
        rows.append(row)
    totals = {}
    for platform in campaign["expected_platforms"]:
        records = [r["platforms"][platform] for r in rows]
        valid = [r["estimated_seconds"] for r in records if r["estimated_seconds"] is not None]
        complete = len(valid) == len(rows)
        total = math.fsum(valid)
        if not math.isfinite(total):
            message = "Total overflow"
            raise ValueError(message)
        totals[platform] = {
            "complete": complete,
            "eligible_stages": len(valid),
            "estimated_seconds": total if complete else None,
            "partial_estimated_seconds": total if valid else None,
        }
        for record in records:
            record["share"] = (
                record["estimated_seconds"] / total if complete and record["estimated_seconds"] is not None else None
            )
    comparisons = []
    for index, platform in enumerate(campaign["expected_platforms"][1:]):
        stage_comparisons = [r["comparisons"][index] for r in rows]
        ref = campaign["expected_platforms"][0]
        comparable = all(c["relative_change"] is not None for c in stage_comparisons)
        comparisons.append(
            {
                "reference": ref,
                "platform": platform,
                "comparable": comparable,
                "relative_change": totals[platform]["estimated_seconds"] / totals[ref]["estimated_seconds"] - 1
                if comparable
                else None,
            }
        )
    return {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "source": source,
        "rows": rows,
        "totals": totals,
        "comparisons": comparisons,
        "complete": source["collection"]["status"] == "complete" and all(t["complete"] for t in totals.values()),
    }


def esc(value: object) -> str:
    return escape(str(value), quote=True)


def duration(seconds: float | None) -> str:
    return "Unavailable" if seconds is None else f"{seconds / 3600:,.3f} h ({seconds:,.3f} s)"


def relative(change: float | None) -> str:
    return "Not comparable" if change is None else f"{change:+.1%}"


def render(result: dict) -> str:
    source = result["source"]
    campaign = source["campaign"]
    platforms = campaign["expected_platforms"]
    labels = {
        r["platform_id"]: r.get("platform_label") or r["platform_id"] for r in source["runs"] if r["role"] == "current"
    }
    headers = "".join(f"<th>{esc(labels.get(p, p))}</th>" for p in platforms)
    table, panels = [], []
    for index, row in enumerate(result["rows"]):
        cells, evidence = [], []
        for platform, record in row["platforms"].items():
            share = f"; {record['share']:.1%} of total" if record["share"] is not None else ""
            reasons = "; ".join(record.get("reasons", []) + record.get("warnings", []))
            cells.append(
                f"<td>{esc(duration(record['estimated_seconds']))}<small>{esc(record['status'] + share)} {esc(reasons)}</small></td>"
            )
            metrics = record.get("metrics", {})
            volumes = {
                key: metrics.get(key)
                for key in (
                    "num_input_documents",
                    "num_documents_processed",
                    "num_output_documents",
                    "input_text_bytes",
                    "output_text_bytes",
                )
            }
            evidence.append(
                f"<h3>{esc(labels.get(platform, platform))}</h3><p>{esc(record.get('formula', 'No valid current conversion'))}</p>"
                f"<p>Measured processing runtime: {esc(duration(record.get('seconds')))}</p>"
                f"<pre>{esc(json.dumps(volumes, indent=2))}</pre>"
                f"<p>History: {esc(record['history']['status'])}; comparable samples: {record['history']['sample_count']}; "
                f"{esc(record['history'].get('reason', ''))}; "
                f"median runtime: {esc(duration(record['history'].get('median_seconds')))}; "
                f"change: {esc(relative(record['history'].get('relative_change')))}</p>"
                f"<pre>{esc(json.dumps(record, indent=2, allow_nan=False))}</pre>"
            )
        deltas = "; ".join(
            f"{c['platform']} vs {c['reference']}: {relative(c['relative_change'])}" for c in row["comparisons"]
        )
        table.append(
            f"<tr><th><a href='#stage-{index}'>{esc(row['stage'])}</a></th>{''.join(cells)}<td>{esc(deltas)}</td></tr>"
        )
        panels.append(
            f"<details id='stage-{index}'><summary>{esc(row['stage'])}: calculations and evidence</summary>"
            f"<p>Target volumes and scale metric:</p><pre>{esc(json.dumps({k: v for k, v in row.items() if k not in ('platforms', 'comparisons')}, indent=2))}</pre>"
            + "".join(evidence)
            + f"<h3>Comparison gates</h3><pre>{esc(json.dumps(row['comparisons'], indent=2))}</pre></details>"
        )
    total_cells = "".join(
        f"<td>{esc(duration(result['totals'][p]['estimated_seconds']))}<small>{result['totals'][p]['eligible_stages']}/{len(ENTRIES)} eligible stages; partial sum: {esc(duration(result['totals'][p]['partial_estimated_seconds']))}</small></td>"
        for p in platforms
    )
    deltas = "; ".join(
        f"{c['platform']} vs {c['reference']}: {relative(c['relative_change'])}" for c in result["comparisons"]
    )
    status = "Complete evidence" if result["complete"] else "INCOMPLETE evidence — complete totals may be unavailable"
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Estimated Common Crawl curation workflow</title><style>
body{{font:16px/1.5 system-ui;color:#22303b;background:#f4f6f7;margin:2rem auto;padding:0 1rem;max-width:1200px}}table{{border-collapse:collapse;width:100%;background:white}}th,td{{padding:1rem;text-align:left;border-bottom:1px solid #ccd}}small{{display:block}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;max-height:40rem;overflow:auto}}.scroll{{overflow:auto}}.scope{{background:#fff2ce;padding:1rem}}details{{margin:1rem 0}}summary{{cursor:pointer;font-weight:bold}}
</style></head><body><h1>Estimated Common Crawl curation workflow</h1>
<p>{esc(campaign["id"])} · {esc(result["generated_at"])}</p><h2>{esc(status)}</h2>
<p class="scope">Illustrative, unvalidated linear scaling of standalone benchmarks to CC-MAIN-2024-18. Curation only: download and extraction excluded. This is not an end-to-end CC measurement or calibrated planning prediction. Target yields are assumptions, not measured retention. Missing data is never zero or replaced with history.</p>
<div class="scroll"><table><thead><tr><th>Stage</th>{headers}<th>Relative elapsed change</th></tr></thead><tbody>{"".join(table)}</tbody><tfoot><tr><th>Curation total</th>{total_cells}<td>{esc(deltas)}</td></tr></tfoot></table></div>
<p>Changes are (platform - reference) / reference; negative means less estimated elapsed time. Comparisons describe whole CPU, memory, GPU and I/O platforms; no pure-GPU speedup or statistical significance is established. Exact-removal fixtures are small and startup/cache sensitive. Language confidence filtering does not select English. Quality-model policy and workload transfer to a connected CC cascade are unvalidated. Processing timers exclude queueing/bootstrap; exact-removal preparation and identification are excluded from removal timing. Identification scales by documents; other stages use UTF-8 payload bytes, not compressed file bytes or tokens.</p>
<p>Historical medians use only compatible earlier per-platform cohorts; original performance warnings remain visible. Null history settings use the approved defaults: latest five compatible scheduled campaigns within 14 days, minimum three, median runtime, strictly above 10% increase. This nonblocking screen does not attribute changes to a commit. Missing history never blocks current estimates. Null staleness policy remains undecided. Reservation, architecture, dependency, cache and storage differences remain in provenance; equal effective counts do not imply equal cost or hardware.</p>
{"".join(panels)}<details><summary>Exact scenario, policies, sources and collection diagnostics</summary><pre>{esc(json.dumps(source, indent=2, allow_nan=False))}</pre></details>
</body></html>"""  # noqa: S608


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.input.read_text())
    result = calculate(source)
    html = render(result)
    analysis = json.dumps(result, indent=2, allow_nan=False) + "\n"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "analysis.json").write_text(analysis)
    (args.output_dir / "report.html").write_text(html)


if __name__ == "__main__":
    main()
