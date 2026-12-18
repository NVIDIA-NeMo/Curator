# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build an offline, curation-only scenario report from a versioned CI evidence bundle.

Arithmetic and presentation adapted from work-ops build_cc_cross_sku_report.py
and build_nmcur519_progress.py. No collection, launch, or notification side effects.
"""

import argparse
import json
import math
import statistics
from datetime import UTC, datetime, timedelta
from html import escape
from pathlib import Path

ENTRIES = (
    ("modifier_xenna", "Normalize text", "normalization", "cc.normalize-text", "input_text_bytes"),
    ("fasttext_language_xenna", "Language selection", "language", "cc.fasttext-language", "input_text_bytes"),
    ("score_filter_xenna", "Heuristic filtering", "heuristic", "cc.heuristic-filter", "input_text_bytes"),
    (
        "exact_dedup_identification",
        "Exact duplicate identification",
        None,
        "cc.exact-identification",
        "num_input_documents",
    ),
    ("exact_dedup_removal_sample_xenna", "Exact duplicate removal", "exact", "cc.exact-removal", "input_text_bytes"),
    (
        "fuzzy_dedup_identification",
        "Fuzzy duplicate identification",
        None,
        "cc.fuzzy-identification",
        "num_input_documents",
    ),
    ("dedup_removal_xenna", "Fuzzy removal and write", "fuzzy", "cc.fuzzy-removal", "input_text_bytes"),
    ("fasttext_quality_xenna", "Quality filtering", "quality", "cc.fasttext-quality", "input_text_bytes"),
)
PERFORMANCE_REQUIREMENTS = {"throughput_docs_per_sec", "io_percentage"}
MEASUREMENT_FIELDS = ("measurement_contract", "dataset_identity", "comparison_config")
HISTORY_MAXIMUM = 5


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
    for name, label, retention, operation, scale_metric in ENTRIES:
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
                "measurement_contract": {
                    "id": operation,
                    "version": 1,
                },
                "scale_unit": "documents" if scale_metric == "num_input_documents" else "utf8_bytes",
                "input_documents": docs,
                "input_text_bytes": text,
                "output_documents": out_docs,
                "output_text_bytes": out_text,
                "scale_metric": scale_metric,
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
    if not isinstance(campaign.get("id"), str) or not campaign["id"]:
        message = "Campaign needs an id"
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


def observed_budget(resources: object) -> dict | None:
    """Summarize observed budgets for comparison; never certify stage suitability."""
    if not isinstance(resources, dict):
        return None
    driver = resources.get("driver") or {}
    ray = resources.get("ray_resources") or {}
    config = resources.get("ray_system_config") or {}
    if not all(isinstance(v, dict) for v in (driver, ray, config)):
        return None
    affinity = driver.get("affinity")
    if not isinstance(affinity, list) or not affinity or any(type(v) is not int or v < 0 for v in affinity):
        return None
    profile = {
        "driver_cpus": len(set(affinity)),
        "visible_gpus": driver.get("cuda_device_count"),
        "ray_cpus": ray.get("CPU"),
        "ray_gpus": ray.get("GPU", 0),
        "object_store_bytes": ray.get("object_store_memory"),
        "spilling": config.get("automatic_object_spilling_enabled"),
    }
    if not all(positive(profile[k]) for k in ("driver_cpus", "ray_cpus", "object_store_bytes")):
        return None
    if not all(nonnegative(profile[k]) for k in ("visible_gpus", "ray_gpus")) or type(profile["spilling"]) is not bool:
        return None
    return profile


def saved_measurement(entry: dict, params: dict) -> dict:
    metadata = entry["artifacts"].get("entry.json", {})
    if not isinstance(metadata, dict):
        message = "Malformed saved measurement metadata"
        raise TypeError(message)
    saved = {}
    for key in MEASUREMENT_FIELDS:
        values = [source[key] for source in (params, metadata, entry) if key in source]
        if values and any(v != values[0] for v in values[1:]):
            message = f"Conflicting saved {key}"
            raise ValueError(message)
        saved[key] = values[0] if values else None
    return saved


def validate_contract(contract: object, target: dict) -> None:
    required = {"time_taken_s": "seconds", "num_input_documents": "documents"}
    if target["scale_unit"] == "documents":
        required["num_duplicates"] = "document_ids"
    else:
        required.update(
            num_output_documents="documents", input_text_bytes="utf8_bytes", output_text_bytes="utf8_bytes"
        )
    expected = target["measurement_contract"]
    if (
        not isinstance(contract, dict)
        or contract.get("id") != expected["id"]
        or type(contract.get("version")) is not int
        or contract["version"] != expected["version"]
    ):
        message = "Missing or incompatible saved measurement contract; legacy metadata is unknown"
        raise ValueError(message)
    metrics = contract.get("metrics")
    timing = contract.get("timing")
    if (
        not isinstance(metrics, dict)
        or not isinstance(timing, dict)
        or not isinstance(timing.get("boundary"), str)
        or not timing["boundary"].strip()
    ):
        message = "Missing declared metrics or timing boundary"
        raise ValueError(message)
    for name, unit in required.items():
        definition = metrics.get(name)
        if (
            not isinstance(definition, dict)
            or definition.get("unit") != unit
            or not isinstance(definition.get("semantics"), str)
            or not definition["semantics"].strip()
        ):
            message = f"Missing/incompatible declared metric unit or meaning: {name} ({unit})"
            raise ValueError(message)
    for key in ("dataset_keys", "comparison_keys"):
        keys = contract.get(key)
        if (
            not isinstance(keys, list)
            or any(not isinstance(k, str) or not k for k in keys)
            or len(set(keys)) != len(keys)
        ):
            message = f"Invalid declared {key}"
            raise ValueError(message)
    if not contract["dataset_keys"]:
        message = "Missing declared dataset keys"
        raise ValueError(message)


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
        "platform_id": run["platform_id"],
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
    started = utc(run.get("started_at"))
    finished = utc(run.get("finished_at"))
    observed = utc(source["collected_at"])
    if not started <= finished <= observed:
        message = "Invalid measurement/collection timestamp order"
        raise ValueError(message)
    age_limit = source["campaign"]["comparison_policy"]["max_age_seconds"]
    if run["role"] == "current" and age_limit is not None and (observed - finished).total_seconds() > age_limit:
        message = "Stale measurement"
        raise ValueError(message)
    artifacts = entry["artifacts"]
    record["provenance"] = entry.get("provenance", artifacts.get("provenance.json", run.get("provenance")))
    record["resources"] = entry.get("resources", artifacts.get("resources.json", run.get("resources")))
    record["resource_budget"] = observed_budget(record["resources"])
    if "resources" in entry and "resources.json" in artifacts and entry["resources"] != artifacts["resources.json"]:
        record["resource_budget"] = None
        record["warnings"].append("Conflicting resource metadata; comparisons unavailable")
    if record["resource_budget"] is None:
        record["warnings"].append(
            "Observed resource budget unavailable; current estimate retained, comparisons unavailable"
        )
    result = artifacts["results.json"]
    metrics = merged_artifact(entry, result, "metrics.json", "metrics")
    params = merged_artifact(entry, result, "params.json", "params")
    record.update(metrics=metrics, params=params)
    record.update(saved_measurement(entry, params))
    validate_contract(record["measurement_contract"], target)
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


def compatibility(left: dict, right: dict, history: bool = False) -> list[str]:
    if any(r["estimated_seconds"] is None for r in (left, right)):
        return ["Ineligible measurement", *left.get("reasons", []), *right.get("reasons", [])]
    reasons = []
    contracts = [r["measurement_contract"] for r in (left, right)]
    if any(contracts[0][key] != contracts[1][key] for key in ("id", "version")):
        reasons.append("Different measurement contract")
    for key, declared in (("dataset_identity", "dataset_keys"), ("comparison_config", "comparison_keys")):
        for record in (left, right):
            value = record.get(key)
            if (
                not isinstance(value, dict)
                or set(value) != set(record["measurement_contract"][declared])
                or (key == "dataset_identity" and any(not isinstance(v, str) or not v.strip() for v in value.values()))
            ):
                reasons.append(f"Unknown {key}")
                break
        if left.get(key) != right.get(key):
            reasons.append(f"Different {key}")
    if left["resource_budget"] is None or right["resource_budget"] is None:
        reasons.append("Unknown observed resource budget")
    elif left["resource_budget"] != right["resource_budget"]:
        reasons.append("Different observed resource budgets")
    if history:
        reasons.extend(history_compatibility(left, right))
    return reasons


def history_compatibility(left: dict, right: dict) -> list[str]:
    reasons = []
    if left["platform_id"] != right["platform_id"]:
        reasons.append("Different history platform")
    controls = [r.get("platform_controls") for r in (left, right)]
    for key in ("cpu_model", "gpu_model"):
        if any(not isinstance(c, dict) or not known(c.get(key)) for c in controls):
            reasons.append(f"Unknown same-SKU {key}")
        elif controls[0][key] != controls[1][key]:
            reasons.append(f"Different same-SKU {key}")
    if not left.get("campaign_id") or not right.get("campaign_id"):
        reasons.append("Missing scheduled campaign identity")
    elif left["campaign_id"] == right["campaign_id"]:
        reasons.append("Same campaign as current measurement")
    if left.get("campaign_kind") != "nightly" or right.get("campaign_kind") != "nightly":
        reasons.append("Not a scheduled nightly campaign (ad hoc/replay/synthetic excluded)")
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
            candidates.append(
                dict(
                    identity,
                    seconds=sample["estimated_seconds"],
                    measured_seconds=sample["seconds"],
                    measured_input=sample["measured_input"],
                )
            )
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
            "version": "rolling-nightly-v3-measurement-contract",
            "basis": "step estimates at the current scenario target volume",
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
        change = current["estimated_seconds"] / median - 1
        result.update(
            median_seconds=median,
            relative_change=change,
            reason="Nonblocking runtime screen; not statistical significance or causal attribution",
            status="regression" if current["estimated_seconds"] - median > median * threshold else "within_policy",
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
        "complete": all(t["complete"] for t in totals.values()),
    }


def esc(value: object) -> str:
    return escape(str(value), quote=True)


def duration(seconds: float | None) -> str:
    return "Unavailable" if seconds is None else f"{seconds / 3600:,.3f} h ({seconds:,.3f} s)"


def relative(change: float | None) -> str:
    return "Not comparable" if change is None else f"{change:+.1%}"


def estimated_duration(seconds: float | None) -> str:
    return "Unavailable" if seconds is None else f"{seconds / 3600:,.1f} h"


def volume(value: float | None, unit: str) -> str:
    if not nonnegative(value):
        return "Unavailable"
    if unit == "bytes":
        for divisor, label in ((1024**4, "TiB"), (1024**3, "GiB"), (1024**2, "MiB")):
            if value >= divisor:
                return f"{value / divisor:,.2f} {label} UTF-8 text"
        return f"{value:,.0f} UTF-8 bytes"
    return f"{value:,.0f} {unit}"


def volumes(documents: float | None, text_bytes: float | None) -> str:
    return f"<b>{esc(volume(documents, 'documents'))}</b><br><span>{esc(volume(text_bytes, 'bytes'))}</span>"


def evidence_panel(record: dict, label: str, index: int) -> str:
    metrics = record.get("metrics", {})
    measurement_cost = (
        f"<p>Post-run text measurement (excluded from processing runtime): "
        f"{esc(duration(metrics['text_measurement_time_s']))}</p>"
        if nonnegative(metrics.get("text_measurement_time_s"))
        else ""
    )
    history = record["history"]
    return (
        f'<section data-platform="platform-{index}"><h3>{esc(label)} evidence and conversion</h3>'
        f'<p class="formula">{esc(record.get("formula", "No valid current conversion"))}</p>'
        f"<p>Measured processing runtime: {esc(duration(record.get('seconds')))}</p>{measurement_cost}"
        f"<p>History: {esc(history['status'])}; comparable samples: {history['sample_count']}; "
        f"{esc(history.get('reason', ''))}; median estimated step runtime: "
        f"{esc(duration(history.get('median_seconds')))}; "
        f"change: {esc(relative(history.get('relative_change')))}</p>"
        f"<details><summary>Exact measurements, workload, provenance and resources</summary>"
        f"<pre>{esc(json.dumps(record, indent=2, allow_nan=False))}</pre></details></section>"
    )


def stage_rows(row: dict, index: int, platforms: list[str], labels: dict, acquisition: bool = False) -> str:
    rows, panels = [], []
    count = len(platforms)
    target = (
        '<span class="io">IN</span>'
        + (
            "Raw archive volume unavailable"
            if acquisition
            else volumes(row["input_documents"], row["input_text_bytes"])
        )
        + '<div class="output"><span class="io">OUT</span>'
        + volumes(row["output_documents"], row["output_text_bytes"])
        + "</div>"
    )
    comparisons = "; ".join(
        f"{labels.get(c['platform'], c['platform'])} vs {labels.get(c['reference'], c['reference'])}: "
        + ("Not comparable: " + "; ".join(c["reasons"]) if c["reasons"] else relative(c["relative_change"]))
        for c in row.get("comparisons", [])
    )
    for platform_index, platform in enumerate(platforms):
        record = row["platforms"][platform]
        metrics = record.get("metrics", {})
        reasons = "; ".join(record.get("reasons", []) + record.get("warnings", []))
        label = labels.get(platform, platform)
        status = {"eligible": "All checks passed", "performance_warning": "Performance warning"}.get(
            record["status"], "Not measured" if acquisition else "Unavailable measurement"
        )
        history = record["history"]
        annotation = (
            f"Regression: {relative(history['relative_change'])} vs prior estimated step runtime"
            if history["status"] == "regression"
            else (
                "Within history policy"
                if history["status"] == "within_policy"
                else f"History unavailable ({history.get('sample_count', 0)} compatible samples)"
            )
        )
        shared = ""
        if platform_index == 0:
            details = (
                ""
                if acquisition
                else (
                    f'<button class="detail-toggle" aria-expanded="false" aria-controls="detail-{index}">'
                    'Details <span aria-hidden="true">+</span></button>'
                )
            )
            shared = (
                f'<th class="shared-cell" rowspan="{count}" scope="rowgroup"><span class="stage-number">'
                f"{'1a' if acquisition else str(index + 1)}</span><strong>{esc(row['stage'])}</strong>{details}</th>"
                f'<td class="shared-cell mapping" rowspan="{count}"><code>{esc(row["entry"])}</code>'
                f"<small>{esc(comparisons)}</small></td>"
            )
        if acquisition:
            observed = "Unavailable"
        else:
            docs = metrics.get("num_input_documents", metrics.get("num_documents_processed"))
            output = (
                f"<b>{esc(volume(metrics.get('num_duplicates'), 'duplicate IDs'))}</b>"
                if row["scale_metric"] == "num_input_documents"
                else volumes(metrics.get("num_output_documents"), metrics.get("output_text_bytes"))
            )
            observed = (
                '<span class="io">IN</span>'
                + volumes(docs, metrics.get("input_text_bytes"))
                + '<div class="output"><span class="io">OUT</span>'
                + output
                + "</div>"
            )
        factor = f"{record['scale_factor']:,.2f}\u00d7" if record.get("scale_factor") is not None else "Unavailable"
        basis = "documents" if row.get("scale_metric") == "num_input_documents" else "UTF-8 input bytes"
        share = record.get("share")
        share_text = f"{share:.1%}" if share is not None else "Unavailable"
        width = f"{share * 100:.6f}%" if share is not None else "0%"
        estimate = estimated_duration(record["estimated_seconds"])
        runtime = f"{record['seconds']:,.3f} s" if record.get("seconds") is not None else "Unavailable"
        badge = "measured" if record["status"] == "eligible" else "caution"
        placeholder = (
            '<td class="no-platform-placeholder" colspan="6" hidden>No platforms selected</td>'
            if platform_index == 0
            else ""
        )
        rows.append(
            f'<tr class="stage-row platform-{platform_index}" data-platform="platform-{platform_index}">{shared}'
            f'<td class="volumes"><span class="sku-label">{esc(label)}</span>{observed}</td>'
            f'<td class="runtime"><b>{esc(runtime)}</b>'
            f'<span class="tag {badge}">{esc(status)}</span><small>{esc(reasons)}</small></td>'
            f'<td class="volumes target">{target}</td><td class="scaling"><b>{esc(factor)}</b>'
            f"<small>{esc(basis)}</small><small>target input ÷ measured input</small></td>"
            f'<td class="estimate"><strong>{esc(estimate)}</strong>'
            f'<small class="history {"regression" if history["status"] == "regression" else ""}">{esc(annotation)}</small></td>'
            f'<td class="contribution"><b data-curation-share="{esc(share_text)}">{esc(share_text)}</b>'
            f'<div class="bar-track"><span data-curation-width="{width}" style="width:{width}"></span></div></td>'
            f"{placeholder}</tr>"
        )
        if not acquisition:
            panels.append(evidence_panel(record, label, platform_index))
    if panels:
        rows.append(
            f'<tr class="detail-row" id="detail-{index}" hidden><td colspan="8"><div class="detail-grid">'
            + "".join(panels)
            + '</div><details class="panel"><summary>Target volumes and comparison gates</summary><pre>'
            + esc(json.dumps({k: v for k, v in row.items() if k != "platforms"}, indent=2))
            + "</pre></details></td></tr>"
        )
    boundary = ' data-boundary="acquisition" hidden' if acquisition else ""
    return f'<tbody class="stage-group"{boundary}>' + "".join(rows) + "</tbody>"


def render(result: dict) -> str:
    source = result["source"]
    campaign = source["campaign"]
    platforms = campaign["expected_platforms"]
    labels = {
        r["platform_id"]: r.get("platform_label") or r["platform_id"] for r in source["runs"] if r["role"] == "current"
    }
    cards, controls, totals = [], [], []
    for index, platform in enumerate(platforms):
        total = result["totals"][platform]
        label = esc(labels.get(platform, platform))
        estimate = estimated_duration(total["estimated_seconds"]) if total["complete"] else "Incomplete"
        coverage = f"{total['eligible_stages']}/{len(ENTRIES)} eligible measurements"
        warnings = sum(r["platforms"][platform]["status"] == "performance_warning" for r in result["rows"])
        description = f"Pre-extracted text → curated output · {coverage}; {warnings} performance warning(s)"
        cards.append(
            f'<div class="card platform-{index}" data-platform="platform-{index}"><div class="label">{label}</div>'
            f'<div class="big" data-curation-total="{esc(estimate)}">{esc(estimate)}</div>'
            f'<small class="boundary-description" data-curation-description="{esc(description)}">{esc(description)}</small></div>'
        )
        controls.append(f'<button data-toggle-platform="platform-{index}" aria-pressed="true">{label}</button>')
        totals.append(
            f'<tr class="platform-{index}" data-platform="platform-{index}"><th colspan="4" scope="row">{label}</th>'
            f'<td colspan="3"><strong data-curation-total="{esc(estimate)}">{esc(estimate)}</strong>'
            f"<small>{esc(coverage)}; curation partial sum: {esc(duration(total['partial_estimated_seconds']))}</small></td>"
            f'<td><span class="total-share" data-curation-share="{"100%" if total["complete"] else "Unavailable"}">'
            f"{'100%' if total['complete'] else 'Unavailable'}</span></td></tr>"
        )
    acquisition = {
        "entry": "No matching measured entry",
        "stage": "Download and extract",
        "output_documents": result["rows"][0]["input_documents"],
        "output_text_bytes": result["rows"][0]["input_text_bytes"],
        "platforms": {
            p: {
                "status": "unmeasured",
                "estimated_seconds": None,
                "reasons": ["Download/extraction excluded from the eight-stage curation recipe"],
                "history": {"status": "no_current_measurement"},
            }
            for p in platforms
        },
    }
    table = stage_rows(acquisition, -1, platforms, labels, acquisition=True) + "".join(
        stage_rows(row, index, platforms, labels) for index, row in enumerate(result["rows"])
    )
    status = (
        "Complete measurements"
        if result["complete"]
        else "INCOMPLETE measurements — complete totals may be unavailable"
    )
    deltas = "; ".join(
        f"{labels.get(c['platform'], c['platform'])} vs {labels.get(c['reference'], c['reference'])}: {relative(c['relative_change'])}"
        for c in result["comparisons"]
    )
    assets = Path(__file__).parent
    css = (assets / "estimated_workflow.css").read_text()
    javascript = (assets / "estimated_workflow.js").read_text()
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Estimated Common Crawl curation workflow</title><style>{css}</style></head><body><main>
<header><div class="eyebrow">Curator · Workflow performance</div><h1>Preparing a Common Crawl snapshot</h1>
<p class="subtitle">Measured benchmark work → scale conversion → estimated workflow runtime. Separate estimates use the same target recipe.</p>
<p class="muted">{esc(campaign["id"])} · {esc(result["generated_at"])}</p></header>
<div class="chips"><span class="chip primary">{esc(campaign["scenario"]["snapshot"])}</span><span class="chip">Scaling not calibrated</span></div>
<div class="warning"><strong>Scenario estimates, not validated end-to-end performance claims</strong>
<p>Illustrative linear scaling of eight standalone workloads. Target yields are assumptions, not measured retention. Missing data is never zero or replaced with history. Exact-removal fixtures are small and startup/cache sensitive.</p>
<p>{esc(status)}. Artifact collection: {esc(source["collection"]["status"])}</p></div>
<section class="cards" aria-label="Scenario summary">{"".join(cards)}</section>
<section class="report" aria-labelledby="table-title"><div class="toolbar"><div><h2 id="table-title">From benchmark to workflow</h2>
<p id="boundary-note">Sequential materialized stages · pre-extracted / staged text · share of each platform's complete curation total</p></div>
<div class="controls"><div class="segmented" role="group" aria-label="Workflow boundary"><button id="full" aria-pressed="false">Full Workflow</button><button id="curation" aria-pressed="true">Curation Only</button></div>
<div class="segmented" role="group" aria-label="Visible platforms">{"".join(controls)}</div><button class="quiet" id="expand">Expand all details</button></div></div>
<noscript><p class="table-note">Controls require JavaScript. All curation platforms are shown; download/extraction is unmeasured and full-workflow totals are unavailable.</p></noscript>
<p id="no-platforms" class="table-note" role="status" hidden>No platforms selected. Toggle a platform on to show its measurements and estimates.</p>
<div class="table-scroll" role="region" aria-label="Workflow measurements and estimates" tabindex="0"><table>
<colgroup><col class="stage"><col class="mapping"><col class="work"><col class="time"><col class="target"><col class="scale"><col class="estimate"><col class="share"></colgroup>
<thead><tr class="groups"><th rowspan="2" scope="col">CC stage</th><th colspan="3" scope="colgroup">Measured benchmark · observed workload</th><th colspan="4" scope="colgroup" class="target-group">Target workflow · scenario assumptions + extrapolation</th></tr>
<tr class="columns"><th scope="col">Suite entry</th><th scope="col">Input → output</th><th scope="col">Run time</th><th scope="col">Input → output</th><th scope="col">Scale factor</th><th scope="col">Estimated time</th><th scope="col">Share of total</th></tr></thead>
{table}<tfoot>{"".join(totals)}</tfoot></table></div><p class="table-note">Complete curation totals: {esc(deltas)}. Negative change means less estimated elapsed time. Incomplete subtotals are not whole-workflow comparisons.</p></section>
<div class="below"><details class="panel"><summary>How the workflow is composed</summary><p>Sequential materialized stages, not a connected Common Crawl run. Estimate = measured processing time &times; target input &divide; measured input. Identification scales by documents; other stages use UTF-8 payload bytes, not compressed file bytes or tokens. No CPU/GPU count scaling is applied. Identification emits IDs; removal changes the corpus. Download and extraction are unmeasured and excluded from curation totals. Full-workflow totals are unavailable.</p>
<p>Language confidence filtering does not select English. Quality-model policy and workload transfer to a connected CC cascade are unvalidated. Processing timers exclude queueing/bootstrap; exact-removal preparation and identification are excluded from removal timing. Separately reported post-run counting costs are excluded from primary timers.</p></details>
<details class="panel"><summary>Target workload and retention assumptions</summary><p>All downstream volumes and retention yields are illustrative, not measured CC yields. Document and byte retention are independent. Linear scaling does not normalize workload difficulty.</p><pre>{esc(json.dumps(campaign["scenario"], indent=2))}</pre></details>
<details class="panel"><summary>Resource and comparison limits</summary><p>Comparisons use saved operation/version contracts and declared dataset/configuration values, assuming stable paths. Cross-SKU comparisons match observed resource budgets but allow different hardware models; same-SKU history also matches CPU/GPU models. Package, image, cache and storage differences are not exclusion gates. Equal effective counts do not imply equal cost or hardware. No pure-GPU speedup, statistical significance, source/content verification or worker-GPU suitability certification is established.</p><pre>{esc(json.dumps(result["comparisons"], indent=2))}</pre></details>
<details class="panel"><summary>History policy and availability</summary><p>Historical medians use only compatible earlier per-platform cohorts. Null history settings use the agreed defaults: latest five compatible scheduled campaigns within 14 days, minimum three, median estimated step runtime at the current scenario target volume, strictly above 10% increase. This nonblocking screen does not attribute changes to a commit. Missing history never blocks current estimates. Null staleness policy remains undecided.</p></details></div>
<details class="panel"><summary>Exact scenario, policies, sources and collection diagnostics</summary><pre>{esc(json.dumps(source, indent=2, allow_nan=False))}</pre></details>
<script>{javascript}</script></main></body></html>"""  # noqa: S608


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
