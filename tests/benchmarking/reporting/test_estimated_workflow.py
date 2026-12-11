# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline reporting tests; all measurements in example-input.json are synthetic."""

import copy
import json
import math
import subprocess
import sys
import tempfile
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from benchmarking.reporting.estimated_workflow import calculate, render, resource_profile

ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = ROOT / "benchmarking/reporting/example-input.json"


@pytest.fixture(scope="session")
def shared_ray_cluster() -> None:
    """Offline reporting must not start the repository's shared Ray cluster."""


def fixture() -> dict:
    return json.loads(EXAMPLE.read_text())


def history_fixture() -> dict:
    source = fixture()
    # Synthetic scheduled campaigns exercise selection, not real nightly history.
    source["runs"][0].update(
        campaign_id="unit-current",
        campaign_kind="nightly",
        platform_controls={
            "cpu_model": "unit-cpu",
            "gpu_model": "unit-gpu",
            "memory_bytes": 1024,
            "storage": "unit-storage",
            "cache_policy": "unit-cold",
        },
    )
    return source


def add_history(source: dict, days: int, seconds: float = 100) -> dict:
    past = copy.deepcopy(source["runs"][0])
    start = datetime(2026, 12, 10, 18, tzinfo=UTC) - timedelta(days=days)
    past.update(
        role="history",
        run_key=f"unit-{days}",
        campaign_id=f"unit-{days}",
        started_at=start.isoformat(),
        finished_at=(start + timedelta(minutes=30)).isoformat(),
    )
    for entry in past["entries"]:
        entry["artifacts"]["results.json"]["metrics"]["time_taken_s"] = seconds
    source["runs"].append(past)
    return past


def result_at(source: dict, platform: int = 0, entry: int = 0) -> dict:
    return source["runs"][platform]["entries"][entry]["artifacts"]["results.json"]


class TestEstimatedWorkflow:
    def test_independent_decimal_arithmetic_and_volume_chain(self):
        source = fixture()
        result = calculate(source)
        assert result["complete"]
        docs, text = (Decimal(2430000000), Decimal(12150000000000))
        total = Decimal(0)
        for row, doc_yield, byte_yield in zip(
            result["rows"],
            [1, ".5", ".8", 1, ".9", 1, ".85", ".7"],
            [".9", ".5", ".75", 1, ".9", 1, ".85", ".7"],
            strict=True,
        ):
            assert math.isclose(row["input_documents"] / float(docs), 1, rel_tol=1e-12)
            assert math.isclose(row["input_text_bytes"] / float(text), 1, rel_tol=1e-12)
            target, measured = (docs, 1000) if row["scale_metric"] == "num_input_documents" else (text, 5000000)
            expected = Decimal(100) * target / measured
            assert math.isclose(row["platforms"]["platform-a"]["estimated_seconds"], float(expected), rel_tol=1e-12)
            assert row["comparisons"][0]["relative_change"] == -0.5
            total += expected
            docs *= Decimal(str(doc_yield))
            text *= Decimal(str(byte_yield))
            assert math.isclose(row["output_documents"] / float(docs), 1, rel_tol=1e-12)
            assert math.isclose(row["output_text_bytes"] / float(text), 1, rel_tol=1e-12)
        assert math.isclose(result["totals"]["platform-a"]["estimated_seconds"], float(total), rel_tol=1e-12)
        assert math.isclose(sum(r["platforms"]["platform-a"]["share"] for r in result["rows"]), 1, rel_tol=1e-12)
        assert result["comparisons"][0]["relative_change"] == -0.5

    def test_invalid_metrics_never_become_zero_or_partial_total(self):
        for key in (
            "time_taken_s",
            "num_input_documents",
            "input_text_bytes",
            "output_text_bytes",
            "num_output_documents",
        ):
            for bad in (None, -1, True, "null"):
                source = fixture()
                result_at(source)["metrics"][key] = bad
                r = calculate(source)
                assert r["totals"]["platform-a"]["estimated_seconds"] is None
                assert r["totals"]["platform-a"]["eligible_stages"] == 7
                assert r["comparisons"][0]["relative_change"] is None
                assert r["totals"]["platform-b"]["estimated_seconds"] is not None
        for key in ("time_taken_s", "num_input_documents", "input_text_bytes"):
            source = fixture()
            result_at(source)["metrics"][key] = 0
            assert not calculate(source)["totals"]["platform-a"]["complete"]
        for value in (float("inf"), float("nan"), -float("inf")):
            source = fixture()
            result_at(source)["metrics"]["time_taken_s"] = value
            with pytest.raises(ValueError, match=r".+"):
                calculate(source)

    def test_missing_platform_entry_and_unconfirmed_terminal(self):
        source = fixture()
        source["runs"].pop()
        result = calculate(source)
        assert not result["complete"]
        assert result["totals"]["platform-b"]["partial_estimated_seconds"] is None
        assert result["rows"][0]["platforms"]["platform-b"]["history"]["sample_count"] == 0
        assert "INCOMPLETE" in render(result)
        source = fixture()
        source["runs"][0]["entries"].pop()
        assert calculate(source)["totals"]["platform-a"]["estimated_seconds"] is None
        for key, value in [("terminal", False), ("terminal_evidence", None)]:
            source = fixture()
            source["runs"][0][key] = value
            assert calculate(source)["totals"]["platform-a"]["eligible_stages"] == 0

    def test_performance_vs_correctness_and_unclassified_failures(self):
        source = fixture()
        entry = result_at(source)
        entry["requirements_not_met"] = {"throughput_docs_per_sec": "below unchanged floor"}
        entry["success"] = False
        result = calculate(source)
        assert result["complete"]
        assert result["rows"][0]["platforms"]["platform-a"]["status"] == "performance_warning"
        assert "below unchanged floor" in render(result)
        for failures in ({"output_correctness_verified": "wrong output"}, {}):
            entry["requirements_not_met"] = failures
            assert not calculate(source)["totals"]["platform-a"]["complete"]
        for key, value in [("exit_code", 1), ("timed_out", True)]:
            source = fixture()
            result_at(source)[key] = value
            assert not calculate(source)["totals"]["platform-a"]["complete"]
        source = fixture()
        result_at(source)["metrics"]["is_success"] = False
        assert not calculate(source)["totals"]["platform-a"]["complete"]
        source = fixture()
        result_at(source, entry=4)["metrics"]["output_correctness_verified"] = False
        assert not calculate(source)["totals"]["platform-a"]["complete"]

    def test_unknown_and_incompatible_identities_suppress_ratios_only(self):
        for key in ("workload_identity", "metric_identity", "timer_identity"):
            for value in (None, {}, {"unknown": None}, {"different": "recipe"}):
                source = fixture()
                source["runs"][1]["entries"][0][key] = value
                result = calculate(source)
                assert result["totals"]["platform-b"]["complete"]
                assert result["rows"][0]["comparisons"][0]["relative_change"] is None
                assert result["comparisons"][0]["relative_change"] is None
        source = fixture()
        source["runs"][0]["provenance"]["benchmark_revision"] = "d" * 40
        assert calculate(source)["totals"]["platform-a"]["eligible_stages"] == 8
        source = fixture()
        del source["runs"][0]["provenance"]["image_digest"]
        assert calculate(source)["totals"]["platform-a"]["complete"]
        assert calculate(source)["comparisons"][0]["comparable"]

    def test_resources_are_observed_and_not_fixed_counts(self):
        source = fixture()
        assert calculate(source)["comparisons"][0]["comparable"]
        source["runs"][1]["resources"]["driver"]["affinity"].append(8)
        result = calculate(source)
        assert result["totals"]["platform-b"]["complete"]
        assert not result["comparisons"][0]["comparable"]
        for mutation in ("spilling", "worker_gpu", "worker_affinity", "configured_cpu"):
            source = fixture()
            resource = source["runs"][0]["resources"]
            if mutation == "spilling":
                resource["ray_system_config"]["automatic_object_spilling_enabled"] = True
            elif mutation == "worker_gpu":
                resource["workers"][0]["cuda_device_count"] = 1
            elif mutation == "worker_affinity":
                resource["workers"][0]["affinity"] = [999]
            else:
                result_at(source)["params"]["ray_num_cpus"] = 3
            assert not calculate(source)["totals"]["platform-a"]["complete"]

    def test_history_cohorts_dates_and_explicit_thresholds(self):
        source = history_fixture()
        past = copy.deepcopy(source["runs"][0])
        past.update(
            role="history",
            run_key="synthetic/history",
            campaign_id="unit-past",
            started_at="2026-12-09T18:00:00Z",
            finished_at="2026-12-09T19:00:00Z",
        )
        for e in past["entries"]:
            e["artifacts"]["results.json"]["metrics"]["time_taken_s"] = 80
        source["runs"].append(past)
        policy = source["campaign"]["comparison_policy"]
        record = calculate(source)["rows"][0]["platforms"]["platform-a"]["history"]
        assert record["sample_count"] == 1
        assert record["status"] == "insufficient_comparable_history"
        policy["history_min_samples"] = 2
        assert (
            calculate(source)["rows"][0]["platforms"]["platform-a"]["history"]["status"]
            == "insufficient_comparable_history"
        )
        policy["history_min_samples"] = 1
        record = calculate(source)["rows"][0]["platforms"]["platform-a"]["history"]
        assert record["status"] == "regression"
        assert record["relative_change"] == 0.25
        policy["regression_threshold_fraction"] = 0.2
        assert calculate(source)["rows"][0]["platforms"]["platform-a"]["history"]["status"] == "regression"
        assert record["samples"][0]["finished_at"] == "2026-12-09T19:00:00Z"
        past["provenance"]["image_digest"] = "sha256:" + "f" * 64
        record = calculate(source)["rows"][0]["platforms"]["platform-a"]["history"]
        assert record["sample_count"] == 1
        assert not record["rejected"]

    def test_staleness_is_policy_not_implicit_history_substitution(self):
        source = fixture()
        source["campaign"]["comparison_policy"]["max_age_seconds"] = 1800
        result = calculate(source)
        assert result["totals"]["platform-a"]["eligible_stages"] == 0
        assert "Stale" in render(result)

    def test_invalid_schema_scenario_and_duplicate_selection(self):
        for mutation in ("version", "retention", "platforms", "entries", "run", "current", "policy"):
            source = fixture()
            if mutation == "version":
                source["schema_version"] = 2
            elif mutation == "retention":
                source["campaign"]["scenario"]["language_byte_retention"] = 1.2
            elif mutation == "platforms":
                source["campaign"]["expected_platforms"].append("platform-a")
            elif mutation == "entries":
                source["runs"][0]["entries"].append(copy.deepcopy(source["runs"][0]["entries"][0]))
            elif mutation in ("run", "current"):
                run = copy.deepcopy(source["runs"][0])
                if mutation == "current":
                    run["attempt_id"] = "2"
                source["runs"].append(run)
            else:
                source["campaign"]["comparison_policy"]["history_min_samples"] = True
            with pytest.raises(ValueError, match=r".+"):
                calculate(source)

    def test_conflicting_artifacts_and_doc_aliases_fail_closed(self):
        source = fixture()
        e = source["runs"][0]["entries"][0]
        e["artifacts"]["metrics.json"] = dict(e["artifacts"]["results.json"]["metrics"], time_taken_s=2)
        assert not calculate(source)["totals"]["platform-a"]["complete"]
        source = fixture()
        result_at(source)["metrics"]["num_documents_processed"] = 999
        assert not calculate(source)["totals"]["platform-a"]["complete"]

    def test_real_cli_outputs_and_html_escape(self):
        source = fixture()
        source["runs"][0]["platform_label"] = '<script>alert("label")</script>'
        source["campaign"]["scenario"]["assumption_basis"] = "</pre><img src=x onerror=alert(1)>"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "input.json").write_text(json.dumps(source))
            subprocess.run(  # noqa: S603
                [
                    sys.executable,
                    str(ROOT / "benchmarking/reporting/estimated_workflow.py"),
                    "--input",
                    str(path / "input.json"),
                    "--output-dir",
                    str(path / "out"),
                ],
                check=True,
            )
            analysis = json.loads((path / "out/analysis.json").read_text())
            html = (path / "out/report.html").read_text()
            assert analysis["complete"]
            assert "<script>" not in html
            assert "<img" not in html
            assert "&lt;script&gt;" in html
            assert "SYNTHETIC-EXAMPLE-NOT-A-NIGHTLY" in html
            assert "100 s" in html
            assert "insufficient_comparable_history" in html

    def test_zero_filter_output_is_valid_but_expansion_is_not(self):
        source = fixture()
        metrics = result_at(source, entry=1)["metrics"]
        metrics.update(num_output_documents=0, output_text_bytes=0)
        assert calculate(source)["totals"]["platform-a"]["complete"]
        metrics["num_output_documents"] = 1001
        assert not calculate(source)["totals"]["platform-a"]["complete"]

    def test_workload_paths_required_but_measured_volumes_can_differ(self):
        source = fixture()
        for run in source["runs"]:
            run["entries"][0]["workload_identity"] = {"entry": "same-name"}
        result = calculate(source)
        assert result["totals"]["platform-a"]["complete"]
        assert not result["comparisons"][0]["comparable"]
        source = fixture()
        result_at(source, platform=1)["metrics"]["input_text_bytes"] += 1
        assert calculate(source)["comparisons"][0]["comparable"]

    def test_history_cannot_supply_missing_current_and_resource_conflicts(self):
        source = fixture()
        past = copy.deepcopy(source["runs"][0])
        past.update(
            role="history",
            run_key="synthetic/history",
            campaign_id="unit-past",
            started_at="2026-12-09T18:00:00Z",
            finished_at="2026-12-09T19:00:00Z",
        )
        source["runs"].append(past)
        source["runs"][0]["entries"].pop(0)
        source["campaign"]["comparison_policy"]["history_min_samples"] = 1
        result = calculate(source)
        record = result["rows"][0]["platforms"]["platform-a"]
        assert record["estimated_seconds"] is None
        assert record["history"]["sample_count"] == 0
        source = fixture()
        entry = source["runs"][0]["entries"][0]
        entry["resources"] = source["runs"][0]["resources"]
        entry["artifacts"]["resources.json"] = {"different": True}
        assert not calculate(source)["totals"]["platform-a"]["complete"]

    def test_current_staleness_window_does_not_discard_older_history(self):
        source = history_fixture()
        source["campaign"]["comparison_policy"].update(max_age_seconds=3600, history_min_samples=1)
        past = copy.deepcopy(source["runs"][0])
        past.update(
            role="history",
            run_key="synthetic/history",
            campaign_id="unit-past",
            started_at="2026-12-09T18:00:00Z",
            finished_at="2026-12-09T19:00:00Z",
        )
        source["runs"].append(past)
        record = calculate(source)["rows"][0]["platforms"]["platform-a"]
        assert record["history"]["sample_count"] == 1
        assert record["history"]["median_seconds"] == record["estimated_seconds"]

    def test_observed_receipts_allow_absent_env_but_require_actual_worker_proof(self):
        source = fixture()
        for run in source["runs"]:
            resources = run["resources"]
            resources.update(capture_schema_version=1, worker_source_verified=True)
            resources["driver"]["automatic_object_spilling_enabled_env"] = None
            for worker in resources["workers"]:
                worker.update(
                    automatic_object_spilling_enabled_env=None,
                    automatic_object_spilling_enabled=False,
                    stage_class="actual.Stage",
                    stage="actual_work",
                    pipeline="actual_pipeline",
                    requested_cpus=1,
                    requested_gpus=0,
                )
        source["runs"][1]["resources"]["workers"] *= 3
        result = calculate(source)
        assert result["comparisons"][0]["comparable"]
        source["runs"][0]["resources"]["workers"][0]["requested_gpus"] = 1
        assert not calculate(source)["totals"]["platform-a"]["complete"]
        source["runs"][0]["resources"]["workers"][0]["requested_gpus"] = 0
        source["runs"][0]["resources"]["worker_source_verified"] = False
        assert calculate(source)["totals"]["platform-a"]["complete"]

    def test_ci_can_complete_only_missing_image_ci_provenance_without_rewriting_source(self):
        source = fixture()
        entry = source["runs"][0]["entries"][0]
        original = dict(
            source["runs"][0]["provenance"],
            capture_schema_version=1,
            source_verified=True,
            nemo_ci_revision=None,
            image=None,
            image_digest=None,
        )
        entry["artifacts"]["provenance.json"] = original
        entry["provenance"] = dict(
            original, nemo_ci_revision="b" * 40, image="synthetic:test", image_digest="sha256:" + "c" * 64
        )
        assert calculate(source)["totals"]["platform-a"]["complete"]
        entry["provenance"]["library_revision"] = "f" * 40
        assert not calculate(source)["totals"]["platform-a"]["complete"]

    def test_gpu_entry_requires_observed_gpu_workload_process(self):
        source = fixture()
        resources = source["runs"][0]["resources"]
        resources.update(capture_schema_version=1, worker_source_verified=True)
        resources["ray_resources"]["GPU"] = 1
        worker = resources["workers"][0]
        worker.update(
            stage="gpu_work",
            pipeline="actual",
            stage_class="actual.Stage",
            requested_cpus=1,
            requested_gpus=0,
            automatic_object_spilling_enabled=False,
        )
        params = dict(result_at(source)["params"], ray_num_gpus=1)
        with pytest.raises(ValueError, match="No observed actual GPU workload worker"):
            resource_profile(resources, params)
        worker.update(requested_gpus=1, cuda_device_count=1)
        assert resource_profile(resources, params)["ray_gpus"] == 1


class TestRollingNightlyHistory:
    def test_changed_code_images_and_curator_package_are_permitted(self):
        source = history_fixture()
        for days in (1, 2, 3):
            past = add_history(source, days)
            past["provenance"].update(
                library_revision="c" * 40, benchmark_revision="d" * 40, image_digest="sha256:" + "e" * 64
            )
            past["provenance"]["software_versions"]["nemo_curator"] = "previous"
        result_at(source)["metrics"]["time_taken_s"] = 110
        result = calculate(source)
        history = result["rows"][0]["platforms"]["platform-a"]["history"]
        assert history["sample_count"] == 3
        assert math.isclose(
            history["median_seconds"], result["rows"][0]["platforms"]["platform-a"]["estimated_seconds"] / 1.1
        )
        assert history["status"] == "within_policy"
        result_at(source)["metrics"]["time_taken_s"] = 110.001
        assert calculate(source)["rows"][0]["platforms"]["platform-a"]["history"]["status"] == "regression"
        assert result["complete"]

    def test_latest_five_one_per_campaign_and_median(self):
        source = history_fixture()
        for days in range(1, 8):
            add_history(source, days, days * 10)
        retry = copy.deepcopy(source["runs"][2])
        retry.update(attempt_id="retry", finished_at="2026-12-09T19:00:00Z")
        retry["entries"][0]["artifacts"]["results.json"]["metrics"]["time_taken_s"] = 15
        source["runs"].append(retry)
        history = calculate(source)["rows"][0]["platforms"]["platform-a"]["history"]
        assert history["sample_count"] == 5
        assert (
            history["median_seconds"]
            == 30
            * source["campaign"]["scenario"]["published_pages"]
            * source["campaign"]["scenario"]["extracted_documents_per_page"]
            * source["campaign"]["scenario"]["extracted_utf8_bytes_per_document"]
            / 5000000
        )
        assert history["samples"][0]["attempt_id"] == "retry"
        assert len(history["rejected"]) == 3

    @pytest.mark.parametrize(
        "mutation",
        [
            "labels",
            "same_campaign",
            "overlap",
            "old",
            "recipe",
            "timer",
            "metric",
            "failure",
        ],
    )
    def test_confounders_and_unknowns_remain_visible_and_nonblocking(self, mutation: str):
        source = history_fixture()
        past = add_history(source, 1)
        if mutation == "labels":
            past["campaign_kind"] = "replay"
        elif mutation == "same_campaign":
            past["campaign_id"] = source["runs"][0]["campaign_id"]
        elif mutation == "overlap":
            past["finished_at"] = source["runs"][0]["started_at"]
        elif mutation == "old":
            past.update(started_at="2026-11-25T18:00:00Z", finished_at="2026-11-25T19:00:00Z")
        elif mutation in ("recipe", "timer", "metric"):
            key = "workload_identity" if mutation == "recipe" else mutation + "_identity"
            if mutation == "recipe":
                past["entries"][0][key]["arguments"]["input_path"] = "/changed"
            else:
                past[key]["version"] = "changed"
        elif mutation == "failure":
            past["entries"][0]["artifacts"]["results.json"]["metrics"]["is_success"] = False
        result = calculate(source)
        history = result["rows"][0]["platforms"]["platform-a"]["history"]
        assert result["complete"]
        assert history["sample_count"] == 0
        assert history["rejected"][0]["reasons"]
        assert history["reason"]

    def test_lookback_boundary_and_insufficient_minimum(self):
        source = history_fixture()
        past = add_history(source, 14)
        past["finished_at"] = "2026-11-26T18:00:00Z"
        past["started_at"] = "2026-11-26T17:00:00Z"
        history = calculate(source)["rows"][0]["platforms"]["platform-a"]["history"]
        assert history["sample_count"] == 1
        assert history["status"] == "insufficient_comparable_history"


class TestSimplifiedReportingPolicy:
    def test_provenance_and_environment_are_informational(self):
        source = history_fixture()
        source["campaign"]["comparison_policy"]["history_min_samples"] = 1
        past = add_history(source, 1)
        past["provenance"] = {"installed_distribution_version": "old"}
        past["platform_controls"] = None
        for run in source["runs"][:2]:
            run["provenance"] = {}
        result = calculate(source)
        assert result["complete"]
        assert result["comparisons"][0]["comparable"]
        record = result["rows"][0]["platforms"]["platform-a"]
        assert record["warnings"]
        assert record["history"]["sample_count"] == 1

    def test_volume_normalization_does_not_flag_larger_benchmark_as_regression(self):
        source = history_fixture()
        source["campaign"]["comparison_policy"]["history_min_samples"] = 1
        past = add_history(source, 1)
        metrics = past["entries"][0]["artifacts"]["results.json"]["metrics"]
        metrics["time_taken_s"] /= 2
        metrics["input_text_bytes"] /= 2
        metrics["output_text_bytes"] /= 2
        record = calculate(source)["rows"][0]["platforms"]["platform-a"]
        assert record["history"]["status"] == "within_policy"
        assert record["history"]["relative_change"] == 0
        assert record["history"]["median_seconds"] == record["estimated_seconds"]
        result_at(source)["metrics"]["time_taken_s"] *= 1.11
        assert calculate(source)["rows"][0]["platforms"]["platform-a"]["history"]["status"] == "regression"

    @pytest.mark.parametrize("setting", ["input_path", "model_path", "threshold"])
    def test_changed_configured_workload_excludes_history(self, setting: str):
        source = history_fixture()
        past = add_history(source, 1)
        past["entries"][0]["workload_identity"]["arguments"][setting] = "changed"
        history = calculate(source)["rows"][0]["platforms"]["platform-a"]["history"]
        assert history["sample_count"] == 0
        assert "workload_identity" in str(history["rejected"])

    def test_regression_annotation_is_visible_without_opening_details(self):
        source = history_fixture()
        source["campaign"]["comparison_policy"]["history_min_samples"] = 1
        add_history(source, 1)
        result_at(source)["metrics"]["time_taken_s"] *= 1.2
        html = render(calculate(source))
        assert "Regression: +20.0%" in html.split("<details>", 1)[0]

    def test_missing_platform_still_renders_an_incomplete_report(self):
        source = fixture()
        source["runs"].pop(1)
        result = calculate(source)
        assert not result["complete"]
        assert "No current platform run" in render(result)
