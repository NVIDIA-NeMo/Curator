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
from html.parser import HTMLParser
from pathlib import Path

import pytest

from benchmarking.reporting.estimated_workflow import calculate, render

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


class ReportMarkup(HTMLParser):
    def __init__(self, markup: str):
        super().__init__()
        self.elements = []
        self.feed(markup)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.elements.append((tag, dict(attrs)))

    def select(self, tag: str, css_class: str) -> list[dict]:
        return [attrs for name, attrs in self.elements if name == tag and css_class in attrs.get("class", "").split()]


class TestStackedPresentation:
    def test_stacked_rows_controls_and_inline_assets_preserve_analysis(self):
        result = calculate(fixture())
        before = copy.deepcopy(result)
        html = render(result)
        markup = ReportMarkup(html)
        assert result == before
        assert len(markup.select("tbody", "stage-group")) == 9
        assert len(markup.select("tr", "stage-row")) == 18
        assert all(a["rowspan"] == "2" for a in markup.select("th", "shared-cell"))
        assert len(markup.select("button", "detail-toggle")) == 8
        ids = {attrs["id"] for _, attrs in markup.elements if "id" in attrs}
        assert all(a["aria-controls"] in ids for a in markup.select("button", "detail-toggle"))
        assert all("hidden" in a for a in markup.select("tr", "detail-row"))
        assert "hidden" in markup.select("tbody", "stage-group")[0]
        assert all("src" not in attrs for tag, attrs in markup.elements if tag == "script")
        assert not any(tag == "link" for tag, _ in markup.elements)
        for row in result["rows"]:
            for record in row["platforms"].values():
                assert record["formula"] in html
        assert "Input → output" in html
        assert "target input ÷ measured input" in html

    @pytest.mark.parametrize("count", [1, 3])
    def test_platform_controls_follow_input_without_sku_names(self, count: int):
        source = fixture()
        if count == 1:
            source["runs"] = source["runs"][:1]
            source["campaign"]["expected_platforms"] = ["platform-a"]
        else:
            other = copy.deepcopy(source["runs"][1])
            other.update(platform_id="third-platform", platform_label="Third architecture", run_key="third-run")
            source["runs"].append(other)
            source["campaign"]["expected_platforms"].append("third-platform")
        html = render(calculate(source))
        markup = ReportMarkup(html)
        toggles = [a for _, a in markup.elements if "data-toggle-platform" in a]
        assert len(toggles) == count
        assert len(markup.select("tr", "stage-row")) == 9 * count
        assert all(a["rowspan"] == str(count) for a in markup.select("th", "shared-cell"))
        assert "H100" not in html
        assert "GB200" not in html

    def test_missing_stage_never_displays_complete_total_or_share(self):
        source = fixture()
        source["runs"][0]["entries"].pop()
        result = calculate(source)
        html = render(result)
        markup = ReportMarkup(html)
        assert result["totals"]["platform-a"]["estimated_seconds"] is None
        assert result["totals"]["platform-b"]["complete"]
        assert "INCOMPLETE" in html
        assert "Missing current entry" in html
        assert "7/8 eligible measurements" in html
        assert "insufficient_comparable_history" in html
        shares = [a["data-curation-share"] for _, a in markup.elements if "data-curation-share" in a]
        assert shares.count("Unavailable") == 11  # Eight curation stages, two acquisition rows and one total.
        assert "no pure-gpu" in html.lower()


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
            assert html.count("<script>") == 1
            assert '<script>alert("label")</script>' not in html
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

    def test_history_cannot_supply_missing_current_or_certify_resources(self):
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
        result = calculate(source)
        assert result["totals"]["platform-a"]["complete"]
        assert not result["comparisons"][0]["comparable"]
        assert "Conflicting resource metadata" in render(result)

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
            "contract",
            "config",
            "dataset",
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
        elif mutation == "contract":
            past["entries"][0]["artifacts"]["results.json"]["params"]["measurement_contract"]["version"] = 2
        elif mutation == "config":
            past["entries"][0]["artifacts"]["results.json"]["params"]["comparison_config"]["input_filetype"] = (
                "changed"
            )
        elif mutation == "dataset":
            past["entries"][0]["artifacts"]["results.json"]["params"]["dataset_identity"]["input_path"] = "/other"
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
        source["campaign"].pop("curator_revision")
        source["campaign"]["comparison_policy"]["history_min_samples"] = 1
        past = add_history(source, 1)
        past["provenance"] = {"installed_distribution_version": "old"}
        for run in source["runs"][:2]:
            run["provenance"] = {}
        result = calculate(source)
        assert result["complete"]
        assert result["comparisons"][0]["comparable"]
        record = result["rows"][0]["platforms"]["platform-a"]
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


class TestMeasurementContracts:
    @pytest.mark.parametrize("mutation", ["missing", "version", "operation", "unit", "timing"])
    def test_unknown_or_incompatible_contract_produces_partial_report(self, mutation: str):
        source = fixture()
        params = result_at(source)["params"]
        contract = params["measurement_contract"]
        if mutation == "missing":
            params.pop("measurement_contract")
        elif mutation == "version":
            contract["version"] = 2
        elif mutation == "operation":
            contract["id"] = "different-operation"
        elif mutation == "unit":
            contract["metrics"]["input_text_bytes"]["unit"] = "compressed_bytes"
        else:
            contract.pop("timing")
        result = calculate(source)
        assert result["totals"]["platform-a"]["eligible_stages"] == 7
        assert result["totals"]["platform-a"]["estimated_seconds"] is None
        assert result["rows"][0]["platforms"]["platform-a"]["reasons"]
        assert "INCOMPLETE" in render(result)

    def test_irrelevant_config_and_optimization_remain_comparable(self):
        source = history_fixture()
        past = add_history(source, 1)
        source["campaign"]["comparison_policy"]["history_min_samples"] = 1
        result_at(source)["params"].update(unrelated_diagnostic="new")
        source["runs"][0]["provenance"] = {"library_revision": "changed", "image": "new"}
        past["provenance"] = {"library_revision": "old", "image": "old"}
        result_at(source)["metrics"]["time_taken_s"] = 80
        result = calculate(source)
        record = result["rows"][0]["platforms"]["platform-a"]
        assert record["history"]["sample_count"] == 1
        assert record["history"]["relative_change"] == pytest.approx(-0.2)
        past["entries"][0]["artifacts"]["results.json"]["params"]["comparison_config"]["input_filetype"] = "parquet"
        assert calculate(source)["rows"][0]["platforms"]["platform-a"]["history"]["sample_count"] == 0

    def test_same_sku_history_matches_hardware_cross_sku_allows_different_models(self):
        source = history_fixture()
        past = add_history(source, 1)
        past["platform_controls"]["gpu_model"] = "different-gpu"
        result = calculate(source)
        assert result["comparisons"][0]["comparable"]
        history = result["rows"][0]["platforms"]["platform-a"]["history"]
        assert history["sample_count"] == 0
        assert "Different same-SKU gpu_model" in str(history["rejected"])
        past["platform_controls"] = None
        assert "Unknown same-SKU" in str(calculate(source)["rows"][0]["platforms"]["platform-a"]["history"])
        source["runs"][1]["resources"]["ray_resources"]["CPU"] += 1
        result = calculate(source)
        assert result["complete"]
        assert not result["comparisons"][0]["comparable"]

    @pytest.mark.parametrize("support", ["resources", "provenance"])
    def test_absent_supporting_metadata_does_not_block_current_estimates(self, support: str):
        source = fixture()
        for run in source["runs"]:
            run.pop(support)
        result = calculate(source)
        assert result["complete"]
        assert result["totals"]["platform-a"]["eligible_stages"] == 8
        if support == "resources":
            assert not result["comparisons"][0]["comparable"]
            assert "resource budget unavailable" in render(result)
            source["collection"].update(status="incomplete", diagnostics=["optional resources unavailable"])
            result = calculate(source)
            assert result["complete"]
            assert "Artifact collection: incomplete" in render(result)

    def test_cpu_timed_removal_is_valid_on_gpu_equipped_cluster(self):
        source = fixture()
        resources = source["runs"][0]["resources"]
        resources["driver"]["cuda_device_count"] = 4
        resources["ray_resources"]["GPU"] = 4
        resources["workers"] = [{"requested_gpus": 0, "cuda_device_count": 0, "stage": "timed_cpu_removal"}]
        result_at(source, entry=4)["params"].update(ray_num_gpus=4)
        record = calculate(source)["rows"][4]["platforms"]["platform-a"]
        assert record["status"] == "eligible"
        assert record["estimated_seconds"] > 0
        assert record["resources"]["workers"][0]["cuda_device_count"] == 0

    def test_legacy_history_and_current_results_are_not_backfilled(self):
        source = history_fixture()
        past = add_history(source, 1)
        params = past["entries"][0]["artifacts"]["results.json"]["params"]
        params.pop("measurement_contract")
        params["workload_identity"] = {"entry": "legacy"}
        result = calculate(source)
        assert result["complete"]
        assert "legacy metadata is unknown" in str(result["rows"][0]["platforms"]["platform-a"]["history"])
        result_at(source)["params"].pop("measurement_contract")
        assert calculate(source)["rows"][0]["platforms"]["platform-a"]["estimated_seconds"] is None

    def test_conflicting_saved_declarations_are_not_silently_selected(self):
        source = fixture()
        entry = source["runs"][0]["entries"][0]
        entry["measurement_contract"] = dict(result_at(source)["params"]["measurement_contract"], version=2)
        record = calculate(source)["rows"][0]["platforms"]["platform-a"]
        assert record["estimated_seconds"] is None
        assert "Conflicting saved measurement_contract" in str(record["reasons"])

    @pytest.mark.parametrize(
        ("field", "value"), [("dataset_identity", {"input_path": 0}), ("comparison_config", None)]
    )
    def test_unknown_comparison_values_preserve_current_measurement(self, field: str, value: object):
        source = fixture()
        result_at(source)["params"][field] = value
        result = calculate(source)
        assert result["complete"]
        assert not result["comparisons"][0]["comparable"]
        assert f"Unknown {field}" in str(result["rows"][0]["comparisons"])
