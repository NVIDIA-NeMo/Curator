# Offline estimated curation workflow report

```sh
python benchmarking/reporting/estimated_workflow.py \
  --input benchmarking/reporting/example-input.json --output-dir /tmp/workflow-example
```

Outputs: `report.html` and `analysis.json`. The checked-in input contains **synthetic
measurements**, not nightly evidence. Python 3.11+ standard library only; no
Curator import, cluster access, workstation service, provider, or credentials.
Run from a pinned Curator checkout. Collection, bounded waits and artifact retention
belong to NeMo-CI. Keep the exact input alongside both outputs. The original
work-ops prototype is unchanged; its scenario chain, scaling arithmetic, outcome
checks and escaped evidence presentation are adapted here.

## Input contract v1

The complete example is executable documentation. Required top-level fields:

- `schema_version`: integer `1`.
- `campaign`: `id`, full lowercase 40-character `curator_revision`, unique opaque
  `expected_platforms`, the eight `expected_entries` in the example, exact
  `scenario`, and `comparison_policy`.
- `collected_at`: UTC ISO 8601 observation time, distinct from measurement times.
- `collection`: object with `status: complete|incomplete` and collection diagnostics.
- `runs`: explicit execution/attempt records, never silently pooled. Fields:
  `run_key`, `attempt_id`, `role: current|history`, `platform_id`, `platform_label`,
  `results_uri`, UTC `started_at`/`finished_at`, `terminal`, `terminal_evidence`,
  `provenance`, `resources`, identities below, and `entries`.

Only one selected current attempt per platform is allowed. Duplicate selections,
malformed schema/scenarios and nonfinite JSON fail generation. Missing or failed
measurements produce a report with reasons and null estimates. A partial sum is
explicitly labeled and never presented as a complete total. History cannot fill
missing current data. Unknown input values are null, never fabricated zeroes.

Each entry has `name`, `artifacts` (original compact JSON keyed by filename),
`sources` (file SHA256 and relative staging path per artifact), and optionally
`log_uri`, `resources`, `provenance`, and per-entry identity overrides.
`results.json` must preserve `exit_code`, `timed_out`, `success`,
`requirements_not_met`, and `metrics`. Parameters may be embedded as `params`
or provided as `params.json`; likewise `metrics.json`. Conflicting duplicated
metrics/parameters or entry-versus-artifact resources/provenance are rejected. Entry resources/provenance override run records;
original artifacts and source metadata remain in analysis. Source references are
rendered as text, never fetched or executed. Do not include secrets/signed URLs.

Provenance: `library_revision`, `benchmark_revision`, `nemo_ci_revision`, `image`,
`image_digest` (`sha256:…`), and `software_versions`. Current library and benchmark
revisions must both match the campaign candidate. A missing digest prevents
comparisons; missing source revisions prevent timing eligibility.

Observed resources follow the existing prototype shape, without fixed counts:
`driver.affinity`, `driver.cuda_device_count`,
`driver.automatic_object_spilling_enabled_env` (`"0"`/`"1"`),
`ray_resources.CPU/GPU/object_store_memory`,
`ray_system_config.automatic_object_spilling_enabled`, and `workers[]` containing
affinity, device count and the same environment key. CPU-only workers must expose
zero GPUs; worker affinity must be within driver affinity. Ray observations must
agree with entry parameters `ray_num_cpus`, `ray_num_gpus`,
`object_store_size_bytes`, `ray_enable_object_spilling`. Scheduler reservations,
architecture and storage details may be retained alongside these fields. They
are displayed, not silently equated with effective resources or cost.

### Comparison identities and policies

Known, exactly equal per-entry `workload_identity`, `metric_identity` and
`timer_identity` objects are required for cross-platform ratios and history.
Use entry overrides for heterogeneous workloads. Required workload keys:

- `dataset_sha256`: SHA256 of a documented corpus/selection identity manifest.
  Preserve whether this proves contents or only selected paths/sizes; a manifest
  hash does not turn an unhashed multi-TB corpus into content-verified data.
- `recipe_sha256`: SHA256 of resolved recipe/config, not the entry name.
- `model_sha256`: list of actual model SHA256s; empty means no models.

Each hash is lowercase, 64 characters. Unknown or differing identities suppress
comparisons, while otherwise eligible standalone estimates remain visible.
Metric identity should specify version, document/strict UTF-8 units and processing
seconds. Timer identity must specify inclusions/exclusions (reader, processing,
measurement, writer versus bootstrap, fixture preparation, etc.). Do not label
unverified identities as known. Matching measured input volumes, immutable image
digest evidence and equal effective resource profiles are also required. Profiles
compare driver CPU/device counts, Ray CPU/GPU/store/spilling and worker
CPU/device counts, not host-specific CPU IDs. Different binary/dependency images
are allowed across platforms and preserved in provenance: these are whole-platform
elapsed comparisons, not pure GPU speedup claims.

History additionally requires equal source revisions, immutable image digest and
known equal `software_versions`, and must predate the current measurement. It is
per-platform/per-stage only. Rejected samples retain reasons and dates. Accepted
sample count and dates are reported even when insufficient for assessment.
The baseline is the median measured processing runtime of compatible samples,
never a mixture of resource/workload cohorts.

`comparison_policy` requires these explicit fields; no numerical defaults:

- `max_age_seconds`: positive maximum current-measurement age relative to `collected_at`, or null
  (staleness policy undecided; no age exclusion).
- `history_min_samples`: positive integer, or null (no history assessment).
- `regression_threshold_fraction`: nonnegative fraction, or null (no regression
  classification). A change strictly greater than this value is a regression,
  once the minimum comparable sample count is met.

Findings stay in artifacts. No notification destinations or schedules are enabled.

### Scaling and validity

The scenario's snapshot is `CC-MAIN-2024-18`. It includes `published_pages`,
`extracted_documents_per_page`, `extracted_utf8_bytes_per_document`,
`normalization_byte_retention`, and document/byte retention pairs for `language`,
`heuristic`, `exact`, `fuzzy`, and `quality`. Positive yields at most one are
required. The same target chain is used on every platform. Identification emits
IDs without changing scenario volume; removal applies the assumed retention.
No acquisition time or historical assumed benchmark rate enters this report.

Each estimate is `measured processing seconds * target input / measured input`.
Identification scales by actual input documents; other stages use strict UTF-8
input bytes. Runtime and denominator must be positive finite values. Explicit
input/output documents and bytes are required for curation; output may be zero,
but expansion is rejected and normalization must preserve documents. Identification
requires input documents and duplicate IDs; unknown text bytes remain unknown.
Existing `num_documents_processed` is accepted as an input-document alias, with
conflict detection. Exact-removal output correctness must be explicitly verified.

Exit zero, no timeout, functional `metrics.is_success: true`, and no correctness
requirement failures are necessary. Only the original `throughput_docs_per_sec`
and `io_percentage` failures are performance warnings. Runner `success: false`
is allowed only with such enumerated failures; the failures remain displayed.
Unknown failures never become valid timing anchors. No benchmark requirement,
metric implementation, threshold or workload is changed by this generator.

These remain unvalidated scenario estimates of independent prepared workloads,
not connected CC end-to-end measurements. Exact fixtures are tiny/startup sensitive;
language confidence filtering does not select English; quality policy/yields,
caches, scaling and hardware transfer remain uncalibrated. One sample establishes
neither sustained GPU utilization nor statistical significance.

## Focused tests

In an existing Curator environment/image:

```sh
python -m pytest --confcutdir=tests/benchmarking/reporting \
  tests/benchmarking/reporting/test_estimated_workflow.py -q
```

The confcutdir keeps these standard-library reporting tests independent of the
repository's Ray/GPU session fixtures. Tests cover independent Decimal arithmetic,
CLI artifacts, missing/failed/stale data, policy/cohort gates, original performance
versus correctness outcomes, resource validation, and HTML escaping.
