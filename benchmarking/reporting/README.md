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

Provenance is informational. Capture records `installed_distribution_version` via
Python package metadata; only when unavailable does it record
`imported_module_path`. Missing both produces a warning, not an invalid estimate.
No Git command, source inventory, file verification or package-inventory scan is
performed. CI owns selecting/building the intended installed library. CI may
supply `library_revision`, `benchmark_revision`, `nemo_ci_revision`, `image` and
architecture-specific `image_digest` as recorded build facts, without implying
that the benchmark independently verified them. Missing/different values do not
exclude estimates or comparisons. Original artifacts remain preserved; CI can
complete explicit null revision/image fields without rewriting recorded facts.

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

Comparisons require equal configured workloads, metric/timer definitions and
observed effective resource profiles. They do not require source/model/data hashes,
matching dependency inventories, image digests or cache/storage attestations.

`workload_identity` contains:

- `basis`: `configured-paths-and-arguments-v1`.
- `benchmark`: benchmark function name.
- `arguments`: bound CLI/function settings, including dataset/model paths. Null
  defaults are legitimate settings. Output/result paths and `work` are excluded.
  Volume caps (`dataset_size_gb`, `limit`) are excluded because the measured
  denominator supplies the volume normalization. The YAML config location is
  relative to the script checkout when inside it; dataset/model paths are kept
  verbatim. The exact-removal sample uses its outer source/cap configuration,
  rather than generated temporary corpus/ID/registry paths. Its text-byte cap is
  retained, as its small-fixture workload is particularly startup sensitive.

This assumes stable contents at those paths; replacing a model/config/dataset in
place or changing unrecorded library defaults is not detected. Different mount
paths are not asserted equivalent. Matching bytes/documents does not normalize
text difficulty, document length, duplicate prevalence or nonlinear scaling.
Existing resolved YAML/modifier configuration in params remains diagnostic; no
additional workflow/stage introspection or consumed ID/registry hashing occurs.
Legacy hash-only identities remain recorded but are not silently promoted to the
configured-workload policy. Timer versions with different capture overhead do not
compare automatically.

`metric_identity` defines document counts, text units and seconds;
`timer_identity` records the primary boundary and included/excluded work. Unknown
or differing identities suppress comparisons, not standalone valid estimates.
Profiles compare observed driver/Ray/worker resource shapes, not host-specific
CPU IDs or sample multiplicity. Cross-SKU comparisons describe whole platforms,
not isolated GPU speedups. Hardware/cache/storage observations remain useful
context and are not additional mandatory history gates.

History policy `rolling-nightly-v2-configured-workload` selects the latest
compatible execution per distinct scheduled `campaign_id`, then up to five prior
nightly campaigns within 14 days, minimum three. Ad hoc/replay campaigns stay
truthfully labeled and are not nightly history. Prior executions must finish
strictly before the current execution starts. Missing history never fills or
blocks current estimates. Rejection reasons remain visible.

History compares **estimated step runtimes at the current scenario target
volume**, using each measurement's own time and input denominator. Thus doubling
measured volume and runtime is not a regression. `history.median_seconds` and
accepted sample `seconds` are scaled estimates; samples also retain
`measured_seconds` and `measured_input`. `history.policy.basis` makes this explicit.
An increase strictly above 10% of the median is annotated. No separate historical
regression assessment of the summed workflow total or causal attribution is made.

The existing `comparison_policy` fields remain required; no new CLI flags or
schema version are needed:

- `max_age_seconds`: positive current-measurement age limit relative to
  `collected_at`, or null (no age exclusion; unchanged).
- `history_min_samples`: positive integer, or null for the approved default **3**.
- `regression_threshold_fraction`: nonnegative fraction, or null for the approved
  default **0.10**. Increase must be strictly above the threshold.

Use explicit 3 and 0.10 in the nightly collector plan. Existing explicit overrides
are retained and displayed; they are not new reference-group controls. The fixed
five-sample cap means a larger minimum never becomes assessed. Insufficient or
unavailable history reports sample count and reasons; it never replaces or blocks
current estimates. Transport diagnostics remain in `collection.diagnostics`.
Named/release baselines, statistical calibration and causal attribution are deferred.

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

## Automatic benchmark evidence

Capture runs automatically for the supported benchmark scripts, using the existing
`--benchmark-results-path`. No evidence environment variables or additional CLI
flags are needed. Direct Python calls supply the same `benchmark_results_path`
argument; nested benchmark calls share the outer capture directory. Compact
metadata lives beside the metrics, and worker receipts live under
`<benchmark_results_path>/evidence/<unique-capture-id>/`. Capture never uses the
processed dataset's `output_path`. Normal Curator pipelines do not activate observations.
This is capture support, not launch or resource-isolation enforcement.

Capture covers normalization, heuristic filtering, standalone FastText language
and quality, exact/fuzzy identification, and both removal entries. It writes
`resources.json`, `provenance.json`, `entry.json` alongside existing metrics.
Unique raw receipts and identity/coverage/cost details live under `evidence/`.
Collection must retain those details with the compact artifacts. Errors are
reported as `evidence-error.json` or raw error receipts; they do not convert
successful workload results into failures or create valid missing observations.
Reused entry output directories have stale compact capture artifacts cleared before execution.

Resources come from the actual benchmark driver and actual completed stage work,
including the shuffle adapter used for GPU identification. There are no probe
actors. Each process/stage is sampled once; this is not a census of allocated or
simultaneously active actors. Receipts preserve PID, host, pipeline/stage/class,
affinity, CUDA runtime-visible device count, requested stage resources, Ray cluster
resources, and the running GCS spilling setting. CPU-only worker visibility and
configured-versus-observed counts are still checked. An absent spilling environment
label is permitted only in the new capture format with the actual GCS observation;
a contradictory label remains invalid. No requested scheduler flag becomes an
observed affinity/device count. Worker source files are not inspected or verified.

In this capture format, comparison profiles use unique observed per-stage
CPU/device/request shapes. The number of collected samples is kept as evidence,
not mistaken for actor allocation or fixed parallelism. Legacy input profiles
retain their existing inventory comparison. Differences in effective driver/Ray
counts, memory store, spilling or stage shapes still suppress ratios. Successful
capture does not prove the requested profile was enforced by the cluster launcher.

Imported-version metadata and driver resources are captured before the measured
function. Finalization writes metadata after it. Worker observation/receipt writes
remain inside the primary wall timer and are not subtracted; their observation
seconds are recorded as a sum, not wall time. Timer identity version4 explicitly
separates this resource-only observer from older hashing/attestation capture.
There are no selection, model, source, registry or ID hashing passes in capture.
The exact-removal sample's original fixture/output correctness checks remain
unchanged; they are benchmark correctness, not optional reporting verification.

Missing resource observations remain explicit gaps. Original workload correctness,
metric validation and configured-versus-observed resource checks are retained.
Capture exceptions preserve the original workload result and write an error receipt.
No arbitrary environment dump, probe actors or extra corpus scan is added.

Ray startup passes configured `num_gpus=0` explicitly; `None` retains discovery.
False spilling emits `automatic_object_spilling_enabled:false` in Ray system
configuration. These initialization fixes also apply outside the benchmark scripts.
