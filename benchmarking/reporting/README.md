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

History uses the nonblocking `rolling-nightly-v1` screen. Source revisions,
Curator package version and architecture-specific image digests are **recorded,
not required equal**. Current source pin verification and immutable digest validity
still apply. Known equal non-Curator Python distribution inventories are required.
Image changes can include unobserved OS/native-driver changes: this screen does
not establish causality or equivalent native environments.

History run metadata (also on the current run):

- `campaign_id`: stable identity of the scheduled campaign, shared by its retries
  and platforms; distinct from job/run/attempt identity.
- `campaign_kind`: exactly `nightly`, from the scheduler/CI evidence. Ad hoc,
  synthetic and replay campaigns must retain their true kind; never relabel them.
- `platform_controls`: known, equal `cpu_model`, `gpu_model`, `memory_bytes`,
  `storage`, `cache_policy` fields. Use stable observed values, keeping per-execution evidence references separately
  in retained run metadata so changing receipt URLs do not change control identity. Unknown facts are null/absent, not guessed from platform names or
  reservations. Memory describes observed host memory, not Ray object store.
  These controls apply only within one platform's history, not across SKUs.

Existing observed effective resources, measured input, semantic workload/model,
metric/timer identities and correctness gates remain required. Unknown controls
or identities produce explicit exclusions, not invented equivalence. Select the
latest compatible execution per scheduled campaign, then the latest five campaigns
whose execution finished strictly before the current execution started and no more
than 14 days earlier (boundary inclusive). Campaign/attempt selection and rejection
reasons remain in analysis JSON and HTML evidence. Median uses raw processing
seconds, never scaled estimates or samples from other platforms/stages.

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

## Opt-in evidence for real runs

Set `CURATOR_BENCHMARK_CAPTURE_EVIDENCE=1` in an approved benchmark job. The runner
sets `CURATOR_BENCHMARK_EVIDENCE_DIR` to that entry's actual result directory.
Direct local script callers must set both variables. Default execution is
unchanged. This is capture support, not launch or resource-isolation enforcement.

Capture covers normalization, heuristic filtering, standalone FastText language
and quality, exact/fuzzy identification, and both removal entries. It writes
`resources.json`, `provenance.json`, `entry.json` alongside existing metrics.
Unique raw receipts and identity/coverage/cost details live under `evidence/`.
Collection must retain those details with the compact artifacts. Errors are
reported as `evidence-error.json` or raw error receipts; they do not convert
successful workload results into failures or create valid missing observations.
Reused entry output directories have stale capture artifacts cleared on opt-in.

Resources come from the actual benchmark driver and actual completed stage work,
including the shuffle adapter used for GPU identification. There are no probe
actors. Each process/stage is sampled once; this is not a census of allocated or
simultaneously active actors. Receipts preserve PID, host, pipeline/stage/class,
affinity, CUDA runtime-visible device count, requested stage resources, Ray cluster
resources, and the running GCS spilling setting. CPU-only worker visibility and
configured-versus-observed counts are still checked. An absent spilling environment
label is permitted only in the new capture format with the actual GCS observation;
a contradictory label remains invalid. No requested scheduler flag becomes an
observed affinity/device count. Actual worker defining source files are verified
against the source receipt; unknown/mixed source is ineligible.

In this capture format, comparison profiles use unique observed per-stage
CPU/device/request shapes. The number of collected samples is kept as evidence,
not mistaken for actor allocation or fixed parallelism. Legacy input profiles
retain their existing inventory comparison. Differences in effective driver/Ray
counts, memory store, spilling or stage shapes still suppress ratios. Successful
capture does not prove the requested profile was enforced by the cluster launcher.

Provenance verifies the imported library's Python file inventory and contents
against the benchmark checkout, requiring a clean source checkout and recording
both actual import root and installed distribution version. It does not trust a
requested SHA/version suffix as proof. Source verification is outside the primary
processing timer. A different installed library, uncommitted source, missing or
extra imported Python files leaves source revisions unknown. Code inside native
binaries/dependencies is not content-attested by this Python-source receipt.

Curator leaves `nemo_ci_revision`, `image`, `image_digest` null. NeMo-CI must fill
these from independently observed CI and architecture-specific image evidence.
For capture-schema provenance only, entry metadata may complete these missing
fields (plus image-attestation/index metadata) while retaining every non-null
Curator source fact exactly. The original `provenance.json` and source hash remain
available. It cannot rewrite source revisions or turn `source_verified:false`
into true. Existing legacy provenance conflict checks are unchanged. Missing CI
source/image evidence leaves the relevant estimates/comparisons unavailable.
Image digests are recorded separately per SKU; they need not be equal across SKUs.

Dataset identity comes from the existing partitioner's actual emitted groups and
listing sizes, with the real partition limit/order. It does not rescan directories,
reimplement file-cap selection, or hash TB-scale corpus contents. It normalizes
only the input root, retaining relative names/sizes/grouping and explicit coverage.
Missing/conflicting/unknown-size selections suppress ratios. Recipe identity uses
bound benchmark settings/defaults, resolved filter/modifier settings, function
configuration with a declared semantic version, independently of script hashes or
library revisions (retained as provenance). Execution-local paths become named roots;
workload settings are retained. Selected FastText models are streamed and hashed
after the measured function, with a 1GiB-per-model ceiling and stat stability
check during hashing; unused model arguments are not read. These hashes do not
prove a model was immutable throughout the earlier execution. The receipts state
that limitation. No arbitrary environment dump or credentials are captured.

Exact/fuzzy identification and removal capture the actual constructed workflow
settings and built pipeline-stage settings, including constructor defaults and
resolved settings such as exact partition count, fuzzy seed/ngrams/hash/band policy,
ID fields, readers and writers. This reuses the real pipeline build; it never
constructs a second workflow or runs a second selection. Automatic resource policies
remain recorded as policies, not invented observed allocations. Source provenance
stays separate; operation-meaning changes require a semantic-version change.

Removal adds evidence at the existing reads: canonical parsed registry content is
hashed before it is passed to the real ID actor; its actual key/file-group/range
lookups are recorded. Actual readers hash ordered typed input ID columns; removal
rehashes the IDs actually consumed and hashes its existing filtered Parquet ID
result. No corpus/ID-file rescan, second reader, sorting of global IDs, or model/
corpus-content hashing is added. Completed reader/removal groups must exactly cover
the existing selection and measured input-document count; missing, conflicting,
failed or bounded receipts leave identity null with reasons. Preexisting IDs are
an explicit mode and do not pretend to use a registry.

Comparison identity binds selected relative file groups, actual ordered typed ID
sequences, filters/fields and observed assigned ranges. Raw registry keys and full
parsed-content hashes remain unchanged in receipts/coverage. Semantic registry
identity uses the **directly observed selected file-group/range mapping**; it never
reverses or rewrites UUID keys. Different roots can compare only when that observed
mapping and consumed IDs agree. Unused Parquet IDs/registry entries are outside
selected-input identity; whole registry loading/hashing cost is nevertheless inside
the timer and raw registry differences remain visible. This is selected-input
attestation, not proof of whole-registry/corpus equivalence or immutable files.
Exact fixture output correctness remains independent and unchanged.

Bounds (fixed, evidence only): at most 1,000,000 IDs per column observation,
16 MiB encoded data per digest/receipt, 100,000 registry groups, one second of
cooperatively checked compute per observation, ten seconds cumulative per
process/scope. IDs stream in chunks of1024; registry encoding streams from already
loaded data. The next observation after cumulative exhaustion fails closed;
one failing process/scope stops further attestation attempts. Filesystem writes
are not interruptible hard deadlines. Errors/bounds preserve workload results and
are explicit evidence gaps, never valid truncated hashes. No claim that these
bounds have been calibrated against full CC is made.

Workflow timer identity version3 includes configuration/selection/worker receipts,
registry hashing/lookups and reader/removal ID attestation in the primary workflow
wall timer. Existing modifier/FastText/heuristic timer identity remains version2.
Capture adds real CPU/I/O cost inside reader/removal stage timers too; the original
I/O-percentage calculation and requirement are unchanged. Driver source/model
verification and finalization remain outside the primary function timer. Raw
attestation receipts record observation seconds through the pre-write timestamp
and encoded ID bytes; identity.json sums observation cost explicitly as **not wall
time**, excluding receipt-write cost from that sum. The full primary elapsed time
includes those writes; no observer time is silently subtracted. Tiny/startup-sensitive
fixtures can have material overhead. Older timer versions are not pooled with3.

All eight selected entries now have implemented recipe/selected-input identity
capture. Eligibility still depends on real complete receipts, installed-source,
resource, image, workload and correctness evidence. No new measurements or history
are supplied by this implementation. The rolling history amendment retains its
existing checks; no new qualification phase or notification mechanism is added.

Run the focused real actor/reader integration test explicitly in the existing
Curator environment/image (a local CPU Ray head; no benchmark job):

```sh
CURATOR_TEST_REAL_ID_ACTOR=1 python -m pytest --confcutdir=tests/benchmarking \
  tests/benchmarking/scripts/test_benchmark_evidence.py -k actual_registry_actor -q
```

Ray startup now passes configured `num_gpus=0` explicitly; `None` retains automatic
GPU discovery. Configured false spilling emits Ray system configuration
`automatic_object_spilling_enabled:false`; true retains the existing filesystem
policy with valid nested JSON. These correct the shared initialization contract,
including ordinary callers; evidence capture remains opt-in. Externally connected
clusters are unchanged and must still pass actual runtime observation checks.
