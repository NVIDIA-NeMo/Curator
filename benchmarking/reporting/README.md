# Estimated Common Crawl curation workflow

```sh
python benchmarking/reporting/estimated_workflow.py \
  --input benchmarking/reporting/example-input.json --output-dir /tmp/workflow-example
```

Outputs `report.html` and `analysis.json`. Retain the exact input with both outputs.
The example contains **synthetic measurements**, not nightly evidence. Rendering
uses Python 3.11+ standard library only; no Curator import, cluster, workstation,
credentials or network access. Local artifact collection lives beside the renderer;
job/attempt selection, transport, execution pins, retention and publishing belong
to NeMo-CI. Arithmetic/presentation adapt the existing work-ops prototype;
the original prototype and older measured artifacts remain unchanged.

The stacked view groups platforms under each stage, showing observed input/output,
primary runtime, target volumes, scale factor, estimated runtime and share of a
complete platform total. Controls select platforms, expand evidence, and switch
between **Curation Only** (default) and **Full Workflow**. Full Workflow exposes the
unmeasured download/extraction stage; it never promotes the curation subtotal to a
full-workflow total. Incomplete platforms have no complete total or stage shares.
Original performance warnings and historical regression annotations stay visible;
unavailable compatible history does not block publication.

Keep `estimated_workflow.css` and `estimated_workflow.js` beside the renderer when
copying these tools outside a checkout. Both are embedded into the generated HTML,
so the published report is a standalone file with no CDN or asset requests.
The CLI, input schema and `analysis.json` calculations are unchanged. Collection,
campaign selection and publishing remain the caller's responsibility; this layout
does not enable schedules, AI commentary or alerts.

## Collecting staged results

```sh
python benchmarking/reporting/collect_estimated_workflow.py \
  --manifest /path/to/staged/manifest.json --output-dir /path/to/new-report
```

The collector embeds selected local JSON artifacts into `input.json`, then invokes
its sibling renderer to produce `report.html` and `analysis.json`. Use a fresh output
directory; existing report artifacts are never overwritten. `--collect-only` stops
after `input.json`. Existing `--wait-seconds` (default zero) and `--poll-seconds`
(default 30) optionally wait for missing local artifacts, not remote jobs. Collection
coverage and benchmark success are separate: failed results are retained unchanged.
A missing artifact produces diagnostics and can leave a partial report; malformed JSON,
nonfinite numbers, duplicate attempts and unexpected artifact fields are rejected.

The staging manifest uses `schema_version: 1`, the same `campaign` object as the
saved input below, optional `diagnostics`, and `runs` bindings:

```json
{
  "metadata_path": "run.json",
  "entries": {
    "modifier_xenna": {
      "results.json": "normalize/results.json",
      "params.json": "normalize/params.json"
    }
  },
  "entry_metadata": {"modifier_xenna": "normalize/entry.json"},
  "retained_evidence": {"modifier_xenna": {"identity.json": "normalize/identity.json"}}
}
```

Each binding's metadata file contains the selected run's fields, excluding entries.
Paths are relative to the manifest directory (absolute staged paths also work).
`entry_metadata` and `retained_evidence` are optional. Embeddable artifacts are
`results.json`, `params.json`, `metrics.json`, `resources.json` and `provenance.json`.
Entry metadata accepts the saved measurement fields, resource/provenance metadata,
log URI and legacy identity fields; retaining a legacy field does not qualify it.
Retained evidence is referenced with its local path and SHA-256, not embedded.
These hashes identify the small staged JSON artifacts, not dataset/model contents.
Stage files atomically so collection never sees a partial write; do not stage
credentials, environment dumps or signed URLs. Refer to large logs by URI.

NeMo-CI selects current/history attempts and stages run metadata and artifacts;
there is no cluster, scheduler, storage or credential logic here. Any CI provenance
completion happens before staging; the old `ci_provenance` binding is rejected
rather than silently ignored. The collector does not accept `--curator-dir` or
`--renderer-revision`: NeMo-CI selects the checkout and records its execution and
renderer pins itself. This keeps the collector and renderer from that checkout
together without requiring Git at report time.

`example-input.json` remains synthetic test data and a runnable preview, not a
second format specification. Tests stage its artifacts, collect them and run the
real renderer, checking complete estimates and unchanged totals. Incompatible
format changes must update code and this sample together in the same repository;
there is no separate example generator or copied NeMo-CI collector to synchronize.

## Measurement declarations

The selected scripts declare `MEASUREMENT_CONTRACT` beside their benchmark
function. FastText declares its language/quality variants and existing combined
mode. Common metric/timer vocabulary comes from `measurement_contract` in
`benchmark_metadata.py`. There is no registry, plugin system or inference of
operation meaning from a benchmark function name.

Declarations contain:

- `id`, `version`: operation identity and integer compatibility version.
- `metrics`: metric names, units and semantics. Elapsed wall time uses seconds;
  text volumes use strict UTF-8 payload bytes; identification uses documents and
  emitted duplicate IDs. Input/output counts are distinguished explicitly.
- `timing`: primary boundary, included worker observation/task metadata transport costs,
  excluded setup/finalization. Exact-removal preparation, identification and output
  verification are excluded from its removal timer.
- `dataset_keys`: input-path arguments identifying the configured dataset.
- `comparison_keys`: the small set of relevant settings/model/config paths.

Capture saves a copy of the declaration as `measurement_contract`, the dataset
argument values as `dataset_identity`, and relevant settings as `comparison_config`
in **both params and entry.json**. Local dataset/model paths are made absolute at
capture time; URI strings are preserved. Nested results retain their own declaration.
The exact sample publishes its sample contract and explicitly selects its inner
CPU-removal resource scope. Paths are recorded, not content-attested. YAML config
paths inside the checkout are installation-relative; dataset/model roots are never
silently equated. Missing declared comparison keys are unknown; null defaults are
legitimate settings. Capture adds no corpus/model/source/registry/ID hashing;
the original fixture correctness checks remain unchanged.

**Maintainers:** change the compatibility version when operation, metric or timer
semantics change, updating the consuming recipe explicitly. Ordinary refactors or
performance improvements do not automatically change it. Runtime setting/dataset
values are recorded per run, not new versions for each value. Changes to the set
of comparison settings also need an explicit compatibility review. Contracts do
not prove linear scaling, equivalent quality or complete runtime behavior.

## Saved-input contract

The existing JSON envelope stays `schema_version: 1`:

- `campaign`: `id`, optional `curator_revision` (informational CI pin), unique
  `expected_platforms`, the eight `expected_entries`, `scenario`, `comparison_policy`.
- `collected_at`: UTC observation timestamp.
- `collection`: `status: complete|incomplete`, with transport diagnostics.
- `runs`: explicitly selected `run_key`, `attempt_id`, `role: current|history`,
  `platform_id`, optional label/URI, UTC start/finish times, `terminal`,
  `terminal_evidence`, `entries`, and optional resource/provenance/platform metadata.

Each entry contains `name`, `artifacts` and optional `sources`/log URI. Artifacts
retain original results/params/metrics and optional compact/raw evidence references.
`results.json` retains exit code, timeout, success, original requirements and metrics.
Params/metrics may be embedded or separate; conflicting copies are invalid.
The new measurement fields can be in saved params, entry.json or copied entry
metadata. Conflicting copies are invalid. The renderer only reads saved facts;
it never imports a current declaration to annotate an old run. Legacy timer,
metric or workload identity labels alone are unknown. No legacy mapping or
backfill is supplied; a future mapping must be explicit and reviewed.

Duplicate/ambiguous current selections, malformed scenarios/schema, nonfinite JSON
and conflicting measurement data remain rejected. A missing/failed/incompatible
stage produces a reason, partial sum and null complete total. History cannot fill
current gaps. Missing supporting resource/provenance metadata alone must not
invalidate a valid current estimate or cause campaign-wide report refusal.
Analysis `complete` describes current measurements; the original collection status
and diagnostics remain separate and visible, including incomplete optional evidence.

Source references are escaped text, never executed or fetched. Do not include
secrets or signed URLs. Source/image/package information remains informational;
Curator reports installed distribution version or module-path fallback, without
Git or imported-file verification. CI owns selecting/building the intended code.

## Recipe consumption and scaling

`ENTRIES` and `scenario_targets` declare the required operation/version and scaling
metric/unit for each CC stage. Current measurements require success, compatible
saved declarations/units and finite, meaningful metrics. The version check is a
declared-interface check, not runtime proof that the timer was implemented correctly.

Each estimate is `measured seconds * target input / measured input`.
Identification scales by input documents; other steps use input UTF-8 payload
bytes. The denominator must be positive. Input/output counts and volumes must be
nonnegative integers, output cannot exceed input, and normalization preserves
documents. Identification includes a valid duplicate-ID count. Existing
`num_documents_processed` remains an input-count alias, with conflict detection.
Exact-removal output correctness must still be explicitly verified.

Exit zero, no timeout, functional success and no correctness requirement failures
are required. Original throughput/I/O-percentage requirement failures remain
performance warnings; unknown failures are not valid timing anchors. Nothing here
changes benchmark workloads, original checks, thresholds or timeouts.

The scenario remains CC-MAIN-2024-18 with published pages, extracted documents per
page, extracted UTF-8 bytes per document, and explicit document/byte retention
assumptions. All yields must be positive and at most one. Identification leaves
scenario volume unchanged; removal applies its assumed yield. This is a curation
estimate over prepared inputs, excluding download/extraction. Exact fixtures are
startup/cache sensitive; language confidence does not select English; quality
policy, yields and scaling to a connected CC cascade remain uncalibrated.

## Resources and comparisons

Capture retains actual driver/Ray/workload-worker observations, not probe actors.
Worker observations extend the existing `WorkerMetadata` setup object and travel
in the existing `Task._metadata` path. `TaskPerfUtils.collect_worker_metadata`
exports structured records separately from numeric metrics; no numeric aggregation
format is changed. A sample is not an actor census or proof of simultaneous allocation. Worker counts,
affinities, visible GPUs, requested stage resources and observed spilling remain
available for diagnosis, without report suitability certification. In particular,
CPU timed removal is valid on a GPU-equipped cluster used for prerequisite work.

The old `resource_profile(resources, params)` certification API is removed.
`observed_budget(resources)` only summarizes driver CPU/device counts and Ray
CPU/GPU/store/spilling values. Unknown/malformed observations mean unknown
comparison context, not invalid current measurements. Requested-versus-observed
execution-budget enforcement belongs to an explicit launcher/execution contract.
**NeMo-CI must retire its obsolete post-run report gate before adopting this
candidate**, rather than treating the summary as an execution validator.

Comparisons match saved operation/version, declared dataset/configuration values,
and known equal observed resource budgets. Cross-SKU comparisons allow different
hardware models and describe whole platforms at matched budgets. Same-SKU history
also matches platform ID and known CPU/GPU model names in `platform_controls`.
Unknown/incompatible context gets a clear exclusion reason. Source SHA, image,
cache/storage and dependency equality are not gates. Volume normalization does
not remove differences in data difficulty, document lengths or duplicate rates.

`rolling-nightly-v3-measurement-contract` preserves the latest compatible attempt
per distinct scheduled campaign, up to five campaigns within 14 days, minimum
three, median estimated step time, increase **strictly above 10%**. Prior runs must
finish before the current run starts. Ad hoc/replay results retain their true
kind; never manufacture nightly history. The comparison normalizes each measured
runtime by its own input volume to the current scenario target. Accepted history
retains measured seconds/input alongside estimated seconds; `policy.basis` states
this. Missing history never blocks current estimates. There is no separate total
regression screen or causal/statistical claim.

The existing `comparison_policy` fields remain: `max_age_seconds` positive or null
(no age exclusion), `history_min_samples` positive integer or null (default3),
`regression_threshold_fraction` nonnegative or null (default0.10). Explicit
existing overrides remain visible. No new baseline-selection features are added.

## Capture and local validation

Supported scripts capture automatically using `--benchmark-results-path`; no
capture environment variables or extra CLI flag. Direct Python calls supply the
same `benchmark_results_path`; nested calls share the outer capture directory.
Compact metadata lives beside metrics; only a driver-written cost/limitations
record remains under `evidence/<unique-capture-id>/identity.json`. There are no
worker-side receipt files or shared-filesystem requirement for worker observations.
Processed dataset output directories are not used. Normal Curator pipelines outside
a benchmark do not activate observation. Existing imports of `WorkerMetadata` from
`nemo_curator.backends.base` remain supported.

Outside benchmarks, callers can use the same generic runtime facility:

```python
from nemo_curator.tasks.utils import TaskPerfUtils
from nemo_curator.utils.worker_metadata import collect_worker_metadata

with collect_worker_metadata() as collection_id:
    tasks = pipeline.run(executor=executor)
workers = TaskPerfUtils.collect_worker_metadata(tasks, collection_id)
```

The driver context is scoped and restored on exit; pipeline execution temporarily
serializes its collection ID onto stages and restores reused stages afterward.
Each worker metadata object caches its observation on its first successful batch
with surviving outputs. Records are attached to outputs and deduplicated by the
driver across worker/stage/collection identities. Backend-provided worker/node IDs
are retained where available, without interpreting backend-specific allocation objects.
Observations can be lost when a stage drops all outputs or replaces/discards task
metadata; zero samples means unknown, not a fabricated complete inventory. Carried
metadata adds serialization/payload cost per task, not just the once-per-worker
observation cost. There is no new collector actor, environment variable or probe.

Worker observations and task metadata transport remain inside the primary wall timer, never subtracted.
Driver metadata/observation and finalization are outside it. Recorded observation
sums are not wall time or exhaustive capture overhead; declaration construction
and serialization are also outside the primary timer. Errors preserve original outcomes and report evidence gaps;
lightweight declarations persist in params/entry.json even when observation fails.
CPU Ray-zero-GPU and explicit false-spilling startup fixes remain independent.

In an existing Curator environment/image:

```sh
python -m pytest --confcutdir=tests/benchmarking \
  tests/benchmarking/reporting/test_estimated_workflow.py \
  tests/benchmarking/scripts/test_benchmark_metadata.py -q
```

Tests cover saved declarations, tiny real reader/operator/writer round-trip,
independent scaling arithmetic, units/metrics, missing legacy data, resource
metadata versus execution policy, same-SKU/cross-SKU selection, bounded history,
original outcomes, incomplete HTML and escaped content. No schedule, launch,
hosted publication or external notification is installed by this renderer.

## Text-volume measurement timing

Normalization, heuristic/FastText filtering and exact/fuzzy removal retain version1
measurement contracts while the initial PR/MR are unmerged. Their primary timer covers the original processing pipeline
without text-counting stages. After that timer stops, a separate pass uses the same
executor and existing readers to reread the exact source-file groups recorded on
writer outputs and those written output files. It does not reselect input files,
regenerate IDs, rerun filters or modify the original returned tasks. The existing
one-output-task-per-input-batch assumption remains; missing or overlapping source
groups fail measurement rather than inventing a denominator. Fully removed batches
retain their input contribution through their empty output files.

`text_measurement_time_s` records this additional pass separately; it is excluded
from `time_taken_s` and throughput. Both passes still count toward the outer entry
timeout. The extra reads add storage traffic and job time, and can affect cache
state for subsequent jobs; counting after processing avoids warming the input cache
for that same primary measurement. This is not a cache-isolation guarantee. Source
and output files are assumed stable during the entry; no new content attestation
is performed. Earlier draft inline-counting runs are diagnostic evidence, not the initial
performance baseline. Start that baseline with fresh runs of the finalized
implementation and exclude the old draft runs from history manifests. Existing
history policy excludes ad hoc campaigns. Contract versions become compatibility
commitments after merge; draft revisions do not each need a version increment.
Identification registry-count aggregation was already outside the primary timer.

Driver metadata preparation/export remains outside the timer. Cached observations
from actual processing workers and their task-metadata transport remain inside it;
parallel observation durations are not subtracted from elapsed wall time.
