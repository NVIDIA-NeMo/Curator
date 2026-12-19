# NeMo Curator Benchmarking Framework

A comprehensive benchmarking framework for measuring and tracking the performance of NeMo Curator. This tool enables developers to ensure quality and performance by running standardized benchmark scripts in reproducible environments.

## Table of Contents

- [Quick Start](#quick-start)
- [Nightly Benchmark Ownership](#nightly-benchmark-ownership)
- [Concepts](#concepts)
- [Configuration](#configuration)
- [Running benchmarks and using the container](#running-benchmarks-and-using-the-container)
- [Audio Benchmark Matrix](#audio-benchmark-matrix)
- [Audio Benchmark Data Setup](#audio-benchmark-data-setup)
- [Granary Stage Benchmarks](#granary-stage-benchmarks)
- [Writing Benchmark Scripts](#writing-benchmark-scripts)
- [Sinks: Custom Reporting & Actions](#sinks-custom-reporting--actions)

---

## Quick Start

**1. Choose where Curator runs:**

For an installed Curator environment on the local machine (bare
metal), run the source-tree runner directly:

```bash
python benchmarking/run.py --help
```

For a Docker image, use the source-tree container helper. The standard
Curator image is the Curator-under-test; the benchmark tools come from
this checkout on the host:

```bash
python benchmarking/tools/container.py start \
  --image nvcr.io/nvidia/nemo-curator:latest \
  --name curator-benchmark \
  --config ./benchmarking/benchmarks.yaml
```

By default, the container can access all GPUs unless `GPUS` is set in the host
environment. See [Container Resources](#container-resources) to select GPUs and
set memory limits before starting it.

**2. Update config:**

Update the `host_path` values in the `paths` section of the YAML config file based on your preferences. In this example, we'll edit the YAML config `./benchmarking/benchmarks.yaml`

```yaml
paths:
  - name: results_path
    host_path: /path/where/results/are/stored
    # in this case, container_path defaults to /MOUNT/path/where/results/are/stored
  - name: datasets_path
    host_path: /path/to/datasets
    container_path: /datasets
  - name: model_weights_path
    host_path: /path/to/model_weights
    container_path: /model_weights
```

Keep `model_weights_path` configured when running benchmarks that consume
pre-staged model snapshots or caches, such as audio tagging.

**3. Run benchmarks:**

**Bare metal:** run directly in the environment containing Curator:

```bash
python benchmarking/run.py \
  --config ./benchmarking/benchmarks.yaml
```

**Container:** run from the host, targeting the container started in step 1:

```bash
python benchmarking/tools/container.py run \
  --container curator-benchmark \
  --config ./benchmarking/benchmarks.yaml
```

The start command runs `benchmarking/tools/setup_benchmark_env.sh` by default.
If the selected image is missing benchmark runtime dependencies, setup installs
`benchmarking/requirements.txt` and the required system tools inside the
container before the first run. Reuse that container for subsequent runs.

For a 4-GPU, 64-CPU GB200 environment, layer the SKU override after the full-suite
config in either run command. For example, on bare metal:

```bash
python benchmarking/run.py \
  --config ./benchmarking/benchmarks.yaml \
  --config ./benchmarking/4xGB200-64CPU.yaml
```

The 4xGB200-64CPU override updates resource counts, timeout values, known 4-GPU video
throughput thresholds, and workload-specific scaling settings. Other performance
requirements are inherited from `benchmarks.yaml` until 4xGB200-64CPU-specific
baselines are measured.
For container runs, this YAML override does not restrict Docker to four GPUs;
select the devices separately with `start --gpus` as described under
[Container Resources](#container-resources).

**4. View results:**

Results are written to the `results_path` specified in your
configuration, organized by session timestamp.

Task performance statistics are always aggregated into `metrics.json`. The
benchmark scripts default to saving full task objects in `tasks.pkl`. When
`save_tasks` is omitted globally and for an entry, the runner adds no retention
flag, preserving compatibility with custom scripts. The full-suite `benchmarks.yaml` explicitly
sets `save_tasks: false` to reduce retained artifacts. Set `save_tasks: true`
globally or within an individual entry to retain tasks for inspection. Entry
settings override the global setting in either direction. Scripts run directly
also save tasks by default; pass `--no-save-tasks` to opt out or `--save-tasks`
to enable retention explicitly. The runner passes the effective YAML setting
using these same CLI flags.

```yaml
save_tasks: false
entries:
  - name: alm_pipeline_xenna
    save_tasks: true
```

This override can be layered on top of the full-suite config. Task pickles can
be very large because they include data payloads, not just performance statistics.

Archived Ray and inference-server `.log` files larger than 10 MiB are stored as
`.log.gz` files, preserving their full contents. Read them with
`gzip -cd path/to/file.log.gz`. The default benchmark config uses INFO-level
Ray Data logging; an environment override can set `RAY_DATA_LOG_LEVEL: DEBUG`
for detailed debugging.

---

## Nightly Benchmark Ownership

Curator owns the benchmark workload: `benchmarking/benchmarks.yaml`,
the benchmark runner, benchmark scripts, data setup scripts, and local developer
tools such as `benchmarking/tools/container.py`.

The scheduled nightly run is orchestrated outside of the Curator repository by
CI infrastructure. That pipeline reads Curator's
`benchmarking/benchmarks.yaml` plus any selected SKU override config, generates
one scheduler job per enabled entry from the merged config, and starts each job
in a benchmark runtime environment.

An install override can also set a top-level `entry_filter` (a `--entries`
style expression). `build_benchmark_config_plan` in
`nemo_curator_benchmarking/config.py` and `benchmarking/run.py` both apply it,
so a generator that merges `audio-cpu.yaml` or `audio-tensorrt.yaml` schedules
only the entries valid on that install. Adding the CPU and TensorRT installs to
the nightly schedule (their images and override files) is configured in that CI
layer, outside Curator.

Each generated job invokes Curator's `benchmarking/run.py` for its assigned
entry. The jobs share a session name and results root so their per-entry outputs
are collected as one logical nightly benchmark session. The CI layer also
provides environment-specific path overrides, such as mapping the public
benchmark config's logical dataset and results paths to the storage locations
available in that runtime environment.

When a CI job starts in a container, it should run
`benchmarking/tools/setup_benchmark_env.sh` inside that container before
invoking `benchmarking/run.py`. That keeps Curator-specific benchmark
environment checks and setup steps in this repository instead of duplicating
them in orchestration code.

CI-only files that control job generation, path mapping, and runtime launch
behavior live in a CI orchestration repository outside Curator. Keeping those
files out of Curator lets benchmark infrastructure change independently of the
Curator source ref or prebuilt Curator image being benchmarked, which is
important for release-candidate and historical-image runs.

---

## Concepts

### Session

A **session** represents a single invocation of the benchmarking framework. Each session:
- Has a unique name with timestamp (e.g., `benchmark-run__2025-01-23__14-30-00`)
- Contains one or more benchmark entries
- Produces a session directory with results
- Captures environment metadata (system info, package versions, etc.)

### Scripts

**Benchmark scripts** are Python programs that:
- Reside in the `scripts/` directory
- Receive arguments from the framework (paths, parameters, etc.)
- Execute Curator operations and collect metrics
- Write standardized output files (params.json, metrics.json, tasks.pkl)
- Can be run standalone outside of the benchmark framework to debug problems, perform useful work, or be used as examples.
- Can be written by users to benchmark specific use cases.
- Are referenced in the YAML configuration as "entries" to be included in benchmark runs with specific options.

See [Writing Benchmark Scripts](#writing-benchmark-scripts) for details.

### Entry

An **entry** is a single benchmark run within a session. Each entry:
- Runs a specific benchmark script with defined arguments
- Has its own timeout, Ray configuration, sink configuration, pass/fail requirments, or can inherit from session-wide defaults
- Produces metrics, parameters, and run performance data
- Can reference datasets using template syntax
- Can pass additional data to sinks to provide for customized operations unique to the entry. For example, the `slack_sink` can accept additional metrics to report for an entry that other entries may not have.
- Can specify specific requirements that must be met in order to return a passing status. For example, an entry can require that a specific throughput metric meet or exceed a minimum value.

### Sinks

**Sinks** are pluggable modules that are called by the framework at various stages to allow for custom processing of benchmark data:
- Initialize at session start
- Process each entry's individual benchmark results
- Finalize at session end

Built-in sinks include:
- **Slack**: Post results to Slack channels

See [Sinks: Custom Reporting & Actions](#sinks-custom-reporting--actions) for details.

### Automation Helpers

Automation can use the same config loading and entry planning helpers as the
runner without importing `run.py` or installing a separate benchmark package.
From the repository root:

```bash
PYTHONPATH="$PWD/benchmarking${PYTHONPATH:+:$PYTHONPATH}" python - <<'PY'
from nemo_curator_benchmarking.config import build_benchmark_config_plan, merge_config_files

config = merge_config_files(["benchmarking/benchmarks.yaml"])
plan = build_benchmark_config_plan(config)
for entry in plan.entries:
    print(entry.name, entry.timeout_s)
PY
```

The helpers require PyYAML, but do not import Curator runtime dependencies.

## Configuration

### YAML Configuration Files

The framework uses one or more YAML files to configure benchmark sessions. Multiple configuration files are merged, allowing separation of concerns (e.g., machine-specific paths vs. benchmark definitions).

A useful pattern is to use multiple YAML files, where configuration that does not typically change is in one or more files, and user or machine-specific configuration is others.  For example, `my_paths_and_reports.yaml` could have results / datasets paths and personal sink settings (individual slack channel, etc.), and `release-benchmarks.yaml` could have the team-wide configuration containing the individual benchmark entries and performance requirements.

This can be especially useful during development. Benchmark configs, scripts,
and tutorials are copied from the host checkout into the container at start and
before each benchmark run, so most benchmark-only changes do not require an image rebuild. The
`--use-host-curator` flag is for testing local Curator library changes too; it
mounts the host checkout at `/opt/Curator`, replacing the Curator package from
the image.

An example of a development scenario using this pattern looks like this:
```bash
python benchmarking/tools/container.py start \
  --image nvcr.io/nvidia/nemo-curator:latest \
  --name curator-dev \
  --use-host-curator \
  --config ~/curator_benchmark_paths.yaml \
  --config ./benchmarking/release-benchmarks.yaml

python benchmarking/tools/container.py run \
  --container curator-dev \
  --config ~/curator_benchmark_paths.yaml \
  --config ./benchmarking/release-benchmarks.yaml
```

### Configuration Structure

```yaml
# Required: Paths to files and directories used by the benchmarks.
# Each entry must have a "name" and a "host_path". The name can be referenced elsewhere
# in the config using {name} placeholders (e.g. {datasets_path}).
# When running in Docker with benchmarking/tools/container.py, each path is
# automatically mounted into the container. An optional "container_path"
# overrides the default mount point (which is the host_path prefixed with
# "/MOUNT").
# An entry with name "results_path" is required.
paths:
  - name: results_path
    host_path: /path/to/results
  - name: datasets_path
    host_path: /path/to/datasets
    container_path: /datasets  # optional override
  - name: model_weights_path
    host_path: /path/to/model_weights
    container_path: /model_weights  # optional override

# Optional: Global timeout for entries that omit timeout_s (seconds)
default_timeout_s: 7200

# Optional: Maximum allowed effective timeout for any entry (seconds).
# Defaults to 14340 (3h59m).
max_timeout_s: 14340

# Optional: Free-text reason for the run, persisted in env.json and surfaced to sinks.
run_reason: "26.06 RC7 benchmarks"

# Optional: Resolved benchmark viewer URL, persisted in env.json and surfaced to sinks.
# Set either viewer_url or viewer_url_template, not both.
viewer_url: "http://viewer.example.com/run-viewer?dir=/path/to/results/session"

# Optional: Benchmark viewer URL template. Used when viewer_url is not set, and
# rendered after the session name/path are known. Supported placeholders are:
# {results_path}, {results_path_url}, {session_name}, {session_name_url},
# {session_path}, and {session_path_url}. The *_url forms are URL-encoded.
viewer_url_template: "http://viewer.example.com/run-viewer?dir={results_path_url}&run={session_name_url}"

# Optional: Delete scratch directories after each entry completes
# The path {session_entry_dir}/scratch is automatically created when an entry starts and can be used by benchmark
#scripts for writing temp files. This directory is automatically cleaned up on completion of the entry if
# delete_scratch is true.
delete_scratch: true

# Optional: Configure sinks for result processing
sinks:
  - name: slack
    enabled: true
    channel_id: ${SLACK_CHANNEL_ID}
    default_metrics: ["exec_time_s"]  # Metrics to report by default for all entries

# Optional: Global Ray settings inherited by all entries; per-entry ray sections override these values
ray:
  num_cpus: 64
  num_gpus: 8
  enable_object_spilling: false

# Optional: Global environment variables inherited by benchmark subprocesses.
# Per-entry environment sections add variables and override matching names.
environment:
  NCCL_DEBUG: WARN
  HF_HOME: "{model_weights_path}/hf_cache"

# Optional: Define datasets for template substitution
datasets:
  - name: common_crawl
    formats:
      - type: json
        path: "{datasets_path}/cc_sample"  # Can reference base paths
      - type: parquet
        path: "{datasets_path}/cc_sample"

# Required: List of benchmark entries to run
entries:
  - name: my_benchmark
    enabled: true  # Optional: Whether to run this entry (default: true)
    script: my_script.py
    args: >-
      --input {dataset:common_crawl,parquet}
      --output {session_entry_dir}/output
    timeout_s: 1800  # Optional: Override global timeout

    # Optional: Per-entry sink configuration
    sink_data:
      - name: slack
        additional_metrics: ["throughput_docs_per_sec", "num_documents_processed"]

    # Optional: Ray configuration for this entry
    ray:
      num_cpus: 32
      num_gpus: 1
      enable_object_spilling: false

    # Optional: Add or override environment variables for this entry subprocess.
    # This entry inherits NCCL_DEBUG from the top-level environment and overrides HF_HOME.
    environment:
      HF_HOME: "{session_entry_dir}/scratch/hf_cache"
      UCX_TLS: all

    # Optional: Requirements for the benchmark to pass
    requirements:
      - metric: throughput_docs_per_sec
        min_value: 100

    # Optional: Override global delete_scratch setting
    delete_scratch: false
```

Environment variables configured in YAML are merged into the current process
environment before each benchmark subprocess starts. Top-level `environment`
values apply to every entry. Entry-level `environment` values are merged on top
of the top-level values and override individual variables with the same name.
The full list of subprocess environment variable names is written to the
entry's `logs/stdouterr.log` before the command output starts. Values inherited
from the parent process are redacted by default. Values configured in YAML are
shown only when their variable names do not look secret-bearing; tokens,
passwords, credentials, keys, webhooks, and similar values are redacted.

### Passing Configuration Files

**Multiple config files:**

```bash
python benchmarking/run.py \
  --config config.yaml \
  --config paths.yaml \
  --config machine_specific.yaml
```

Files are merged in order using a deep recursive merge, so later files can override or extend specific nested values without replacing entire top-level keys. `benchmarking/benchmarks.yaml` is the complete full-suite reference config and is calibrated for the default 8-GPU H100 nightly environment. SKU-specific files such as `benchmarking/4xGB200-64CPU.yaml` should be passed after it to override only the values that differ for that environment.

**Merge behavior:**
- **Scalar values** (strings, numbers, booleans): later file wins.
- **Nested dicts**: merged recursively — only the keys present in the later file are updated.
- **Lists of dicts** (e.g. `entries`, `paths`, `requirements`, `sinks`): items are matched by their `name` key when present (the canonical identifier for most list items), falling back to the first key otherwise. If a matching item is found, it is merged recursively; if not, the item is appended. Use `name` in override files whenever possible to ensure reliable matching.

This makes it practical to write small override files that change only specific entries or requirements without duplicating the full configuration.

**Example — overriding a single entry's timeout and requirements:**

Base config (`benchmarks.yaml`) defines many entries including:
```yaml
entries:
  - name: domain_classification_xenna
    timeout_s: 1400
    requirements:
      - metric: throughput_docs_per_sec
        min_value: 3000
```

Override file (`my_overrides.yaml`) changes only that entry's timeout and requirement minimum:
```yaml
entries:
  - name: domain_classification_xenna
    timeout_s: 2000
    requirements:
      - metric: throughput_docs_per_sec
        min_value: 2000
```

Running with both files:
```bash
python benchmarking/run.py \
  --config benchmarks.yaml \
  --config my_overrides.yaml
```

Results in `domain_classification_xenna` using `timeout_s: 2000` and `min_value: 2000`, while all other entries remain unchanged.

**Session naming:**

```bash
python benchmarking/run.py \
  --config config.yaml \
  --session-name my-experiment-v2
```

**Benchmark viewer URL:**

To include a link to a benchmark run viewer in sinks such as Slack, pass a resolved URL with `--viewer-url`:

```bash
python benchmarking/run.py \
  --config config.yaml \
  --viewer-url "http://viewer.example.com/run-viewer?dir=/path/to/results/&run=my-session"
```

If part of the URL depends on the selected results path or session name, use `--viewer-url-template`. The template is rendered after the final session name and session path are known. When benchmarks run in a container with configured `host_path` / `container_path` mounts, path placeholders use the host-visible path so links work outside the container:

```bash
python benchmarking/run.py \
  --config config.yaml \
  --session-name my-session \
  --viewer-url-template "http://viewer.example.com/run-viewer?dir={results_path_url}&run={session_name_url}"
```

For a viewer that reads results from a remote host path, include the host in the template:

```bash
python benchmarking/run.py \
  --config config.yaml \
  --viewer-url-template "http://viewer.example.com:5050/run-viewer?dir=results-host%3A{results_path_url}%2F&run={session_name_url}"
```

Supported `--viewer-url-template` placeholders:

| Placeholder | Value |
| --- | --- |
| `{results_path}` | The configured results root directory, unmapped to the host-visible path when running in a container. |
| `{results_path_url}` | URL-encoded `results_path`. |
| `{session_name}` | The resolved session name, either from `--session-name` or the generated default. |
| `{session_name_url}` | URL-encoded `session_name`. |
| `{session_path}` | The full session result directory, equivalent to `{results_path}/{session_name}`, unmapped to the host-visible path when running in a container. |
| `{session_path_url}` | URL-encoded `session_path`. |

Use `results_path` when the viewer expects the results root and a separate `run` parameter. Use `session_path` when the viewer expects a single path directly to the session directory. Set either `viewer_url` or `viewer_url_template`, not both.

### Environment Variables

Configuration values can reference environment variables using `${VAR_NAME}` syntax:

```yaml
paths:
  - name: results_path
    host_path: "${HOME}/benchmarks/results"
sinks:
  - name: slack
    channel_id: ${SLACK_CHANNEL_ID}
```

### Template Substitution and Path Resolution

The framework supports several types of placeholders in configuration values:

**Path references** - Reference paths by their `name` from the `paths` section:

```yaml
datasets:
  - name: my_dataset
    formats:
      - type: parquet
        path: "{datasets_path}/subdir/data.parquet"
```

Any name defined in the `paths` section can be used as a placeholder. For example, if your `paths` section defines entries named `datasets_path` and `model_weights_path`, both `{datasets_path}` and `{model_weights_path}` are valid placeholders.

**Dataset references** - Reference datasets in entry arguments:

```yaml
args: --input {dataset:common_crawl,parquet}
```

Resolves to the path defined in the `datasets` section for that dataset and format.

**Session entry directory** - Reference the entry's runtime directory:

```yaml
args: --output {session_entry_dir}/results
```

Resolves to the entry's unique directory within the session (e.g., `/results/session-name__timestamp/entry-name/results`).

### Entry Configuration Details

**enabled**: Controls whether an entry is run (default: `true`). Useful for temporarily disabling entries without removing them from the configuration.

**sink_data**: Provides entry-specific configuration for sinks. For example, the Slack sink can accept `additional_metrics` to report metrics beyond the default set:

```yaml
sink_data:
  - name: slack
    additional_metrics: ["num_documents_processed", "throughput_docs_per_sec"]
```

**requirements**: Defines pass/fail criteria for the benchmark. If any requirement is not met, the entry is marked as failed:

```yaml
requirements:
  - metric: throughput_docs_per_sec
    min_value: 100
  - metric: peak_memory_gb
    max_value: 64
```

**ray**: Configures Ray resources. A global `ray` section can be defined at the top level of the configuration to set defaults inherited by all entries. Per-entry `ray` sections override individual keys from the global defaults.

Global defaults (applies to all entries unless overridden):
```yaml
ray:
  num_cpus: 64
  num_gpus: 8
  enable_object_spilling: false
```

Per-entry override (only the differing keys need to be specified):
```yaml
entries:
  - name: my_benchmark
    ray:
      num_gpus: 0  # overrides global num_gpus; num_cpus and enable_object_spilling inherit global values
```

---

## Running benchmarks and using the container

Use `python benchmarking/run.py` when Curator is already installed in the
current Python environment. Use `python benchmarking/tools/container.py` when
Curator is installed in a Docker image or an already-running Docker container.
The host running `container.py` needs Docker, Python, and PyYAML; the rest of
the benchmark runtime dependencies are checked and installed inside the
container.

### Bare-metal runs

Run the source-tree benchmark runner directly:

```bash
python benchmarking/run.py \
  --config benchmarking/benchmarks.yaml \
  --config /path/to/paths.yaml
```

Install `benchmarking/requirements.txt` in this environment when the runner is
missing benchmark-only Python packages such as `rich` or `slack_sdk`.
To check the current environment first:

```bash
bash benchmarking/tools/setup_benchmark_env.sh --check
```

### Reusable Docker container

Start a container from a standard Curator image:

```bash
python benchmarking/tools/container.py start \
  --image nvcr.io/nvidia/nemo-curator:latest \
  --name curator-benchmark \
  --config benchmarking/benchmarks.yaml \
  --config /path/to/paths.yaml
```

The start command mounts this checkout read-only at
`/tmp/.curator-benchmark-source`, copies only `benchmarking` and `tutorials` to
`/opt/curator-benchmark-source`, reads the supplied configs, and mounts
configured benchmark paths into the container. Config files outside this
checkout are mounted under `/MOUNT/...`. Pass all configs that introduce host
paths to `start`; Docker cannot add new mounts to an already-running container.
Source preparation also runs with `--setup-benchmark-env no`; that option skips
dependency installation, not the source copy.

Run one or more benchmark entries in that container:

```bash
python benchmarking/tools/container.py run \
  --container curator-benchmark \
  --config benchmarking/benchmarks.yaml \
  --config /path/to/paths.yaml \
  -- --entries score_filter_raydata
```

Use `--` before arguments that should be passed through to `benchmarking/run.py`.
Each `run` refreshes the benchmark scripts, configs, and tutorials from the mounted
checkout without reinstalling Curator or dependencies. If your edits add a dependency,
run environment setup again before benchmarking. Use one benchmark run at a time
per container, since runs share the runtime source copy.
When finished, remove the container with Docker:

```bash
docker rm -f curator-benchmark
```

### CPU-only audio (`audio_cpu`)

The nightly image installs the CUDA extras. To benchmark the CPU-only audio
install, build an image with the `audio_cpu` extra:

```bash
docker build -f docker/Dockerfile --build-arg CURATOR_EXTRA=audio_cpu \
  -t nemo_curator:audio_cpu .
```

Start the container without GPUs, then run the CPU-valid audio entries with the
`benchmarking/audio-cpu.yaml` override and your own paths file:

```bash
python benchmarking/tools/container.py start \
  --image nemo_curator:audio_cpu \
  --name curator-audio-cpu \
  --gpus none \
  --config benchmarking/benchmarks.yaml \
  --config benchmarking/audio-cpu.yaml \
  --config /path/to/paths.yaml

python benchmarking/tools/container.py run \
  --container curator-audio-cpu \
  --config benchmarking/benchmarks.yaml \
  --config benchmarking/audio-cpu.yaml \
  --config /path/to/paths.yaml
```

The override sets Ray GPUs to zero, disables the GPU stats recorder and sets
`entry_filter: "alm_pipeline or whisper_hallucination"`, so only the
`alm_pipeline_*` and `audio_whisper_hallucination_raydata` entries run; the
other audio entries run GPU stages. `--entries` and `--entries-exact` still
narrow the selection further.

### TensorRT audio (`audio_tensorrt`)

`benchmarking/audio-tensorrt.yaml` enables the entries that exercise TensorRT
paths and sets `entry_filter` so only those entries run. Run it in the Granary
tutorial image (see [Granary Stage Benchmarks](#granary-stage-benchmarks)) with
the engines staged under `{model_weights_path}/granary_metadata`:

```bash
python benchmarking/run.py \
  --config benchmarking/benchmarks.yaml \
  --config benchmarking/audio-tensorrt.yaml \
  --config /path/to/paths.yaml
```

`audio_model_stages_tensorrt_xenna` and `audio_model_stages_pytorch_xenna` run
the same Sortformer, Silero VAD and PANNs SED graph
(`benchmarking/audio_pipelines/model_stages.yaml`) on the same input with
TensorRT and PyTorch adapters and the same GPU reservations, so their
throughputs compare directly. Build the Sortformer bundle with
`build_sortformer_tensorrt_engine --output .../granary_metadata/sortformer_trt/sortformer.plan`
(see `tutorials/audio/sortformer/README.md`); the entry reads its
`sortformer.plan`, `sortformer.json` and `sortformer.sortformer_modules.py`.
The PyTorch entry loads `granary_metadata/sortformer.nemo`.

The CUDA install needs no override: `benchmarks.yaml` already targets the
default CUDA nightly image.

### Benchmark environment setup

`benchmarking/tools/setup_benchmark_env.sh` is the shared benchmark environment
setup entry point. It is used by `container.py start` and can also be run
directly by bare-metal users or scheduler orchestration before invoking
`benchmarking/run.py`.

```bash
bash benchmarking/tools/setup_benchmark_env.sh --check
bash benchmarking/tools/setup_benchmark_env.sh
```

`--check` verifies Curator workflow dependencies, benchmark Python
dependencies, and required system tools without copying sources or installing anything.
The default action prepares the source copy when the host mount is present, runs every
benchmark-compatible `install_*.sh` script in the selected `docker/common` directory,
installs `benchmarking/requirements.txt`, then checks again.

The legacy `install_etcd_nats.sh` and `install_h264_support.sh` helpers are not
part of this discovery contract. The former is used by the image build; the
latter is retained for existing standalone installation instructions.
Setup prefers the Curator-under-test checkout when it includes this benchmark
setup entry point. For older checkouts, it warns and uses the benchmark-source
`docker/common` installers instead.

`CURATOR_BENCHMARK_CURATOR_REPO_DIR` must point at the full Curator-under-test
source checkout. Container runs set it to `/opt/Curator`; bare-metal users
should set it when benchmark configs use `{curator_repo_dir}` placeholders or
when setup needs Curator-under-test dependency scripts.

`start` runs setup by default. `run` assumes the existing container was already
prepared. Use the `check` command to verify a reusable container explicitly.
Both Docker helpers and standalone install-mode setup use
`benchmarking/tools/prepare_benchmark_source.py` for source preparation. Bare-metal
runs use their checkout directly and do not need a source copy.

To force or skip setup:

```bash
python benchmarking/tools/container.py start --setup-benchmark-env yes ...
python benchmarking/tools/container.py start --setup-benchmark-env no ...
```

### Shell and checks

Open an interactive shell:

```bash
python benchmarking/tools/container.py shell --container curator-benchmark
```

Run a command in the container:

```bash
python benchmarking/tools/container.py shell --container curator-benchmark -- \
  python -c 'import nemo_curator; print(nemo_curator.__version__)'
```

Check whether a running container has the expected benchmark runtime
dependencies:

```bash
python benchmarking/tools/container.py check --container curator-benchmark
```

### Container Resources

Set container resources with `container.py start`:

| Option | Default | Purpose |
|---|---|---|
| `--gpus` | Host `GPUS` environment variable, otherwise `all` | GPU devices exposed to Docker. Use `none` to request no GPUs. |
| `--container-memory` | Detected memory, capped at 2 TiB | Container memory limit, in bytes. |
| `--shm-size` | Half the selected container memory limit | Size of `/dev/shm`, in bytes. |

Memory arguments accept integer byte counts, not values such as `400g`. The helper
currently has no CPU-limit option. YAML CPU counts configure benchmark usage;
they do not impose a Docker CPU limit.

For example, expose host GPUs 0 and 1:

```bash
python benchmarking/tools/container.py start \
  --image nvcr.io/nvidia/nemo-curator:latest \
  --name curator-benchmark \
  --gpus '"device=0,1"' \
  --config benchmarking/benchmarks.yaml \
  --config /path/to/two-gpu-overrides.yaml
```

The GPU value is passed directly to Docker's `--gpus` flag. Preserve the nested
quotes around comma-separated device selections, as shown above.

Docker controls the resources available to the container; YAML configures what
the benchmarks use. Selecting fewer GPUs does not automatically scale workers,
workloads, timeouts, or requirements. Use a YAML override appropriate for the
hardware exposed to the container.

Resource options apply to `start`, not `run`. To change them through this helper,
recreate the container with the new settings.

---

## Audio Benchmark Matrix

Each audio processor family, the install it needs, the executors it is
benchmarked on, and who owns the entries. "Nightly" is the state in
`benchmarks.yaml`; disabled entries are registered so a site override can
enable them with `enabled: true`. Owners are the `ping_on_failure` contacts of
the entries; entries without an earlier contact default to the first audio
code owner in `.github/CODEOWNERS`.

| Entries | Processor family | Install | Executors | GPUs | aarch64 (GB200) | Nightly | Owner |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `alm_pipeline_*` | ALM window builder and overlap | `audio_cpu` or `audio_cuda12` | Xenna, Ray Data | 0 | Yes (pure Python) | Enabled; CPU run via `audio-cpu.yaml` | Aaftab V |
| `audio_sortformer_*` | Sortformer diarization (NeMo) | `audio_cuda12` | Xenna, Ray Data | 1 per worker | No: `nemo_toolkit` is x86_64-only | Enabled | Aaftab V |
| `audio_librispeech_*` | NeMo ASR, WER, duration filter | `audio_cuda12` | Xenna (Ray Data disabled) | 1 per worker | No: `nemo_toolkit` | Xenna enabled | Aaftab V |
| `audio_readspeech_*` | VAD, band filter, UTMOS, SIGMOS, speaker separation | `audio_cuda12` | Xenna, Ray Data | 0.5-1 per filter | No: speaker separation uses NeMo Sortformer | Enabled | Shubham Bhawsar |
| `audio_tagging_tts_*` | PyAnnote diarization, NeMo ASR alignment, SQUIM, bandwidth | `audio_cuda12` | Xenna, Ray Data | 1 per model | No: `pyannote-audio`, `nemo_toolkit` | Enabled | Sushmitha Deva |
| None | Granary metadata, ASR and text stages | Granary tutorial images | Xenna, Ray Data | - | - | Not registered; run by hand, see [Granary Stage Benchmarks](#granary-stage-benchmarks) | - |
| `audio_whisper_hallucination_raydata` | Whisper hallucination text filter (after reading durations from file headers) | `audio_cpu` or `audio_cuda12` | Ray Data | 0 | Yes (pure Python) | Enabled; CPU run via `audio-cpu.yaml` | Aaftab V |
| `audio_model_stages_{pytorch,tensorrt}_xenna` | Sortformer, Silero VAD, PANNs SED: PyTorch vs TensorRT | Granary tutorial image | Xenna | 1 per model (VAD reserves 4 GB) | No: `nemo_toolkit`, `tensorrt` | Disabled; enabled by `audio-tensorrt.yaml` | Aaftab V |
| `audio_lid_whisperx_vad_xenna` | WhisperX VAD, SpeechBrain language identification | `audio_cuda12` | Xenna | 1 per model | No: `whisperx`, `speechbrain` | Disabled | Aaftab V |
| `audio_faster_whisper_raydata` | Faster-Whisper ASR | `audio_cuda12` | Ray Data | 1 | Not checked | Disabled | Aaftab V |
| `audio_qwen3_asr_raydata` | Qwen3-ASR | `audio_cuda12` | Ray Data | 1 | No: `qwen-asr` | Disabled | Aaftab V |
| `audio_mfa_alignment_raydata` | MFA forced alignment | `audio_cpu` plus the `mfa` binary | Ray Data | 0 | Not checked | Disabled | Aaftab V |
| `audio_chatterbox_tts_raydata` | Chatterbox TTS | `audio_cuda12` | Ray Data | 1 | Not checked | Disabled | Aaftab V |
| None | Disfluency WER guard (`DisfluencyWerGuardStage`) | `audio_cpu` | - | 0 | - | No benchmark yet | - |
| None | Conversation merging (`MergeConversationSDPStage`) | `audio_cpu` | - | 0 | - | No benchmark yet | - |
| None | NeMo speech tarred I/O (`NeMoSpeechReaderStage`, `NeMoSpeechWriterStage`, `NeMoSpeechDiscoveryStage`) | `audio_cpu` | - | 0 | - | No benchmark yet | - |
| None | Manifest group export (`ManifestGroupExportStage`) | `audio_cpu` | - | 0 | - | No benchmark yet | - |
| None | Segment extraction (`SegmentExtractionStage`) | `audio_cpu` | - | 0 | - | No benchmark yet | - |
| None | Text normalization (`InverseTextNormalizationStage`, `ChineseConversionStage`) | `audio_cpu` | - | 0 | - | No benchmark yet | - |
| None | Indic Conformer hybrid ASR, PyTorch and TensorRT (`InferenceIndicConformerHybridStage`) | `audio_cuda12` / `audio_tensorrt` | - | 1 | - | No benchmark yet | - |
| None | ALM pretraining data (`nemo_curator/stages/audio/alm/pretrain`) | `audio_cpu` | - | 0 | - | No benchmark yet | - |
| None | Audio folder source (`CreateInitialManifestAudioFolderStage`) | `audio_cpu` | - | 0 | - | No benchmark yet | - |
| None | Channel count and sample-rate filters (`ChannelCountStage`, `SampleRateFilterStage`) | `audio_cpu` | - | 0 | - | No benchmark yet | - |
| None | FLEURS manifest creation (`CreateInitialManifestFleursStage`, data preparation) | `audio_cpu` | - | 0 | - | No benchmark yet | - |

The aarch64 column follows the `platform_machine == 'x86_64'` markers in
`pyproject.toml`; it has not been confirmed with a GB200 run. Entries marked
"No" are expected to fail at import on aarch64 even though
`4xGB200-64CPU.yaml` sets their timeouts.

Processor families with no dedicated script run through
`scripts/audio_yaml_pipeline_benchmark.py`: it loads a tutorial `pipeline.yaml`
(or one under `benchmarking/audio_pipelines/` when no tutorial YAML exists)
with `nemo_curator.config.run`, applies `--set key=value` overrides, and fails
when the output manifest has no rows. Entries registered disabled have not had
a GPU run yet; enable them once one confirms their inputs and models.

Throughput limits are ordinary `requirements` with a `min_value` on a
`throughput_*` metric. Set them at about half of a baseline measured on the
entry's own input and timer, say in a comment which input that was, override
them per SKU in an override file, and leave a `TODO` comment where no such
baseline exists yet.

## Audio Benchmark Data Setup

Audio benchmarks that depend on external corpora use the same two-layer setup:

1. The benchmark runner executes each configured
   `benchmarking/data_prep/prepare_*_data.py` entry before the benchmarks to
   populate or reuse persistent paths under `{datasets_path}` and, when needed,
   `{model_weights_path}`.
2. Run nightly entries from the staged data and local model paths so the
   benchmark itself never downloads inputs during the scheduled run. Entries
   that support a standalone download fallback also pass `--no-auto-download`.

Benchmarks that expose a standalone auto-download path keep it for ad hoc local
debugging only. That fallback stages into `{session_entry_dir}/scratch` or a
local scratch path and uses a stable Hugging Face cache to avoid re-fetching
blobs across reruns, but it is not the nightly path.

The `data_setups` section of `benchmarks.yaml` holds the checked-in audio
setup, so every `benchmarking/run.py` invocation, including each per-entry
nightly job, loads it without an extra config. A setup stages the dataset of the
same name and runs only when a selected entry references that dataset with
`{dataset:<name>,<format>}`; the runner logs the setups it skips and warns
about any setup whose name matches no dataset, since no entry can select it.
`benchmarking/nightly-data-setup.yaml` is kept as an empty stub so older
command lines that still pass it keep working. Setups reuse existing
versioned manifests or download and stage data into the configured paths before
the benchmark entries start. Jobs that share `datasets_path` take a
`.<setup name>.setup.lock` file there, so concurrent jobs wait for one staging
run and then reuse its output. A job waits for the lock at most the setup's
`timeout_s`. When the lock file cannot be opened (read-only `datasets_path`,
another user's lock file) or the filesystem has no `flock` support, the runner
warns and stages without a lock; across nodes, the lock only serializes jobs
when the filesystem provides cluster-wide `flock` (for example Lustre `flock`,
not `localflock`). The first staging run can take much longer than the entry
itself and is not covered by the entry's `timeout_s`.

A failed setup does not stop the session: entries that reference its dataset
are reported to the sinks as failed without running, and the other entries
still run.

Current audio setup commands:

```bash
python benchmarking/data_prep/prepare_librispeech_data.py \
  --output-path {datasets_path}/librispeech_all_train_750h_71cacbfb \
  --cache-dir {datasets_path}/_hf_cache/librispeech \
  --hf-repo-id openslr/librispeech_asr \
  --hf-revision 71cacbfb7e2354c4226d01e70d77d5fca3d04ba1 \
  --hf-config all \
  --hf-split train.clean.100+train.clean.360+train.other.500 \
  --target-audio-hours 750.0

python benchmarking/data_prep/prepare_librispeech_data.py \
  --output-path {datasets_path}/qwen_omni_asr_librispeech_clean_5h_71cacbfb \
  --cache-dir {datasets_path}/_hf_cache/librispeech \
  --hf-repo-id openslr/librispeech_asr \
  --hf-revision 71cacbfb7e2354c4226d01e70d77d5fca3d04ba1 \
  --hf-config all \
  --hf-split train.clean.100 \
  --target-audio-hours 5.0

python benchmarking/data_prep/prepare_audio_tagging_data.py \
  --output-path {datasets_path}/audio_tagging_ami_sdm_8cdaae2_30h_max60m \
  --min-audio-hours 30 --max-meeting-duration-minutes 60 \
  --model-output-path {model_weights_path}/audio_tagging/pyannote-speaker-diarization-community-1_8a52737

python benchmarking/data_prep/prepare_alm_data.py \
  --output-path {datasets_path}/alm_ami_sdm_8cdaae2

python benchmarking/data_prep/prepare_audio_sortformer_data.py \
  --output-path {datasets_path}/audio_sortformer_librispeech_450h_1800x15m_71cacbfb \
  --model-output-path {model_weights_path}/audio_sortformer/diar_streaming_sortformer_4spk-v2.1.nemo

python benchmarking/data_prep/prepare_readspeech_data.py \
  --output-path {datasets_path}/read_speech \
  --num-parts 3 \
  --expected-wav-count 43354 \
  --expected-wav-bytes 20011661694 \
  --expected-inventory-sha256 ac097a3d4187d8e0e82fab14c8d0a59c0ab6f9de47f8784f2638054580232c20
```

The setup pins each Hugging Face revision and selects the configured workload
scale in one pass. Timed entries consume these versioned paths and validate
pipeline outputs without rescanning or downloading the staged corpus.

#### Audio workload summary

The ReadSpeech setup reuses staging only when its file count, byte count, and
relative-path inventory match the configured cohort. It automatically stages,
validates, and publishes a replacement when an older or incomplete cohort is
present.

| Workload | Before | Current result and target decision |
| --- | --- | --- |
| LibriSpeech ASR | Full English FLEURS, 7.4908h: Xenna 92.45s, Ray Data 143.92s | Shared 750h `openslr/librispeech_asr` manifest (CC BY 4.0), 217,974 unique clips with no repeated rows. |
| Audio tagging | Three AMI meetings: 100s; synthetic 8× repeat entry: 243s | 56 unique AMI SDM meetings / 30.2032h: 12m02s wall / 11m45s processing. Target achieved with real data; the repeat entry and repeat-factor support were removed |
| ALM | Ticket baselines: Ray Data 65s, Xenna 187s | Full AMI metadata (168 meetings / 82,063 segments / 96.41 timeline hours): Ray Data 32.37s, Xenna 38.72s. CPU-only, so the 8-GPU target does not apply |
| ReadSpeech | Ticket baselines: Xenna 315s; Ray Data did not finish when checked | Three DNS ReadSpeech parts (43,354 WAV files / 18.63 GB / ~57h), 48 kHz full-band on 8× H100: Xenna 732.18s wall / 711.52s processing; Ray Data 4314.47s wall / 4285.61s processing. Xenna target achieved. |

---

## Granary Stage Benchmarks

Three scripts each run the stage YAML given as `--yaml-config` on the executor given as `--executor` (`ray_data` or
`xenna`; without it, the YAML's `backend`), from `tutorials/audio/granary_v2` (English and European) or
`tutorials/audio/granary_v3_indic` (Indic), so a run measures one stage on one Ray cluster. Every other setting comes
from the stage YAML as written. Each run writes into `<benchmark-results-path>/results`, and the next stage's run reads
that output as its `--input-manifest`:

| Script | `--yaml-config` | `--input-manifest` | Output in `results/` |
| --- | --- | --- | --- |
| `audio_granary_metadata_benchmark.py` | a tree's `metadata/pipeline.yaml` | staged recordings | `metadata.jsonl`, Opus clips, RTTM files |
| `audio_qwen_omni_asr_benchmark.py` | an ASR group's `pipeline.yaml` (`granary_v2/asr_pipeline/<group>/` or `granary_v3_indic/asr_pipeline/`) | the tree's `metadata.jsonl` | the group's `<stem>_asr.jsonl` |
| `audio_text_llm_benchmark.py` | a tree's `text_pipeline/pipeline.yaml` | the ASR output | `<stem>.jsonl` |

`--max-input-hours` sizes each stage on its own: the run takes input rows in a fixed shuffled order (seed 0, so every
source in the input shows up) until it has that many audio hours, writes them to `input/` under its results path, and
runs on them. Without it, a run takes its whole input.

The text benchmark starts the YAML's inference server (NVIDIA Dynamo) before its run and reports the start-up separately
as `inference_server_startup_s`. The benchmarks have no entries or enablement overlay in the standard nightly matrix.
The commands below run from the repository root on one node with eight H100 80 GB GPUs (the YAMLs' default allocation),
inside `curator-granary-full` for the `granary_v2` YAMLs and the `granary_v3_indic` text YAML, and
`curator-granary-indic` for the `granary_v3_indic` metadata and ASR YAMLs, each built as its tutorial README describes.
They use these mount points: `/models` holds the models prepared as in the [English and
European](../tutorials/audio/granary_v2/metadata/README.md) or
[Indic](../tutorials/audio/granary_v3_indic/README.md) README, `/datasets` the cohorts, `/results` the results and
`/cache` the text stage's compilation cache, which later runs reuse.

`data_prep/prepare_audio_granary_data.py` stages each ASR group's cohort from open, ungated Hugging Face parquet or
`.tar.gz` data at pinned revisions; it is not part of the nightly data setup. Each `--source` is one language's files;
every source supplies an equal share of `--target-audio-hours`, longest recordings first, so the smallest source sets
a cohort's size. The manifest has `audio_item_id`, `audio_filepath` and `duration` (no recording transcript: VAD clips
would inherit it as a label), and `sources.json` beside it records the `--source` list: a rerun reuses an existing
`--output-path` only for the same sources and at most the hours it holds.

```bash
LIBRISPEECH='hf://datasets/openslr/librispeech_asr@71cacbfb7e2354c4226d01e70d77d5fca3d04ba1'
MLS='hf://datasets/facebook/multilingual_librispeech@2e83e61823b4c47dcbcb1980bb88601274127609'
FLEURS='hf://datasets/google/fleurs@168de341b3db6859a9bac1c50a2ef5e3b47647e0'
NEYSHEKAR='hf://datasets/shekar-ai/Neyshekar@781130530b8e229699122d4eba89721d1e5e521a'
YODAS_GRANARY='hf://datasets/espnet/yodas-granary@969944574ea3f37890beaf67ea651e160cfaf043'
YODAS2='hf://datasets/espnet/yodas2.1@1b8ee741784192802c676d3a168eb5f6bbda5059'
LIEPA3='hf://datasets/Digisensus/lithuanian-phone-speech-liepa-3-429h-punctuated@3a5403cff6377e2274a0fc6bb275ecb41ecd0352'
PORJAI='hf://datasets/CMKL/Porjai-Thai-voice-dataset-central@b4fbcbb638b6942399afad9871297032e6c6eb89'
KATHBATH='hf://datasets/astaxmjyorewa/indic-asr-ccby@327e5980f50ae6720ad6fb3048681953faafa258/data/kathbath'

python benchmarking/data_prep/prepare_audio_granary_data.py \
  --output-path /datasets/audio_granary_full_en_librispeech_other_370h_71cacbfb --cache-dir /datasets/_hf_cache \
  --target-audio-hours 370 --source "$LIBRISPEECH/all/train.other.500/*.parquet"

python benchmarking/data_prep/prepare_audio_granary_data.py \
  --output-path /datasets/audio_granary_full_european_qwen_omni_mls_it_es_fr_600h_2e83e618 \
  --cache-dir /datasets/_hf_cache --target-audio-hours 600 --source "$MLS/italian/[dt]*.parquet" \
  --source "$MLS/spanish/train-0000[0-7]-of-00030.parquet" --source "$MLS/french/train-0000[0-7]-of-00034.parquet"

python benchmarking/data_prep/prepare_audio_granary_data.py \
  --output-path /datasets/audio_granary_full_european_parakeet_v3_pl_hu_226h_2e83e618_96994457 \
  --cache-dir /datasets/_hf_cache --target-audio-hours 226 --source "$MLS/polish/train-*.parquet" \
  --source "$YODAS_GRANARY/data/pl000/ast/000000[01]?.parquet" --source "$YODAS_GRANARY/data/hu000/ast/*.parquet"

python benchmarking/data_prep/prepare_audio_granary_data.py \
  --output-path /datasets/audio_granary_full_european_whisper_uk_lt_230h_96994457_3a5403cf \
  --cache-dir /datasets/_hf_cache --target-audio-hours 230 \
  --source "$YODAS_GRANARY/data/uk000/ast/000000[0-2]?.parquet" --source "$LIEPA3/data/train-000[01]?-*.parquet"

python benchmarking/data_prep/prepare_audio_granary_data.py \
  --output-path /datasets/audio_granary_full_qwen_asr_whisper_th_fa_196h_b4fbcbb6_78113053 \
  --cache-dir /datasets/_hf_cache --target-audio-hours 196 --source "$PORJAI/data/train-0000[0-3]-*.parquet" \
  --source "$NEYSHEKAR/data/*.parquet"

python benchmarking/data_prep/prepare_audio_granary_data.py \
  --output-path /datasets/audio_granary_full_whisper_qwen_asr_ms_tl_48h_168de341_1b8ee741 \
  --cache-dir /datasets/_hf_cache --target-audio-hours 48 --source "$FLEURS/ms_my/*/*.parquet" \
  --source "$FLEURS/fil_ph/*/*.parquet" --source "$YODAS2/data/ms000/audio/0000000[0-3].tar.gz" \
  --source "$YODAS2/data/ms000/audio/0000000[4-7].tar.gz"

python benchmarking/data_prep/prepare_audio_granary_data.py \
  --output-path /datasets/audio_granary_full_indic_kathbath_10lang_270h_327e5980 --cache-dir /datasets/_hf_cache \
  --target-audio-hours 270 --source "$KATHBATH/bn/train-0000[0-3].parquet" \
  --source "$KATHBATH/gu/train-0000[0-3].parquet" --source "$KATHBATH/kn/train-0000[0-3].parquet" \
  --source "$KATHBATH/ml/train-0000[0-3].parquet" --source "$KATHBATH/mr/train-0000[0-3].parquet" \
  --source "$KATHBATH/or/train-0000[0-3].parquet" --source "$KATHBATH/pa/train-0000[0-3].parquet" \
  --source "$KATHBATH/ta/train-0000[0-3].parquet" --source "$KATHBATH/te/train-0000[0-3].parquet" \
  --source "$KATHBATH/ur/train-0000[0-3].parquet"
```

Each `--max-input-hours` below caps that stage's input; every group's metadata output came out below its ASR cap, so
each ASR stage ran on all of it. On 8 H100s (2026-12-09) these commands took 8 to 212 minutes per metadata run, 11 to
77 per ASR run and 27 to 110 per text run (without the text server's start-up); each tutorial README's
observed-throughput section has its runs.

| ASR group | Cohort (licences) | Metadata | ASR | Text |
| --- | --- | ---: | ---: | ---: |
| `en_qwen_omni_qwen_asr` | 370 h, LibriSpeech `train.other.500` (CC-BY-4.0) | all | 347 h | 130 h |
| `european_qwen_omni_qwen_asr` | 600 h, MLS Italian, Spanish and French (CC-BY-4.0) | all | 471 h | 127 h |
| `european_parakeet_v3_whisper` | 226 h, MLS Polish (CC-BY-4.0), YODAS-Granary Polish and Hungarian (CC-BY-3.0) | all | 212 h | 153 h |
| `european_whisper_parakeet_v3` | 230 h, YODAS-Granary Ukrainian (CC-BY-3.0), Liepa-3 Lithuanian (CC-BY-4.0) | all | 165 h | 122 h |
| `th_fa_qwen_asr_whisper` | 196 h, Porjai Thai (CC-BY-SA-4.0), Neyshekar Persian (CC0-1.0) | all | 90 h | all |
| `ms_tl_whisper_qwen_asr` | 48 h, FLEURS Malay and Filipino, YODAS2 Malay (CC-BY-4.0) | all | all | all |
| `indic` | 270 h, Kathbath in 10 Indic languages (CC-BY-4.0) | 180 h | 172 h | 139 h |

Run a group's commands in order. On Xenna, add `--executor=xenna` to each command; the cohort, caps and everything
else stay the same. Each script stops the Ray cluster it started by ending its GCS process, and some of the cluster's
workers can outlive it, still holding GPU memory that the next stage then lacks; `ray stop --force` between the
commands stops them, along with any other Ray process on the node.

`en_qwen_omni_qwen_asr`:

```bash
python benchmarking/scripts/audio_granary_metadata_benchmark.py \
  --yaml-config=tutorials/audio/granary_v2/metadata/pipeline.yaml \
  --benchmark-results-path=/results/en_qwen_omni_qwen_asr_metadata --model-dir=/models \
  --input-manifest=/datasets/audio_granary_full_en_librispeech_other_370h_71cacbfb/manifest.jsonl
ray stop --force
python benchmarking/scripts/audio_qwen_omni_asr_benchmark.py \
  --yaml-config=tutorials/audio/granary_v2/asr_pipeline/en_qwen_omni_qwen_asr/pipeline.yaml \
  --benchmark-results-path=/results/en_qwen_omni_qwen_asr_asr --model-dir=/models --max-input-hours=347 \
  --input-manifest=/results/en_qwen_omni_qwen_asr_metadata/results/metadata.jsonl
ray stop --force
python benchmarking/scripts/audio_text_llm_benchmark.py \
  --yaml-config=tutorials/audio/granary_v2/text_pipeline/pipeline.yaml \
  --benchmark-results-path=/results/en_qwen_omni_qwen_asr_text --model-dir=/models --cache-root=/cache/compilation \
  --max-input-hours=130 --input-manifest=/results/en_qwen_omni_qwen_asr_asr/results/english_asr.jsonl
```

`european_qwen_omni_qwen_asr`:

```bash
python benchmarking/scripts/audio_granary_metadata_benchmark.py \
  --yaml-config=tutorials/audio/granary_v2/metadata/pipeline.yaml \
  --benchmark-results-path=/results/european_qwen_omni_qwen_asr_metadata --model-dir=/models \
  --input-manifest=/datasets/audio_granary_full_european_qwen_omni_mls_it_es_fr_600h_2e83e618/manifest.jsonl
ray stop --force
python benchmarking/scripts/audio_qwen_omni_asr_benchmark.py \
  --yaml-config=tutorials/audio/granary_v2/asr_pipeline/european_qwen_omni_qwen_asr/pipeline.yaml \
  --benchmark-results-path=/results/european_qwen_omni_qwen_asr_asr --model-dir=/models --max-input-hours=471 \
  --input-manifest=/results/european_qwen_omni_qwen_asr_metadata/results/metadata.jsonl
ray stop --force
python benchmarking/scripts/audio_text_llm_benchmark.py \
  --yaml-config=tutorials/audio/granary_v2/text_pipeline/pipeline.yaml \
  --benchmark-results-path=/results/european_qwen_omni_qwen_asr_text --model-dir=/models \
  --cache-root=/cache/compilation --max-input-hours=127 \
  --input-manifest=/results/european_qwen_omni_qwen_asr_asr/results/european_qwen_omni_asr.jsonl
```

`european_parakeet_v3_whisper`:

```bash
python benchmarking/scripts/audio_granary_metadata_benchmark.py \
  --yaml-config=tutorials/audio/granary_v2/metadata/pipeline.yaml \
  --benchmark-results-path=/results/european_parakeet_v3_whisper_metadata --model-dir=/models \
  --input-manifest=/datasets/audio_granary_full_european_parakeet_v3_pl_hu_226h_2e83e618_96994457/manifest.jsonl
ray stop --force
python benchmarking/scripts/audio_qwen_omni_asr_benchmark.py \
  --yaml-config=tutorials/audio/granary_v2/asr_pipeline/european_parakeet_v3_whisper/pipeline.yaml \
  --benchmark-results-path=/results/european_parakeet_v3_whisper_asr --model-dir=/models --max-input-hours=212 \
  --input-manifest=/results/european_parakeet_v3_whisper_metadata/results/metadata.jsonl
ray stop --force
python benchmarking/scripts/audio_text_llm_benchmark.py \
  --yaml-config=tutorials/audio/granary_v2/text_pipeline/pipeline.yaml \
  --benchmark-results-path=/results/european_parakeet_v3_whisper_text --model-dir=/models \
  --cache-root=/cache/compilation --max-input-hours=153 \
  --input-manifest=/results/european_parakeet_v3_whisper_asr/results/european_parakeet_v3_asr.jsonl
```

`european_whisper_parakeet_v3`:

```bash
python benchmarking/scripts/audio_granary_metadata_benchmark.py \
  --yaml-config=tutorials/audio/granary_v2/metadata/pipeline.yaml \
  --benchmark-results-path=/results/european_whisper_parakeet_v3_metadata --model-dir=/models \
  --input-manifest=/datasets/audio_granary_full_european_whisper_uk_lt_230h_96994457_3a5403cf/manifest.jsonl
ray stop --force
python benchmarking/scripts/audio_qwen_omni_asr_benchmark.py \
  --yaml-config=tutorials/audio/granary_v2/asr_pipeline/european_whisper_parakeet_v3/pipeline.yaml \
  --benchmark-results-path=/results/european_whisper_parakeet_v3_asr --model-dir=/models --max-input-hours=165 \
  --input-manifest=/results/european_whisper_parakeet_v3_metadata/results/metadata.jsonl
ray stop --force
python benchmarking/scripts/audio_text_llm_benchmark.py \
  --yaml-config=tutorials/audio/granary_v2/text_pipeline/pipeline.yaml \
  --benchmark-results-path=/results/european_whisper_parakeet_v3_text --model-dir=/models \
  --cache-root=/cache/compilation --max-input-hours=122 \
  --input-manifest=/results/european_whisper_parakeet_v3_asr/results/european_whisper_asr.jsonl
```

`th_fa_qwen_asr_whisper`:

```bash
python benchmarking/scripts/audio_granary_metadata_benchmark.py \
  --yaml-config=tutorials/audio/granary_v2/metadata/pipeline.yaml \
  --benchmark-results-path=/results/th_fa_qwen_asr_whisper_metadata --model-dir=/models \
  --input-manifest=/datasets/audio_granary_full_qwen_asr_whisper_th_fa_196h_b4fbcbb6_78113053/manifest.jsonl
ray stop --force
python benchmarking/scripts/audio_qwen_omni_asr_benchmark.py \
  --yaml-config=tutorials/audio/granary_v2/asr_pipeline/th_fa_qwen_asr_whisper/pipeline.yaml \
  --benchmark-results-path=/results/th_fa_qwen_asr_whisper_asr --model-dir=/models --max-input-hours=90 \
  --input-manifest=/results/th_fa_qwen_asr_whisper_metadata/results/metadata.jsonl
ray stop --force
python benchmarking/scripts/audio_text_llm_benchmark.py \
  --yaml-config=tutorials/audio/granary_v2/text_pipeline/pipeline.yaml \
  --benchmark-results-path=/results/th_fa_qwen_asr_whisper_text --model-dir=/models --cache-root=/cache/compilation \
  --input-manifest=/results/th_fa_qwen_asr_whisper_asr/results/qwen_asr_whisper_asr.jsonl
```

`ms_tl_whisper_qwen_asr`:

```bash
python benchmarking/scripts/audio_granary_metadata_benchmark.py \
  --yaml-config=tutorials/audio/granary_v2/metadata/pipeline.yaml \
  --benchmark-results-path=/results/ms_tl_whisper_qwen_asr_metadata --model-dir=/models \
  --input-manifest=/datasets/audio_granary_full_whisper_qwen_asr_ms_tl_48h_168de341_1b8ee741/manifest.jsonl
ray stop --force
python benchmarking/scripts/audio_qwen_omni_asr_benchmark.py \
  --yaml-config=tutorials/audio/granary_v2/asr_pipeline/ms_tl_whisper_qwen_asr/pipeline.yaml \
  --benchmark-results-path=/results/ms_tl_whisper_qwen_asr_asr --model-dir=/models \
  --input-manifest=/results/ms_tl_whisper_qwen_asr_metadata/results/metadata.jsonl
ray stop --force
python benchmarking/scripts/audio_text_llm_benchmark.py \
  --yaml-config=tutorials/audio/granary_v2/text_pipeline/pipeline.yaml \
  --benchmark-results-path=/results/ms_tl_whisper_qwen_asr_text --model-dir=/models --cache-root=/cache/compilation \
  --input-manifest=/results/ms_tl_whisper_qwen_asr_asr/results/whisper_qwen_asr_asr.jsonl
```

`indic`:

```bash
python benchmarking/scripts/audio_granary_metadata_benchmark.py \
  --yaml-config=tutorials/audio/granary_v3_indic/metadata/pipeline.yaml \
  --benchmark-results-path=/results/indic_metadata --model-dir=/models --max-input-hours=180 \
  --input-manifest=/datasets/audio_granary_full_indic_kathbath_10lang_270h_327e5980/manifest.jsonl
ray stop --force
python benchmarking/scripts/audio_qwen_omni_asr_benchmark.py \
  --yaml-config=tutorials/audio/granary_v3_indic/asr_pipeline/pipeline.yaml \
  --benchmark-results-path=/results/indic_asr --model-dir=/models --max-input-hours=172 \
  --input-manifest=/results/indic_metadata/results/metadata.jsonl
ray stop --force
# The text stage runs in curator-granary-full.
python benchmarking/scripts/audio_text_llm_benchmark.py \
  --yaml-config=tutorials/audio/granary_v3_indic/text_pipeline/pipeline.yaml \
  --benchmark-results-path=/results/indic_text --model-dir=/models --cache-root=/cache/compilation \
  --max-input-hours=139 --input-manifest=/results/indic_asr/results/indic_asr.jsonl
```

Each run fails on output it cannot account for:

- metadata: every recording reaches `metadata.jsonl` as speech clips (readable mono Opus with an RTTM file and valid
  interval, language, speaker and sound-event fields) or one VAD-empty row, and the only skip reasons are VAD-empty and
  the language-ID rejections;
- ASR: every `metadata.jsonl` clip in the YAML's languages has exactly one output row, an unflagged row has a nonempty
  `best_prediction`, and not every row is flagged;
- text: every input row comes back once with its input fields and earlier notes unchanged, every text operation leaves
  a string output and a processing note on every row, and at least one inference request is made. With a
  `language_id_split`, each row's language check comes from the model that handles its language.

Metrics include `time_taken_s`, the stage's rows, audio hours and `throughput_audio_hours_per_hour` (metadata and ASR)
or per-operation request counts (text), and per-stage timing from the run's tasks (`task_<stage>_process_time_sum`).
`throughput_audio_hours_per_hour` is for the whole node; divide it by the number of GPUs for audio hours per GPU hour,
the unit of the tutorial READMEs' tables.
Throughput is not accuracy: review transcripts separately.

## Writing Benchmark Scripts

### Script Location

Benchmark scripts should be placed in the `benchmarking/scripts/` directory. Scripts are referenced by filename in the YAML configuration.

### Required Script Interface

Benchmark scripts must follow these requirements:

#### 1. Accept Framework Arguments

Your script must accept the `--benchmark-results-path` argument. This is automatically passed by the framework and specifies the directory where output files should be written. You can add any additional custom arguments your benchmark needs.

#### 2. Generate Required Output Files

Your script **must** write three JSON/pickle files to the `--benchmark-results-path` directory:

**`params.json`** - A JSON file containing all parameters used in the benchmark run (input paths, configuration options, etc.). This allows for reproducibility and tracking of what settings were used.

**`metrics.json`** - A JSON file containing all measured metrics from the benchmark (execution time, throughput, memory usage, etc.). Metric names used here can be referenced in entry requirements and sink configurations.

**`tasks.pkl`** - An optional pickle file containing complete NeMo Curator `Task` objects, including payloads and individual performance statistics. Written only when `save_tasks: true` is enabled for the entry. Scripts return completed tasks to `write_benchmark_results()`, which saves aggregate statistics in `metrics.json` regardless of task retention.

### Reference Implementations

See existing scripts in `scripts/` for complete examples:
- `alm_pipeline_benchmark.py` - ALM audio pipeline benchmark
- `domain_classification_benchmark.py` - Domain classification with model inference
- `embedding_generation_benchmark.py` - Embedding generation benchmark
- `removal_benchmark.py` - Data removal operations benchmark

---

## Sinks: Custom Reporting & Actions

### Overview

Sinks extend the framework to perform custom actions at various stages of the benchmark lifecycle:

1. **Initialize**: Called once at session start with session metadata
2. **Process Result**: Called after each entry completes with that entry's results
3. **Finalize**: Called once at session end to perform final actions

### Built-in Sinks

#### Slack Sink

Posts results to Slack channels:

```yaml
sinks:
  - name: slack
    channel_id: C1234567890  # Your Slack channel ID
    enabled: true
```

Results are posted as interactive Slack messages with environment info and metrics. Requires:
- `SLACK_BOT_TOKEN` environment variable set to your Slack Bot User OAuth Token
- `SLACK_CHANNEL_ID` in config or environment variable for the target channel

### Writing a Custom Sink

**1. Create a new sink class** in `runner/sinks/`:

```python
# runner/sinks/my_custom_sink.py
from typing import Any
from loguru import logger
from runner.sinks.sink import Sink


class MyCustomSink(Sink):
    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        self.config = config
        self.enabled = config.get("enabled", True)
        self.api_endpoint = config.get("api_endpoint")

        # Initialize any resources
        if not self.api_endpoint:
            raise ValueError("MyCustomSink: api_endpoint is required")

    def initialize(self, session_name: str, env_data: dict[str, Any]) -> None:
        """Called at session start."""
        self.session_name = session_name
        self.env_data = env_data

        if self.enabled:
            logger.info(f"MyCustomSink: Starting session {session_name}")
            # Perform initialization (e.g., create remote session)

    def process_result(self, result: dict[str, Any]) -> None:
        """Called after each entry completes."""
        if self.enabled:
            logger.info(f"MyCustomSink: Processing {result['name']}")
            # Send result to your API, database, etc.
            self._send_to_api(result)

    def finalize(self) -> None:
        """Called at session end."""
        if self.enabled:
            logger.info("MyCustomSink: Finalizing session")
            # Perform cleanup, send summary, etc.

    def _send_to_api(self, data: dict) -> None:
        """Helper method for API calls."""
        # Your implementation
        pass
```

**2. Register your sink** in `runner/matrix.py`:

```python
@classmethod
def load_sinks(cls, sink_configs: list[dict]) -> list[Sink]:
    sinks = []
    for sink_config in sink_configs:
        sink_name = sink_config["name"]
        if sink_name == "my_custom":
            from runner.sinks.my_custom_sink import MyCustomSink
            sinks.append(MyCustomSink(config=sink_config))
        # ... other sinks ...
    return sinks
```

**3. Use in configuration:**

```yaml
sinks:
  - name: my_custom
    api_endpoint: https://api.example.com/benchmarks
    enabled: true
```

### Result Data Structure

Results passed to `process_result()` contain:

```python
{
    "name": "entry_name",
    "success": True,
    "exec_time_s": 123.45,
    "timeout": False,
    "script_params": { ... },  # From params.json
    "script_metrics": { ... },  # From metrics.json
    "tasks": [ ... ],  # From tasks.pkl
    "command": "python script.py ...",
    "returncode": 0,
    "stdouterr_file": "/path/to/log.txt"
}
```

---

## License

Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

Licensed under the Apache License, Version 2.0. See the main repository LICENSE file for details.
