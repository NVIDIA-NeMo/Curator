# PDF Extraction Pipeline using Nemotron-Parse

Convert PDFs into structured, interleaved parquet — text blocks, tables, images,
and captions in reading order — using **Nemotron Parse 3.5** through an
OpenAI-compatible endpoint or managed Dynamo. `main.py` defaults to the 3.5 model
and `single` mode. Explicit legacy selection and `inprocess.py` retain Parse v1.2
support; the public reader defaults remain unchanged. New Parse 3.5 and PNG-reuse
options are keyword-only, preserving existing positional reader and HTTP-client
calls.

Choose one of two serving paths; both use Curator's HTTP extraction stage:

| Serving path | Server ownership and processing |
| --- | --- |
| Native vLLM HTTP | Run vLLM separately and pass its OpenAI-compatible endpoint to Curator. |
| Curator-managed Dynamo | Curator starts and stops Dynamo; a native Rust frontend routes requests to vLLM model workers. |

The Python vLLM compatibility chat processor is an advanced Dynamo alternative.
It is not a third primary serving path. The Rust selector affects frontend chat
processing, not PDF rendering or all model-side image processing.

The original tutorial validation used 8 H100 GPUs with request concurrency
values of 32 and 64. Use this as a starting configuration and validate it for
your Parse 3.5 workload:

- One inference-server replica per GPU.
- A fixed HTTP stage pool of `4 * num_gpus` workers.
- `inference_batch_size=32`, which is the maximum number of concurrent page
  requests sent by each HTTP client worker. Because the best value depends on
  the GPU and corpus, benchmark 64 on the target workload and keep it only if it
  improves throughput without request failures or out-of-memory errors.

## Setup

```bash
git clone https://github.com/NVIDIA-NeMo/Curator.git
cd Curator
pip install uv
uv venv
source .venv/bin/activate
uv pip install -e ".[interleaved_cpu,text_cpu,cv2]"
```

OpenCV is required for PDF page rendering and postprocessing but is not part of
the `all` extra, so the NeMo Curator container does not include it. Inside the
container, install it with `uv pip install "nemo-curator[cv2]"`. Verify with
`python -c "import cv2"`.

Install the matching model-team parser package as described in
[Served Nemotron Parse 3.5](#served-nemotron-parse-35). The first example below
reuses an existing server; the CPU environment does not load the model.
Managed Dynamo additionally requires a compatible driver stack and local
`etcd` and NATS binaries, as described in that section.

For programmatic serving, prefer `NemotronParsePDFReader`. If you compose Parse
3.5 stages manually, use `PDFPreprocessStage(retain_failures=True)` to retain
physical page numbers; the HTTP stage rejects input without `page_number`.

## Run the tutorial

The tutorial and generic benchmark check local manifest readability and
output-directory write access before GPU discovery or managed-server startup.
These preflights do not validate all manifest records or guarantee later writes.

**Step 1 — Create a manifest listing your PDFs:**

```bash
# One JSON line per PDF
for f in /path/to/pdfs/*.pdf; do
    echo "{\"file_name\": \"$(basename $f)\"}" >> manifest.jsonl
done
```

**Choice 1 — Native vLLM HTTP:** run the model server separately, then give
Curator its Parse 3.5 endpoint:

```bash
python tutorials/interleaved/nemotron_parse_pdf/main.py \
    --manifest manifest.jsonl \
    --pdf-dir /path/to/pdfs \
    --output-dir /path/to/output \
    --inference-server-endpoint http://localhost:8000/v1 \
    --model-path nvidia/Nemotron-3.5-Parse \
    --inference-server-model-name nemotron-parse \
    --inference-batch-size 32
```

`main.py` starts no model server when given an existing endpoint. It uses four
HTTP client workers by default; set `--client-num-workers` for your topology.
The default parse mode is `single`; choose `--parse-mode double` or `triple` for
additional crop/detection passes.

**Choice 2 — Curator-managed Dynamo:** provide a complete local repository with
`--nemotron-parse-path` and `--model-path`; see
[Served Nemotron Parse 3.5](#served-nemotron-parse-35). Curator detects the
Ray-visible GPUs, starts one replica per GPU, waits for readiness, runs the
pipeline, and stops Dynamo. Managed runs use `4 * num_gpus` HTTP workers unless
`--client-num-workers` is set. Use `CUDA_VISIBLE_DEVICES` or your Ray cluster
resources to select the GPUs. `main.py` does not expose a `--backend` option.

**Legacy alternative — Serve Parse v1.2:**

In a compatible v1.2 environment, explicitly select the legacy parser and model:

```bash
python tutorials/interleaved/nemotron_parse_pdf/main.py \
    --manifest manifest.jsonl --pdf-dir /path/to/pdfs --output-dir /path/to/output-v12 \
    --legacy-parse --model-path nvidia/NVIDIA-Nemotron-Parse-v1.2
```

Add `--inference-server-endpoint` to reuse an existing v1.2 endpoint. The
`--legacy-parse` and `--parse-mode` selectors are mutually exclusive.

**Legacy alternative — Run Parse v1.2 in process:**

```bash
uv sync --extra interleaved_cuda12 --extra inference_server --extra cv2
uv pip install albumentations==2.0.8  # required by the model's remote processor code
uv run python tutorials/interleaved/nemotron_parse_pdf/inprocess.py \
    --manifest manifest.jsonl \
    --pdf-dir /path/to/pdfs \
    --output-dir /path/to/output \
    --model-path nvidia/NVIDIA-Nemotron-Parse-v1.2 \
    --backend vllm \
    --enforce-eager
```

Use `inprocess.py` for Parse v1.2 local validation and debugging when you do not
want a separate serving topology. It keeps the v1.2 default and rejects served
Parse 3.5 modes.

The in-process and Ray Serve paths use Triton attention automatically on
Ampere GPUs, following the model's A100/A10 guidance. On Blackwell, they also
use Triton with vLLM versions before 0.23 to avoid the affected
FlashInfer/TRTLLM implementation. Ray Serve bases this choice on the
driver-visible GPU and assumes its architecture matches the serving replicas.
Explicit settings are preserved.

The entry point uses `create_nemotron_parse_inference_server`, which keeps the
Nemotron-Parse vLLM, Dynamo, and runtime-environment settings shared with the
benchmark. See the [Inference Server guide](https://docs.nvidia.com/nemo/curator/latest/curate-text/synthetic/inference-server)
for details about the underlying configuration objects.

## Input formats

The pipeline supports three input formats selected by a mutually exclusive flag:

| Flag | Description |
|------|-------------|
| `--pdf-dir PATH` | Flat directory of `.pdf` files |
| `--zip-base-dir PATH` | CC-MAIN-style numbered zip archives |
| `--jsonl-base-dir PATH` | GitHub-style JSONL with base64-encoded PDFs |

For a page-level subset, add `selected_page_indices` to a single-PDF manifest
entry (`file_name`, or the configured `file_name_field`):

```json
{"file_name": "document.pdf", "selected_page_indices": [0, 4, 12]}
```

Use a nonempty list of unique, nonnegative integers. The values identify physical
pages in the original PDF, starting at zero. Explicit selection replaces the
first-`--max-pages` selection for that entry and keeps the original page numbers.
Rendering and inference receive the declared selection order. PDF-based output
orders content and error rows by ascending physical page number, so `[2, 0]`
produces page `0` before page `2`. Page-based tasking instead retains the declared
selection order during document regrouping. With served Parse 3.5, failed selected
pages retain error rows.

Grouped `cc_pdf_file_names` records do not retain per-file selections. For selected
CC-MAIN pages, expand the group into one `file_name` record per PDF, copy the
source `url`, and add each PDF's `selected_page_indices`; keep the same
`--zip-base-dir` storage source.

## Output schema

Each row in the output parquet is one **document element** in reading order:

| Column | Type | Description |
|--------|------|-------------|
| `sample_id` | string | PDF filename without extension |
| `position` | int | Element index within document |
| `modality` | string | `text`, `image`, `table`, or `metadata` |
| `content_type` | string | `text/markdown`, `text/html`, `image/png`, or `application/json` |
| `text_content` | string | Extracted text (Markdown; served tables use HTML) |
| `binary_content` | bytes | PNG bytes for image elements |
| `page_number` | int | Source page (0-indexed) |
| `url` | string | Source URL from manifest |

**Read the output:**

```python
import pandas as pd

df = pd.read_parquet("output/my_doc.parquet")
print(df[["modality", "content_type", "text_content"]].head(10))

# All text
text_blocks = df[df["modality"] == "text"]["text_content"].tolist()

# All images
from PIL import Image
import io
images = [Image.open(io.BytesIO(b)) for b in df[df["modality"] == "image"]["binary_content"]]
```

## Key options

| Flag | Default | Description |
|------|---------|-------------|
| `--model-path` | `nvidia/Nemotron-3.5-Parse` (`main.py`, benchmark); v1.2 (`inprocess.py`) | Served model or local weights; legacy main/benchmark runs require an explicit model. |
| `--parse-mode` | `single` (`main.py`, benchmark) | Served Parse 3.5 mode: `single`, `double`, or `triple`. |
| `--legacy-parse` | off (`main.py`, benchmark) | Select the v1.2 path with an explicit `--model-path`; mutually exclusive with `--parse-mode`. |
| `--backend` | `vllm` | In-process engine (`inprocess.py`); benchmark also supports `hf` for explicit legacy in-process runs. |
| `--enforce-eager` | off | Skip vLLM CUDA graph capture; startup time and throughput depend on runtime, hardware, and workload |
| `--max-num-seqs` | 64 | Max concurrent sequences for vLLM |
| `--inference-batch-size` | 32 (`main.py`), 4 (`inprocess.py`) | Concurrent requests per HTTP worker, or pages per in-process HF pass |
| `--pdfs-per-task` | 10 | PDFs per task; ignored with `--pages-per-task` |
| `--pages-per-task` | off | Optional selected-page budget across PDFs; requires served single mode and Ray Data |
| `--page-budget-extraction-config` | — | Resolved extraction-identity JSON required with `--pages-per-task`. To opt in to blank-page handling and flagged partial output, see [Recover Partial Pages](../../../fern/versions/main/pages/curate-text/load-data/nemotron-parse-pdf.mdx#recover-partial-pages). |
| `--max-pdfs` | — | Cap total PDFs (for testing) |
| `--dpi` | 300 | PDF rendering resolution |
| `--raster-max-size WIDTH HEIGHT` | `1664 2048` | Fit each page within this pixel cap while preserving aspect ratio. In page mode, match `render.raster_max_size` in the extraction config. |
| `--max-pages` | 50 | Legacy per-PDF limit; page mode processes the complete manifest selection |
| `--text-in-pic` | off | Predict text inside images (v1.2+ feature) |
| `--nemotron-parse-path` | — | Complete local Parse 3.5 repository required for managed Dynamo in `main.py` or the benchmark |
| `--reuse-encoded-images` | off | Reuse verified rendered PNG bytes for served Parse 3.5 `single` mode only |
| `--persistent-rendering` | off | Reuse a PDFium subprocess and reset it between ranges. Requires POSIX and PyPDFium2 5.7.1 or 5.15.0. Curator uses a fresh child when reuse is unavailable. |
| `--overlap-rendering` | off | Send completed render ranges while the remaining ranges render. Requires served Parse 3.5 `single` mode, Ray Data, and `--pages-per-task` from 1 to 64. |
| `--stream-page-tasks` | off | Render the next task while current requests finish and publish each PDF when all its ranges arrive. Requires `--overlap-rendering` and its page-mode setup. |
| `--repetition-detection MAX_PATTERN_SIZE MIN_COUNT [MIN_PATTERN_SIZE]` | off | Stop a repeated generation. By default, Curator retains the page as a failure. Use `--pages-per-task` and an external vLLM endpoint that declares the field in its OpenAPI schema. A gateway must forward it to every identically configured replica. The extraction config must record the same values. Both launchers reject this option unless `--inference-server-endpoint` is given. See [Stop Repeated Output](../../../fern/versions/main/pages/curate-text/load-data/nemotron-parse-pdf.mdx#stop-repeated-output). |

## Served Nemotron Parse 3.5

For an existing vLLM endpoint, install the parser package at the revision served
by the model. The client needs the Python package and PDF dependencies; weights
stay on the server.

```bash
uv pip install "nemo-curator[interleaved_cpu,text_cpu,cv2]"
hf download nvidia/Nemotron-3.5-Parse --revision 62cb1e4ba153d113ff64aaf2be6e068c377cf53c \
    --exclude "*.safetensors" --local-dir nemotron-parse
uv pip install --no-deps ./nemotron-parse
```

Run the [external-endpoint example](#run-the-tutorial). Single pass reads the
whole page. Double pass also reads table and chart crops. Triple pass adds a
region-detection request. See [parsing modes and failures][parse-modes] for the
request sequence, render timeouts, and the errors recorded in the output.

For managed Dynamo, download the **complete** model repository. Pass its path to
both `--model-path` and `--nemotron-parse-path`. The [managed setup][managed]
includes the launch command, driver and worker versions, `etcd` and NATS
requirements, CUDA selection, and multi-node paths. The [serving guide][serving]
also documents the default MTP setup and the optional DFlash2 drafter.

### Optional PNG reuse

Add `--reuse-encoded-images` in served single-pass mode. Curator can send the
rasterizer's original PNG when its pixels and provenance verify. Other images
follow the ordinary encoding path. See [PNG reuse][png-reuse] for the Python
settings, eligibility checks, and counters.

### Optional page-based tasking

Use a counted, versioned manifest, a matching extraction contract and a fresh
output directory shared by all writers and the validating driver. This example
packs up to 64 selected pages per task across PDF boundaries. Each result keeps
its physical page number.

```bash
python tutorials/interleaved/nemotron_parse_pdf/main.py \
    --manifest counted-versioned.jsonl --pdf-dir /path/to/pdfs \
    --output-dir /path/to/fresh-output \
    --inference-server-endpoint http://localhost:8000/v1 \
    --model-path nvidia/Nemotron-3.5-Parse --inference-server-model-name nemotron-parse \
    --parse-mode single --executor ray-data \
    --pages-per-task 64 --page-budget-extraction-config extraction.json
```

See [page-based tasking][page-mode] for the manifest and contract fields, storage
requirements, output identity and final readback. Add
`--overlap-rendering --stream-page-tasks` to render the next task while current
requests finish and publish each complete PDF. The [streaming guide][stream]
covers memory use, placement and failure handling.

[serving]: ../../../fern/versions/main/pages/curate-text/load-data/nemotron-parse-pdf.mdx#served-nemotron-parse-35
[managed]: ../../../fern/versions/main/pages/curate-text/load-data/nemotron-parse-pdf.mdx#curator-managed-dynamo
[parse-modes]: ../../../fern/versions/main/pages/curate-text/load-data/nemotron-parse-pdf.mdx#parsing-modes-and-failures
[png-reuse]: ../../../fern/versions/main/pages/curate-text/load-data/nemotron-parse-pdf.mdx#reuse-rendered-png-bytes
[page-mode]: ../../../fern/versions/main/pages/curate-text/load-data/nemotron-parse-pdf.mdx#page-based-tasking
[stream]: ../../../fern/versions/main/pages/curate-text/load-data/nemotron-parse-pdf.mdx#stream-page-tasks

## Reproducing the Parse 3.5 serving benchmarks

These scripts preserve fixed eight-GPU B200 workflows for CUDA 13 Dynamo and
direct vLLM. Their replica counts, FlashAttention 3 settings, and memory budgets
are B200 experiment settings, not portable defaults. These recipes are untested
on RTX GPUs. Use the parameterized `main.py` entry point for another topology
and validate its dependencies, memory headroom, output coverage, and failures.
The benchmark launchers refuse to overwrite existing result directories.

The generic `benchmarking/scripts/nemotron_parse_pdf_benchmark.py` also defaults
to Parse 3.5 single mode: supply `--nemotron-parse-path` for managed Dynamo, or
`--inference-server-endpoint` to reuse an existing server, and always provide
`--benchmark-results-path`. For v1.2 use `--legacy-parse` with an explicit
`--model-path`; the pinned v1.2 regression configurations retain that selection.

For an external endpoint, the generic benchmark requires explicit positive
`--num-replicas` and `--inference-server-num-gpus`. Replicas determine the HTTP
client-worker count; GPU count is only the throughput-normalization denominator.
It does not use client-side GPU discovery for external endpoints, or discover or
verify the remote topology. Declare the actual serving topology; managed-server
GPU discovery is unchanged.

For two replicas sharing one remote GPU:

```bash
python benchmarking/scripts/nemotron_parse_pdf_benchmark.py \
    --manifest manifest.jsonl --pdf-dir /path/to/pdfs --output-dir ./benchmark-output \
    --benchmark-results-path ./benchmark-results \
    --inference-server-endpoint http://parse-server:8000/v1 \
    --model-id nemotron-parse --executor ray_data \
    --num-replicas 2 --inference-server-num-gpus 1
```

The default four client workers per replica produce eight client workers here;
per-GPU throughput is divided by one. These flags apply to the benchmark only.

### Included files

| File | Purpose |
|---|---|
| `run_dynamo_uncapped.py` | Start Curator-managed Dynamo and run eager mode on, off, or both |
| `run_extractions.sh` | Run capped and uncapped DC10K cases through direct vLLM |
| `run_8gpu.sh` | Run the 16-replica direct-vLLM topology on eight GPUs |
| `run_8gpu_x100_direct.sh` | Run that topology on the physically repeated corpus |
| `create_x100_dataset.sh` | Create and validate the 100x physical corpus |
| `round_robin_proxy.py` | Distribute OpenAI-compatible requests across local vLLM replicas |
| `benchmark_run.py` | Record wall time and one-second GPU telemetry around a command |
| `benchmarking/scripts/nemotron_parse_pdf_benchmark.py` | Collect shared Parse throughput and output metrics |

### Prerequisites

- A Curator checkout with the Parse 3.5 and CUDA 13 Dynamo changes.
- A CUDA 13 Python environment containing Curator's PDF dependencies, vLLM,
  Dynamo, Ray, `aiohttp`, and the model's Python dependencies.
- Dynamo's `etcd` and NATS executables on `PATH` for managed-Dynamo runs.
- Linux with Bash, `setsid`, `nvidia-smi`, and `curl` on `PATH`.
- A local Nemotron Parse 3.5 model directory.
- A JSONL PDF manifest and the corresponding PDF root.
- Eight physical GPUs assigned to the experiment for the preserved 16-replica
  topology. The direct launchers preserve the order of eight distinct GPU
  indexes or eight full GPU UUIDs supplied in `CUDA_VISIBLE_DEVICES`. An
  explicit empty, partial, or invalid list stops the launch. On a dedicated
  eight-GPU node with no visibility setting, the archived profile uses
  indexes 0–7.

The shell launchers derive `CURATOR_ROOT` from their location and default
`PYTHON` to `${CURATOR_ROOT}/.venv-parse35-cuda13/bin/python`. Set either value
explicitly when the environment lives elsewhere.

### Managed Dynamo: uncapped DC10K

Run both graph mode and eager mode in separate processes:

```bash
python tutorials/interleaved/nemotron_parse_pdf/run_dynamo_uncapped.py \
  --eager-mode both \
  --curator-root /path/to/Curator \
  --python /path/to/cuda13-env/bin/python \
  --manifest /path/to/dc10k-manifest.jsonl \
  --pdf-dir /path/to/dc10k-pdfs \
  --model-path /path/to/Nemotron-3.5-Parse \
  --output-root /path/to/results \
  --run-name dc10k-reproduction-01
```

Use `--eager-mode off` or `--eager-mode on` for one mode. The runner sets
`NEMO_CURATOR_DYNAMO_CUDA_TAG=cu130`, starts 16 half-GPU replicas, excludes
server startup from pipeline throughput, and samples all eight GPUs once per
second. It uses the experimental `DynamoVLLMModelConfig.gpu_fraction=0.5`
reservation with normal GPU capacity checks; the Ray fraction does not reserve
VRAM. The B200 profile uses 16 HTTP workers, four concurrent requests per worker,
16 PDFs per task, and an effectively uncapped page limit. It sets
`gpu_memory_utilization=0.45` and an 8-GiB KV cache per replica. A unique
`--run-name` without path separators is required for every repeat.

### Direct vLLM: eight-GPU corpus

```bash
export CURATOR_ROOT=/path/to/Curator
export PYTHON=/path/to/cuda13-env/bin/python
export ROOT=/path/to/results
export MODEL=/path/to/Nemotron-3.5-Parse
export MANIFEST=/path/to/manifest.jsonl
export PDF_DIR=/path/to/pdfs

tutorials/interleaved/nemotron_parse_pdf/run_8gpu.sh
```

This starts two vLLM replicas per GPU in two waves, waits for every endpoint,
starts the round-robin proxy on port 8000, and runs the Curator pipeline with
16 PDFs per task, 36 HTTP workers, concurrency 64, 300 DPI, and a 50-page cap.

### Direct vLLM: capped and uncapped DC10K

`run_extractions.sh` expects `manifest-capped50.jsonl` and
`manifest-uncapped-window50.jsonl` under `ROOT`. Preflight requires these exact
filenames before starting the servers:

```bash
export CURATOR_ROOT=/path/to/Curator
export PYTHON=/path/to/cuda13-env/bin/python
export ROOT=/path/to/dc10k-experiment
export MODEL=/path/to/Nemotron-3.5-Parse
export PDF_DIR=/path/to/dc10k-pdfs

tutorials/interleaved/nemotron_parse_pdf/run_extractions.sh both
```

Pass `capped50` or `uncapped` instead of `both` to run only one condition.

### Creating and running the 100x corpus

The dataset builder makes independent physical copies rather than reflinks or
hard links:

```bash
tutorials/interleaved/nemotron_parse_pdf/create_x100_dataset.sh \
  /path/to/source-corpus \
  /path/to/repeated-corpus
```

After it validates the PDF and manifest counts, run:

```bash
export CURATOR_ROOT=/path/to/Curator
export PYTHON=/path/to/cuda13-env/bin/python
export ROOT=/path/to/results
export MODEL=/path/to/Nemotron-3.5-Parse
export MANIFEST=/path/to/repeated-corpus/manifest.jsonl
export PDF_DIR=/path/to/repeated-corpus

tutorials/interleaved/nemotron_parse_pdf/run_8gpu_x100_direct.sh
```

### Outputs and timing boundaries

Each measured run writes a result directory containing:

- `output/` with extracted Parquet data;
- `command.log` with pipeline stdout and stderr;
- `gpu-samples.csv` with one row per GPU per second;
- `run-summary.json` with elapsed time and per-GPU utilization; and
- `topology.json` for the Dynamo runner.

Managed Dynamo readiness checks that the model is listed by `/v1/models`; it
is not a separate readiness acknowledgment from every replica. Verify each
worker's readiness in its logs before treating a timed interval as excluding
all replica startup.

The Dynamo summary reports server startup separately and measures GPU
utilization only around `pipeline.run()`. The direct launchers start vLLM before
invoking `benchmark_run.py`, so their recorded interval also excludes model
startup. Both paths include PDF rendering, inference, postprocessing, and
output writing in the measured pipeline interval. These are pipeline-window
utilization measurements; use a separate whole-job monitor to include model
startup and shutdown. Compare the reported timestamps and per-GPU sample counts,
and keep idle gaps inside the measured interval. Sampling or command failures
remain visible in `run-summary.json` instead of producing a successful timing.
For served Parse 3.5, both the Dynamo runner and direct vLLM benchmark launchers
require at least one successfully processed page. Empty or all-error results exit
nonzero, with a failed status in `run-summary.json`; direct-run errors are also
retained in `command.log`. Extracted outputs are preserved. Partial-success runs
can still pass this check, which does not establish complete page coverage or
semantic quality.

The launchers trap normal exit and signals and terminate the processes they
start. After an interrupted Dynamo run, verify that no experiment-owned etcd,
NATS, frontend, or vLLM process remains before starting another run.
