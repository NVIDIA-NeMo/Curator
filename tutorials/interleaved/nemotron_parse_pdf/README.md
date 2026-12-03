# PDF Extraction Pipeline using Nemotron-Parse

Run these examples from the Curator checkout. The tutorial writes text, tables and
images to interleaved Parquet. `main.py` defaults to served Nemotron Parse 3.5 in
single-pass mode. The reader API and `inprocess.py` retain their v1.2 defaults.

## Setup

Install the checkout's CPU dependencies, including `cv2` even in the Curator container. Install the client parser from the revision served by your endpoint:

```bash
uv pip install -e ".[interleaved_cpu,text_cpu,cv2]"
hf download nvidia/Nemotron-3.5-Parse --revision 62cb1e4ba153d113ff64aaf2be6e068c377cf53c \
    --exclude "*.safetensors" --local-dir nemotron-parse
uv pip install --no-deps ./nemotron-parse
```

## Run the tutorial

Create a JSONL manifest with one record per PDF. Filenames are relative to
`--pdf-dir`. For example:

```json
{"file_name": "report.pdf"}
```

With an existing OpenAI-compatible model server:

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

The external client defaults to four workers and 32 concurrent pages per worker.
For managed Dynamo, pass the complete local model repository with both `--model-path` and `--nemotron-parse-path`.
It starts one replica and four HTTP workers per Ray-visible GPU.
[Managed setup and tuning](../../../fern/versions/main/pages/curate-text/load-data/nemotron-parse-pdf.mdx#curator-managed-dynamo)

## Served Nemotron Parse 3.5

For a packaged client, use `uv pip install "nemo-curator[interleaved_cpu,text_cpu,cv2]"` in place of the editable install in [Setup](#setup).
For external vLLM, optional DFlash2, or the matching Dynamo chat processor and template, see the [serving guide](../../../fern/versions/main/pages/curate-text/load-data/nemotron-parse-pdf.mdx#served-nemotron-parse-35).

### Optional page-based tasking

To pack up to 64 selected pages per task, add `--parse-mode single --executor ray-data --pages-per-task 64 --page-budget-extraction-config extraction.json` to the external endpoint command above.
Use a counted, versioned manifest and a fresh output directory shared by all writers and the validating driver. Record the effective parser, model, request, rendering and output settings in the config.
Add `--overlap-rendering --stream-page-tasks` to publish documents as their ranges complete.
[Manifest and extraction config](../../../fern/versions/main/pages/curate-text/load-data/nemotron-parse-pdf.mdx#page-based-tasking) · [Streaming](../../../fern/versions/main/pages/curate-text/load-data/nemotron-parse-pdf.mdx#stream-page-tasks)

### Optional PNG reuse

For served single-pass mode, `--reuse-encoded-images` reuses verified producer
PNGs and falls back to normal encoding for other inputs.
[PNG verification and counters](../../../fern/versions/main/pages/curate-text/load-data/nemotron-parse-pdf.mdx#reuse-rendered-png-bytes)

## Input formats

The pipeline supports three input formats selected by a mutually exclusive flag:

| Flag | Description |
|------|-------------|
| `--pdf-dir PATH` | Flat directory of `.pdf` files |
| `--zip-base-dir PATH` | CC-MAIN-style numbered zip archives |
| `--jsonl-base-dir PATH` | GitHub-style JSONL with base64-encoded PDFs |

For subsets, use `selected_page_indices` in
a single-PDF manifest record. [Examples and ordering](../../../fern/versions/main/pages/curate-text/load-data/nemotron-parse-pdf.mdx#select-a-page-subset)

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

Use `main.py --help` for all CLI flags. The reference covers
[parsing modes](../../../fern/versions/main/pages/curate-text/load-data/nemotron-parse-pdf.mdx#parsing-modes-and-failures),
[rendering and timeout recovery](../../../fern/versions/main/pages/curate-text/load-data/nemotron-parse-pdf.mdx#render-timeout),
[repetition detection](../../../fern/versions/main/pages/curate-text/load-data/nemotron-parse-pdf.mdx#stop-repeated-output) and
[partial-page recovery](../../../fern/versions/main/pages/curate-text/load-data/nemotron-parse-pdf.mdx#recover-partial-pages).

For served v1.2, use `--legacy-parse --model-path nvidia/NVIDIA-Nemotron-Parse-v1.2`.
For local v1.2 inference:

```bash
uv sync --extra interleaved_cuda13 --extra inference_server --extra cv2
uv pip install albumentations==2.0.8  # required by the model's remote processor code
uv run python tutorials/interleaved/nemotron_parse_pdf/inprocess.py \
    --manifest manifest.jsonl \
    --pdf-dir /path/to/pdfs \
    --output-dir /path/to/output \
    --model-path nvidia/NVIDIA-Nemotron-Parse-v1.2 \
    --backend vllm \
    --enforce-eager
```

## Reproducing the Parse 3.5 serving benchmarks

For the generic benchmark, declare remote replicas and physical GPUs separately.
The [benchmark reference](../../../fern/versions/main/pages/curate-text/load-data/nemotron-parse-pdf.mdx#benchmarking) explains client sizing and throughput normalization.
The launchers below reproduce fixed eight-B200 CUDA 13 experiments in fresh result directories. On other hardware use `main.py` and validate capacity and page coverage.

### Prerequisites

- Use a checkout with the Parse 3.5 and CUDA 13 Dynamo changes. Install Curator’s PDF dependencies, the model's Python dependencies, vLLM, Dynamo, Ray and `aiohttp` in a CUDA 13 environment.
- Provide a local Parse 3.5 model directory, the JSONL manifest and its PDF root. Linux launchers require Bash, `setsid`, `nvidia-smi` and `curl`. Managed serving also needs `etcd` and `nats-server` on `PATH`.
- Assign eight physical GPUs for the 16 replicas. Direct launchers honor eight distinct indexes or full UUIDs in `CUDA_VISIBLE_DEVICES`, in order. An explicitly empty, partial or invalid list fails. An unset variable selects indexes 0–7 on a dedicated eight-GPU node.

The shell launchers derive `CURATOR_ROOT` from their location. Override `PYTHON` if the CUDA 13 environment is outside `${CURATOR_ROOT}/.venv-parse35-cuda13/bin/python`.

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

This starts two vLLM replicas per GPU in two waves, then the round-robin proxy
on port 8000. The profile uses 36 HTTP workers, concurrency 64, 16 PDFs per
task, 300 DPI and a 50-page cap.

### Direct vLLM: capped and uncapped DC10K

With the same environment, place `manifest-capped50.jsonl` and
`manifest-uncapped-window50.jsonl` under `ROOT`. Run
`tutorials/interleaved/nemotron_parse_pdf/run_extractions.sh both`, or select
`capped50` or `uncapped`.

### Creating and running the 100x corpus

```bash
tutorials/interleaved/nemotron_parse_pdf/create_x100_dataset.sh \
  /path/to/source-corpus \
  /path/to/repeated-corpus
```

The builder makes independent physical copies and checks PDF and manifest counts.
Point `PDF_DIR` and `MANIFEST` at the repeated corpus, set a fresh `ROOT` and
run `tutorials/interleaved/nemotron_parse_pdf/run_8gpu_x100_direct.sh`.

### Outputs and timing boundaries

The launchers save Parquet output, the command log, 1 Hz per-GPU samples and a
JSON summary. The Dynamo runner also saves `topology.json` and reports startup
time separately. Both measure rendering through output writing. Direct vLLM
starts before the timer. Dynamo checks the model list for readiness, so check
each worker's log when comparing warm runs.

Sampling failures, command failures and zero successful pages produce a failed
run. Check retained page errors and inventory even on a successful run. After an
interrupted managed run, check for remaining experiment-owned Dynamo, vLLM, etcd
and NATS processes before restarting.
