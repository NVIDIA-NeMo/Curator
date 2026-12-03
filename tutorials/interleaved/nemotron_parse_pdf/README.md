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

These recipes use eight B200s on CUDA 13. For other hardware, start with `main.py` or the [generic benchmark](../../../fern/versions/main/pages/curate-text/load-data/nemotron-parse-pdf.mdx#benchmarking), which accepts independent remote replica and physical GPU counts.

### Prerequisites

Install Curator’s PDF dependencies, the model package, vLLM, Dynamo, Ray and `aiohttp` in the CUDA 13 environment. The Linux launchers use Bash, `setsid`, `nvidia-smi` and `curl`. Managed Dynamo also needs `etcd` and `nats-server` on `PATH`.
The direct launchers accept eight distinct indexes or eight full UUIDs in `CUDA_VISIBLE_DEVICES`, in order. An unset variable selects 0–7 on a dedicated eight-GPU node. Empty, partial and invalid assignments fail.

Set the input and output paths once for the recipes below:

```bash
export CURATOR_ROOT=/path/to/Curator
export PYTHON=/path/to/cuda13-env/bin/python
export ROOT=/path/to/results
export MODEL=/path/to/Nemotron-3.5-Parse
export MANIFEST=/path/to/manifest.jsonl
export PDF_DIR=/path/to/pdfs
cd "$CURATOR_ROOT"
```

The shell launchers default to the checkout containing them and its `.venv-parse35-cuda13/bin/python`.

### Managed Dynamo: uncapped DC10K

```bash
"$PYTHON" tutorials/interleaved/nemotron_parse_pdf/run_dynamo_uncapped.py \
  --curator-root "$CURATOR_ROOT" --python "$PYTHON" \
  --manifest "$MANIFEST" --pdf-dir "$PDF_DIR" --model-path "$MODEL" \
  --output-root "$ROOT" --run-name dc10k-reproduction-01 --eager-mode both
```

`both` launches separate processes for graph (`off`) and eager (`on`) mode. Choose a fresh run name without path separators for each repeat.
The default is `cu130`, with 16 half-GPU replicas, 16 HTTP workers, four concurrent requests per worker, 16 PDFs per task and an effectively uncapped page limit. Ray checks fractional GPU capacity. vLLM controls memory separately with `gpu_memory_utilization=0.45` and an 8-GiB KV cache per replica.

### Direct vLLM: eight-GPU corpus

Run `tutorials/interleaved/nemotron_parse_pdf/run_8gpu.sh` for two vLLM replicas per GPU, started in two waves behind a round-robin proxy on port 8000. It uses 36 HTTP workers, concurrency 64, 16 PDFs per task, 300 DPI and a 50-page cap.

### Direct vLLM: capped and uncapped DC10K

Place `manifest-capped50.jsonl` and `manifest-uncapped-window50.jsonl` under `ROOT`. Run `tutorials/interleaved/nemotron_parse_pdf/run_extractions.sh both`, or select `capped50` or `uncapped`.

### Creating and running the 100x corpus

```bash
tutorials/interleaved/nemotron_parse_pdf/create_x100_dataset.sh /path/to/source-corpus /path/to/repeated-corpus
```

The builder creates independent physical copies and checks PDF and manifest counts. Point `PDF_DIR` and `MANIFEST` at the repeated corpus, set a fresh `ROOT` and run `tutorials/interleaved/nemotron_parse_pdf/run_8gpu_x100_direct.sh`.

### Outputs and timing boundaries

Both recipes save Parquet, command logs, 1 Hz per-GPU samples and a JSON summary. Direct vLLM times the tutorial command after its endpoints are ready. Dynamo times the pipeline call and records server startup separately with `topology.json`. Both windows include rendering and writing. Dynamo checks readiness by served model name. Check each worker’s log when comparing warmed runs.

Sampling failures, command failures and zero successful pages fail the run. Check retained page errors and inventory before using the results. After an interrupted managed run, check for surviving experiment-owned Dynamo, vLLM, etcd and NATS processes before restarting.
