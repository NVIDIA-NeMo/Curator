# Omni-Fuse Data Curation

Omni-Fuse ([paper](https://arxiv.org/pdf/2605.01163v1)) curates paired multimodal datasets by tightening raw/annotation alignment and ranking records for a target data blend. This tutorial implements the pipeline with NeMo Curator stages:

1. **Validate (`0_validate_inputs.py`)**: check data manifests, API credentials, LanguageBind, and model weights.
2. **Symmetric Nucleus Subsampling (`1_sns.py`)**: trim raw inputs (forward SNS) and annotations (backward SNS) to mutually informative content.
3. **Expert Embedding Engine (`2_embed.py`)**: embed raw and annotation views with text-based, fusion, and end-to-end experts (or overlap Steps 1–2 on multiple GPUs with `1_2_parallel.py`).
4. **Projection (`3_project.py`)**: train an MLP with contrastive and modality-bias losses to align concatenated expert embeddings.
5. **Datablend Ranking (`4_datablend.py`)**: rank projected records against a target query and export the blend.

The tutorial uses an API-first hybrid setup: NVIDIA Build APIs handle media description and text embeddings (with an option to self-host), while local models handle multimodal similarity, forward extraction, and fusion/end-to-end embeddings.

| Component | Backend | Default Model / Asset |
| --- | --- | --- |
| Media descriptions (backward SNS, text-based EEE) | NVIDIA API (or self-hosted) | `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` |
| Text embeddings (text-based EEE) | NVIDIA API (or self-hosted) | `nvidia/nemotron-3.5-embed-1b` |
| Multimodal similarity & end-to-end EEE | Local GPU | `nvidia/omni-embed-nemotron-3b` |
| Forward SNS (image / audio / video) | Local GPU | `IDEA-Research/grounding-dino-tiny`, `lighthouse-emnlp2024/AM-DETR`, Lighthouse CG-DETR (`model_files/best.ckpt`) |
| Fusion EEE | Local GPU | LanguageBind (image, audio, video towers) |

## Hardware Requirements

This tutorial requires at least one NVIDIA CUDA GPU (the local SNS and EEE stages reserve GPU resources in Ray):

| Mode | GPUs / VRAM | Notes |
| --- | --- | --- |
| **Sequential** (`1_sns.py` → `2_embed.py` → `3_project.py` → `4_datablend.py`) | **1× GPU, ≥ 24 GiB VRAM** | Stages run one at a time. An SNS worker uses ~10–14 GiB (`omni-embed-nemotron-3b` + forward extractors); an EEE worker uses ~14–18 GiB (`omni-embed-nemotron-3b` + LanguageBind towers). |
| **Parallel** (`1_2_parallel.py`) | **2× GPUs, ≥ 24 GiB VRAM each** (or **2× 46+ GiB** for packed SNS workers) | Runs SNS and EEE concurrently. On 24 GiB GPUs, set `sns_workers: 1` and `sns_gpus_per_worker: 1.0`. The default `configs/omni_fuse_hybrid.yaml` packs 2 SNS workers onto one 46 GiB GPU (`sns_gpus_per_worker: 0.5`) and reserves a second GPU for EEE. |
| **Optional self-hosted API models** | **+3× 46+ GiB GPUs** | `serve_models.py` (NeMo Curator `InferenceServer`) serving `Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16` (`--describer-tp 2`; or `1` on 80+ GiB GPUs) + `Nemotron-3.5-Embed-1B-BF16` (1 GPU), isolated from pipeline GPUs via `CUDA_VISIBLE_DEVICES`. |

- **Storage & RAM**: ~35 GB free disk for Hugging Face model caches (~100 GB if self-hosting both API models via `serve_models.py`, which adds ~62 GB for `Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16` and ~3 GB for `Nemotron-3.5-Embed-1B-BF16`) and ≥ 32 GiB system RAM.
- **Development & test environment**: Developed and tested on NVIDIA A40 GPUs (46 GiB VRAM each, 8-GPU node with 128 CPU cores / 1 TiB RAM) — using 1 A40 for sequential runs, 2 A40s for `1_2_parallel.py`, and 3 additional A40s when self-hosting via `serve_models.py`.

## Setup

### Local Setup (`uv`)

Run the following from the Curator repository root:

```bash
cd tutorials/multimodal/omni-fuse-data-curation

# 1. Ensure ffmpeg is installed (Ubuntu/Debian example; skip if already on PATH)
sudo apt-get update && sudo apt-get install -y ffmpeg

# 2. Install Python dependencies (includes spaCy en_core_web_sm and the hf CLI)
uv sync
source .venv/bin/activate

# 3. Log in to Hugging Face and configure API credentials
hf auth login
cp .env.example .env
# Edit .env and set NV_BUILD_API_KEY=<key from https://build.nvidia.com>

# 4. Clone LanguageBind (required for the EEE fusion expert)
git clone --depth 1 https://github.com/PKU-YuanGroup/LanguageBind.git third_party/LanguageBind

# 5. Download the Lighthouse CG-DETR checkpoint (required for SNS video forward extraction)
mkdir -p model_files
curl -L -o model_files/best.ckpt \
  https://zenodo.org/records/13960580/files/clip_cg_detr_qvhighlight.ckpt
```

### Docker Setup

The provided `Dockerfile` pre-installs Python 3.12, `ffmpeg`, `LanguageBind` (at `/opt/LanguageBind`), and all dependencies from `pyproject.toml`. Prepare `.env` and `model_files/best.ckpt` in the tutorial directory, then build and run:

```bash
cd tutorials/multimodal/omni-fuse-data-curation
cp .env.example .env  # edit .env to set NV_BUILD_API_KEY
mkdir -p model_files
curl -L -o model_files/best.ckpt \
  https://zenodo.org/records/13960580/files/clip_cg_detr_qvhighlight.ckpt

docker build -t omnifuse-tutorial .
docker run --gpus all --ipc=host --shm-size=16g --rm -it \
  -v "$PWD:/workspace" \
  -v /path/to/data:/data \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  omnifuse-tutorial
```

Inside the container, run `hf auth login` once if your host `~/.cache/huggingface` is not already authenticated. The image installs the default API-first dependencies; if you plan to run `serve_models.py` inside the container, run `uv sync --extra serve` first.

### Optional: Self-Hosting the API Models

Instead of `build.nvidia.com`, you can self-host the describer and embedder locally using NeMo Curator's `InferenceServer` (`serve_models.py`, backed by Ray Serve + vLLM). First install the optional `serve` extra:

```bash
uv sync --extra serve
```

Then launch both models behind a single OpenAI-compatible endpoint in a separate terminal, pinned to GPUs reserved for serving via `CUDA_VISIBLE_DEVICES` (`serve_models.py` uses an isolated Ray temp directory so pipeline runs do not collide with it):

```bash
# Serve both models on one endpoint (2 GPUs for the 30B describer + 1 GPU for the 1B embedder)
CUDA_VISIBLE_DEVICES=2,3,4 python serve_models.py --port 8000

# On 80+ GiB GPUs (e.g., H100 / B200), you can run the describer with TP=1:
# CUDA_VISIBLE_DEVICES=2,3 python serve_models.py --port 8000 --describer-tp 1
```

You can also serve only one model at a time with `--models describer` or `--models embedder` (for example on separate ports or machines). Once ready, point `.env` at the server (no API key is required for non-NVIDIA URLs unless your server enforces one):

```dotenv
NVIDIA_API_BASE_URL=http://localhost:8000/v1
# Optional when serving both models on one port (defaults to NVIDIA_API_BASE_URL):
NVIDIA_EMBEDDING_BASE_URL=http://localhost:8000/v1
```

`serve_models.py` automatically isolates `transformers` v5 in the embedder's Ray actor `runtime_env` (keeping the tutorial's `transformers<5` environment intact for LanguageBind and GroundingDINO) and disables FlashInfer's JIT sampler when `nvcc` is unavailable (such as inside the `cuda-runtime` Docker image). You can also point `.env` at any external OpenAI-compatible server (e.g. standalone vLLM or NIM).

## Data Preparation

### Data Layout

This tutorial is bring-your-own data. Supported raw modalities are `text`, `image`, `audio`, and `video`. Each pool directory contains raw files, text annotations, and a `pair_mapping.jsonl` manifest:

```text
my_pool/
  raw/
  annotations/
  pair_mapping.jsonl
```

Each line in `pair_mapping.jsonl` must specify `data_path` plus either `annotation_path` or inline `annotation` text (any extra keys are preserved as record metadata):

```json
{"id": "sample-1", "data_path": "raw/sample.jpg", "annotation_path": "annotations/sample.txt"}
{"id": "sample-2", "data_path": "raw/sample.wav", "annotation": "A person speaks over background music."}
```

### Reference Datasets

The Omni-Fuse paper and tutorial runs use five public datasets across the four modalities. Each dataset must be formatted into the [Data Layout](#data-layout) above (`raw/`, `annotations/`, and `pair_mapping.jsonl`, with ALFRED trajectory frames encoded as `.mp4` videos) before pointing `configs/omni_fuse_hybrid.yaml` at it:

- **Image — TextCaps**: [lmms-lab-encoder/TextCaps](https://huggingface.co/datasets/lmms-lab-encoder/TextCaps)
- **Audio — AudioCaps**: [OpenSound/AudioCaps](https://huggingface.co/datasets/OpenSound/AudioCaps)
- **Video — ALFRED**: [KoeYe/ALFRED](https://huggingface.co/datasets/KoeYe/ALFRED) (trajectory frames; official full release at [askforalfred/alfred](https://github.com/askforalfred/alfred))
- **Text (code) — CoNaLa**: [neulab/conala](https://huggingface.co/datasets/neulab/conala)
- **Text (QA) — TriviaQA**: [mandarjoshi/trivia_qa](https://huggingface.co/datasets/mandarjoshi/trivia_qa)

## Running the Pipeline

Update `data_pools` in `configs/omni_fuse_hybrid.yaml` to point to your dataset directories (the shipped config uses small smoke-test defaults; see [Configuration Reference](#configuration-reference) at the end for all tunable settings).

### End-to-End

Run all steps sequentially (prefix `python` with `uv run` if your virtualenv is not activated):

```bash
CONFIG=configs/omni_fuse_hybrid.yaml
(
  for step in 0_validate_inputs 1_sns 2_embed 3_project 4_datablend; do
    python "${step}.py" --config "${CONFIG}" || exit "$?"
  done
)
```

For multi-GPU runs, replace `1_sns` and `2_embed` with `1_2_parallel`:

```bash
CONFIG=configs/omni_fuse_hybrid.yaml
(
  for step in 0_validate_inputs 1_2_parallel 3_project 4_datablend; do
    python "${step}.py" --config "${CONFIG}" || exit "$?"
  done
)
```

### Step-by-Step Reference

Local GPU stages pre-download required Hugging Face weights once per node via Curator's `setup_on_node()` lifecycle before workers load models locally in `setup()`.

- **Step 0 — Validate (`0_validate_inputs.py`)**: Checks data manifests, API key availability, LanguageBind checkout, and the CG-DETR checkpoint path, and prints a resolved summary.
- **Step 1 — SNS (`1_sns.py`)**: Runs forward and/or backward SNS (both starting from the original pair in `bidirectional` mode). Audio descriptions use inline `input_audio` payloads and automatically fall back to an opening preview if the endpoint rejects the full file size. Writes `sns/manifest.jsonl` and JSONL records under `sns/records/` via Curator's `JsonlWriter`.
- **Step 2 — EEE (`2_embed.py`)**: Reads `sns/records/` with Curator's `JsonlReader`, computes `raw` and `annotation` embeddings per expert, and writes Parquet files under `embeddings/data/` via `ParquetWriter` alongside `metadata.json` and `errors.json`.
- **Parallel Steps 1–2 (`1_2_parallel.py`)**: Streams record shards from SNS workers directly into EEE workers while keeping each worker's model stack resident, writes per-shard Parquet outputs into `embeddings/data/` via `ParquetWriter`, and merges shard manifests/errors into the same canonical `sns/` and `embeddings/` layout for Step 3 (plus `parallelism/summary.json`). With the default two-A40 profile:

  ```text
  GPU 0: SNS worker A: shard 0 -> shard 2 -> shard 4 -> ...
         SNS worker B: shard 1 -> shard 3 -> shard 5 -> ...
  GPU 1: EEE:                    shard 0 -> shard 1 -> ...
  ```

- **Step 3 — Projection (`3_project.py`)**: Reads `embeddings/data/` with Curator's `ParquetReader`, trains the projection MLP over all expert embeddings (global barrier), and writes `model.json`, `model.pt`, `loss_history.json`, `metrics.json`, and projected Parquet records under `projection/data/` via `ParquetWriter`.
- **Step 4 — Datablend (`4_datablend.py`)**: Reads `projection/data/` with Curator's `ParquetReader`, embeds `datablend.query` with the projection's anchor expert (`text-based`, or the first configured expert), ranks projected records by cosine similarity, and writes `datablend_ranked.jsonl` plus the selected blend under `datablend/topk/` via `JsonlWriter` (text rows include the SNS-refined `raw_text` alongside the original `raw_path`).

## Output Layout

```text
outputs/<experiment_id>/
  config.resolved.json
  sns/
    manifest.jsonl
    records/*.jsonl
    media/
    shards/
  embeddings/
    metadata.json
    errors.json
    data/*.parquet
    shards/
  parallelism/
    summary.json
  projection/
    model.json
    model.pt
    loss_history.json
    metrics.json
    data/*.parquet
  datablend/
    datablend_ranked.jsonl
    topk/*.jsonl
```

## Configuration Reference

`configs/omni_fuse_hybrid.yaml` ships with tiny smoke-test overrides (`n_samples: 1`, `num_epochs: 1`, `batch_size: 4`, `hidden_layer_size: 256`, `top_k: 4`) and omits fields that already use sensible defaults. Update the pool paths first, then tune the sections below for full runs (relative paths set in YAML resolve relative to the YAML file's directory):

- **Top-level (`experiment_id`, `output_dir`)**: Artifacts are written to `<output_dir>/<experiment_id>/` (`output_dir` defaults to `outputs/` in the tutorial directory). Change `experiment_id` to avoid overwriting earlier runs.
- **`data_pools`**: List of input pools. Each entry takes:
  - `name`, `modality` (`text`, `image`, `audio`, or `video`), `root_dir`, and optional `mapping_file` (default `pair_mapping.jsonl`).
  - `n_samples`: cap records loaded per pool (omit or set `null` to load the full pool).
  - `shuffle` (default `false`): deterministically shuffle before applying `n_samples`.
  - `max_file_size_mb` (default `null`): skip raw files exceeding this size in MiB (useful to stay within inline API payload limits).
- **`sns`** (optional; defaults apply when omitted):
  - `enabled` (`true`) and `direction` (`forward`, `backward`, or `bidirectional`).
  - `mi_ratio` (`0.75`): mutual-information gate `sim(candidate) >= mi_ratio * max(sim(original), 0.05)`. Lower values accept more aggressive trims; higher values keep originals unless similarity stays close.
  - `tau_forward_text` (`0.05`), `tau_forward_image` (`0.10`), `tau_forward_audio` (`0.10`), `tau_forward_video` (`0.10`), `tau_backward` (`0.10`): per-modality relevance thresholds. Higher values prune more aggressively; lower values retain more content.
  - `cg_detr_checkpoint`: path to the Lighthouse CG-DETR checkpoint (defaults to `model_files/best.ckpt` in the tutorial directory).
- **`eee`** (optional; defaults apply when omitted):
  - `experts` (default `["text-based", "fusion", "e2e"]`): subset of experts to run.
  - API credentials and self-hosted endpoint overrides are configured via `.env` (`NV_BUILD_API_KEY`, `NVIDIA_API_BASE_URL`, `NVIDIA_EMBEDDING_BASE_URL`).
- **`parallelism`** (used only by `1_2_parallel.py`):
  - `records_per_shard` (`25`): smaller shards start SNS→EEE overlap sooner with slightly more merge overhead.
  - `sns_workers` (`1`), `eee_workers` (`1`), `sns_gpus_per_worker` (`1.0`), `eee_gpus_per_worker` (`1.0`): match to your GPU count and VRAM (see [Hardware Requirements](#hardware-requirements)).
- **`projection`**:
  - `num_gpus` (`1`): set `0` for CPU, `1` for single GPU, or `> 1` for PyTorch `DataParallel`.
  - `num_epochs` (`100`), `batch_size` (`128`), `hidden_layer_size` (`512`): smoke-test config overrides these to `1`, `4`, and `256`; remove those overrides or raise them for full datasets.
- **`datablend`**:
  - `query` (required): natural-language description of the target blend (e.g., `"natural, real-world scenes containing objects, landscapes, subjects, or people"`).
  - `top_k` or `blend_fraction`: select either the top *K* rows (`top_k` takes precedence) or a fraction of the pool (`0 < blend_fraction <= 1`); if neither is set, all ranked rows are exported.
