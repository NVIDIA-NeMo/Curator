# PDF Extraction Pipeline using Nemotron-Parse 3.5

Convert PDFs into interleaved parquet: text blocks, HTML tables and picture crops in reading order, using
[`nvidia/Nemotron-3.5-Parse`](https://huggingface.co/nvidia/Nemotron-3.5-Parse).

```
manifest.jsonl -> render pages (CPU) -> HTTP requests -> Parse 3.5 server (GPU) -> decode + crop (CPU) -> parquet
```

The pipeline is a client of an OpenAI-compatible endpoint that serves the model. Rendering, requests and decoding are
separate stages, so they overlap and scale on CPU while the server keeps the GPUs busy.

## Setup

```bash
git clone https://github.com/NVIDIA-NeMo/Curator.git
cd Curator
uv sync --extra interleaved_cpu --extra nemotron_parse --extra cv2
```

The `nemotron_parse` extra installs the model's own package, which decodes its output, from a pinned revision of the
model repository; no weights are downloaded. The package also registers a vLLM plugin that needs vLLM 0.25 or later, so
do not load a model with vLLM in-process from this environment.

## Serve the model

The pipeline needs an OpenAI-compatible endpoint that serves the model. Pick one:

- **Curator serves it.** Add `--extra inference_server` to the `uv sync` command, install `etcd` and `nats-server` with
  [`docker/common/install_etcd_nats.sh`](https://github.com/NVIDIA-NeMo/Curator/blob/main/docker/common/install_etcd_nats.sh),
  and pass `--model-path` with a local copy of the
  [model repository](https://huggingface.co/nvidia/Nemotron-3.5-Parse)'s `main` branch, which holds the `dflash2` draft
  model. The tutorial starts one Dynamo replica per GPU of the Ray cluster and eight HTTP client workers per replica.
- **You serve it.** Start the model with vLLM in its own environment, following the model card. Its command serves the
  model as `nemotron-parse`, which is the name the pipeline requests by default. Run one server per GPU and put a load
  balancer in front when you have several GPUs. Pass `--inference-server-endpoint`, and `--client-num-workers` with
  four workers per serving GPU.

## Run the tutorial

```bash
# One JSON line per PDF
for f in /path/to/pdfs/*.pdf; do
    echo "{\"file_name\": \"$(basename $f)\"}" >> manifest.jsonl
done

uv run python tutorials/interleaved/nemotron_parse_pdf/main.py \
    --manifest manifest.jsonl \
    --pdf-dir /path/to/pdfs \
    --output-dir /path/to/output \
    --model-path /path/to/Nemotron-3.5-Parse
```

With your own endpoint, replace `--model-path` with
`--inference-server-endpoint http://localhost:8000/v1 --client-num-workers 4`.

Each HTTP client worker sends up to `--inference-batch-size` (64) page requests at a time. A page whose generation stops
at the token limit or a repetition stop is usually the model repeating itself; it produces no rows.

To account for every page instead, construct `NemotronParsePDFReader` in Python with `track_pages=True` and write with
`on_materialize_error="warn"`. Each PDF's metadata row then lists a `populated`, `partial`, `empty` or `failed` outcome
per page, and `validate_page_outputs` checks the written Parquet against the expected page counts. The
[Nemotron-Parse PDF guide](https://docs.nvidia.com/nemo/curator/latest/curate-text/load-data/nemotron-parse-pdf#check-page-outcomes)
describes the options.

## Faster runs

Opt-in settings, measured on 1,000 PDFs (11,788 pages) against four GPUs:

- `--max-page-size 1024 1024` renders smaller pages: 3.6x fewer prompt tokens, for about one point of word recall
  against the PDFs' text layer (96.4% instead of 97.2% in one test). The default is the model card's maximum, 1664x2048.
- `--sampling-params '{"repetition_detection": {"max_pattern_size": 128, "min_count": 200, "min_pattern_size": 8}}'`
  lets a vLLM server stop a page that is repeating itself instead of running to the token limit: 136 s instead of
  146 s, with the same number of parsed pages. Use it with a plain vLLM server; Dynamo rejects the field.

## Reference

`main.py --help` lists every flag. The
[Nemotron-Parse PDF guide](https://docs.nvidia.com/nemo/curator/latest/curate-text/load-data/nemotron-parse-pdf)
describes the reader's parameters, the output schema and the inference metrics.
