# PDF Extraction Pipeline using Nemotron Parse 3.5

Convert PDFs into interleaved Parquet with text, tables, and images in reading
order. The served tutorial runs Nemotron Parse 3.5 in single-pass mode by default.

## Setup

From the Curator checkout, install the tutorial dependencies in your active Python
environment:

```bash
uv pip install -e ".[interleaved_cpu,text_cpu,cv2]"
```

## Served Nemotron Parse 3.5

Install the client parser from the same model revision as your server. The
[serving guide](../../../fern/versions/main/pages/curate-text/load-data/nemotron-parse-pdf.mdx#served-nemotron-parse-35)
covers the model package, external vLLM, and managed Dynamo. For an installed
Curator package, use `uv pip install "nemo-curator[interleaved_cpu,text_cpu,cv2]"`
in place of the editable install.

## Run the tutorial

Create `manifest.jsonl` with one filename per line, relative to your PDF source:

```jsonl
{"file_name": "document.pdf"}
```

Run the pipeline against your existing Parse 3.5 endpoint. Set the model name
to the name reported by the server's `/v1/models` endpoint.

```bash
python tutorials/interleaved/nemotron_parse_pdf/main.py \
    --manifest manifest.jsonl \
    --pdf-dir /path/to/pdfs \
    --output-dir /path/to/output \
    --inference-server-endpoint http://parse-server:8000/v1 \
    --inference-server-model-name nemotron-parse
```

This command processes up to 50 pages per PDF by default. Set `--max-pages` for a different limit, or use page-based tasks below to cover every selected page.

The external client starts four workers with up to 32 concurrent requests per
worker. Set `--client-num-workers` and `--inference-batch-size` for your workload.

For [Curator-managed Dynamo](../../../fern/versions/main/pages/curate-text/load-data/nemotron-parse-pdf.mdx#curator-managed-dynamo),
replace the two endpoint options with `--model-path /path/to/model
--nemotron-parse-path /path/to/model`. Dynamo starts one replica per Ray-visible
GPU, and the client defaults to four workers per GPU. On a Slurm-backed Ray
cluster, run the tutorial once with `RAY_ADDRESS` set to your job's Ray head.
Use shared paths for the manifest, PDFs, and output, and make the matching
client package available on the workers. For managed serving, the local model
and template paths must also be available on the serving nodes.

### Page-based tasks and streaming

For a counted, versioned manifest, add `--pages-per-task 64
--page-budget-extraction-config extraction.json` and select a fresh output
directory. Use single-pass mode and the Ray Data executor. Add
`--overlap-rendering --stream-page-tasks` to render the next task while the
current requests finish and write each PDF as soon as its ranges are complete.
The driver checks the final output against the manifest. See
[page-based tasking](../../../fern/versions/main/pages/curate-text/load-data/nemotron-parse-pdf.mdx#page-based-tasking)
and [streaming limits](../../../fern/versions/main/pages/curate-text/load-data/nemotron-parse-pdf.mdx#stream-page-tasks).

To compare Ray-scheduled rendering, use `--range-per-task` in place of the two overlap flags. This runs rendering and HTTP inference in separate Ray actor pools and keeps the same per-document writer. Each pool starts with the configured number of client workers.

When Dynamo and streaming share a Ray cluster, size `--client-num-workers` to
leave CPU slots for serving, postprocessing, and writing. If inference starts
and no PDFs are written, check Ray for pending postprocessing tasks.

### Migrate an in-process invocation

`inprocess.py` forwards to the same served CLI as `main.py`. Replace
`--backend` with the endpoint or managed Dynamo arguments above. Use the
Parse 3.5 model and matching client package.

## Input formats

Choose one PDF source.

| Flag | Input |
|------|-------|
| `--pdf-dir` | Directory of PDFs |
| `--zip-base-dir` | CC-MAIN-style numbered ZIP archives |
| `--jsonl-base-dir` | JSONL files containing base64-encoded PDFs |

## Output

Each row represents a document element. Use `page_number` for the zero-based
physical page, `position` for reading order, and `modality` to identify text,
tables, images, and metadata. Served 3.5 tables use HTML in `text_content`.
Image rows contain PNG bytes in `binary_content`.

```python
from pathlib import Path

import pandas as pd

path = next(Path("/path/to/output").glob("*.parquet"))
rows = pd.read_parquet(path)
print(rows[["page_number", "modality", "text_content"]].head())
```

Run `main.py --help` for all options. See the
[PDF pipeline reference](../../../fern/versions/main/pages/curate-text/load-data/nemotron-parse-pdf.mdx)
for raster settings, recovery, and the hardware-independent benchmark.
