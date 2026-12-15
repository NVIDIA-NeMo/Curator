# Granary v2 text stage

[pipeline.yaml](pipeline.yaml) is the text stage of the Granary v2
English and European pipelines. It enriches one ASR group's output with eight
operations (PnC, language ID, text normalization, captioning, code switching,
speech QA, ITN and disfluency removal) on the Qwen3.6-27B-FP8 server its
`inference_server` block defines in [common.yaml](common.yaml): four NVIDIA Dynamo
replicas of two GPUs each. It has no entity-recovery step. It runs as its own job, from the group's
`<stem>_asr.jsonl` to `<stem>.jsonl`, after the [metadata](../metadata/README.md) and
[ASR](../asr_pipeline/README.md) stages.
[pipeline_sharded.yaml](pipeline_sharded.yaml) runs the same operations on sharded input and writes one manifest per
shard; see the [sharded text example](#sharded-text-example).

## 1. Prepare the environment

This stage runs in the `curator-granary-full` image, with the `model_dir` and on the node of the metadata tutorial's
[shared environment](../metadata/README.md#1-build-and-prepare-the-shared-environment). The text model downloads from
Hugging Face on first use unless already cached; setting `model_identifier` to a local snapshot directory avoids that.
For other GPU counts, Ray detects the node's GPUs; set `inference_server.models.0.num_replicas` (two GPUs each) and,
if needed, `ray_client.num_cpus`.

The input is the group's `$ASR_FILE` from the [ASR tutorial](../asr_pipeline/README.md). Keep the values the metadata
tutorial set (`MODELS`, `DATA`, `OUTPUT`, `GROUP`, `ASR_FILE`, `OUT_FILE` and `LANGS`).

## 2. Start the model server

The text stage needs the text server. Start the container in a first terminal, unless the ASR tutorial's is still
open:

```bash
docker run --rm -it --name granary --gpus all --ipc=host \
  -v "$MODELS:$MODELS:ro" -v "$DATA:$DATA:ro" \
  -v "$PWD/.cache/granary:/cache" -v "$OUTPUT:/output" \
  -e HF_HOME=/cache/huggingface -e HF_HUB_OFFLINE -e MODELS -e DATA -e GROUP -e ASR_FILE -e OUT_FILE \
  curator-granary-full bash
```

In the container, start a Ray cluster from the text YAML's `ray_client` block and the server from its
`inference_server` block. The server's four replicas take all eight GPUs, so no metadata or ASR job can run while it
is up:

```bash
source /opt/venv/env.sh
set -euo pipefail
RAY_AUTH_TOKEN="$(openssl rand -hex 32)"
export RAY_AUTH_MODE=token RAY_AUTH_TOKEN
printf '%s\n' "$RAY_AUTH_TOKEN" > /tmp/ray_auth_token
python -u - <<'PY_SERVER' 2>&1 | tee /output/server.log
import os
from pathlib import Path
from threading import Event

from huggingface_hub import snapshot_download
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from nemo_curator.config.run import create_ray_client_from_yaml

with initialize_config_dir(config_dir=os.path.abspath("tutorials/audio/granary_v2/text_pipeline"), version_base=None):
    cfg = compose(
        "pipeline",
        overrides=[f"model_dir={os.environ['MODELS']}", "output_dir=/output/run", "cache_root=/cache/compilation"],
    )
# Keep the served model name as the Hub id after model_identifier becomes a local snapshot path.
cfg.model_name = str(cfg.model_name)
cfg.model_identifier = snapshot_download(
    repo_id=cfg.model_identifier, revision=cfg.inference_server.models[0].engine_kwargs.revision
)
with create_ray_client_from_yaml(cfg), instantiate(cfg.inference_server) as server:
    Path("/tmp/ray_address").write_text(os.environ["RAY_ADDRESS"] + "\n")
    Path("/tmp/endpoint").write_text(server.endpoint + "\n")
    print(f"Ready: {server.endpoint}. Keep this terminal open; Ctrl-C stops serving.", flush=True)
    try:
        Event().wait()
    except KeyboardInterrupt:
        pass
PY_SERVER
```

Wait for `Ready:`. The snapshot download fixes the text model to the YAML's revision; `HF_HOME` keeps it in the mounted
cache across runs.

## 3. Run the pipeline

In a second terminal, enter the container and run the text stage on the server's Ray cluster (`RAY_ADDRESS`) and
endpoint:

```bash
docker exec -it granary bash
```

```bash
source /opt/venv/env.sh
set -euo pipefail
export RAY_AUTH_MODE=token RAY_AUTH_TOKEN="$(cat /tmp/ray_auth_token)" RAY_ADDRESS="$(cat /tmp/ray_address)"
STAGES=../../tutorials/audio/granary_v2
python -u nemo_curator/config/run.py --config-path "$STAGES/text_pipeline" --config-name pipeline \
  manifest_path="/output/run/$ASR_FILE" output_path="/output/run/$OUT_FILE" \
  model_dir="$MODELS" output_dir=/output/run endpoint="$(cat /tmp/endpoint)" \
  2>&1 | tee /output/text.log
```

With `RAY_ADDRESS` set, the shared runner joins that cluster instead of starting one, and it never starts or stops the
text server. A run on two or three clips is dominated by model start-up (several minutes for the text model on first
use). The run saves its composed config and command-line overrides under `/output/run/.hydra/text`.

## 4. Inspect the result

```bash
docker run --rm -i -v "$OUTPUT:/output:ro" --entrypoint python curator-granary-full - "$OUT_FILE" "$LANGS" <<'PY'
import json
import sys
from pathlib import Path

root = Path('/output/run')
name, langs = sys.argv[1], set(sys.argv[2].split(','))
metadata = [json.loads(line) for line in (root / 'metadata.jsonl').read_text().splitlines()]
final = [json.loads(line) for line in (root / name).read_text().splitlines()]
expected = {row['audio_item_id']: row for row in metadata if row.get('source_lang') in langs}
actual = {row['audio_item_id']: row for row in final}
assert len(actual) == len(final) == len(expected)
assert actual.keys() == expected.keys()
fields = (
    'best_prediction',
    'abbreviated_text',
    'pnc_text', 'llm_language_prediction', 'tn_raw', 'captioning_text',
    'code_switched_text', 'speech_qa_text', 'itn_raw', 'itn_clean',
)
flagged = 0
for clip_id, row in actual.items():
    assert row['source_lang'] in langs
    if row.get('best_prediction_source') == 'fallback':
        assert row.get('fallback_model_prediction')
    for key in ('audio_filepath', 'original_audio_filepath', 'original_offset', 'original_end'):
        assert row[key] == expected[clip_id][key], (clip_id, key)
    assert Path(row['audio_filepath']).is_file()
    if row.get('_skipme'):
        flagged += 1
        print('FLAGGED', clip_id, row['_skipme'], row.get('additional_notes'))
    else:
        assert all(isinstance(row.get(key), str) and row[key].strip() for key in fields), row
print(f'{len(metadata)} metadata rows; {len(final)} final rows; {flagged} flagged')
assert final, 'No clips selected; inspect metadata language/VAD notes'
PY
```

The check prints `FLAGGED` for rows the pipeline rejected and fails if the final rows do not map back to the metadata
clips; it does not judge transcript quality, so read the transcripts in `$OUTPUT/run/$OUT_FILE`. `$OUTPUT/run/`
contains:

| Path | Contents |
| --- | --- |
| `metadata.jsonl` | All metadata results, including rejected, other-language and no-speech audit rows |
| `$ASR_FILE` | Selected clips with primary/recovery predictions, selection source and the cleaned transcript |
| `$OUT_FILE` | The same rows with the enriched text and rejection notes |
| `audio/` | Opus clips for all speech segments |
| `rttm/` | Recording-level speaker turns |
| `speechbrain_cache/` | SpeechBrain language-ID model cache |

Empty output can reflect no speech, language rejection or the wrong ASR group for the input; inspect
`metadata.jsonl` before changing settings. Nonempty fields and successful requests do not establish
transcript accuracy or semantic quality; review generated text and `additional_notes` first.

## 5. Stop the server

When the text stage finishes, press Ctrl-C in the first terminal to stop the server and its Ray cluster, then `exit`.

## Sharded text example

[pipeline_sharded.yaml](pipeline_sharded.yaml) runs the eight text operations of `pipeline.yaml` on the shard
manifests the [sharded ASR example](../asr_pipeline/README.md#sharded-asr-example) publishes. It treats each manifest as one
shard, writes one manifest per shard, and on a rerun skips the shards that are finished. List the published manifests
in a third `input_cfg`, with the same `corpus` names:

```yaml
- input_cfg:
    - type: nemo
      corpus: corpus_a
      manifest_filepath: /output/sharded_asr/corpus_a/shard__OP_0..63_CL_.jsonl
    - type: nemo
      corpus: corpus_b
      manifest_filepath: /output/sharded_asr/corpus_b/manifest__OP_0..63_CL_.jsonl
```

Start the text server as in section 2. In section 3's second terminal, in place of its text command, run the stage into a new `output_dir` and publish the shard manifests:

```bash
STAGES=../../tutorials/audio/granary_v2
python -u nemo_curator/config/run.py --config-path "$STAGES/text_pipeline" --config-name pipeline_sharded \
  input_cfg_path=/data/text_input_cfg.yaml model_dir="$MODELS" output_dir=/output/sharded_text \
  endpoint="$(cat /tmp/endpoint)" 2>&1 | tee /output/text_sharded.log
python -c "from nemo_curator.stages.audio.io import finalize_nemo_speech_output as f; print(f('/output/sharded_text'))"
```

The first command sends the text requests and writes one receipt per row. The second checks that every shard is
complete and publishes each shard's manifest with its `.done` marker:

```text
/output/sharded_text/
├── corpus_a/
│   ├── shard_0.jsonl         # one row per row of /output/sharded_asr/corpus_a/shard_0.jsonl
│   ├── shard_0.jsonl.done
│   └── ...
└── corpus_b/
    ├── manifest_0.jsonl
    ├── manifest_0.jsonl.done
    └── ...
```

Each row keeps the ASR columns and adds the columns `pipeline.yaml` writes: `pnc_text`, `llm_language_prediction`,
`tn_raw`, `captioning_text`, `code_switched_text`, `speech_qa_text`, `itn_raw` and `itn_clean`. The clips are not
copied, and `audio_filepath` stays the clip's absolute path. The shard reader decodes each clip although the text
operations use no audio, so the clips must be reachable from this job.

A row whose `_skipme` is set (a clip the ASR example did not transcribe, or flagged) gets no text request. It is
written with `read_error: true`, an empty `audio_filepath` and empty text columns; `_skipme` and the row's other
columns keep their values. The rows keep the ASR shard manifest's order, so its clip path is on the same row there.

To resume or extend a run, repeat both commands with the same `output_dir`, as for the metadata example. A rerun of
finished shards sends no text request.

Limits of this example:

- Publishing is all or nothing, as for the metadata example. A text request that still fails after its retries stops
  the run before anything is published, and the rerun repeats every shard of that run.
- `pipeline.yaml` is not a substitute on this data: given the ASR `output_dir` as `manifest_path`, it
  also reads that run's receipt files as rows.

## What each stage does

The M English rows of the ASR tutorial's [one-hour recording](../asr_pipeline/README.md#what-each-stage-does):

```mermaid
flowchart TD
    ASROUT[("english_asr.jsonl: M rows")] --> PNC
    subgraph TXT["text: the same M rows; Qwen3.6-27B on four two-GPU Dynamo replicas"]
        PNC["PnC: pnc_text"] --> LANG["LanguageID: flags a wrong language"]
        LANG --> TN["TN: tn_raw"]
        TN --> FUSED["Captioning, code switching and SpeechQA<br/>sent together"]
        FUSED --> ITN["ITN: itn_raw"]
        ITN --> DIS["Disfluency removal: itn_clean"]
    end
    DIS --> OUT[("english.jsonl: M rows, flagged rows included")]
```

**Text.** The text model runs with 512 output tokens per reply and a 2048-token context. PnC, TN, code switching, ITN
and disfluency removal each return the whole transcript plus their edits, so a transcript longer than about 500 tokens
cannot be returned in full. That is rare for real speech: at average speaking rates a 40 s transcript is 80–330
tokens. A reply that stops at the cap is discarded in every step: the row keeps the step's input text, or `SKIP` for
SpeechQA, gets the note `fallback (output_truncated)` and is flagged `Output truncated:<step>`, so the later text steps
skip it. vLLM rejects a request whose prompt plus 512 output tokens exceeds the context: that row keeps its input text
instead of failing the batch, gets the note `skipped (input_too_long)` and is flagged `Input too long:<step>`. At the
defaults this happens in the code-switching step, whose prompt is about 1,300 tokens, for a transcript above roughly
200 tokens; `ignore_skip_me=true`, which sends flagged rows on, can cause it in other steps.

**Text options.** `ignore_skip_me=true` (off by default) makes every text stage process flagged rows too; the language
check still keeps an existing flag.

## Observed throughput

The 2026-12-09 stage benchmarks ran this YAML on each English and European ASR group's ASR output, on one node with
eight NVIDIA H100 80 GB GPUs per run, in the `curator-granary-full` image. Each run used the group's text command from
[benchmarking/README.md](../../../../benchmarking/README.md#granary-stage-benchmarks), as written on Ray Data and with
`--executor=xenna` added on Xenna; `<ASR_FILE>` is the group's ASR output (the group table of
[asr_pipeline/README.md](../asr_pipeline/README.md)) and `<text cap>` its text cap from the benchmarking README's
table (`th_fa_qwen_asr_whisper` and `ms_tl_whisper_qwen_asr` have none):

```bash
python benchmarking/scripts/audio_text_llm_benchmark.py \
  --yaml-config=tutorials/audio/granary_v2/text_pipeline/pipeline.yaml \
  --benchmark-results-path=/results/<group>_text --model-dir=/models --cache-root=/cache/compilation \
  --max-input-hours=<text cap> --input-manifest=/results/<group>_asr/results/<ASR_FILE>
```

| ASR group | Rows (audio) | Requests (fallbacks) | Ray Data | Xenna |
| --- | ---: | ---: | ---: | ---: |
| `en_qwen_omni_qwen_asr` | 46,448 (130.0 h) | 371,490 (554) | 79.2 min, **12.3** | 74.0 min, **13.2** |
| `european_qwen_omni_qwen_asr` | 34,308 (127.0 h) | 274,380 (696) | 77.0 min, **12.4** | 70.5 min, **13.5** |
| `european_parakeet_v3_whisper` | 46,308 (153.0 h) | 370,057 (2,693) | 86.7 min, **13.2** | 92.6 min, **12.4** |
| `european_whisper_parakeet_v3` | 52,273 (122.0 h) | 417,895 (4,048) | 89.1 min, **10.3** | 110.1 min, **8.3** |
| `th_fa_qwen_asr_whisper` | 45,435 (86.5 h) | 360,143 (6,530) | 77.6 min, **8.4** | 77.2 min, **8.4** |
| `ms_tl_whisper_qwen_asr` | 8,324 (29.3 h) | 61,804 (390) | 26.5 min, **8.3** | 27.4 min, **8.0** |

Times are `time_taken_s`, which covers the reader, the eight operations and the writer. Throughput is in audio hours per
GPU hour: the rows' audio hours (their clips' durations) divided by eight GPUs times `time_taken_s`. The rows are the
Ray Data run's; each executor drew its capped sample from its own ASR output. The server's start-up (0.8 to 2.5 minutes)
is reported separately and excluded; counting it lowers these rates by at most 3.2%. These runs used the YAML's earlier
Ray Serve server block, which added replicas (two GPUs each, up to four) while the stage ran, so their start-up fell
inside the timer. The YAML now starts four Dynamo replicas before the stage; that setup has not been measured yet.
Requests and fallbacks are the Ray Data run's. Main's text benchmark did not record its rows' audio hours, so it has no
rate in this unit: it measured 1.53 (Ray Data) and 3.79 (Xenna) rows per GPU-second on 14,290 English rows (2026-10-20),
with Gemma-4-31B and four replicas up before the timer. On LibriSpeech this YAML runs at 1.22 and 1.30 rows per
GPU-second with Qwen3.6-27B-FP8. The model, the rows and when the replicas start differ, so the gap is not attributed to
any one of them.

## Troubleshooting

- **Text stage requests fail to connect:** the first terminal's server stopped; start it again and pass its new
  `endpoint`.
- **Slow first start:** the text replicas install their packages and compile kernels on first use; later runs reuse
  `/cache`.
- **`Input too long:` flags:** the step's prompt, its input and its output cap did not fit `max_model_len`; at the
  defaults the code-switching step flags transcripts above roughly 200 tokens. Raise the text model's `max_model_len`
  (`text_model.engine_kwargs`).
- **Many `Output truncated:` flags:** the model is looping, or the transcripts are longer than 512 output tokens
  allow; raise `max_tokens` in `text_pipeline/common.yaml` (`text_generation`) and the text model's `max_model_len`
  (`text_model.engine_kwargs`) by the same amount.
- **Other errors:** read `$OUTPUT/server.log` and the stage's log, `$OUTPUT/text.log`.
