# Granary v2 text stage

[pipeline.yaml](pipeline.yaml) is the text stage of the Granary v2
English and European pipelines. It enriches one ASR group's output with eight
operations (PnC, language ID, text normalization, captioning, code switching,
speech QA, ITN and disfluency removal) on the Qwen3.6-27B-FP8 server its
`inference_server` block defines in [common.yaml](common.yaml): Ray Serve
replicas of two GPUs each, up to four. It has an opt-in entity-recovery step. It runs as its own job, from the group's
`<stem>_asr.jsonl` to `<stem>.jsonl`, after the [metadata](../metadata/README.md) and
[ASR](../asr_pipeline/README.md) stages.
[pipeline_sharded.yaml](pipeline_sharded.yaml) runs the same operations on sharded input and writes one manifest per
shard; see the [sharded text example](#sharded-text-example).

## 1. Prepare the environment

This stage runs in the `curator-granary-full` image, with the `model_dir` and on the node of the metadata tutorial's
[shared environment](../metadata/README.md#1-build-and-prepare-the-shared-environment). The text model downloads from
Hugging Face on first use unless already cached; setting `model_identifier` to a local snapshot directory avoids that.
For other GPU counts, Ray detects the node's GPUs; set
`inference_server.models.0.deployment_config.autoscaling_config.max_replicas` (two GPUs each) and, if needed,
`ray_client.num_cpus`.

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
`inference_server` block. Its replicas start when the text stage sends requests and take up to all eight GPUs, so no
metadata or ASR job can run while it is up:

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

## Optional: contextual-ASR context and prompts

[common.yaml](common.yaml) defines two more stages that neither text YAML lists, so a default run does not change.
They add, per row, the context a contextual (biased) ASR model is trained with:

- `contextual_asr_extraction` sends `pnc_text` with the [contextual_asr](prompts/contextual_asr.yaml) prompt and
  keeps the model's reply, one JSON object, in `context_asr_raw`.
- `contextual_asr_prompt_variant` sends no request. It parses that reply into the `context_asr` column: up to three
  domain labels (`coarse_context_terms`), the transcript's entities (`fine_context_terms`, and in nine buckets
  `entity_categories`), up to eight same-domain terms that are not in the transcript (`distractor_terms`), the
  model's own 1–5 ratings (`confidence_coarse`, `confidence_fine`, `estimated_difficulty`) and `speaking_style`. From
  these and the templates in [contextual_asr_prompt_variants.yaml](prompts/contextual_asr_prompt_variants.yaml) it
  adds five instruction prompts: `coarse_context_prompt` (the domain), `fine_context_prompt` (the domain and the
  entities), `distractor_prompt` (the entities mixed with the distractor terms), `partial_context_prompt` (50–80% of
  the entities) and `negative_context_prompt` (a wrong domain).

To run them, list both after `${shared.disfluency_removal}` in the `stages` of `pipeline.yaml`, or in those of
`pipeline_sharded.yaml` before its own writer:

```yaml
  - ${shared.disfluency_removal}
  - ${shared.contextual_asr_extraction}
  - ${shared.contextual_asr_prompt_variant}
  - ${shared.manifest_writer_stage}
```

The extraction allows a reply of up to 2,048 tokens, which with its prompt does not fit the default 2048-token
context: the server would reject every request and each row would be flagged
`Input too long:ContextualASRExtraction`. Start the server with a larger context by adding
`"text_model.engine_kwargs.max_model_len=8192"` to the `overrides` in section 2; the other steps then also accept
the long transcripts they reject at the default.

What to expect:

- A flagged row gets no request. A row whose reply is empty or holds no JSON object gets `context_asr: null` and
  the note `skipped (empty)` or `fallback (invalid_json)` under `ContextualASRPromptVariant`.
- A reply cut off at the cap, or a request still too long for the context, flags the row as in the other steps
  (`Output truncated:ContextualASRExtraction`, `Input too long:ContextualASRExtraction`); the two stages run last so
  that no other step skips such a row.
- The template, the list style and the kept entities of each prompt are drawn from `seed` (42) and the row's
  `audio_filepath` alone, so a rerun gives a row the same prompts in any batch or worker order, and a row whose
  path changes draws anew (`sample_id_key` names the column). `source_lang` adds the templates that name the
  language.
- The terms and ratings are the text model's and are not checked against the audio; review them before training on
  them.
- Distractor generation by sound similarity is not included: `distractor_terms` holds only the terms the text model
  proposes, and when it proposes none the distractor prompt lists the entities alone.

## Optional: pack training instructions

`shared.instruction_packer` in [common.yaml](common.yaml) is defined but is in no `stages` list, so it does not run by
default. It is a CPU step that sends no request: it adds `preference_instructions` to each row, one prompt/target
record per text field the row has, for training a speech-language model:

```json
{"prompt": "Transcribe this audio.", "target": "So we went to the market.", "tags": {"type": "tn-pnc", "target_lang": "en"}}
```

To run it, list `${shared.instruction_packer}` before the writer in the YAML's `stages`, or add this override to
section 3's command:

```bash
  'stages=[${shared.manifest_reader},${shared.pn_c_restoration},${shared.language_id},${shared.text_normalization},${shared.fused_text_l_l_m},${shared.i_t_n_restoration},${shared.disfluency_removal},${shared.instruction_packer},${shared.manifest_writer_stage}]'
```

| `tags.type` | Target | Prompt |
| --- | --- | --- |
| `tn-pnc`, or `tn` when the PnC note does not start with `applied` | `tn_raw`, else `pnc_text` | Drawn from the `transcription` pool plus the pool of the type |
| `itn`, `itn_no-disfluencies`, `captioning`, `code_switched` | `itn_raw`, `itn_clean`, `captioning_text`, `code_switched_text` | Drawn from the pool of the type |
| `speech_qa` | The `A:` line of `speech_qa_text` | Its `Q:` line |
| `context_asr-<variant>` | The transcription target | Each prompt of the row's `context_asr` mapping |
| `translation` | Each entry of the row's `translations` mapping scored 0.7 or more | Drawn from the `translation` pool |

- The pools are in [prompts/instruction_pools.yaml](prompts/instruction_pools.yaml). A row's prompts are drawn from
  its `audio_filepath` and `seed` (42) alone, so a rerun draws the same ones; editing a pool or moving the clips
  changes them.
- A task is skipped when the row has no text in its field or its pool is removed from that file. `context_asr` is
  written only when the contextual-ASR stages above run, listed before the packer; no stage here writes
  `translations`, so the last row of the table applies only to input rows that already carry that field.
- The code-switched text is checked without a model before it is packed. Commentary, a text much longer than the
  transcript and a whole translation are left out; an English word that neither sounds like the word it replaces nor
  appears in another transcript of the row is put back to the transcript's wording. `additional_notes` records
  either under `InstructionPacker`, and `code_switched_text` itself is not changed. `code_switch_guard: false` on
  the stage packs the text as it is.
- The packer does not read `_skipme`, nor any step's note but PnC's: a flagged row is packed from the text it has,
  and a step that fell back leaves its input text as the target. Select rows by `_skipme` before training on the
  instructions.

## What each stage does

The M English rows of the ASR tutorial's [one-hour recording](../asr_pipeline/README.md#what-each-stage-does):

```mermaid
flowchart TD
    ASROUT[("english_asr.jsonl: M rows")] --> PNC
    subgraph TXT["text: the same M rows; Qwen3.6-27B on up to four two-GPU Ray Serve replicas"]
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

**Entity recovery (optional).** [common.yaml](common.yaml) defines `${shared.entity_recovery}` without listing it,
because it needs a human reference transcript in each row's `granary_v1_prediction` field. To run it, list it right
after the reader in `stages` and pass `text_key=entity_recovered_text`. The step gives the named entities of
`abbreviated_text` the reference's spelling and casing and writes the result to `entity_recovered_text`, which PnC
then reads. A row without a reference keeps its transcript, with the note `skipped (empty)`.

**Row gate (optional).** A text stage given `require_true_key: <field>` sends only the rows whose `<field>` is true;
the other rows pass through untouched. For example, `require_true_key: high_quality` in a later run over output that
carries the quality flag below processes only the rows that flag marked.

**Quality flag (optional).** [common.yaml](common.yaml) defines `${shared.transcript_quality_flag}` without listing
it. To run it, list it after `${shared.disfluency_removal}` in the YAML's `stages`. It drops no row and adds two
columns to every row: `wer_for_filtration`, the error rate between two transcripts of the clip in percent, and
`high_quality`, `true` when that rate is at most `max_wer_pct` (1.0, that is 1 %). The rate is the word error rate
after lowercasing and removing punctuation, or the character error rate for a language written without spaces between
words. The two keys it compares depend on the labels:

| Labels | `reference_text_key` | `hypothesis_text_key` |
| --- | --- | --- |
| Pseudo-labels (default) | `primary_model_prediction` | `fallback_model_prediction` |
| Human labels | the human transcript's key, for example `granary_v1_prediction` | `primary_model_prediction` |

Set them as `shared.transcript_quality_flag.reference_text_key=<key>` and
`shared.transcript_quality_flag.hypothesis_text_key=<key>`. With human labels, do not use `best_prediction` as the
hypothesis: it can be a copy of the human transcript, which scores 0.

Before it compares, the stage flags an unflagged row (`_skipme` and a note in `additional_notes`) whose `tn_raw` has
fewer than 4 or more than 30 characters per second (the minimum is 1.5 for `zh`, `ja`, `ko` and `yue`), starts with
`five percent`, or still holds a digit. A flagged row, and a row whose reference is empty or whose hypothesis is
missing, gets `wer_for_filtration: null` and `high_quality: false`. Every row is held to the same threshold: the
stage sees one row at a time, so it applies no allowance that depends on other rows, such as judging the rows ITN
rewrote against their dataset's mean error rate. `wer_for_filtration` and `additional_notes` stay on the row for such
a pass over the output. `high_quality` says that two transcripts agree, not that either is correct.

## Observed throughput

The 2026-12-19 stage benchmarks ran this YAML on each English and European ASR group's ASR output, on one node with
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

| ASR group | Rows (audio) | Requests (fallbacks) | Ray Data: time, **audio-h/GPU-h (H100)** | Xenna: time, **audio-h/GPU-h (H100)** |
| --- | ---: | ---: | ---: | ---: |
| `en_qwen_omni_qwen_asr` | 46,376 (130.0 h) | 370,938 (568) | 79.2 min, **12.3** | 83.4 min, **11.7** |
| `european_qwen_omni_qwen_asr` | 34,224 (127.0 h) | 273,688 (698) | 58.5 min, **16.3** | 62.1 min, **15.3** |
| `european_parakeet_v3_whisper` | 46,241 (153.0 h) | 369,534 (2,745) | 78.9 min, **14.5** | 91.1 min, **12.6** |
| `european_whisper_parakeet_v3` | 52,184 (122.0 h) | 417,220 (3,985) | 92.8 min, **9.9** | 101.5 min, **9.0** |
| `th_fa_qwen_asr_whisper` | 45,431 (86.5 h) | 360,201 (6,535) | 77.5 min, **8.4** | 68.8 min, **9.4** |
| `ms_tl_whisper_qwen_asr` | 8,322 (29.2 h) | 66,162 (411) | 28.5 min, **7.7** | 33.5 min, **6.6** |

Times are `time_taken_s`, which covers the reader, the eight operations and the writer. Throughput (bold) is in audio
hours per GPU hour (audio-h/GPU-h) on NVIDIA H100 80 GB GPUs: the rows' audio hours (their clips' durations) divided by
eight GPUs times `time_taken_s`. The rows are the Ray Data run's; each executor drew its capped sample from its own ASR
output. The server's start-up (0.6 to 2.4 minutes) is reported separately and excluded; counting it lowers these rates
by at most 4.5%. The server adds replicas (two GPUs each, up to four) while the stage runs, so their start-up falls
inside the timer. Requests and fallbacks are the Ray Data run's. Main's text
benchmark (2026-10-20, 14,290 English rows, Gemma-4-31B, four replicas up before the timer) did not record its rows'
audio hours, so it has no rate in this unit to compare with.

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
