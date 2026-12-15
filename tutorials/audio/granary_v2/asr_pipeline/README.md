# Granary v2 ASR stage

The ASR stage of the Granary v2 English and European pipelines keeps one language group's clips from the
[metadata stage](../metadata/README.md)'s `metadata.jsonl`, transcribes each with a language-dependent *primary* and
*recovery* model, flags transcripts that look hallucinated, and writes the selected, cleaned transcript to
`<stem>_asr.jsonl`, the input of the [text stage](../text_pipeline/README.md). Each language group is one ASR group,
with its own `<group>/pipeline.yaml` and a README that lists its languages, what each model gets and its stages in
order:

| ASR group | Languages | ASR (primary → recovery) | ASR output | Output |
| --- | --- | --- | --- | --- |
| [en_qwen_omni_qwen_asr](en_qwen_omni_qwen_asr/README.md) | English | Qwen3-Omni → Qwen3-ASR | `english_asr.jsonl` | `english.jsonl` |
| [european_qwen_omni_qwen_asr](european_qwen_omni_qwen_asr/README.md) | `de es fr it pt ru nl zh ja ko ar id vi tr` | Qwen3-Omni → Qwen3-ASR | `european_qwen_omni_asr.jsonl` | `european_qwen_omni.jsonl` |
| [european_parakeet_v3_whisper](european_parakeet_v3_whisper/README.md) | `pl cs ro hu fi da sv` | Parakeet-v3 → Whisper | `european_parakeet_v3_asr.jsonl` | `european_parakeet_v3.jsonl` |
| [european_whisper_parakeet_v3](european_whisper_parakeet_v3/README.md) | `lt lv hr et bg sk sl mt uk el` | Whisper → Parakeet-v3 | `european_whisper_asr.jsonl` | `european_whisper.jsonl` |
| [th_fa_qwen_asr_whisper](th_fa_qwen_asr_whisper/README.md) | `th fa` | Qwen3-ASR → Whisper | `qwen_asr_whisper_asr.jsonl` | `qwen_asr_whisper.jsonl` |
| [ms_tl_whisper_qwen_asr](ms_tl_whisper_qwen_asr/README.md) | `ms tl` | Whisper → Qwen3-ASR | `whisper_qwen_asr_asr.jsonl` | `whisper_qwen_asr.jsonl` |

There is no Hebrew group: the language ID models label Hebrew differently (SpeechBrain `iw`, Whisper `he`), so they
never agree and no clip is selected as Hebrew. Filipino keeps the language ID's code, Tagalog (`tl`), and goes to
`ms_tl_whisper_qwen_asr`; the text language check counts `tl` and `fil` as one language.

[common.yaml](common.yaml) holds the stages and settings the ASR group YAMLs share, so each group YAML lists the
stages it runs. The two Qwen3-Omni groups keep their prompts in their own `prompts/`: English in
[en_qwen_omni_qwen_asr/prompts/](en_qwen_omni_qwen_asr/prompts), the other 14 languages in
[european_qwen_omni_qwen_asr/prompts/](european_qwen_omni_qwen_asr/prompts); Parakeet-v3, Whisper and Qwen3-ASR
take no prompt. [prompts/regex.yaml](prompts/regex.yaml) holds the text-cleanup rules every group applies (rule set
`default`). The metadata and text YAMLs take theirs from
[../metadata/common.yaml](../metadata/common.yaml) and [../text_pipeline/common.yaml](../text_pipeline/common.yaml),
and the text prompts (one YAML per prompt) are in [../text_pipeline/prompts/](../text_pipeline/prompts).

The stages around the ASR step are the same in every group:

```mermaid
flowchart TD
    E[metadata.jsonl + Opus clips] --> F[Keep this group's languages]
    F --> G[Resample clips + primary ASR]
    G --> R[Recovery ASR + recheck on every row]
    R --> H[Selection + cleanup]
    H --> J[ASR_FILE manifest]
```

The metadata audit keeps non-matching, rejected and no-speech rows in `metadata.jsonl`; only clips
whose selected `source_lang` is in the group's language set continue to ASR. Unrecovered ASR and
text rejection flags stay in the final manifest, so the output is an audit manifest, not a guarantee
that every row suits training.

## 1. Set up the environment

This stage runs in the `curator-granary-full` image, with the `model_dir` and on the node of the metadata tutorial's
[shared environment](../metadata/README.md#1-build-and-prepare-the-shared-environment). Qwen3-Omni, Qwen3-ASR,
Parakeet-v3 and Whisper large-v3 download from Hugging Face on first use unless already cached; setting `model_id`
(Qwen3-Omni) to a local snapshot directory avoids that for that model.

## 2. Prepare the input

The input is the `metadata.jsonl` and the Opus clips of the metadata stage. Run sections 2 and 3 of the
[metadata tutorial](../metadata/README.md#2-download-the-sample-clips) for the group, and keep the values it set
(`MODELS`, `DATA`, `OUTPUT`, `GROUP`, `ASR_FILE`, `OUT_FILE` and `LANGS`).

## 3. Run the pipeline

The stage is its own job: one `run.py` command on the group's YAML, which starts a Ray cluster from the YAML's
`ray_client` block, runs the YAML's stages and stops the cluster. It reads `metadata.jsonl` from the output directory
and writes `$ASR_FILE` there.

Start the container, unless the metadata tutorial's is still open:

```bash
docker run --rm -it --name granary --gpus all --ipc=host \
  -v "$MODELS:$MODELS:ro" -v "$DATA:$DATA:ro" \
  -v "$PWD/.cache/granary:/cache" -v "$OUTPUT:/output" \
  -e HF_HOME=/cache/huggingface -e HF_HUB_OFFLINE -e MODELS -e DATA -e GROUP -e ASR_FILE -e OUT_FILE \
  curator-granary-full bash
```

In the container, run the group's ASR stage. The run saves its composed config and command-line overrides under
`/output/run/.hydra/$GROUP`:

```bash
source /opt/venv/env.sh
set -euo pipefail
RAY_AUTH_TOKEN="$(openssl rand -hex 32)"
export RAY_AUTH_MODE=token RAY_AUTH_TOKEN
STAGES=../../tutorials/audio/granary_v2
python -u nemo_curator/config/run.py --config-path "$STAGES/asr_pipeline/$GROUP" --config-name pipeline \
  model_dir="$MODELS" output_dir=/output/run \
  2>&1 | tee /output/asr.log
```

`--config-path` is relative to `run.py`, and the Ray token keeps other containers off the stage's Ray head, as in the
metadata tutorial. A run on two or three clips is dominated by model start-up (several minutes for Qwen3-Omni on first
use). Keep the container open for the [text tutorial](../text_pipeline/README.md), or `exit` it.

## 4. Check the results

```bash
docker run --rm -i -v "$OUTPUT:/output:ro" --entrypoint python curator-granary-full - "$ASR_FILE" "$LANGS" <<'PY'
import json
import sys
from pathlib import Path

root = Path('/output/run')
name, langs = sys.argv[1], set(sys.argv[2].split(','))
metadata = [json.loads(line) for line in (root / 'metadata.jsonl').read_text().splitlines()]
asr = [json.loads(line) for line in (root / name).read_text().splitlines()]
expected = {row['audio_item_id']: row for row in metadata if row.get('source_lang') in langs}
actual = {row['audio_item_id']: row for row in asr}
assert len(actual) == len(asr) == len(expected)
assert actual.keys() == expected.keys()
fields = ('best_prediction', 'abbreviated_text')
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
print(f'{len(metadata)} metadata rows; {len(asr)} ASR rows; {flagged} flagged')
assert asr, 'No clips selected; inspect metadata language/VAD notes'
PY
```

The check prints `FLAGGED` for rows the stage rejected and fails if the ASR rows do not map back to the metadata
clips; it does not judge transcript quality, so read the transcripts in `$OUTPUT/run/$ASR_FILE`, which holds the
selected clips with primary/recovery predictions, selection source and the cleaned transcript.

Empty output can reflect no speech, language rejection or the wrong ASR group for the input; inspect
`metadata.jsonl` before changing settings.

## Use your own audio

Run the metadata tutorial on [your recordings](../metadata/README.md#use-your-own-recordings), then section 3 with the
`GROUP` and `ASR_FILE` of the group whose languages you want. Each ASR group keeps only its languages, so run each
group in its own output directory on the same recordings.

### Sharded ASR example

[en_qwen_omni_qwen_asr/pipeline_sharded.yaml](en_qwen_omni_qwen_asr/pipeline_sharded.yaml)
runs the English ASR stages of that group's `pipeline.yaml` on the shard manifests the
[sharded metadata example](../metadata/README.md#sharded-metadata-example) publishes. It treats each manifest as one
shard, writes one manifest per shard, and on a rerun skips the shards that are finished. List the published manifests
in a second `input_cfg`, every entry `type: nemo` with the same `corpus` names:

```yaml
- input_cfg:
    - type: nemo
      corpus: corpus_a
      manifest_filepath: /output/sharded/corpus_a/shard__OP_0..63_CL_.jsonl
    - type: nemo
      corpus: corpus_b
      manifest_filepath: /output/sharded/corpus_b/manifest__OP_0..63_CL_.jsonl
```

Run the stage into a new `output_dir`, then publish the shard manifests. Do not reuse the metadata `output_dir`: its
`.done` markers carry the same shard names, so every shard would be skipped.

```bash
STAGES=../../tutorials/audio/granary_v2
python -u nemo_curator/config/run.py --config-path "$STAGES/asr_pipeline/en_qwen_omni_qwen_asr" \
  --config-name pipeline_sharded input_cfg_path=/data/asr_input_cfg.yaml model_dir="$MODELS" \
  output_dir=/output/sharded_asr 2>&1 | tee /output/asr_sharded.log
python -c "from nemo_curator.stages.audio.io import finalize_nemo_speech_output as f; print(f('/output/sharded_asr'))"
```

The first command transcribes the clips and writes one receipt per clip. The second checks that every shard is
complete and publishes each shard's manifest with its `.done` marker:

```text
/output/sharded_asr/
├── corpus_a/
│   ├── shard_0.jsonl         # one row per row of /output/sharded/corpus_a/shard_0.jsonl
│   ├── shard_0.jsonl.done
│   └── ...
└── corpus_b/
    ├── manifest_0.jsonl
    ├── manifest_0.jsonl.done
    └── ...
```

Each row keeps the metadata columns and adds the columns `pipeline.yaml` writes: `primary_model_prediction`,
`fallback_model_prediction`, `best_prediction`, `best_prediction_source`, `cleaned_text`, `abbreviated_text` and
`_skipme`. The clips are not copied: `audio_filepath` is the absolute path of the clip in the metadata output, and
`duration` stays as the metadata manifest has it.

`pipeline.yaml` drops the clips whose `source_lang` is not `en`. A shard is complete only when every one of its rows
is written, so here those rows are kept, not transcribed: their text columns are empty and `_skipme` is
`not_supported`, or `language_missing` for a row with no `source_lang`.

A row without a clip (the metadata example's `read_error` row) and a row whose `_skipme` is already set are not
decoded and do not stop the run. Each is written with `read_error: true`, an empty `audio_filepath` and empty text
columns; `_skipme` keeps its value, or is `read_error` when it had none.

To resume or extend a run, repeat both commands with the same `output_dir`, as for the metadata example. A rerun starts
both models even when every shard is finished.

Limits of this example:

- Publishing is all or nothing, as for the metadata example.
- The other ASR groups have no sharded YAML.

## What each stage does

**One one-hour recording through `en_qwen_omni_qwen_asr`.** The metadata stage splits the recording into N clips of
0.5–40 s ([its diagram](../metadata/README.md#what-each-stage-does), which also describes how audio is decoded and
passed between the stages); this stage handles one task per clip.

```mermaid
flowchart TD
    META[("metadata.jsonl: N rows, every language")] --> GATE{"ASR: source_lang = en?"}
    GATE -->|"no"| STOP["stops here; stays in metadata.jsonl and audio/"]
    GATE -->|"yes: M of the N clips"| RC
    subgraph ASR["ASR: M English clip tasks"]
        RC["ResampleClip: decode the Opus clip once"] --> OMNI["Qwen3-Omni, 2 GPUs<br/>the whole clip in one request"]
        OMNI --> H1["Hallucination check on the primary"]
        H1 --> QA["Qwen3-ASR recovery on every clip,<br/>then the clip audio is released"]
        QA --> H2["Hallucination re-check:<br/>a clean recovery clears a primary flag"]
        H2 --> BEST["Select best prediction:<br/>the primary, or the recovery when the primary was flagged or empty"]
        BEST --> CLEAN["Regex cleanup, then abbreviation joining"]
    end
    CLEAN --> ASROUT[("english_asr.jsonl: M rows")]
```

**Selection.** When a clip still carries a hallucination flag after the re-check (both transcripts flagged, or only the
recovery), every group keeps the primary, and clears the flag, when the two agree to 80% or more
(`min_agreement_pct: 80`: at most 20% WER, or CER for languages written without spaces); otherwise the clip stays
flagged, unless only the recovery was flagged: a primary that passed its own check is kept, unflagged. An empty
primary yields to a non-empty recovery transcript. A
Qwen3-Omni transcript that stops at its 256-token cap (`max_output_tokens`) is discarded and flagged
`Hallucination:output_truncated`, so a clean Qwen3-ASR recovery clears the flag and is used.

**ASR follow-ups.** Qwen3-Omni gives one transcript per clip; a second, disfluency-free turn, which
`DisfluencyWerGuardStage` would undo when it drifts too far from the first, is not wired.

## Observed throughput

The 2026-12-09 stage benchmarks ran each group's metadata, ASR and text YAMLs one after another on the group's cohort,
on one node with eight NVIDIA H100 80 GB GPUs per run, in the `curator-granary-full` image. Each run used the group's
three commands from [benchmarking/README.md](../../../../benchmarking/README.md#granary-stage-benchmarks), as written
on Ray Data and with `--executor=xenna` added to each on Xenna. The ASR command, with the group's ASR cap from that
README's table (`ms_tl_whisper_qwen_asr` has none):

```bash
python benchmarking/scripts/audio_qwen_omni_asr_benchmark.py \
  --yaml-config=tutorials/audio/granary_v2/asr_pipeline/<group>/pipeline.yaml \
  --benchmark-results-path=/results/<group>_asr --model-dir=/models --max-input-hours=<ASR cap> \
  --input-manifest=/results/<group>_metadata/results/metadata.jsonl
```

| ASR group (cohort) | ASR input clips | Ray Data: time, **audio-h/GPU-h (H100)** | Xenna: time, **audio-h/GPU-h (H100)** | Flagged (Ray Data / Xenna) |
| --- | ---: | ---: | ---: | ---: |
| `en_qwen_omni_qwen_asr` (370 h, LibriSpeech `train.other.500`) | 122,457 (343.5 h) | 68.1 min, **37.8** | 48.9 min, **52.7** | 4 / 4 |
| `european_qwen_omni_qwen_asr` (600 h, MLS Italian, Spanish and French) | 104,391 (386.2 h) | 72.8 min, **39.8** | 50.8 min, **57.1** | 2 / 2 |
| `european_parakeet_v3_whisper` (226 h, MLS Polish, YODAS-Granary Polish and Hungarian) | 63,078 (208.5 h) | 63.7 min, **24.5** | 60.3 min, **25.9** | 7 / 7 |
| `european_whisper_parakeet_v3` (230 h, YODAS-Granary Ukrainian, Liepa-3 Lithuanian) | 65,135 (152.2 h) | 66.5 min, **17.2** | 55.5 min, **20.6** | 4 / 4 |
| `th_fa_qwen_asr_whisper` (196 h, Porjai Thai, Neyshekar Persian) | 45,435 (86.5 h) | 48.9 min, **13.3** | 47.6 min, **13.6** | 0 / 0 |
| `ms_tl_whisper_qwen_asr` (48 h, FLEURS Malay and Filipino, YODAS2 Malay) | 8,324 (29.3 h) | 11.3 min, **19.4** | 11.7 min, **18.8** | 0 / 0 |

Times are `time_taken_s`, which includes model start-up and warm-up. ASR throughput (bold) is in input clip audio hours
per GPU hour (audio-h/GPU-h) on NVIDIA H100 80 GB GPUs: the clips' audio hours divided by eight GPUs times
`time_taken_s`. Every group's metadata output was below its ASR cap, so each run took all of it. The input clips are the
Ray Data run's; Xenna's differ by the few clips whose language selection differed. The metadata and text stages' numbers
are in [metadata/README.md](../metadata/README.md#observed-throughput) and
[text_pipeline/README.md](../text_pipeline/README.md#observed-throughput), and the three stages' total in the
[index](../README.md#observed-throughput). Main's Qwen3-Omni ASR benchmark measured 28.6 (Ray Data) and 50.8 (Xenna)
audio-h/GPU-h on 80.6 hours of LibriSpeech utterances with Qwen3-Omni alone, on the same kind of node (2026-10-20, its
whole-node rates divided by eight); `en_qwen_omni_qwen_asr` also runs Qwen3-ASR recovery, the hallucination checks and
agreement on every clip, and reaches 37.8 and 52.7 (132% and 104% of those rates) on its 343.5 hours of VAD clips.

## Troubleshooting

- **No rows in `$ASR_FILE`:** read the language notes in `metadata.jsonl`; the clips may be another ASR group's,
  or the language ID models disagreed.
- **`FileExistsError` from a manifest writer:** the output directory holds an earlier run; choose a new `output_dir`.
- **A metadata or ASR stage waits for GPUs:** a text server is still up and holds all eight; stop it first.
- **`Hallucination:output_truncated` flags:** raise the Qwen3-Omni stage's `max_output_tokens`.
- **Other errors:** read the stage's log in `$OUTPUT` (`metadata.log`, `asr.log`).
