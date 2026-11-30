# Granary v2 English and European pipelines

These pipelines split recordings into speech clips with speaker, sound-event and language metadata; transcribe each
clip with a language-dependent *primary* and *recovery* model and flag transcripts that look hallucinated; then derive
punctuated, normalized, inverse-normalized and disfluency-free text, code-switched text, captions and question-answer
pairs. The 22 Indic languages have their own pipelines in [granary_v3_indic](../../granary_v3_indic/README.md).

Not yet covered (follow-ups): a `high_quality` flag, contextual ASR and translation on high-quality rows,
packing the labels into `preference_instructions`, and modes for corpora that already carry human transcripts
(these pipelines start from whole recordings).

Each language group is one ASR group. A group runs three YAMLs in order, each as its own job with Curator's shared
runner (`nemo_curator/config/run.py`), in one output directory:

1. [metadata/pipeline.yaml](../metadata/pipeline.yaml): recordings to Opus speech clips and `metadata.jsonl`
   (language ID: SpeechBrain + Whisper). Every group runs the same metadata YAML.
2. The group's `asr_pipeline/<group>/pipeline.yaml`: keeps the group's languages from `metadata.jsonl` and transcribes
   them into `<stem>_asr.jsonl`. The group's README lists its languages, what each model gets and its stages in order.
3. [text_pipeline/pipeline.yaml](../text_pipeline/pipeline.yaml): eight text operations on the text model server
   (NVIDIA Dynamo), from `<stem>_asr.jsonl` to `<stem>.jsonl`.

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
    A[Recording manifest] --> B[Resample + Sortformer diarization]
    B --> C[Silero VAD speech segments]
    C --> D[Sound events + language ID]
    D --> E[Write Opus clips + metadata.jsonl]
    E --> F[Keep this group's languages]
    F --> G[Resample clips + primary ASR]
    G --> R[Recovery ASR + recheck on every row]
    R --> H[Selection + cleanup]
    H --> J[ASR_FILE manifest]
    J --> I[Eight text operations on the text server]
    I --> L[OUT_FILE manifest]
```

The metadata audit keeps non-matching, rejected and no-speech rows in `metadata.jsonl`; only clips
whose selected `source_lang` is in the group's language set continue to ASR. Unrecovered ASR and
text rejection flags stay in the final manifest, so the output is an audit manifest, not a guarantee
that every row suits training.

## 1. Set up the environment

Run commands from this checkout's root. The default configuration needs **8 H100 80 GB GPUs**,
128 logical CPUs, 500 GiB shared memory for Ray's object store and more host RAM (2 TiB
recommended): the text model (Qwen3.6-27B-FP8) runs on four NVIDIA Dynamo replicas of two GPUs each (tensor
parallelism 2), which hold all 8 GPUs while the text server is up. The three stages run one after another, each as its
own job, and the server starts only for the text stage, so the metadata and ASR stages can use the whole node. Most
audio stages declare only the GPU memory each model needs (Qwen3-Omni takes two GPUs per actor); Ray Data scales their
worker pools into the free GPUs. Docker and the NVIDIA Container Toolkit are required.

The throughput settings are tuned for this node of eight H100 80 GB GPUs: each stage's `batch_size`,
`max_audio_sec_per_actor` and `gpu_memory_gb` (or `gpus`), and in
[text_pipeline/common.yaml](../text_pipeline/common.yaml) the text stages' `num_workers` and
`max_concurrent_requests` and the text server's replicas, `gpu_memory_utilization` and `max_num_seqs`. On other
GPUs, start by lowering `gpu_memory_gb`, `batch_size` and `max_audio_sec_per_actor`.

Build the image from the repository root, from public base images:

```bash
docker build -f docker/Dockerfile --target nemo_curator \
  --build-arg CURATOR_EXTRA="audio_tensorrt --extra inference_server" --build-arg CURATOR_GROUPS="" \
  -t curator-base .
docker build -f docker/audio/Dockerfile.granary_full -t curator-granary-full .
```

[docker/audio/Dockerfile.granary_full](../../../../docker/audio/Dockerfile.granary_full) extends the repository's
[docker/Dockerfile](../../../../docker/Dockerfile) (CUDA 13.0, Python 3.13, Torch 2.11, vLLM 0.22), built with the
`audio_tensorrt` and `inference_server` extras. It adds the NeMo encoder the eight-speaker Sortformer checkpoint needs
and Ubuntu's `ffmpeg` (libopus included), which torchcodec and the Opus clips need. It needs a host driver that
supports CUDA 13.0 (R580 or newer). The base image also carries `etcd` and `nats-server`, which the Dynamo server
needs. The text-model replicas run in isolated Ray environments (Dynamo's vLLM extra, and Transformers 5.8.0 from the
YAML) and resolve their packages at startup, so the image does not freeze them.

`model_dir` holds the prepared models described in the metadata stage's
[model preparation](../metadata/README.md#prepare-the-models): `sortformer.nemo`, `sed.pth`,
`speechbrain/` and `whisper.pt`. Silero VAD and SED run on torch, so the TensorRT engines are not needed. Qwen3-Omni,
Qwen3-ASR, the text model, Parakeet-v3 and Whisper large-v3 download from Hugging Face on first use unless already
cached; setting `model_id` (Qwen3-Omni) and `model_identifier` (the text model) to local snapshot directories avoids
that for those two.

## 2. Download the sample clips

[download_samples.py](../download_samples.py) fetches two clips per ASR group from the test split of
[FLEURS](https://huggingface.co/datasets/google/fleurs) (`google/fleurs`, CC-BY-4.0) at a pinned revision, checks each
against its SHA-256 and writes a manifest with absolute paths. It reads only the first 2 MiB of each language's archive
and needs only the standard library of Python 3.9 or newer. Pick a row:

| `GROUP` | Clips | `ASR_FILE` | `OUT_FILE` | `LANGS` |
| --- | --- | --- | --- | --- |
| `en_qwen_omni_qwen_asr` | 2 English | `english_asr.jsonl` | `english.jsonl` | `en` |
| `european_qwen_omni_qwen_asr` | Italian, German | `european_qwen_omni_asr.jsonl` | `european_qwen_omni.jsonl` | `de,es,fr,it,pt,ru,nl,zh,ja,ko,ar,id,vi,tr` |
| `european_parakeet_v3_whisper` | Polish, Czech | `european_parakeet_v3_asr.jsonl` | `european_parakeet_v3.jsonl` | `pl,cs,ro,hu,fi,da,sv` |
| `european_whisper_parakeet_v3` | Lithuanian, Ukrainian | `european_whisper_asr.jsonl` | `european_whisper.jsonl` | `lt,lv,hr,et,bg,sk,sl,mt,uk,el` |
| `th_fa_qwen_asr_whisper` | Thai, Persian | `qwen_asr_whisper_asr.jsonl` | `qwen_asr_whisper.jsonl` | `th,fa` |
| `ms_tl_whisper_qwen_asr` | Malay, Filipino | `whisper_qwen_asr_asr.jsonl` | `whisper_qwen_asr.jsonl` | `ms,tl` |

`LANGS` is the group's whole language set: a clip the language ID tags as another language of the group is kept
and checked too. Set the row's values (prepare the models once, section 1) and download its clips:

```bash
export MODELS=/absolute/path/to/prepared/models
export GROUP=en_qwen_omni_qwen_asr ASR_FILE=english_asr.jsonl OUT_FILE=english.jsonl LANGS=en
export DATA="$PWD/.cache/granary/samples/$GROUP"
export OUTPUT="$PWD/granary-output"
mkdir -p "$PWD/.cache/granary" "$OUTPUT"
python3 tutorials/audio/granary_v2/download_samples.py --pipeline "$GROUP" --output-dir "$DATA"
```

The clips land in `$DATA` as `<FLEURS config>_<file id>.wav`, with `$DATA/manifest.jsonl` (one line per clip:
`audio_item_id` and `audio_filepath`). A second run keeps identical files and refuses to overwrite different ones.

## 3. Run the three stages

Each stage is its own job: one `run.py` command on the stage's YAML, which starts a Ray cluster from the YAML's
`ray_client` block, runs the YAML's stages and stops the cluster. Run the three in order in one output directory; each
reads the manifest the one before it wrote. Only the text stage uses the text server.

Start the container in a first terminal:

```bash
docker run --rm -it --name granary --gpus all --ipc=host \
  -v "$MODELS:$MODELS:ro" -v "$DATA:$DATA:ro" \
  -v "$PWD/.cache/granary:/cache" -v "$OUTPUT:/output" \
  -e HF_HOME=/cache/huggingface -e HF_HUB_OFFLINE -e MODELS -e DATA -e GROUP -e ASR_FILE -e OUT_FILE \
  curator-granary-full bash
```

In the container, run the metadata stage and then the group's ASR stage. The manifest writers (`mode: error`) refuse
an earlier run's output, so use a fresh `/output/run` each time. Each run saves its composed config and command-line
overrides under `/output/run/.hydra/` (`metadata`, the ASR group's name and `text`):

```bash
source /opt/venv/env.sh
set -euo pipefail
RAY_AUTH_TOKEN="$(openssl rand -hex 32)"
export RAY_AUTH_MODE=token RAY_AUTH_TOKEN
printf '%s\n' "$RAY_AUTH_TOKEN" > /tmp/ray_auth_token
STAGES=../../tutorials/audio/granary_v2
python -u nemo_curator/config/run.py --config-path "$STAGES/metadata" --config-name pipeline \
  manifest_path="$DATA/manifest.jsonl" model_dir="$MODELS" output_dir=/output/run \
  2>&1 | tee /output/metadata.log
python -u nemo_curator/config/run.py --config-path "$STAGES/asr_pipeline/$GROUP" --config-name pipeline \
  model_dir="$MODELS" output_dir=/output/run \
  2>&1 | tee /output/asr.log
```

`--config-path` is relative to `run.py`. The Ray token stops other containers on the default Docker bridge from
connecting to a stage's Ray head and submitting work that reads the mounted recordings and models. It is generated
inside the container, so it never appears in a host command line.

The text stage needs the text server. When the ASR stage has finished, start a Ray cluster from the text YAML's
`ray_client` block and the server from its `inference_server` block, in the same terminal. The server's four replicas
take all eight GPUs, so no metadata or ASR job can run while it is up:

```bash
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

In a second terminal, enter the container and run the text stage with the same command, on the server's Ray cluster
(`RAY_ADDRESS`) and endpoint:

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

The shared runner runs each stage on Ray Data (`backend: ray_data` in each stage folder's `common.yaml`); it also
accepts `backend=xenna` (Xenna's streaming mode), but the measurements below used Ray Data. With `RAY_ADDRESS` set it
joins that cluster instead of starting one, and it never starts or stops the text server. A run on two or three clips
is dominated by model start-up (several minutes for Qwen3-Omni or the text model on first use). When the text stage
finishes, press Ctrl-C in the first terminal to stop the server and its Ray cluster, then `exit`.

Every stage in a stage YAML's `stages` list runs, in order; the YAMLs have no switch to turn a stage off. To skip a
stage, remove it from the list, after checking that no later stage reads the keys it writes.

## 4. Check the results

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

## Use your own recordings

Use a UTF-8 JSONL manifest, one recording per line, with a unique `audio_item_id` and an absolute
`audio_filepath` visible to every audio worker:

```json
{"audio_item_id":"recording-001","audio_filepath":"/data/recording-001.wav"}
```

Extra provenance fields are preserved. No reference transcript is required, and none is used as a
segment label. Run section 3 with `DATA` set to your recordings directory (mounted at the **same absolute path**, so
manifest paths still resolve) and `manifest_path` pointing at your manifest, and pick `GROUP`, `ASR_FILE` and
`OUT_FILE` from the table in section 2. Each ASR group keeps only its languages, so run each group in its own output
directory on the same recordings.

Each recording is decoded whole, whatever its length. A run that stops starts again in a new output directory. For
the metadata stage, the [sharded metadata example](../README.md#sharded-metadata-example) reads NeMo data configs
of plain or tarred shards, skips finished shards on a rerun, and writes an audit row instead of stopping for a
recording that cannot be decoded or is over 12 h. The [sharded ASR example](../README.md#sharded-asr-example) runs the
English group on the shard manifests it publishes, and the [sharded text example](../README.md#sharded-text-example)
runs the text stage on that group's; sharded input for the other ASR groups is a follow-up.

For other GPU counts, Ray detects the node's GPUs; set `inference_server.models.0.num_replicas` (two GPUs each) and,
if needed, `ray_client.num_cpus`.

## What each stage does

**One one-hour recording through `en_qwen_omni_qwen_asr`.** A single manifest row stays one task until VAD, which
splits it into clips of 0.5–40 s; every later stage handles one task per clip. The number of clips depends on the
speech: an hour of continuous speech gives 91, and pauses of a second or more give more.

```mermaid
flowchart TD
    IN["manifest.jsonl: 1 row<br/>audio_item_id + audio_filepath of a 1-hour recording"] --> RD
    subgraph REC["metadata: 1 task for the whole hour"]
        RD["ManifestReader"] --> RS["ResampleAudio: ffmpeg decodes once<br/>16 kHz mono float32 kept in the task, about 230 MB"]
        RS --> SF["Sortformer diarization over the full hour<br/>num_speakers, diar_segments"]
    end
    SF --> RTTM[("rttm/: 1 RTTM file for the hour")]
    SF --> VAD["Silero VAD: cut at pauses of 1 s or more<br/>speech longer than 40 s is cut at its longest pause over 98 ms,<br/>or exactly at 40 s if it has none<br/>100 ms padding on each side<br/>each clip's num_speakers counts the speakers overlapping it"]
    VAD -->|"1 task becomes N clip tasks, 0.5–40 s each,<br/>each with its own audio slice"| SED
    VAD -.->|"no speech at all: 1 vad_empty placeholder,<br/>passed through untouched"| META
    subgraph CLIP["metadata: N clip tasks"]
        SED["SED: sound events"] --> LID["Language ID<br/>SpeechBrain on the first 10 s, Whisper on the first 30 s"]
        LID --> SEL["Select language: Whisper en means en,<br/>otherwise both models must agree;<br/>clips under 1 s get no language"]
        SEL --> WR["Write the clip as Opus, give it its own audio_item_id,<br/>drop the full-hour waveform and diar_segments"]
    end
    WR --> OPUS[("audio/: N Opus clips")]
    WR --> META[("metadata.jsonl: N rows, every language")]
    META --> GATE{"ASR: source_lang = en?"}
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
    subgraph TXT["text: the same M rows; Qwen3.6-27B on four two-GPU Dynamo replicas"]
        PNC["PnC: pnc_text"] --> LANG["LanguageID: flags a wrong language"]
        LANG --> TN["TN: tn_raw"]
        TN --> FUSED["Captioning, code switching and SpeechQA<br/>sent together"]
        FUSED --> ITN["ITN: itn_raw"]
        ITN --> DIS["Disfluency removal: itn_clean"]
    end
    ASROUT --> PNC
    DIS --> OUT[("english.jsonl: M rows, flagged rows included")]
```

**Audio handling.** Within a stage, audio is read from memory instead of being re-read from intermediate files: the
recording is decoded once into a 16 kHz mono waveform, and the ASR stage decodes each Opus clip once into the 16-bit
samples every ASR model hears; the last ASR stage (`keep_waveform: false`) releases them. ffmpeg still writes a
temporary WAV per recording and per clip, which is read back and deleted; no WAVs are kept. The manifests between the
stages carry no audio: `metadata.jsonl` names each Opus clip, and `$ASR_FILE` holds text and metadata only.

**Language ID.** `SelectAudioLanguageStage` accepts Whisper's answer when it is `en`; otherwise it needs SpeechBrain
and Whisper to agree. These groups therefore drop the Indic Transcribe language ID and its TensorRT-LLM engine, which
the Indic metadata keeps.

**Selection.** When a clip still carries a hallucination flag after the re-check (both transcripts flagged, or only the
recovery), every group keeps the primary, and clears the flag, when the two agree to 80% or more
(`min_agreement_pct: 80`: at most 20% WER, or CER for languages written without spaces); otherwise the clip stays
flagged, unless only the recovery was flagged: a primary that passed its own check is kept, unflagged. An empty
primary yields to a non-empty recovery transcript. A
Qwen3-Omni transcript that stops at its 256-token cap (`max_output_tokens`) is discarded and flagged
`Hallucination:output_truncated`, so a clean Qwen3-ASR recovery clears the flag and is used.

**Text.** The text model runs with 512 output tokens per reply and a 2048-token context. PnC, TN, code switching, ITN
and disfluency removal each return the whole transcript plus their edits, so a transcript longer than about 500 tokens
cannot be returned in full. That is rare for real speech: at average speaking rates a 40 s transcript is 80–330
tokens. A reply that stops at the cap is discarded in every step: the row keeps the step's input text, or `SKIP` for
SpeechQA, gets the note `fallback (output_truncated)` and is flagged `Output truncated:<step>`, so the later text steps
skip it. vLLM rejects a request whose prompt plus 512 output tokens exceeds the context: that row keeps its input text
instead of failing the batch, gets the note `skipped (input_too_long)` and is flagged `Input too long:<step>`. At the
defaults this happens in the code-switching step, whose prompt is about 1,300 tokens, for a transcript above roughly
200 tokens; `ignore_skip_me=true`, which sends flagged rows on, can cause it in other steps.

**ASR follow-ups.** Qwen3-Omni gives one transcript per clip; a second, disfluency-free turn, which
`DisfluencyWerGuardStage` would undo when it drifts too far from the first, is not wired.

**Text options.** `ignore_skip_me=true` (off by default) makes every text stage process flagged rows too; the language
check still keeps an existing flag.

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

| ASR group (cohort) | ASR input clips | Ray Data | Xenna | Flagged (Ray Data / Xenna) | Three stages (Ray Data / Xenna) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `en_qwen_omni_qwen_asr` (370 h, LibriSpeech `train.other.500`) | 122,457 (343.5 h) | 68.1 min, **37.8** | 48.9 min, **52.7** | 4 / 4 | 242.1 / 167.2 min |
| `european_qwen_omni_qwen_asr` (600 h, MLS Italian, Spanish and French) | 104,391 (386.2 h) | 72.8 min, **39.8** | 50.8 min, **57.1** | 2 / 2 | 361.7 / 180.9 min |
| `european_parakeet_v3_whisper` (226 h, MLS Polish, YODAS-Granary Polish and Hungarian) | 63,078 (208.5 h) | 63.7 min, **24.5** | 60.3 min, **25.9** | 7 / 7 | 200.8 / 179.5 min |
| `european_whisper_parakeet_v3` (230 h, YODAS-Granary Ukrainian, Liepa-3 Lithuanian) | 65,135 (152.2 h) | 66.5 min, **17.2** | 55.5 min, **20.6** | 4 / 4 | 250.3 / 203.4 min |
| `th_fa_qwen_asr_whisper` (196 h, Porjai Thai, Neyshekar Persian) | 45,435 (86.5 h) | 48.9 min, **13.3** | 47.6 min, **13.6** | 0 / 0 | 214.9 / 158.2 min |
| `ms_tl_whisper_qwen_asr` (48 h, FLEURS Malay and Filipino, YODAS2 Malay) | 8,324 (29.3 h) | 11.3 min, **19.4** | 11.7 min, **18.8** | 0 / 0 | 49.9 / 47.4 min |

Times are `time_taken_s`, which includes model start-up and warm-up. ASR throughput is in input clip audio hours per
GPU hour: the clips' audio hours divided by eight GPUs times `time_taken_s`. Every group's metadata output was below its
ASR cap, so each run took all of it. The input clips are the Ray Data run's; Xenna's differ by the few clips whose
language selection differed. Three stages sums the metadata, ASR and text `time_taken_s`. The metadata and text stages'
numbers are in [metadata/README.md](../metadata/README.md#observed-throughput) and
[text_pipeline/README.md](../text_pipeline/README.md#observed-throughput). Main's Qwen3-Omni ASR benchmark measured
28.6 (Ray Data) and 50.8 (Xenna) audio hours per GPU hour on 80.6 hours of LibriSpeech utterances with Qwen3-Omni alone
(2026-10-20, its whole-node rates divided by eight); `en_qwen_omni_qwen_asr` also runs Qwen3-ASR recovery, the
hallucination checks and agreement on every clip, and reaches 37.8 and 52.7 (132% and 104% of those rates) on its
343.5 hours of VAD clips.

Each README's sample clips passed sections 2 to 4 on the same kind of node (2026-12-09). Those runs kept one Ray
cluster and a Ray Serve text server up for the three stages; section 3 now runs one job per stage with the text server
on NVIDIA Dynamo, which has not been run on a GPU node yet. CPU tests build every stage YAML and check that each reads
the manifest the previous one writes. Multi-node scaling and transcript quality remain unverified.

## Troubleshooting

- **No rows in `$OUT_FILE`:** read the language notes in `metadata.jsonl`; the clips may be another ASR group's,
  or the language ID models disagreed.
- **`FileExistsError` from a manifest writer:** the output directory holds an earlier run; choose a new `output_dir`.
- **Text stage requests fail to connect:** the first terminal's server stopped; start it again and pass its new
  `endpoint`.
- **A metadata or ASR stage waits for GPUs:** a text server is still up and holds all eight; stop it first.
- **Slow first start:** the text replicas install their packages and compile kernels on first use; later runs reuse
  `/cache`.
- **`Input too long:` flags:** the step's prompt, its input and its output cap did not fit `max_model_len`; at the
  defaults the code-switching step flags transcripts above roughly 200 tokens. Raise the text model's `max_model_len`
  (`text_model.engine_kwargs`).
- **Many `Output truncated:` flags:** the model is looping, or the transcripts are longer than 512 output tokens
  allow; raise `max_tokens` in `text_pipeline/common.yaml` (`text_generation`) and the text model's `max_model_len`
  (`text_model.engine_kwargs`) by the same amount. For `Hallucination:output_truncated`, raise the Qwen3-Omni stage's
  `max_output_tokens`.
- **Other errors:** read `$OUTPUT/server.log` and the stage's log in `$OUTPUT` (`metadata.log`, `asr.log`,
  `text.log`).
