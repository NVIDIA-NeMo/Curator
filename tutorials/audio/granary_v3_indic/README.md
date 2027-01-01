# Granary v3 Indic pipelines

These pipelines turn recordings in the 22 Indic languages into speech clips with metadata, ASR transcripts and
enriched text, as the [English and European pipelines](../granary_v2/README.md) do for theirs. Their
tutorials describe the stages they share (diarization, VAD, sound events, selection and the text operations); this
one covers what differs for Indic and how to run it.

The three stage YAMLs run in order, each as its own job with Curator's shared runner
(`nemo_curator/config/run.py`), in one output directory:

1. [metadata/pipeline.yaml](metadata/pipeline.yaml): recordings to Opus speech clips and `metadata.jsonl`. Language
   ID: SpeechBrain + Indic Transcribe + Whisper; Silero VAD and SED run on TensorRT engines.
2. [asr_pipeline/pipeline.yaml](asr_pipeline/pipeline.yaml): keeps the 22 Indic languages
   (`as bn brx doi gu hi kn kok ks mai ml mni mr ne or pa sa sat sd ta te ur`) and transcribes them with Indic
   Transcribe (TensorRT-LLM), recovered by Parakeet-Riva (`hi`) or IndicConformer (the other languages), into
   `indic_asr.jsonl`. [asr_pipeline/README.md](asr_pipeline/README.md) lists what each model gets per language and the
   stages in order.
3. [text_pipeline/pipeline.yaml](text_pipeline/pipeline.yaml): PnC, language ID, code switching and speech QA on
   the text model server (Ray Serve, Gemma-4-31B-it-FP8) and two CPU language-ID models, from `indic_asr.jsonl`
   to `indic.jsonl`.

Each stage folder's `common.yaml` holds the stages and settings its YAML runs, so each stage YAML lists the stages
it runs. [asr_pipeline/prompts/regex.yaml](asr_pipeline/prompts/regex.yaml) holds the text-cleanup rules (rule set
`indic` for the ASR transcripts) and [text_pipeline/prompts/](text_pipeline/prompts) the Indic PnC, TN, ITN and
romanization prompts with their per-language rules; the other text prompts are
[Granary v2's](../granary_v2/text_pipeline/prompts), which the text YAML adds to its search path.

## 1. Set up the environment

Run commands from this checkout's root. The default configuration needs **8 H100 80 GB GPUs**, 128 logical CPUs,
500 GiB shared memory for Ray's object store and more host RAM (2 TiB recommended). The text model runs on Ray Serve
replicas of two GPUs each (tensor parallelism 2), from one to four on request load, which then hold all 8 GPUs. The
three stages run one after another, each as its own job, and the server starts only for the text stage, so the
metadata and ASR stages can use the whole node. Docker and the NVIDIA Container Toolkit are required.

The throughput settings are tuned for this node: each stage's `batch_size`, `max_audio_sec_per_actor` and
`gpu_memory_gb` (or `gpus`), the TensorRT-LLM stages' `kv_cache_free_gpu_memory_fraction`, and in
[text_pipeline/common.yaml](text_pipeline/common.yaml) the text stages' `num_workers` and `max_concurrent_requests`
and the text server's replicas, `gpu_memory_utilization`, `max_num_seqs` and `max_num_batched_tokens`. On other
GPUs, start by lowering `gpu_memory_gb`, `batch_size` and `max_audio_sec_per_actor`.

Build the image for the metadata and ASR stages from the repository root:

```bash
docker build -f docker/audio/Dockerfile.trt_llm --target granary_serve -t curator-granary-indic .
```

The `granary_serve` target of [docker/audio/Dockerfile.trt_llm](../../../docker/audio/Dockerfile.trt_llm) extends its
`granary` image (Torch 2.9.1, TensorRT-LLM 1.2.1) with Ray 2.57; the Indic metadata and ASR stages run in it on
TensorRT, TensorRT-LLM and NeMo. The text stage and its server run in `curator-granary-full`, the English and European
pipelines' image (Torch 2.11, vLLM 0.22): build it as
[their README](../granary_v2/metadata/README.md#build-the-pipeline-image) describes. It needs a host driver that
supports CUDA 13.0 (R580 or newer).

`model_dir` holds the prepared models described in the Granary v2 metadata stage's
[model preparation](../granary_v2/metadata/README.md#1-build-and-prepare-the-shared-environment): `sortformer.nemo`,
`sed.pth`, `speechbrain/` and `whisper.pt`, plus the TensorRT engines `silero.plan` and `sed.plan`; build those inside
`curator-granary-indic`, because TensorRT engines only load under the TensorRT version that built them. It also needs
`indic_transcribe/` (the prebuilt TensorRT-LLM engine), `indic_parakeet/` (`model.nemo` and its TensorRT engine) and
`indic_conformer/` (one TensorRT bundle per language except `ml` and `ta`), both built below, and the text stage's
two language-ID models, downloaded below. The Indic Transcribe checkpoint
the engine is converted from is published in
[bodhan-ai/indic-transcribe-core](https://huggingface.co/bodhan-ai/indic-transcribe-core) (gated: accept its license
first):

```bash
hf download bodhan-ai/indic-transcribe-core --revision e083ab7dfeeddcb5c0b4a2d7df53f53e7b0f1537 \
  nemo/indic_transcribe_core.nemo nemo/canary_multilingual_tokenizer.py
```

Build `indic_parakeet/` from the Indic Parakeet RNN-T `.nemo` checkpoint inside `curator-granary-indic`; the output
directory must be absent or empty:

```bash
PARAKEET_CHECKPOINT=/absolute/path/to/indic-parakeet.nemo
MODELS=/absolute/path/to/prepared/models
docker run --rm --gpus all --ipc=host \
  --mount "type=bind,src=$PARAKEET_CHECKPOINT,dst=/checkpoints/parakeet.nemo,readonly" \
  --mount "type=bind,src=$MODELS,dst=/models" \
  curator-granary-indic \
  python -m nemo_curator.models.audio.asr.build_indic_parakeet_rnnt_tensorrt_engine \
  --model /checkpoints/parakeet.nemo \
  --output-dir /models/indic_parakeet \
  --min-batch 1 --opt-batch 8 --max-batch 16 \
  --min-frames 8 --opt-frames 800 --max-frames 4001 \
  --max-symbols-per-step 10 --workspace-gb 8
```

It writes `encoder.plan`, `metadata.json` and `model.nemo`. `INDIC_PARAKEET_RNNT_TENSORRT_ENCODER_PARITY_PASSED` means
the encoder's numerical check passed, not full transcription parity; the checkpoint must contain an RNN-T encoder,
decoder and joint network.

The IndicConformer recovery loads one checkpoint per language
(`ai4bharat/indicconformer_stt_<lang>_hybrid_ctc_rnnt_large`, 22 repositories of about 0.5 GB) and runs its encoder on
TensorRT, from one bundle per language in `indic_conformer/<lang>/` (`encoder.plan`, `metadata.json` and `model.nemo`).
Malayalam and Tamil are the exception: on H100 their FP16 engines fail the builder's numerical check, so
`pytorch_languages` in the ASR YAML keeps those two encoders on PyTorch and the loop below builds no bundle for them.
The stage checks the other 20 bundles and those two checkpoints when it starts, even though Hindi recovers with
Parakeet-Riva, and the Hindi checkpoint does not work for other languages. Those repositories need a Hugging Face login
that accepted their terms. Download them and the pinned text model once into the directory the run commands mount as
`/cache` (they set `HF_HOME=/cache/huggingface`) and build each bundle inside `curator-granary-indic` (its output
directory must be absent or empty), then `export HF_HUB_OFFLINE=1` before running (the last line below); the run
commands pass it into the containers, so no model downloads at run time:

```bash
export HF_HOME="$PWD/.cache/granary/huggingface"
# The revisions pinned in the ASR YAML (IndicConformer_recovery's adapter_kwargs.revisions).
for pin in as=d9df41c03b3d1bb4feaecd30336b6e93d9fa6f92 \
    bn=15a1cd06245262b914f27ed445a604b7b278d187 \
    brx=a08215146d4f151baf4f5f2da3c33fc7db491312 \
    doi=cec284aa8c214b280d4b42a3232b72af5936816c \
    gu=85fd7b5800dbeb55daa535c9d5c9bd38874859c7 \
    hi=deada84ce880997c56ee933aa21571d768264700 \
    kn=c42a17ebe0c461cb230664c2e46c42f381973a5b \
    kok=8854a2466e4c99306d0625447d9f6f04be44a19a \
    ks=b3f2225f4103cf2167ea5f2ff502495ec1404599 \
    mai=5f8353c8f4ba564a013791a10790ee2552e63825 \
    ml=e96d81e42e5fe73f282b0322d422a48b461a4ca6 \
    mni=e8a01b57208b1c8a6d6f0636854a4be67b16fc06 \
    mr=17a1e9f2735eab2ca190a01cbf690ace63be6141 \
    ne=cd09ba7720f3b17d259f6bfd03e1463bc5ba517d \
    or=79cf9832955bcda272326930f1b4119bf4e98812 \
    pa=ca37d62ad0b1c42947d82df62c3c778ddc1ea14d \
    sa=68ee6ba0e9ea7566600e8bfffdb34c66363c255b \
    sat=507c3075499820394497b5c6fc73541ae5c9e585 \
    sd=fc40c265a95640e7821fe1128e957bffd63ce0b1 \
    ta=8c31aa8d04964b8fc87e4eaaee7916f7d2c024da \
    te=4133836fef3b0687fdffaa32512f3496657c0b48 \
    ur=0b43717b228f8956d36a226ab0e84a26b1b0412f; do
  lang=${pin%%=*} repo=indicconformer_stt_${pin%%=*}_hybrid_ctc_rnnt_large
  hf download ai4bharat/$repo --revision ${pin#*=}
  case $lang in ml | ta) continue ;; esac  # pytorch_languages in the ASR YAML: these two need no bundle
  checkpoint=$(readlink -f "$HF_HOME/hub/models--ai4bharat--$repo/snapshots/${pin#*=}"/*.nemo)
  docker run --rm --gpus all --ipc=host \
    --mount "type=bind,src=$checkpoint,dst=/checkpoints/model.nemo,readonly" \
    --mount "type=bind,src=$MODELS,dst=/models" \
    curator-granary-indic \
    python -m nemo_curator.models.audio.build_indic_conformer_tensorrt_engine \
    --model /checkpoints/model.nemo --output-dir "/models/indic_conformer/$lang"
done
hf download RedHatAI/gemma-4-31B-it-FP8-dynamic --revision 2563c2cd050cdba6957ac04da0f71c05766708f7
export HF_HUB_OFFLINE=1
```

Each build prints `INDIC_CONFORMER_TENSORRT_ENCODER_PARITY_PASSED` when the encoder's numerical check passed.

The text stage checks the language of 21 of the 22 languages with two CPU models, fastText `lid.176` and AI4Bharat
IndicLID-FTN, which it reads from `model_dir`:

```bash
curl -L -o "$MODELS/lid.176.bin" https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin
curl -L -o /tmp/indiclid-ftn.zip https://github.com/AI4Bharat/IndicLID/releases/download/v1.0/indiclid-ftn.zip
unzip -d "$MODELS" /tmp/indiclid-ftn.zip  # indiclid-ftn/model_baseline_roman.bin
```

## 2. Download the sample clips

[download_samples.py](download_samples.py) fetches one Hindi, one Tamil and one Bengali clip from the test split of
[FLEURS](https://huggingface.co/datasets/google/fleurs) (`google/fleurs`, CC-BY-4.0) at a pinned revision, checks each
against its SHA-256 and writes a manifest with absolute paths. It reads only the first 2 MiB of each language's archive
and needs only the standard library of Python 3.9 or newer:

```bash
export MODELS=/absolute/path/to/prepared/models
export DATA="$PWD/.cache/granary/samples/indic"
export OUTPUT="$PWD/granary-output"
mkdir -p "$PWD/.cache/granary" "$OUTPUT"
python3 tutorials/audio/granary_v3_indic/download_samples.py \
  --pipeline indic --output-dir "$DATA"
```

The clips land in `$DATA` as `<FLEURS config>_<file id>.wav`, with `$DATA/manifest.jsonl` (one line per clip:
`audio_item_id` and `audio_filepath`). A second run keeps identical files and refuses to overwrite different ones.

## 3. Run the three stages

Each stage is its own job: one `run.py` command on the stage's YAML, which starts a Ray cluster from the YAML's
`ray_client` block, runs the YAML's stages and stops the cluster. Run the three in order in one output directory; each
reads the manifest the one before it wrote. The metadata and ASR stages run in `curator-granary-indic`; the text stage
and the text server run in `curator-granary-full`.

Start the Indic container:

```bash
docker run --rm -it --name granary-indic --gpus all --ipc=host \
  -v "$MODELS:$MODELS:ro" -v "$DATA:$DATA:ro" \
  -v "$PWD/.cache/granary:/cache" -v "$OUTPUT:/output" \
  -e HF_HOME=/cache/huggingface -e HF_HUB_OFFLINE -e MODELS -e DATA \
  curator-granary-indic bash
```

In the container, run the metadata stage and then the ASR stage. The manifest writers (`mode: error`) refuse an
earlier run's output, so use a fresh `/output/run` each time. Each run saves its composed config and command-line
overrides under `/output/run/.hydra/` (`metadata`, `indic` and `text`):

```bash
source /opt/venv/env.sh
set -euo pipefail
RAY_AUTH_TOKEN="$(openssl rand -hex 32)"
export RAY_AUTH_MODE=token RAY_AUTH_TOKEN
STAGES=../../tutorials/audio/granary_v3_indic
python -u nemo_curator/config/run.py --config-path "$STAGES/metadata" --config-name pipeline \
  manifest_path="$DATA/manifest.jsonl" model_dir="$MODELS" output_dir=/output/run \
  2>&1 | tee /output/metadata.log
python -u nemo_curator/config/run.py --config-path "$STAGES/asr_pipeline" --config-name pipeline \
  model_dir="$MODELS" output_dir=/output/run \
  2>&1 | tee /output/asr.log
```

`--config-path` is relative to `run.py`. The Ray token stops other containers on the default Docker bridge from
connecting to a stage's Ray head and submitting work that reads the mounted recordings and models. It is generated
inside the container, so it never appears in a host command line. When the ASR stage has finished, `exit` the
container.

The text stage needs the text server, whose four replicas take all eight GPUs. Start the text container in a first
terminal:

```bash
docker run --rm -it --name granary-text --gpus all --ipc=host \
  -v "$MODELS:$MODELS:ro" \
  -v "$PWD/.cache/granary:/cache" -v "$OUTPUT:/output" \
  -e HF_HOME=/cache/huggingface -e HF_HUB_OFFLINE -e MODELS \
  curator-granary-full bash
```

In the container, start a Ray cluster from the text YAML's `ray_client` block and the server from its
`inference_server` block:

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

with initialize_config_dir(config_dir=os.path.abspath("tutorials/audio/granary_v3_indic/text_pipeline"), version_base=None):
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
cache across runs. One replica starts with the server; Serve adds up to three more while the text stage runs, each on
two free GPUs. The replicas run in an isolated Ray environment that adds Transformers 5.8.0 (from the YAML) to the
image's packages at start-up.

In a second terminal, enter the text container and run the text stage on the server's Ray cluster (`RAY_ADDRESS`) and
endpoint:

```bash
docker exec -it granary-text bash
```

```bash
source /opt/venv/env.sh
set -euo pipefail
# The CPU language-ID models need fastText, which only the text_cpu extra installs.
uv pip install fasttext==0.9.3
export RAY_AUTH_MODE=token RAY_AUTH_TOKEN="$(cat /tmp/ray_auth_token)" RAY_ADDRESS="$(cat /tmp/ray_address)"
STAGES=../../tutorials/audio/granary_v3_indic
python -u nemo_curator/config/run.py --config-path "$STAGES/text_pipeline" --config-name pipeline \
  model_dir="$MODELS" output_dir=/output/run endpoint="$(cat /tmp/endpoint)" \
  2>&1 | tee /output/text.log
```

The shared runner runs each stage on Ray Data (`backend: ray_data` in each stage folder's `common.yaml`); it also
accepts `backend=xenna` (Xenna's streaming mode), but the measurements below used Ray Data. With `RAY_ADDRESS` set it
joins that cluster instead of starting one, and it never starts or stops the text server. When the text stage
finishes, press Ctrl-C in the first terminal to stop the server and its Ray cluster, then `exit`.

Every stage in a stage YAML's `stages` list runs, in order; the YAMLs have no switch to turn a stage off. To skip a
stage, remove it from the list, after checking that no later stage reads the keys it writes.

## 4. Check the results

```bash
docker run --rm -i -v "$OUTPUT:/output:ro" --entrypoint python curator-granary-indic - <<'PY'
import json
from pathlib import Path

root = Path('/output/run')
langs = set('as bn brx doi gu hi kn kok ks mai ml mni mr ne or pa sa sat sd ta te ur'.split())
metadata = [json.loads(line) for line in (root / 'metadata.jsonl').read_text().splitlines()]
final = [json.loads(line) for line in (root / 'indic.jsonl').read_text().splitlines()]
expected = {row['audio_item_id']: row for row in metadata if row.get('source_lang') in langs}
actual = {row['audio_item_id']: row for row in final}
assert len(actual) == len(final) == len(expected)
assert actual.keys() == expected.keys()
fields = (
    'best_prediction',
    'abbreviated_text',
    'pnc_text', 'llm_language_prediction', 'tn_raw',
    'code_switched_text', 'speech_qa_text',
)
flagged = 0
for clip_id, row in actual.items():
    assert row['source_lang'] in langs
    if row.get('best_prediction_source') == 'fallback':
        assert row.get('fallback_model_prediction')
    for key in ('audio_filepath', 'original_audio_filepath', 'start_ms', 'end_ms'):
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
clips; it does not judge transcript quality, so read the transcripts in `$OUTPUT/run/indic.jsonl`. `$OUTPUT/run/`
holds `metadata.jsonl` (every metadata result, including audit rows), `indic_asr.jsonl` (the ASR output),
`indic.jsonl` (the enriched output), `audio/`, `rttm/` and `speechbrain_cache/`. For your own recordings, follow
[Use your own recordings](../granary_v2/metadata/README.md#use-your-own-recordings) with these commands.

## Sharded example

[metadata/pipeline_sharded.yaml](metadata/pipeline_sharded.yaml),
[asr_pipeline/pipeline_sharded.yaml](asr_pipeline/pipeline_sharded.yaml) and
[text_pipeline/pipeline_sharded.yaml](text_pipeline/pipeline_sharded.yaml) run the three stages on sharded data. They
work as the English and European
[sharded metadata example](../granary_v2/metadata/README.md#sharded-metadata-example),
[sharded ASR example](../granary_v2/asr_pipeline/README.md#sharded-asr-example) and
[sharded text example](../granary_v2/text_pipeline/README.md#sharded-text-example), which describe the three
`input_cfg` files, the output layout, resuming and the limits. In the Indic container of section 3, run each stage
into its own `output_dir` and publish its shard manifests; the text run needs that section's text server and
fastText install:

```bash
STAGES=../../tutorials/audio/granary_v3_indic
python -u nemo_curator/config/run.py --config-path "$STAGES/metadata" --config-name pipeline_sharded \
  input_cfg_path=/data/input_cfg.yaml model_dir="$MODELS" output_dir=/output/sharded \
  2>&1 | tee /output/metadata_sharded.log
python -c "from nemo_curator.stages.audio.io import finalize_nemo_speech_output as f; print(f('/output/sharded'))"
python -u nemo_curator/config/run.py --config-path "$STAGES/asr_pipeline" --config-name pipeline_sharded \
  input_cfg_path=/data/asr_input_cfg.yaml model_dir="$MODELS" output_dir=/output/sharded_asr \
  2>&1 | tee /output/asr_sharded.log
python -c "from nemo_curator.stages.audio.io import finalize_nemo_speech_output as f; print(f('/output/sharded_asr'))"
python -u nemo_curator/config/run.py --config-path "$STAGES/text_pipeline" --config-name pipeline_sharded \
  input_cfg_path=/data/text_input_cfg.yaml model_dir="$MODELS" output_dir=/output/sharded_text \
  endpoint="$(cat /tmp/endpoint)" 2>&1 | tee /output/text_sharded.log
python -c "from nemo_curator.stages.audio.io import finalize_nemo_speech_output as f; print(f('/output/sharded_text'))"
```

The ASR run transcribes the rows whose `source_lang` is one of the 22 languages and keeps the others as that example
describes. The text run keeps them too: a flagged row is skipped by every text stage, with or without a
`source_lang`.

## What differs for Indic

**Language ID.** `SelectAudioLanguageStage` accepts Whisper's answer when it is `en`; otherwise Indic languages need
SpeechBrain, Whisper and Indic Transcribe to agree. Neither SpeechBrain nor Whisper has a code for Bodo (`brx`), Dogri
(`doi`), Konkani (`kok`), Kashmiri (`ks`), Maithili (`mai`), Manipuri (`mni`), Odia (`or`) or Santali (`sat`), so the
three models can never agree on them. For these eight (`indic_transcribe_only_languages`) the selector takes Indic
Transcribe's answer when SpeechBrain and Whisper both answer some Indic language; the other 14 Indic languages still
need all three models to agree.

**Selection.** As in the English and European pipelines, a clip still flagged after the re-check keeps the primary,
and clears the flag, when the two transcripts agree to 80% or more (`min_agreement_pct: 80`).

**Text.** PnC uses the Indic prompt, [pnc_restoration_indic.yaml](text_pipeline/prompts/pnc_restoration_indic.yaml),
with each language's punctuation marks from [pnc_language_rules.yaml](text_pipeline/prompts/pnc_language_rules.yaml).
Two CPU models check the language where they have a label for it: fastText `lid.176` for `bn hi kn mr pa ta te` and
AI4Bharat IndicLID-FTN for `as brx doi gu kok ks mai ml mni ne or sa sat ur`; only Sindhi (`sd`) stays on the LLM.
Text normalization is not run: `CopyPnCToTN` copies `pnc_text` to `tn_raw`, which code switching and speech QA read.
Captioning, ITN and disfluency removal are not run either (see the text options below).

The text model runs with 512 output tokens per reply and an 8192-token context, with `language_model_only` and
`max_num_batched_tokens: 8192`. A reply that stops at the cap, or a request longer than the context, is handled as in
the English and European pipelines. Because every later step reads a reply of at most 512 tokens, every request fits the
context, including Manipuri ITN (when added) with its 6,607-token prompt. Dense scripts reach the cap soonest: Manipuri
(Meetei Mayek) at a normal pace, Odia, Punjabi and Gujarati only when fast. A request that hits the serving frontend's
detokenizer panic (some Kashmiri generations) keeps the row's input text (`isolate_failed_text_requests: true`).

**Text options.** Pass these to the text stage.

- `language_id_split` lists the languages each CPU model checks in place of the LLM language ID: fastText `lid.176`
  (`fasttext`) and AI4Bharat IndicLID-FTN (`indiclid`), each a `TextLanguageIDStage` listed after the LLM stage. Each
  stage checks only its languages and passes the other rows through; a model with no languages is not loaded, so
  `'language_id_split.fasttext=[]' 'language_id_split.indiclid=[]'` checks every language with the LLM and needs
  neither the two models nor the `fasttext` package. Each model writes `llm_language_prediction` and flags a wrong
  language as the LLM stage does. A row in a language the chosen model has no label for stops the run: `lid.176` has
  none for `brx doi kok ks mni sat`, and IndicLID covers only the Indic languages and English.
- `pnc_prompt=generic` uses the English and European PnC prompt.
- `ignore_skip_me=true` makes every text stage, including the CPU language-ID models, process flagged rows too; the
  language check still keeps an existing flag.
- Text normalization, captioning, ITN and disfluency removal stay defined in
  [text_pipeline/common.yaml](text_pipeline/common.yaml) and are not in the YAML's `stages` list. To normalize with
  the LLM, list `${shared.text_normalization}` in place of `${shared.copy_pnc_to_tn}`. To add captioning
  (`captioning_text`), list `${shared.captioning}` after it. To add ITN and disfluency removal (`itn_raw`,
  `itn_clean`), list `${shared.i_t_n_restoration_indic}` and `${shared.disfluency_removal}` after
  `${shared.fused_text_l_l_m}`; ITN uses the per-language examples in
  [itn_language_rules.yaml](text_pipeline/prompts/itn_language_rules.yaml) (one entry per Indic language), spliced
  into `prompts.itn_restoration_indic` by `source_lang`, without the generic ITN check.
- Text normalization with per-language examples and romanization stay defined there too, outside the `stages` list.
  To normalize with the examples for each row's language, list `${shared.text_normalization_indic}`, not
  `${shared.text_normalization}`, in place of `${shared.copy_pnc_to_tn}`: it splices the `source_lang` entry of
  [tn_language_rules.yaml](text_pipeline/prompts/tn_language_rules.yaml) into `prompts.text_normalization_indic` and
  keeps the TN check. To romanize (`romanized_text`), list `${shared.romanization}` after
  `${shared.fused_text_l_l_m}`: it rewrites `code_switched_text` in Latin script with the `source_lang` guidance of
  [romanization_language_rules.yaml](text_pipeline/prompts/romanization_language_rules.yaml). A reply is rejected
  when it is empty, has a letter or mark of another script, more digits than its input or added Markdown, adds 20
  or more words or keeps under 30% of an input of eight or more words: the row gets an empty `romanized_text`, the
  note `fallback (<reason>)` and the flag `Bad romanization:Romanization`.
- A text stage given `require_true_key: <field>` sends only the rows whose `<field>` is true; the other rows pass
  through untouched.

## Observed throughput

The 2026-12-19 stage benchmarks ran these YAMLs one after another on 180 of the 270 hours of Kathbath in 10 Indic
languages, on one node with eight NVIDIA H100 80 GB GPUs per run, metadata and ASR in the `curator-granary-indic`
image and text in `curator-granary-full`. Each run used these commands from
[benchmarking/README.md](../../../benchmarking/README.md#granary-stage-benchmarks), as written on Ray Data and with
`--executor=xenna` added to each on Xenna:

```bash
python benchmarking/scripts/audio_granary_metadata_benchmark.py \
  --yaml-config=tutorials/audio/granary_v3_indic/metadata/pipeline.yaml \
  --benchmark-results-path=/results/indic_metadata --model-dir=/models --max-input-hours=180 \
  --input-manifest=/datasets/audio_granary_full_indic_kathbath_10lang_270h_327e5980/manifest.jsonl
ray stop --force
python benchmarking/scripts/audio_qwen_omni_asr_benchmark.py \
  --yaml-config=tutorials/audio/granary_v3_indic/asr_pipeline/pipeline.yaml \
  --benchmark-results-path=/results/indic_asr --model-dir=/models --max-input-hours=172 \
  --input-manifest=/results/indic_metadata/results/metadata.jsonl
ray stop --force
python benchmarking/scripts/audio_text_llm_benchmark.py \
  --yaml-config=tutorials/audio/granary_v3_indic/text_pipeline/pipeline.yaml \
  --benchmark-results-path=/results/indic_text --model-dir=/models --cache-root=/cache/compilation \
  --max-input-hours=139 --input-manifest=/results/indic_asr/results/indic_asr.jsonl
```

| Stage | Input | Ray Data: time, **audio-h/GPU-h (H100)** | Xenna: time, **audio-h/GPU-h (H100)** |
| --- | --- | ---: | ---: |
| Metadata | 86,937 recordings (180.0 h) | 161.2 min, **8.4** | 30.4 min, **44.4** |
| ASR | 66,295 clips (132.6 h) | 74.8 min, **13.3** | 25.1 min, **39.5** |
| Text | 66,295 rows (132.6 h), 198,839 requests (405 fallbacks) | 40.3 min, **24.7** | 22.6 min, **44.0** |

Times are `time_taken_s`. Throughput (bold) is in input audio hours per GPU hour (audio-h/GPU-h) on NVIDIA H100 80 GB
GPUs: each stage's input audio hours divided by eight GPUs times `time_taken_s`. Metadata and ASR include model
start-up; text excludes the text server's start-up (6.9 minutes on both executors), and counting it gives 21.1 and
33.7. The text runs started one replica (two GPUs) before the stage and added up to three while it ran. The metadata
output was below the ASR and text caps, so both stages ran on all of it. ASR flagged no clips. Language selection
differed on a few clips between the executors, so Xenna's ASR and text stages received 66,290 rows. On Kathbath's short
recordings (7.5 s on average), Ray Data's metadata and ASR rates are about a fifth and a third of Xenna's. Main's
metadata benchmark measured 20.8 (Ray Data) and 59.0 (Xenna) audio-h/GPU-h on English LibriSpeech, without Indic
Transcribe, and its Indic ASR benchmark 48.5 and 450.6 on 531.8 hours of Hindi with one Parakeet model, on the same
kind of node (2026-10-20, its whole-node rates divided by eight); this ASR stage runs two models on every clip (Indic
Transcribe and the language's IndicConformer) across 10 languages.

In an earlier run (2026-11-19), the IndicConformer recovery text agreed with the primary Indic Transcribe text at 0.97
to 0.99 character similarity in each of nine languages. The sample clips of section 2 passed sections 2 to 4 as
written, one job per stage and the text stage in `curator-granary-full`, on the same kind of node (2026-12-19).
CPU tests build every stage YAML and check that each reads the manifest the previous one writes. Multi-node scaling
and transcript quality remain unverified.

## Troubleshooting

- **No rows in `indic.jsonl`:** read the language notes in `metadata.jsonl`; the language ID models may have
  disagreed.
- **`FileExistsError` from a manifest writer:** the output directory holds an earlier run; choose a new `output_dir`.
- **Text stage requests fail to connect:** the first terminal's server stopped; start it again and pass its new
  `endpoint`.
- **A metadata or ASR stage waits for GPUs:** a text server is still up and holds all eight; stop it first.
- **Model download error:** with `HF_HUB_OFFLINE=1` every model the run loads must be cached first (section 1); the
  gated IndicConformer repositories also need an accepted license.
- **TensorRT engine fails to load:** build `silero.plan`, `sed.plan` and the Indic engines inside the image that runs
  them.
- **Slow first start:** the text replicas install their packages and compile kernels on first use; later runs reuse
  `/cache`.
- **`uv pip check` reports conflicts in the image:** they come from the `granary` base's dependency declarations.
- **`Input too long:` or many `Output truncated:` flags:** see the
  [English and European troubleshooting](../granary_v2/text_pipeline/README.md#troubleshooting).
- **Other errors:** read `$OUTPUT/server.log` and the stage's log in `$OUTPUT` (`metadata.log`, `asr.log`,
  `text.log`).
