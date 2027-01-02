# Granary v2 metadata stage

[pipeline.yaml](pipeline.yaml) is the metadata stage of the Granary v2 English and European pipelines. It
writes one Opus file per speech segment and `metadata.jsonl`, the input of each
[ASR group](../asr_pipeline/README.md); every group runs this same YAML. It takes its stage settings from
[common.yaml](common.yaml), runs Silero VAD and SED on torch, and selects languages with SpeechBrain and
Whisper only (no Indic Transcribe).
[pipeline_sharded.yaml](pipeline_sharded.yaml) runs the same stages on sharded input and writes one manifest per shard;
see the [sharded metadata example](#sharded-metadata-example).

```mermaid
flowchart TD
    A[Recording manifest] --> B[Resample + Sortformer diarization]
    B --> C[Silero VAD speech segments]
    C --> D[Sound events + language ID]
    D --> E[Write Opus clips + metadata.jsonl]
```

## 1. Build and prepare the shared environment

Run commands from this checkout's root. The default configuration needs **8 H100 80 GB GPUs**,
128 logical CPUs, 500 GiB shared memory for Ray's object store and more host RAM (2 TiB
recommended): the text model (Qwen3.6-27B-FP8) runs on Ray Serve replicas of two GPUs each (tensor parallelism 2),
which scale on request load up to four and then hold all 8 GPUs. The three stages run one after another, each as its
own job, and the server starts only for the text stage, so the metadata and ASR stages can use the whole node. Most
audio stages declare only the GPU memory each model needs (Qwen3-Omni takes two GPUs per actor); Ray Data scales their
worker pools into the free GPUs. Docker and the NVIDIA Container Toolkit are required.

The throughput settings are tuned for this node of eight H100 80 GB GPUs: each stage's `batch_size`,
`max_audio_sec_per_actor` and `gpu_memory_gb` (or `gpus`), and in
[text_pipeline/common.yaml](../text_pipeline/common.yaml) the text stages' `num_workers` and
`max_concurrent_requests` and the text server's replicas, `gpu_memory_utilization` and `max_num_seqs`. On other
GPUs, start by lowering `gpu_memory_gb`, `batch_size` and `max_audio_sec_per_actor`.

### Build the pipeline image

The metadata, ASR and text stages all run in one image, `curator-granary-full`. Build it from the repository root,
from public base images:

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
supports CUDA 13.0 (R580 or newer). The text-model replicas run in an isolated Ray environment that adds
Transformers 5.8.0 (from the YAML) to the image's packages at startup, so the image does not freeze it.

### Build the model-preparation image

The remaining steps of this section prepare the `model_dir` that the metadata stages of both Granary trees read. The
English and European pipelines need `sortformer.nemo`, `sed.pth`, `speechbrain/` and `whisper.pt`; the
[Indic pipeline](../../granary_v3_indic/README.md) also needs `indic_transcribe/` and the two TensorRT engines. Use
Linux x86_64 with Docker Buildx and the NVIDIA Container Toolkit.

From the root of this checkout, create a dedicated builder with bounded memory,
CPU, and process use. These limits apply to the build worker, not only the Docker
client. Do not build concurrently with another memory-intensive workload. The
example reserves host CPUs 1–2; those CPUs must exist on the build host.

```bash
docker buildx create --name curator-granary-bounded --driver docker-container \
  --driver-opt image=moby/buildkit:v0.33.1 \
  --driver-opt memory=12g --driver-opt memory-swap=12g \
  --driver-opt cpuset-cpus=1-2 --driver-opt cpu-quota=200000 \
  --driver-opt cpu-period=100000
docker buildx inspect curator-granary-bounded --bootstrap
docker update --pids-limit 2048 buildx_buildkit_curator-granary-bounded0
docker inspect --format '{{json .HostConfig}}' buildx_buildkit_curator-granary-bounded0
```

Before continuing, check that `Memory` and `MemorySwap` are both `12884901888`,
`CpusetCpus` is `1-2`, `CpuQuota` is `200000`, `CpuPeriod` is `100000`, and
`PidsLimit` is `2048`. Reuse this builder only while those limits still match.

```bash
docker buildx build --builder curator-granary-bounded --no-cache --load --target granary \
  -f docker/audio/Dockerfile.trt_llm -t curator-granary-metadata .
```

The `granary` target extends the dedicated Python 3.12 / Torch `2.9.1+cu128` /
TensorRT `10.14.1.48.post1` / TensorRT-LLM `1.2.1` environment. It installs the
[pinned NeMo commit](https://github.com/ipmedenn/NeMo/tree/5d56c27c0e80f4cd8c93b28bacca5f98440a45f9)
without resolving or replacing Torch dependencies. The exact eight-speaker
`8spk-r087-3-50k.nemo` checkpoint requires that fork's RoPE encoder;
released NeMo 3.0.0 cannot restore it.

The image also installs CUDA forward-compatibility package
`cuda-compat-13-3=610.57.04-1ubuntu1` and prepends `/usr/local/cuda-13.3/compat` to
`LD_LIBRARY_PATH`. This is needed on hosts with an older driver for TensorRT's
CUDA 13 runtime; Torch uses CUDA 12.8. Keep this loader path for every Python
process and worker. The image sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`,
`MKL_NUM_THREADS`, and `NUMBA_NUM_THREADS` to `1`, and
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Builds also use one compiler
and package-install worker. Do not run `uv sync` or install additional packages
inside the resulting image. Record its image digest and resolved Python/package
versions when comparing runs; use that same immutable image for both executors.

### Supply the private model inputs and open the container

Obtain the eight-speaker Sortformer checkpoint and the compatible
Indic Transcribe engine bundle from their owners. They have no public download
in this tutorial. A public four-speaker checkpoint changes the workload, and a
Canary `.nemo` alone does not replace its engine bundle. The hashes below identify
the previously validated H100 bundle; a different bundle needs its own validation.
Fresh Canary conversion is not established by this recipe.

Arrange the supplied inputs as `sortformer.nemo` and `indic_transcribe/` inside one
directory. This may be an existing verified model directory, mounted
read-only. Set `GRANARY_MODEL_INPUTS` to its absolute host path. Use a fresh work
directory; it holds all generated models, samples, outputs, and logs. Optional
cached public checkpoints can also live under `GRANARY_MODEL_INPUTS`, using the
same relative paths as their download destinations below.

```bash
export GRANARY_MODEL_INPUTS=/absolute/path/to/model-inputs
mkdir -p granary-metadata-work/models granary-metadata-work/data \
  granary-metadata-work/outputs granary-metadata-work/ray-logs
docker run --rm -it --gpus all --ipc=host \
  -v "$GRANARY_MODEL_INPUTS:/model-inputs:ro" \
  -v "$PWD/granary-metadata-work/models:/models" \
  -v "$PWD/granary-metadata-work:/work" \
  -v "$PWD/granary-metadata-work/ray-logs:/tmp/ray" \
  curator-granary-metadata bash
```

### Initialize the runtime

Run every remaining command **inside this container**, from `/opt/Curator`.
With other container runtimes, use the same image and mount destinations. Initialize the runtime
once in the parent shell before any Python command. Clear inherited distributed
ranks so NeMo does not initialize a Slurm/MPI training group. Ray's CLI and
explicit-address clients share one private authentication file; never print or
archive its contents.

```bash
set -euo pipefail
set +x
cd /opt/Curator
while IFS= read -r name; do
  case "$name" in
    SLURM_*|OMPI_*|PMI_*|PMIX_*|HYDRA_*|I_MPI_*|MPI_*|MPICH_*|MV2_*|WORLD_SIZE|RANK|LOCAL_RANK|LOCAL_WORLD_SIZE|GROUP_RANK|ROLE_RANK|MASTER_ADDR|MASTER_PORT)
      unset "$name" ;;
  esac
done < <(compgen -e)
unset RAY_ADDRESS RAY_AUTH_TOKEN UV_PYTHON UV_VENV_NAME UV_VENV_PATH
export VIRTUAL_ENV=/opt/venv
export PATH=/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export RAY_DATA_LOG_LEVEL=INFO
export RAY_AUTH_MODE=token
export RAY_AUTH_TOKEN_PATH="$(mktemp /tmp/granary-ray-auth.XXXXXXXX)"
trap 'rm -f -- "$RAY_AUTH_TOKEN_PATH"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
python - <<'PYCODE'
import os
import secrets
from pathlib import Path

Path(os.environ['RAY_AUTH_TOKEN_PATH']).write_text(secrets.token_hex(32))
PYCODE
python docker/audio/check_trt_llm.py
python -c "import speechbrain, whisper; print('Language-ID imports passed')"
```

### Verify and copy the private inputs

This copies only the expected files after verifying their SHA-256 hashes. It
reuses an identical destination and refuses a conflicting one. The source mount
is never modified. For the English and European pipelines alone, remove the
`indic_transcribe/` entries from `files`.

```bash
python - <<'PYCODE'
import hashlib
import shutil
from pathlib import Path

files = {
    'sortformer.nemo': '909cca86055c03bc19b28322e47544d749ebe2481e701ca5b066d223b7026d47',  # pragma: allowlist secret
    'indic_transcribe/decoder/config.json': 'abf6061369df404bd4462aec2b1fe5ef6b1dffbb0864ba2dfd0ed735eda054bf',  # pragma: allowlist secret
    'indic_transcribe/decoder/rank0.engine': 'acb96e0eb0fe97aa4e5cf1bd78647c63a24c2d80b37a8fb415cc3396bfe4d690',  # pragma: allowlist secret
    'indic_transcribe/decoder/vocab.json': '2ba7e804f6b6e9c88a767065267e90705a19a4f6da808604d54927999e036bee',  # pragma: allowlist secret
    'indic_transcribe/encoder/config.json': 'f6d1a8e1c207926ff58c8513603a8321e185e10f941c7b278dba73d576601df0',  # pragma: allowlist secret
    'indic_transcribe/encoder/encoder.plan': '1259c33761a2fd7e59bdb496100b19c84371eab4981df89aac4bee4f095f4eb3',  # pragma: allowlist secret
    'indic_transcribe/preprocessor/config.json': '6254bbdaf52a70c1c2d64ffb7ec6c3a98538f5624e7ac805bc4b6507c203bc29',  # pragma: allowlist secret
    'indic_transcribe/preprocessor/mel_basis.pt': '44595c30a2fe50ed073567ff0b009310696487dc67a2842d9bfa695af49d8868',  # pragma: allowlist secret
}

def check(path, expected):
    with path.open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual != expected:
        raise ValueError(f'Unexpected model content: {path}')

for relative, expected in files.items():
    source, target = Path('/model-inputs') / relative, Path('/models') / relative
    check(source, expected)
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    check(target, expected)
    print(relative, expected)
PYCODE
```

### Download the public checkpoints

The public assets are PANNs
[`Cnn14_DecisionLevelMax_mAP=0.385`](https://zenodo.org/records/3987831)
(CC BY 4.0), SpeechBrain
[`lang-id-voxlingua107-ecapa`](https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa/tree/0253049ae131d6a4be1c4f0d8b0ff483a0f8c8e9)
(Apache 2.0), and OpenAI [Whisper medium](https://github.com/openai/whisper)
(MIT). The command pins every asset by content hash and the SpeechBrain snapshot
by revision. It copies a matching cached download from `/model-inputs` when
available, otherwise downloads the pinned URL. Existing different files fail;
partial downloads never become model files.

```bash
python - <<'PYCODE'
import hashlib
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

revision = '0253049ae131d6a4be1c4f0d8b0ff483a0f8c8e9'  # pragma: allowlist secret
speechbrain = {
    'README.md': 'e2a24d3c912f3c02bc104abb86904271bacc245e55b9f856220e71c7d96eaf4c',  # pragma: allowlist secret
    'classifier.ckpt': 'a50d9024ff58d317031c9787d4c6c614d454a87a8ef32f9d36338cd3ff57adbc',  # pragma: allowlist secret
    'config.json': 'a861f8fbc2e23c0fc0823b3c0fd2b3d1e839563c2d4e3f9663a1237cce62bc89',  # pragma: allowlist secret
    'embedding_model.ckpt': 'ab750d5c06d713477045fa798fab5d33e959dbc0dfe4de510a9a47844c79a19a',  # pragma: allowlist secret
    'hyperparams.yaml': '88fec9791a8416a152fb10834327e18d38e5bf7a351e9b714e08cdc4af05de6f',  # pragma: allowlist secret
    'label_encoder.txt': '9f566d83c4f19168be4a0bf86c0c7dac7d3264a95105bcbf33a7c32b83ccc17f',  # pragma: allowlist secret
    'normalizer.ckpt': 'c369e01dfa2e0d84c6b116f33c7b94f1fe28c061642086538e93cde3d97c26ef',  # pragma: allowlist secret
}
whisper_sha = '345ae4da62f9b3d59415adc60127b97c714f32e89e936602e85993674d08dcb1'  # pragma: allowlist secret
files = [
    ('sed.pth', 'https://zenodo.org/api/records/3987831/files/Cnn14_DecisionLevelMax_mAP=0.385.pth/content',
     'dd3b4043a87d4ec13df8082c0fcfee3fb5084151808e47e060987a95eabdd142'),  # pragma: allowlist secret
    ('whisper.pt', f'https://openaipublic.azureedge.net/main/whisper/models/{whisper_sha}/medium.pt', whisper_sha),
]
files += [(f'speechbrain/{name}',
           f'https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa/resolve/{revision}/{name}', digest)
          for name, digest in speechbrain.items()]

def check(path, expected):
    with path.open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual != expected:
        raise ValueError(f'Unexpected model content: {path}')

for relative, url, expected in files:
    target, cached = Path('/models') / relative, Path('/model-inputs') / relative
    if target.exists():
        check(target, expected)
        continue
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        if cached.exists():
            check(cached, expected)
            shutil.copyfile(cached, temporary)
        else:
            request = urllib.request.Request(url, headers={'User-Agent': 'NeMo-Curator-Granary'})
            with urllib.request.urlopen(request, timeout=60) as response, temporary.open('wb') as output:
                shutil.copyfileobj(response, output)
        check(temporary, expected)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    print(relative, expected)
PYCODE
```

### Build the two TensorRT engines

Only the Indic pipeline uses these engines. Build them inside the same image on the H100 that will run inference. Use a
new `/models` directory if engine outputs already exist; the builders refuse
to overwrite them. Silero exports its installed official 16 kHz weights and
validates the recurrent engine. Its default FP32 profiles cover batches 1–64.

```bash
python -m nemo_curator.models.audio.vad.build_silero_tensorrt_engine \
  --output /models/silero.plan --min-batch 1 --opt-batch 16 --max-batch 64
```

SED uses the downloaded CNN14 checkpoint and its published 32 kHz frontend:
1,024-sample window, 320-sample hop, 64 mel bins, and 527 classes. The profile
covers the graph's maximum 40-second speech segment. The stage upsamples its own
copy of each 16 kHz segment; every other stage keeps the 16 kHz waveform.

```bash
python -m nemo_curator.models.audio.sed.build_sed_tensorrt_engine \
  --checkpoint /models/sed.pth --output /models/sed.plan --fp16
```

Keep the generated `silero.plan.json` and `sed.plan.json` provenance sidecars
with their engines. SED checks its checkpoint, frontend, GPU, engine hash, and
TensorRT version; copying an unrelated sidecar cannot make an old engine valid.
The completed layout is:

```text
/models/
├── sortformer.nemo
├── silero.plan
├── silero.plan.json
├── sed.pth
├── sed.plan
├── sed.plan.json
├── speechbrain/          # Pinned complete snapshot
├── whisper.pt
└── indic_transcribe/
    ├── encoder/encoder.plan
    ├── encoder/config.json
    ├── decoder/config.json
    ├── decoder/rank0.engine
    ├── decoder/vocab.json
    ├── preprocessor/config.json
    └── preprocessor/mel_basis.pt
```

Whisper language ID can also run its encoder on TensorRT; the metadata stages of both Granary trees keep it on
PyTorch. To switch, build the optional `whisper.plan` in the image that runs the metadata stage (an engine only loads
under the TensorRT version that built it), then set `backend: tensorrt` and
`tensorrt_engine_path: ${model_dir}/whisper.plan` under `whisper_lang_i_d`'s `adapter_kwargs` in that stage's
`common.yaml`:

```bash
python -m nemo_curator.models.audio.lid.build_whisper_encoder_tensorrt_engine \
  --checkpoint /models/whisper.pt --output /models/whisper.plan --fp16
```

The profile covers batches 1–32 of Whisper's fixed 30-second Mel input. Before it writes `whisper.plan` and
`whisper.plan.json`, the builder loads the engine the way the language-ID stage does and prints how far its features
and detected languages are from the PyTorch encoder's on random input; it applies no tolerance to them.

Keep `/models` unchanged between runs. Subsequent run
containers can mount that directory read-only; all worker caches go under
`output_dir`. Do not enable Hugging Face offline mode until the public-model
and sample-download steps have completed.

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
and checked too. Set the row's values (prepare the models once, section 1; the ASR and text tutorials use the same
values) and download its clips:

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

## 3. Run the pipeline

The stage is its own job: one `run.py` command on the stage's YAML, which starts a Ray cluster from the YAML's
`ray_client` block, runs the YAML's stages and stops the cluster.

Start the container:

```bash
docker run --rm -it --name granary --gpus all --ipc=host \
  -v "$MODELS:$MODELS:ro" -v "$DATA:$DATA:ro" \
  -v "$PWD/.cache/granary:/cache" -v "$OUTPUT:/output" \
  -e HF_HOME=/cache/huggingface -e HF_HUB_OFFLINE -e MODELS -e DATA -e GROUP -e ASR_FILE -e OUT_FILE \
  curator-granary-full bash
```

In the container, run the metadata stage. The manifest writers (`mode: error`) refuse an earlier run's output, so use a
fresh `/output/run` each time. The run saves its composed config and command-line overrides under
`/output/run/.hydra/metadata`:

```bash
source /opt/venv/env.sh
set -euo pipefail
RAY_AUTH_TOKEN="$(openssl rand -hex 32)"
export RAY_AUTH_MODE=token RAY_AUTH_TOKEN
STAGES=../../tutorials/audio/granary_v2
python -u nemo_curator/config/run.py --config-path "$STAGES/metadata" --config-name pipeline \
  manifest_path="$DATA/manifest.jsonl" model_dir="$MODELS" output_dir=/output/run \
  2>&1 | tee /output/metadata.log
```

`--config-path` is relative to `run.py`. The Ray token stops other containers on the default Docker bridge from
connecting to a stage's Ray head and submitting work that reads the mounted recordings and models. It is generated
inside the container, so it never appears in a host command line.

The shared runner runs each stage on Ray Data (`backend: ray_data` in each stage folder's `common.yaml`); it also
accepts `backend=xenna` (Xenna's streaming mode). Keep the container open for the
[ASR tutorial](../asr_pipeline/README.md), or `exit` it: the stages share only the mounted directories, so each can
run in a fresh container.

## 4. Inspect the output

`$OUTPUT/run/` contains:

| Path | Contents |
| --- | --- |
| `metadata.jsonl` | All metadata results, including rejected, other-language and no-speech audit rows |
| `audio/` | Opus clips for all speech segments |
| `rttm/` | Recording-level speaker turns |
| `speechbrain_cache/` | SpeechBrain language-ID model cache |

Count the rows by selected language:

```bash
docker run --rm -i -v "$OUTPUT:/output:ro" --entrypoint python curator-granary-full - <<'PY'
import collections
import json
from pathlib import Path

rows = [json.loads(line) for line in Path('/output/run/metadata.jsonl').read_text().splitlines()]
assert rows, 'metadata.jsonl is empty'
print(len(rows), 'metadata rows by source_lang:', dict(collections.Counter(row.get('source_lang') for row in rows)))
PY
```

Only clips whose selected `source_lang` is in the group's `LANGS` continue to the ASR stage; the other rows stay in
`metadata.jsonl` as audit rows.

## What each stage does

**One one-hour recording.** A single manifest row stays one task until VAD, which splits it into clips of 0.5–40 s;
every later stage handles one task per clip. The number of clips depends on the speech: an hour of continuous speech
gives 91, and pauses of a second or more give more.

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
```

**Audio handling.** Within a stage, audio is read from memory instead of being re-read from intermediate files: the
recording is decoded once into a 16 kHz mono waveform, and the ASR stage decodes each Opus clip once into the 16-bit
samples every ASR model hears; the last ASR stage (`keep_waveform: false`) releases them. ffmpeg still writes a
temporary WAV per recording and per clip, which is read back and deleted; no WAVs are kept. The manifests between the
stages carry no audio: `metadata.jsonl` names each Opus clip, and `$ASR_FILE` holds text and metadata only.

**Language ID.** `SelectAudioLanguageStage` accepts Whisper's answer when it is `en`; otherwise it needs SpeechBrain
and Whisper to agree. These groups therefore drop the Indic Transcribe language ID and its TensorRT-LLM engine, which
the Indic metadata keeps.

## Observed throughput

The 2026-12-19 stage benchmarks ran this YAML on each English and European ASR group's cohort, on one node with eight
NVIDIA H100 80 GB GPUs per run, in the `curator-granary-full` image. Each run used the group's metadata command from
[benchmarking/README.md](../../../../benchmarking/README.md#granary-stage-benchmarks), as written on Ray Data and with
`--executor=xenna` added on Xenna; that README lists each group's `<cohort>`:

```bash
python benchmarking/scripts/audio_granary_metadata_benchmark.py \
  --yaml-config=tutorials/audio/granary_v2/metadata/pipeline.yaml \
  --benchmark-results-path=/results/<group>_metadata --model-dir=/models \
  --input-manifest=/datasets/<cohort>/manifest.jsonl
```

| ASR group (cohort) | Recordings | Speech clips | Ray Data: time, **audio-h/GPU-h (H100)** | Xenna: time, **audio-h/GPU-h (H100)** |
| --- | ---: | ---: | ---: | ---: |
| `en_qwen_omni_qwen_asr` (370 h, LibriSpeech `train.other.500`) | 90,579 | 126,139 | 93.9 min, **29.5** | 48.1 min, **57.7** |
| `european_qwen_omni_qwen_asr` (600 h, MLS Italian, Spanish and French) | 132,486 | 162,077 | 210.1 min, **21.4** | 63.4 min, **71.0** |
| `european_parakeet_v3_whisper` (226 h, MLS Polish, YODAS-Granary Polish and Hungarian) | 44,653 | 67,277 | 50.0 min, **33.9** | 28.7 min, **59.1** |
| `european_whisper_parakeet_v3` (230 h, YODAS-Granary Ukrainian, Liepa-3 Lithuanian) | 95,467 | 98,885 | 94.7 min, **18.2** | 39.4 min, **43.7** |
| `th_fa_qwen_asr_whisper` (196 h, Porjai Thai, Neyshekar Persian) | 88,886 | 89,807 | 87.8 min, **16.7** | 34.8 min, **42.2** |
| `ms_tl_whisper_qwen_asr` (48 h, FLEURS Malay and Filipino, YODAS2 Malay) | 5,727 | 11,354 | 12.8 min, **28.4** | 9.0 min, **40.3** |

Times are `time_taken_s`, which includes model start-up. Throughput (bold) is in source audio hours per GPU hour
(audio-h/GPU-h) on NVIDIA H100 80 GB GPUs: the cohort's audio hours divided by eight GPUs times `time_taken_s`. Both
executors wrote the same speech clips, and their language-ID rejections differed by at most 24 clips per cohort. Ray
Data's rate falls on cohorts of many recordings (18.2 and 16.7 on the Ukrainian-Lithuanian and Thai-Persian cohorts'
89,000 to 95,000 recordings), and on the Italian-Spanish-French cohort it fell after about 100,000 clips. Main's
metadata benchmark measured 20.8 (Ray Data) and 59.0 (Xenna) audio-h/GPU-h on 107.8 hours of LibriSpeech on the same
kind of node (2026-10-20, its whole-node rates divided by eight); on the 370-hour LibriSpeech cohort this YAML runs at
29.5 and 57.7.

## Use your own recordings

Use a UTF-8 JSONL manifest, one recording per line, with a unique `audio_item_id` and an absolute
`audio_filepath` visible to every audio worker:

```json
{"audio_item_id":"recording-001","audio_filepath":"/data/recording-001.wav"}
```

Extra provenance fields are preserved. No reference transcript is required, and none is used as a
segment label. Run section 3 with `DATA` set to your recordings directory (mounted at the **same absolute path**, so
manifest paths still resolve) and `manifest_path` pointing at your manifest, and pick `GROUP`, `ASR_FILE` and
`OUT_FILE` from the table in section 2. Then follow [Use your own audio](../asr_pipeline/README.md#use-your-own-audio)
in the ASR tutorial.

Each recording is decoded whole, whatever its length. A run that stops starts again in a new output directory. The
[sharded metadata example](#sharded-metadata-example) reads NeMo data configs of plain or tarred shards, skips
finished shards on a rerun, and writes an audit row instead of stopping for a recording that cannot be decoded or is
over 12 h. The [sharded ASR example](../asr_pipeline/README.md#sharded-asr-example) runs an ASR group on the
shard manifests it publishes, and the [sharded text example](../text_pipeline/README.md#sharded-text-example) runs
the text stage on that group's.

### Sharded metadata example

[pipeline_sharded.yaml](pipeline_sharded.yaml) runs the metadata stages of `pipeline.yaml` on
sharded data: it reads a NeMo `input_cfg` of plain or tarred manifests, treats each manifest as one shard, writes one
manifest per shard, and on a rerun skips the shards that are finished. List the shards in a YAML file. `_OP_0..63_CL_`
expands to a range, and a `nemo_tarred` entry pairs each manifest with its tar file:

```yaml
- input_cfg:
    - type: nemo
      corpus: corpus_a
      manifest_filepath: /data/corpus_a/shard__OP_0..63_CL_.jsonl
    - type: nemo_tarred
      corpus: corpus_b
      manifest_filepath: /data/corpus_b/manifest__OP_0..63_CL_.json
      tarred_audio_filepaths: /data/corpus_b/audio__OP_0..63_CL_.tar
```

The manifests are NeMo manifests: `audio_filepath` and `duration` per row, where a tarred shard's `audio_filepath`
names the file inside its tar. The `corpus` name must appear exactly once as a folder in each manifest path; the path
from that folder on names the shard's output (`corpus_a/shard_0`). Otherwise set `shard_key_prefix` on the entry.

With the environment and `MODELS` of sections 1 to 3, run the stage, then publish the shard manifests:

```bash
STAGES=../../tutorials/audio/granary_v2
python -u nemo_curator/config/run.py --config-path "$STAGES/metadata" --config-name pipeline_sharded \
  input_cfg_path=/data/input_cfg.yaml model_dir="$MODELS" output_dir=/output/sharded \
  2>&1 | tee /output/metadata_sharded.log
python -c "from nemo_curator.stages.audio.io import finalize_nemo_speech_output as f; print(f('/output/sharded'))"
```

The first command writes the Opus clips and one receipt per clip. The second checks that every shard is complete and
publishes each shard's manifest with its `.done` marker:

```text
/output/sharded/
├── corpus_a/
│   ├── shard_0.jsonl         # one row per speech clip; audio_filepath is relative to this folder
│   ├── shard_0.jsonl.done
│   ├── shard_0/audio/*.opus
│   └── ...
└── corpus_b/
    ├── manifest_0.jsonl
    ├── manifest_0.jsonl.done
    ├── manifest_0/audio/*.opus
    └── ...
```

To resume or extend a run, repeat both commands with the same `output_dir`. Shards with a `.done` marker are skipped
and their manifests stay as they are, so adding entries to the `input_cfg` processes only the new shards.

A recording that cannot be decoded, or is longer than the reader's `max_audio_duration_sec` (12 h), does not stop the
run. Its shard manifest gets one row with `read_error: true` (and `audio_too_long: true` for the length case), an
empty `audio_filepath` and no clip.

Limits of this example:

- Publishing is all or nothing. If any shard of the run is incomplete, the second command raises and publishes
  nothing; a run that stopped before publishing repeats its shards on the rerun and keeps the clips it already wrote.
- Only the ASR groups' `pipeline_sharded.yaml` files read the shard manifests (the
  [sharded ASR example](../asr_pipeline/README.md#sharded-asr-example)), and the
  [sharded text example](../text_pipeline/README.md#sharded-text-example) reads theirs; each `pipeline.yaml` reads a
  single JSONL manifest.
- The reader decodes one shard at a time and passes all of its rows on together, so the decoded audio of one shard
  must fit in a reader worker's memory: about 0.7 GB per hour of 48 kHz audio. Keep shards of long recordings small.
