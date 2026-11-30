# Granary v2 metadata stage

[pipeline.yaml](pipeline.yaml) is the metadata stage of the Granary v2 English and European pipelines. It
writes one Opus file per speech segment and `metadata.jsonl`, the input of each ASR group; see
[asr_pipeline/README.md](../asr_pipeline/README.md) for the commands that run it. It takes its stage settings from
[common.yaml](common.yaml), runs Silero VAD and SED on torch, and selects languages with SpeechBrain and
Whisper only (no Indic Transcribe).
[pipeline_sharded.yaml](pipeline_sharded.yaml) runs the same stages on sharded input and writes one manifest per shard;
see the [sharded metadata example](../README.md#sharded-metadata-example).

## Prepare the models

These steps prepare the `model_dir` that the metadata stages of both Granary trees read. The English and
European pipelines need `sortformer.nemo`, `sed.pth`, `speechbrain/` and `whisper.pt`; the
[Indic pipeline](../../granary_v3_indic/README.md) also needs `indic_transcribe/` and the two TensorRT engines. Use
Linux x86_64 with Docker Buildx and the NVIDIA Container Toolkit.

### Build the image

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

Keep `/models` unchanged between runs. Subsequent run
containers can mount that directory read-only; all worker caches go under
`output_dir`. Do not enable Hugging Face offline mode until the public-model
and sample-download steps have completed.

## Observed throughput

The 2026-12-09 stage benchmarks ran this YAML on each English and European ASR group's cohort, on one node with eight
NVIDIA H100 80 GB GPUs per run, in the `curator-granary-full` image. Each run used the group's metadata command from
[benchmarking/README.md](../../../../benchmarking/README.md#granary-stage-benchmarks), as written on Ray Data and with
`--executor=xenna` added on Xenna; that README lists each group's `<cohort>`:

```bash
python benchmarking/scripts/audio_granary_metadata_benchmark.py \
  --yaml-config=tutorials/audio/granary_v2/metadata/pipeline.yaml \
  --benchmark-results-path=/results/<group>_metadata --model-dir=/models \
  --input-manifest=/datasets/<cohort>/manifest.jsonl
```

| ASR group (cohort) | Recordings | Speech clips | Ray Data | Xenna |
| --- | ---: | ---: | ---: | ---: |
| `en_qwen_omni_qwen_asr` (370 h, LibriSpeech `train.other.500`) | 90,579 | 126,139 | 94.8 min, **29.3** | 44.3 min, **62.6** |
| `european_qwen_omni_qwen_asr` (600 h, MLS Italian, Spanish and French) | 132,486 | 162,077 | 211.9 min, **21.2** | 59.6 min, **75.5** |
| `european_parakeet_v3_whisper` (226 h, MLS Polish, YODAS-Granary Polish and Hungarian) | 44,653 | 67,277 | 50.3 min, **33.7** | 26.6 min, **63.8** |
| `european_whisper_parakeet_v3` (230 h, YODAS-Granary Ukrainian, Liepa-3 Lithuanian) | 95,467 | 98,885 | 94.8 min, **18.2** | 37.9 min, **45.6** |
| `th_fa_qwen_asr_whisper` (196 h, Porjai Thai, Neyshekar Persian) | 88,886 | 89,807 | 88.4 min, **16.6** | 33.4 min, **44.0** |
| `ms_tl_whisper_qwen_asr` (48 h, FLEURS Malay and Filipino, YODAS2 Malay) | 5,727 | 11,354 | 12.1 min, **30.0** | 8.3 min, **43.4** |

Times are `time_taken_s`, which includes model start-up. Throughput is in source audio hours per GPU hour: the cohort's
audio hours divided by eight GPUs times `time_taken_s`. Both executors wrote the same speech clips, and their
language-ID rejections differed by at most 20 clips per cohort. Ray Data's rate falls on cohorts of many recordings
(18.2 and 16.6 on the Ukrainian-Lithuanian and Thai-Persian cohorts' 89,000 to 95,000 recordings), and on the
Italian-Spanish-French cohort it fell after about 100,000 clips. Main's metadata benchmark measured 20.8 (Ray Data) and
59.0 (Xenna) audio hours per GPU hour on 107.8 hours of LibriSpeech on the same kind of node (2026-10-20, its
whole-node rates divided by eight); on the 370-hour LibriSpeech cohort this YAML runs at 29.3 and 62.6.
