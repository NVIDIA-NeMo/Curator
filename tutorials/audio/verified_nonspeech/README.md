# Verified nonspeech from WebDataset audio

Use this recipe to create empty-transcript examples for ASR training. A selected clip is one continuous interval within one original recording. The output contains a transcription prompt and an empty supervision. Music, environmental sounds and silence can all qualify.

## Input and environment

Start at the repository root with uncompressed tar shards containing audio members readable by libsndfile. The individual audio files inside the tar can be compressed. The index records the tar header offset, end offset, member name, sample rate, frame count and channel count. Workers and training consumers need access to the same immutable shard URIs. Object storage requires a compatible fsspec backend and byte-range reads.

Use Python 3.12 and a dedicated environment on each worker. The default recognizers use vLLM's native transcription implementations. The diarization model uses Transformers. The following installs the tested Linux x86-64 vLLM wheel and the recipe dependencies:

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
build=562b8b37a009ec6062cb0de38ff5856af980c5cd  # pragma: allowlist secret (public vLLM commit)
wheel=vllm-0.35.0rc1.dev937%2Bg562b8b37a-cp311-abi3-manylinux_2_28_x86_64.whl
python -m pip install "https://wheels.vllm.ai/$build/$wheel" 'transformers==5.27.0' \
    'silero-vad==6.3.0' 'ray[default,data]==2.57.0' cosmos-xenna==0.2.0 hydra-core \
    nvidia-ml-py librosa loguru pyarrow pandas datasets fsspec scipy soundfile s3fs \
    intervaltree sortedcontainers cytoolz lilcom audioread pyloudnorm tabulate retrying
recipe=tutorials/audio/verified_nonspeech
python "$recipe/index_shards.py" /datasets/audio/*.tar --output sources.jsonl
python "$recipe/run.py" manifest_path="$PWD/sources.jsonl" output_path="$PWD/evidence.jsonl"
```

The default Xenna streaming configuration needs four GPUs and at least 12 CPU cores visible to Ray so that all stages can run concurrently. For Xenna batch execution, pass `execution_mode=batch`. For Ray Data, pass `backend=ray_data` `'~execution_mode'`. The recipe requires two distinct ASR model repositories and pins each Hub model to an immutable commit in the YAML. The first run needs access to the Hugging Face weights. The bundled Silero adapter obtains its model from the versioned Python package. Other providers used by this tutorial driver must accept an explicit Hub model ID and immutable revision. Providers with different weight-loading APIs can use the reusable stages in a separate configuration. When substituting an adapter, verify that it raises on invalid provider outputs and returns an empty segment list only after successful inference. The driver fingerprints the resolved stages, model adapters and inference package versions. Use a separate evidence output path per independently scheduled partition. To verify predetermined crops, add a field containing a list of half-open native frame pairs to each input row and pass its name with `requested_intervals_key`.

## Sparse requested intervals

Run indexing, dependency installation and checkpoint downloads on CPU before requesting GPUs. The CPU planner accepts JSONL rows containing an indexed `audio_member` and, for example, `"requests": [[8000, 24000]]`. Each half-open pair is in native recording frames. Finish writing the input manifests before planning. Run this download once per shared cache with the resolved model presets, or populate each node-local cache from that copy before the allocation:

```bash
python - <<'PY'
from pathlib import Path
from hydra import compose, initialize_config_dir
from huggingface_hub import snapshot_download

with initialize_config_dir(config_dir=str(Path("tutorials/audio/verified_nonspeech").resolve()), version_base=None):
    cfg = compose(config_name="pipeline")
for model in (cfg.first_asr, cfg.second_asr):
    snapshot_download(model.model_id, revision=model.adapter_kwargs.revision,
                      ignore_patterns=list(model.adapter_kwargs.get("exclude_files", [])))
diar = cfg.stages[3].adapter_kwargs
snapshot_download(diar.model_id, revision=diar.revision)
PY
python "$recipe/prepare_partitions.py" proposals/*.jsonl --requested-intervals-key requests \
    --partitions 16 --output "$PWD/ready"
```

The planner streams the metadata, skips empty request lists and assigns each recording to the lightest partition by full recording duration × channel count. Both channel detectors read the whole recording. The planner preserves each row and its original intervals. It publishes a new directory after all inputs close successfully. Pass the entire ready directory to one finite pipeline so each worker can reuse its models across files. The reader uses one file per partition. When the ready directory contains no parts, skip the GPU submission. For intermittent proposals, accumulate another finite directory on CPU before requesting another allocation.

```bash
# Slurm example, from the repository root with the prepared worker environment active.
if compgen -G "$PWD/ready/part-*.jsonl" >/dev/null; then
    sbatch --nodes=1 --gpus-per-node=4 --cpus-per-task=16 --time=02:00:00 \
        --wrap='exec python tutorials/audio/verified_nonspeech/run.py manifest_path="$PWD/ready" requested_intervals_key=requests output_path="$PWD/sparse-evidence.jsonl" execution_mode=batch'
fi
```

Use a distinct evidence destination for each independently scheduled run. The driver probes a temporary sibling through the output filesystem before starting Ray. It writes to a run-specific staging file and publishes the final name only after verification and client shutdown succeed. A failed attempt can be retried with the same inputs and destination. Export from successfully completed runs using explicit final paths. The probe tests current write access. An actual quota or full-disk error during processing still fails the run. On an externally managed cluster, the allocation owner controls resource release.

## Compare dense and sparse workloads

Prepare the dense manifest directory with the same planner and source index, omitting `--requested-intervals-key`. Use identical recordings, model revisions, cache state, hardware and duration settings for both workloads. Run the four combinations of dense/sparse × Xenna streaming/batch on separate finite allocations. Keep dense evidence separate from requested-interval evidence. Use the same export bin settings for every run. Record allocation start, end and GPU count, including model startup and teardown.

```bash
# Example for one sparse/streaming cell. Use different paths for each cell.
# Start this sampler on every allocated node, scoped to the allocated GPUs.
export RAY_DEDUP_LOGS=0 NEMO_CURATOR_LOG_BATCH_STATS=1
nvidia-smi --query-gpu=uuid,utilization.gpu --format=csv,noheader,nounits -l 1 > "gpu-$(hostname).csv" &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true' EXIT
set -o pipefail
python "$recipe/run.py" manifest_path="$PWD/ready" requested_intervals_key=requests \
    execution_mode=streaming output_path="$PWD/sparse-stream.jsonl" 2>&1 | tee stages.log

# After the GPU job exits, export on CPU.
python "$recipe/export.py" sparse-stream.jsonl --output sparse-stream-release --bins 1
```

For the dense cells omit `requested_intervals_key`. For the batch cells set `execution_mode=batch`. Return the allocation as soon as `run.py` exits and perform the export on CPU. On a multi-node job capture each worker log once or collect the single Ray-forwarded driver log, and sample only GPU UUIDs assigned to that job. Stop sampling at allocation end. For a one-node allocation lasting 600 seconds with four GPUs, summarize the recorded samples with:

```bash
python "$recipe/summarize_profile.py" --log stages.log --gpu-csv gpu-*.csv \
    --report sparse-stream-release/report.json --allocated-gpu-hours 0.6666667
```

The summary reports per-stage worker idle seconds between calls, processing seconds and mean items per observed batch. Compare observed ASR batch sizes with the configured stage caps. Duration budgets can split a stage batch again inside the adapter. Processing time for `webdataset_audio_reference` includes range reads and audio decoding. GPU idle fraction is the proportion of valid samples with exactly zero utilization for each UUID. Accepted hours per allocated GPU-hour is exported hours divided by the sum of allocated GPUs × elapsed allocation hours. Use a consistent sampling interval and flag missing samples or worker logs.

If the ASR workers are waiting while reference decoding is busy, compare another run with more decoder CPU workers before increasing the ASR limits. Use bounded input partitions and cap the number staged ahead to what fits in host memory or node-local storage. Compare one versus two ready partitions ahead when staging shard data. If ASR receives full batches and GPU utilization is sustained, vary the ASR batch and padded-audio caps together. Retain native bounds, all channel checks, both ASR vetoes and policy IDs for every comparison.

## Choosing recognizers

Each ASR slot selects a checkpoint, backend and pinned runtime versions from the `asr/` Hydra config group. The default is the original verification pair, `fourier` and `cohere`, using native vLLM GPU inference. To use a different pair in the same environment:

```bash
python "$recipe/run.py" manifest_path="$PWD/sources.jsonl" output_path="$PWD/evidence.jsonl" \
    asr@first_asr=canary asr@second_asr=nemotron_transcribe
```

| Backend | Presets | How it runs |
| --- | --- | --- |
| vLLM | `canary`, `nemotron_transcribe`, `cohere`, `cohere_nano`, `fourier`, `musci`, `oruk` | A persistent local engine batches 16 kHz waveforms using the registered architecture's transcription prompts and output parser. The 30B Nemotron preset uses one 80 GB GPU. |
| vLLM with checkpoint plugin | `sov` | Install the checkpoint's pinned `vllm_plugin/` into a worker environment with vLLM 0.32.0. Set `VLLM_USE_FLASHINFER_SAMPLER=0` in this environment when FlashInfer JIT is unavailable. |
| Compiled ensemble | `ishiki` | PyTorch compiles repeated audio and text layers on GPU. The adapter checks completion inside each decoder selected by the ensemble. Use an isolated worker with Transformers 5.24.0. |
| Fast GPU ASR | `parakeet`, `parakeet_v2` | Export the official NVIDIA v3 or v2 NeMo checkpoint to TensorRT on the worker GPU. Workers reuse a cached engine with the same checkpoint, GPU type, build profile and runtime. |
| Compiled Conformer CTC | `granite_ctc` | Run the Open ASR encoder strategy with compiled Conformer layers, BF16 and bucketed feature lengths. True input lengths mask the padded frames. |

Each ASR worker loads its engine at startup and reuses it across windows and batches. Each additional worker or independently launched pipeline pays its own startup cost. Feed multiple shards to a long-running pipeline to amortize that cost.

For Nemotron Transcribe, the Curator stage batch size follows the vLLM `max_num_seqs` setting. The stage also limits each call to the longest window duration times the number of windows. The preset admits 128 windows of up to 30 seconds. To limit it to 64 in the first ASR slot, use `asr@first_asr=nemotron_transcribe first_asr.adapter_kwargs.engine_kwargs.max_num_seqs=64 first_asr.max_audio_sec_per_actor=1920`. Measure steady-state throughput on your GPU and window distribution.

For a preset that needs its own packages, provision a complete Curator worker environment on every node. Set the slot's Ray `runtime_env.py_executable` to its Python interpreter. Use the same Ray version as the driver. For example:

```bash
python "$recipe/run.py" manifest_path="$PWD/sources.jsonl" output_path="$PWD/evidence.jsonl" \
    asr@first_asr=parakeet_v2 'first_asr_runtime_env={py_executable:/opt/curator-fastgpu/bin/python}'
```

The TensorRT worker uses `fast-gpu-asr==0.2.0`, CPU PyTorch 2.14.1 and CPU torchaudio 2.11.0. Use the PyTorch CPU wheel index for those last two packages. Set `XDG_CACHE_HOME` to a writable cache with space for engine building. The compiled CTC worker uses PyTorch 2.8.0, matching torchaudio, Transformers 4.57.6 and the remote-code implementation from the pinned checkpoint. The default vLLM environment can run both default ASR slots directly.

The runtime version configured in a preset is checked inside the worker. To adapt a preset, configure the adapter class, model ID, immutable revision and its inference parameters. For example, `+first_asr.adapter_kwargs.language=de` sets the transcription language on a vLLM Canary first slot. Check a new pair against speech and nonspeech controls before using its output for training.

## Selection

Silero and Nemotron diarization locate speech independently on every original channel. The recipe proposes crops in the remaining gaps. It rechecks crops using overlapping windows, a shifted pass and windows aligned to the original recording. Identical physical windows on the same channel share one inference result across all their candidate crops and passes. Each window goes through both speech activity models and both recognizers. Words, activity or incomplete results disqualify a crop. vLLM generations that hit their token limit disqualify the crop. The TensorRT and CTC engines decode complete, duration-bounded inputs. The exporter checks window coverage and conflicting evidence across duplicate recordings before counting hours.

```bash
python "$recipe/export.py" evidence*.jsonl --output verified-release \
    --min-seconds 0.5 --max-seconds 3600 --bins 64 --target-hours 10000
```

For overlapping, otherwise eligible cuts from duplicate recordings, the exporter keeps the earliest start and breaks ties by earliest end. This deterministic choice can reduce balanced yield when the discarded alternative fills a scarce duration bin.

The exporter selects equal **clip counts** in logarithmic duration bins. Longer bins therefore contribute more hours. Choose an upper bound supported by the native recordings and use the same duration bounds for generation and export. For a small smoke sample, use one bin and omit the hours target. If a requested target cannot be reached with the available balanced data, the command reports the eligible counts and leaves the output unpublished.

## Output and validation

- `cuts.jsonl` contains Lhotse MonoCuts with byte-range audio pointers, native crop bounds, channel 0 for training, a transcription prompt and empty supervision text. Every source channel participates in verification.
- `cuts.jsonl.idx` contains little-endian 64-bit byte offsets and a final EOF offset.
- `report.json` records hours, eligible counts and selected hours by bin, exclusions, the policy fingerprint and the manifest digest.

Read the cuts in a training environment with Lhotse `shar_ptr` support (commit `516c59b3953132361fbd17c5976f07fa147381b4`). Verify that a sample from each duration bin decodes through the training reader and matches the original crop. Include known speech clips as rejection controls and listen to a stratified sample of accepted clips. Model agreement alone cannot establish a human false-accept rate.
