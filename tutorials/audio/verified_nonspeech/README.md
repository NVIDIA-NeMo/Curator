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
