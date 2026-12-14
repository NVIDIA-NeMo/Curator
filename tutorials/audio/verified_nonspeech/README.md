# Verified nonspeech from WebDataset audio

Use this recipe to create empty-transcript examples for ASR training. A selected clip is one continuous interval within one original recording. The output contains a transcription prompt and an empty supervision. Music, environmental sounds and silence can all qualify.

## Input and environment

Start at the repository root with uncompressed tar shards containing audio members readable by libsndfile. The individual audio files inside the tar can be compressed. The index records the tar header offset, end offset, member name, sample rate, frame count and channel count. Workers and training consumers need access to the same immutable shard URIs. Object storage requires a compatible fsspec backend and byte-range reads.

Use a dedicated Python 3.12 environment for the bundled model policy. The ASR and diarization adapters use the generation and frame-classification APIs in Transformers 5.27.0. The general Curator audio extras pin an earlier major version. Install GPU-enabled matching Torch and torchaudio builds for your system and use the source checkout on PYTHONPATH.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -m pip install 'transformers==5.27.0' 'silero-vad==6.3.0' 'ray[default,data]==2.57.0' \
    cosmos-xenna==0.2.0 hydra-core nvidia-ml-py librosa accelerate loguru pyarrow pandas \
    datasets fsspec scipy soundfile s3fs intervaltree sortedcontainers cytoolz lilcom \
    audioread pyloudnorm tabulate retrying
recipe=tutorials/audio/verified_nonspeech
python "$recipe/index_shards.py" /datasets/audio/*.tar --output sources.jsonl
python "$recipe/run.py" manifest_path="$PWD/sources.jsonl" output_path="$PWD/evidence.jsonl"
```

The default Xenna streaming configuration needs four GPUs and at least 12 CPU cores visible to Ray so that all stages can run concurrently. For Xenna batch execution, pass `execution_mode=batch`. For Ray Data, pass `backend=ray_data` `'~execution_mode'`. The recipe requires two distinct ASR model repositories and pins each Hub model to an immutable commit in the YAML. The first run needs access to the Hugging Face weights. The bundled Silero adapter obtains its model from the versioned Python package. Other providers used by this tutorial driver must accept an explicit Hub model ID and immutable revision. Providers with different weight-loading APIs can use the reusable stages in a separate configuration. When substituting an adapter, verify that it raises on invalid provider outputs and returns an empty segment list only after successful inference. The driver fingerprints the resolved stages, model adapters and inference package versions. Use a separate evidence output path per independently scheduled partition. To verify predetermined crops, add a field containing a list of half-open native frame pairs to each input row and pass its name with `requested_intervals_key`.

## Choosing recognizers

The default pair is Parakeet TDT 0.6B v3 and Canary 1B v2. Select either slot independently with Hydra. For example, to use Parakeet and Nemotron 3.5 Transcribe:

```bash
python "$recipe/run.py" manifest_path="$PWD/sources.jsonl" output_path="$PWD/evidence.jsonl" \
    asr@first_asr=parakeet asr@second_asr=nemotron_transcribe
```

The available presets are `parakeet`, `parakeet_v2` (a community Transformers conversion of the v2 checkpoint), `canary` and `nemotron_transcribe`. Each pins a Transformers checkpoint. Nemotron Transcribe loads the 30B model on one worker GPU. Size the GPU for its weights and inference batch. For Canary, set `+second_asr.adapter_kwargs.request_kwargs.source_language=de` when it occupies the second slot and the input language is German.

To add another recognizer, copy an ASR preset and specify its model repository, immutable revision and generation interface (`tdt`, `speech_seq2seq` or `multimodal_lm`). Optional `request_kwargs` and `decode_kwargs` pass processor-specific prompt and text-decoding options. Changing a preset changes the evidence fingerprint. Check a new pair against speech and nonspeech controls before using its output for training.

## Selection

Silero and Nemotron diarization locate speech independently on every original channel. The recipe proposes crops in the remaining gaps. It rechecks crops using overlapping windows, a shifted pass and windows aligned to the original recording. Identical physical windows on the same channel share one inference result across all their candidate crops and passes. Each window goes through both speech activity models and both recognizers. Words, activity or incomplete results disqualify a crop. Prompted recognizers must emit an end-of-sequence token after the prompt for every chunk. Transducers must advance through all valid encoder frames for each input. The exporter checks window coverage and conflicting evidence across duplicate recordings before counting hours.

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
