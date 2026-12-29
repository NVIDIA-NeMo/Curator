# Faster-Whisper ASR Adapter Tutorial

This tutorial reads a NeMo-style audio manifest, normalizes each file to a
16 kHz mono WAV, transcribes it with Faster-Whisper Large-v3, and writes the
results to JSONL. It composes `ManifestReader`, `ResampleAudioStage`, the generic
`ASRStage` configured with `FasterWhisperASR`, and `ManifestWriterStage`.

The defaults follow the eligible-sample inference contract in
[`nkoluguri/integration-test`](https://github.com/nithinraok/Curator/tree/1e2d639946f28dfd289a0a9456480385d4480c28)
(beam size 5, built-in VAD enabled, one forced language code per sample) with
one deliberate change: audio with more than `timestamps_min_duration_s` (30 s,
one Whisper window) of speech after VAD is decoded with timestamps, while the
reference disables them. Longer audio is decoded window by window, and without
timestamps Faster-Whisper jumps a fixed 30 s after each window, dropping words
that were not finished before the boundary. Shorter audio stays without
timestamps: in a single window they can finish a sentence cut off at the clip's
end with words that were never spoken.

## Requirements

- x86_64 Linux
- `ffmpeg`
- One CUDA GPU per ASR actor for the default configuration, or a supported CPU
  for the CPU override
- Audio files accessible from the machine running the pipeline

Install the audio stack from the Curator repository root:

```bash
# GPU (default tutorial configuration)
uv sync --extra audio_cuda13

# Or CPU only
uv sync --extra audio_cpu

source .venv/bin/activate
```

`audio_cuda13` includes CUDA 12 cuBLAS because the published CTranslate2 wheels
used by Faster-Whisper require it. The adapter loads these libraries for GPU
inference; the remaining GPU dependencies use CUDA 13.

`ResampleAudioStage` invokes `ffmpeg`, so input audio may use any format
supported by the installed build. It writes PCM 16-bit, 16 kHz, mono WAV files
under `resampled_audio_dir` before inference.

## Run the bundled smoke input

The bundled manifest contains two short OPUS files without language fields, so
the command supplies English as the default forced language:

```bash
python nemo_curator/config/run.py \
  --config-path ../../tutorials/audio/faster_whisper \
  --config-name pipeline \
  manifest_path=tests/fixtures/audio/tagging/sample_input.jsonl \
  output_path=/tmp/faster_whisper_output.jsonl \
  workspace_dir=/tmp/faster_whisper_workspace \
  default_language=en
```

The first run downloads the configured `large-v3` checkpoint into
Faster-Whisper's local cache. Set `model_revision=<revision>` to use the same
revision for node prefetch and worker model loading.

## Effective defaults

| Setting | Tutorial value |
|---|---:|
| Model | `large-v3` |
| ASR stage batch size | `128` |
| Maximum padded audio per adapter call | `2400` seconds |
| Maximum duration per stage segment | `2400` seconds |
| Local duration bucketing | Enabled |
| GPUs per ASR actor | `1` |
| GPU compute type | `float16` |
| CPU compute type | `int8` |
| Beam size | `5` |
| Faster-Whisper VAD | Enabled |
| Timestamp decoding | Audio with more than `30` seconds of speech after VAD (only text is written) |
| Prediction field | `asr_prediction` |
| Adapter extras field | `asr_extras` |

The stage batch size controls the candidate-row window supplied to one
`process_batch()` call. Inside that window, `ASRStage` always segments audio at
`max_inference_duration_s`, then plans one or more `transcribe_batch()` calls
whose padded-audio cost does not exceed `max_audio_sec_per_actor`. With
`local_bucketing=true`, segments are ordered by duration while those call
boundaries are optimized; output is restored to parent-row order afterward.

`FasterWhisperASR` still calls `WhisperModel.transcribe()` once per eligible
segment. This adapter is sequential per audio; it does not use
Faster-Whisper's `BatchedInferencePipeline`. The shared batching settings make
the stage contract explicit and bound each adapter call, but do not turn the
128-row candidate window into one native Faster-Whisper model batch.

## Select GPU or CPU execution

The default requests one GPU per actor. To use CPU inference, install
`audio_cpu` and set the GPU request to zero:

```bash
python nemo_curator/config/run.py \
  --config-path ../../tutorials/audio/faster_whisper \
  --config-name pipeline \
  manifest_path=/data/input.jsonl \
  output_path=/tmp/faster_whisper_cpu_output.jsonl \
  default_language=en \
  gpus_per_actor=0
```

GPU workers use `float16`; CPU workers use `int8` by default.

## Input and output

Each JSONL input row must contain `audio_filepath` and a supported
`source_lang`, unless `default_language` is configured:

```json
{"audio_filepath": "/data/sample.wav", "source_lang": "en"}
```

The configured allowlist contains Faster-Whisper Large-v3's 100 canonical
language codes. It also accepts the input aliases normalized by the adapter:
`fil` to `tl`, `jv` to `jw`, `iw` to `he`, `in` to `id`, `ji` to `yi`, and
`nb` to `no`. Missing or unsupported languages are filtered by `ASRStage`
before the adapter is called.

`ASRStage` writes transcription text to `asr_prediction`. For a single stage
segment, it writes the forced, normalized language code under
`asr_extras.language_code`; this value is the requested inference language,
not a detected language. For a segmented input, adapter extras are merged in
temporal order without changing that flat schema; every segment uses the same
forced language code.

The adapter intentionally discards Faster-Whisper's `TranscriptionInfo` and
does not emit detected-language confidence, duration metadata, segment
timestamps, or word timestamps. Set `extras_key=null` to omit the nested
language metadata as well.

Rows remain in the output when processing is skipped. The shared stage uses
`_skipme` and `additional_notes` to describe audio-loading, missing-language,
and unsupported-language cases.

## Select the executor

Ray Data is the default. To use Xenna streaming:

```bash
python nemo_curator/config/run.py \
  --config-path ../../tutorials/audio/faster_whisper \
  --config-name pipeline \
  manifest_path=/data/input.jsonl \
  output_path=/tmp/faster_whisper_output.jsonl \
  default_language=en \
  backend=xenna \
  execution_mode=streaming
```

Use `execution_mode=batch` for Xenna batch execution. `execution_mode` is
ignored by Ray Data.

## Scope

This is a functional manifest-to-transcript example. It does not perform native
multi-file Faster-Whisper batching, timestamp extraction, word alignment,
diarization, WER calculation, or hallucination recovery.
