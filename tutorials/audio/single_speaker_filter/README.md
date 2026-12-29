# Single-Speaker Filtering with Streaming Sortformer

Filter an ASR manifest to keep only audio files containing exactly one speaker, using [Streaming Sortformer v2.1](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1) for diarization with NeMo Curator's adapter-backed `InferenceDiarizationStage`.

The pipeline checkpoints each completed stage. If a run is interrupted,
re-running with the same inputs, options, and `--output-dir` starts at the
first incomplete stage; work inside that interrupted stage is rerun.

## Prerequisites

- Python 3.11+
- NeMo Curator installed (see the [Installation Guide](https://docs.nvidia.com/nemo/curator/latest/admin/installation.html))
- NVIDIA GPU(s) with at least 8 GB VRAM (e.g., V100, A100, H100, or RTX 3090+)

## Input Format

NeMo-style JSONL manifest — one JSON object per line with at least `audio_filepath`:

```json
{"text": "the cat sat on a mat", "audio_filepath": "/data/file1.wav"}
{"text": "hello world", "audio_filepath": "/data/file2.wav", "duration": 3.2}
```

All fields are preserved in the output; extra fields (e.g. `duration`) pass through unchanged.

## Usage

```bash
python tutorials/audio/single_speaker_filter/run.py \
  --manifest /path/to/manifest.jsonl \
  --output-dir /path/to/output
```

### Resume After Failure

Simply re-run with the same `--output-dir`. Completed stages are skipped; an
interrupted stage runs again from its input checkpoint:

```bash
python tutorials/audio/single_speaker_filter/run.py \
  --manifest /path/to/manifest.jsonl \
  --output-dir /path/to/output
```

The tutorial binds checkpoints to the manifest contents and inference options.
If either changes—or after changing the tutorial or Curator code—use `--clean`;
the script rejects detected input/configuration mismatches instead of serving
stale results. Referenced audio bytes are not hashed, so also use `--clean`
after replacing an audio file without changing the manifest.

### Clean Run

```bash
python tutorials/audio/single_speaker_filter/run.py \
  --manifest /path/to/manifest.jsonl \
  --output-dir /path/to/output --clean
```

### All Options

| Argument | Default | Description |
|----------|---------|-------------|
| `--manifest` | *(required)* | Input JSONL manifest |
| `--output-dir` | `output` | Root for checkpoints and filtered manifest |
| `--model` | `nvidia/diar_streaming_sortformer_4spk-v2.1` | Hugging Face Sortformer model ID |
| `--clean` | off | Remove output directory before running |
| `--chunk-len` | `340` | Streaming chunk size (80ms frames) |
| `--chunk-right-context` | `40` | Right context frames |
| `--fifo-len` | `40` | FIFO queue size in frames |
| `--spkcache-update-period` | `300` | Speaker cache update period in frames |
| `--spkcache-len` | `188` | Speaker cache size in frames |

## Pipeline Stages

1. **ManifestReader** — Reads the JSONL manifest and emits one `AudioTask` per entry.
2. **InferenceDiarizationStage** — The task-facing stage loads and normalizes each whole recording, then calls `NeMoSortformerAdapter` on the GPU. It adds `diar_segments` and `num_speakers` to each task.
3. **SingleSpeakerFilterStage** — Counts unique speakers from `diar_segments`. Keeps only entries with exactly 1 speaker; multi-speaker or zero-speaker entries produce an empty task (no output rows).
4. **ManifestWriterStage** — Writes the surviving entries to the output JSONL manifest.

## Output

`<output-dir>/filtered_manifest.jsonl` — same JSONL format as input, with an added `num_speakers` field:

```json
{"text": "the cat sat on a mat", "audio_filepath": "/data/file1.wav", "num_speakers": 1}
```

`<output-dir>/checkpoints/` — completed stage boundaries for resume support.

The stage keeps Curator fields, errors, output assembly, and resume semantics
separate from the model implementation. The tutorial passes streaming model
settings through `adapter_kwargs`, while common executor controls use
`.with_(resources=Resources(gpus=1), batch_size=1)`. To scale across GPUs,
adjust `resources`, `batch_size`, or `num_workers` with `.with_()` rather than
placing worker controls in `adapter_kwargs`.

## Troubleshooting

| Issue | Solution |
|-------|----------|
| SIGSEGV / actor crash during model load | See [Known Issues](../README.md#known-issues) — set `OTEL_SDK_DISABLED=true` |

## Streaming Configuration

All frame values are in 80ms units. See the [callhome_diar tutorial](../callhome_diar/README.md) for latency trade-off configurations.

Each manifest row remains one whole-recording diarization item. Do not split a
recording into arbitrary chunks before Sortformer: speaker clustering and
speaker labels must remain coherent across the recording. Independent rows
may still be batched and reordered internally; outputs are scattered back to
their original row order.

## Model Limitations

- Maximum 4 speakers per recording
- Trained primarily on English speech
- Performance may degrade on noisy or very long recordings
