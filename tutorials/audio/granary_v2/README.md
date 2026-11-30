# Granary v2 audio tutorials

Granary v2 runs English and European recordings to enriched transcripts with three stage YAMLs, in order:

| Stage | YAML | Result |
| --- | --- | --- |
| Metadata | [metadata/pipeline.yaml](metadata/README.md) | Opus speech clips with speaker, sound-event and language metadata (`metadata.jsonl`) |
| ASR | `asr_pipeline/<group>/pipeline.yaml`, one per [ASR group](asr_pipeline/README.md) | The group's languages, transcribed by a primary and a recovery model, the better transcript selected and cleaned |
| Text | [text_pipeline/pipeline.yaml](text_pipeline/README.md) | Punctuation, language check, normalization, captions, code switching, speech QA, ITN and disfluency removal |

[asr_pipeline/README.md](asr_pipeline/README.md) has the environment, sample data, commands, outputs and observed
throughput. Each stage folder's `common.yaml` holds the stages and settings its YAMLs run. Each ASR group's folder
holds its `pipeline.yaml` and a README that lists its languages, what each model gets (prompt, language name or code)
and its stages in order; the two Qwen3-Omni groups keep their prompts in their own `prompts/`.
[asr_pipeline/prompts/regex.yaml](asr_pipeline/prompts/regex.yaml) holds the ASR text-cleanup rules and
[text_pipeline/prompts/](text_pipeline/prompts) the text prompts. The 22 Indic languages run in
[Granary v3 Indic](../granary_v3_indic/README.md).

Run commands from the repository root. Every stage YAML runs as its own job through `nemo_curator/config/run.py`; the
text stage uses a server started from its YAML's `inference_server` block, as the README shows. The
[stage benchmarks](../../../benchmarking/README.md#granary-stage-benchmarks) run the same YAMLs on larger cohorts.

## Sharded metadata example

[metadata/pipeline_sharded.yaml](metadata/pipeline_sharded.yaml) runs the metadata stages of `pipeline.yaml` on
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

With the environment and `MODELS` of [asr_pipeline/README.md](asr_pipeline/README.md), run the stage, then publish the
shard manifests:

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
- Only the English ASR group reads the shard manifests (next section), and the sharded text example reads that
  group's; the other ASR YAMLs read a single JSONL manifest.
- The reader decodes one shard at a time and passes all of its rows on together, so the decoded audio of one shard
  must fit in a reader worker's memory: about 0.7 GB per hour of 48 kHz audio. Keep shards of long recordings small.

## Sharded ASR example

[asr_pipeline/en_qwen_omni_qwen_asr/pipeline_sharded.yaml](asr_pipeline/en_qwen_omni_qwen_asr/pipeline_sharded.yaml)
runs the English ASR stages of that group's `pipeline.yaml` on the shard manifests the sharded metadata example
publishes. It treats each manifest as one shard, writes one manifest per shard, and on a rerun skips the shards that
are finished. List the published manifests in a second `input_cfg`, every entry `type: nemo` with the same `corpus`
names:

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

## Sharded text example

[text_pipeline/pipeline_sharded.yaml](text_pipeline/pipeline_sharded.yaml) runs the eight text operations of
`text_pipeline/pipeline.yaml` on the shard manifests the sharded ASR example publishes. It treats each manifest as one
shard, writes one manifest per shard, and on a rerun skips the shards that are finished. List the published manifests
in a third `input_cfg`, with the same `corpus` names:

```yaml
- input_cfg:
    - type: nemo
      corpus: corpus_a
      manifest_filepath: /output/sharded_asr/corpus_a/shard__OP_0..63_CL_.jsonl
    - type: nemo
      corpus: corpus_b
      manifest_filepath: /output/sharded_asr/corpus_b/manifest__OP_0..63_CL_.jsonl
```

Start the text server as [asr_pipeline/README.md](asr_pipeline/README.md) section 3 does. In that section's second
terminal, in place of its text command, run the stage into a new `output_dir` and publish the shard manifests:

```bash
STAGES=../../tutorials/audio/granary_v2
python -u nemo_curator/config/run.py --config-path "$STAGES/text_pipeline" --config-name pipeline_sharded \
  input_cfg_path=/data/text_input_cfg.yaml model_dir="$MODELS" output_dir=/output/sharded_text \
  endpoint="$(cat /tmp/endpoint)" 2>&1 | tee /output/text_sharded.log
python -c "from nemo_curator.stages.audio.io import finalize_nemo_speech_output as f; print(f('/output/sharded_text'))"
```

The first command sends the text requests and writes one receipt per row. The second checks that every shard is
complete and publishes each shard's manifest with its `.done` marker:

```text
/output/sharded_text/
├── corpus_a/
│   ├── shard_0.jsonl         # one row per row of /output/sharded_asr/corpus_a/shard_0.jsonl
│   ├── shard_0.jsonl.done
│   └── ...
└── corpus_b/
    ├── manifest_0.jsonl
    ├── manifest_0.jsonl.done
    └── ...
```

Each row keeps the ASR columns and adds the columns `pipeline.yaml` writes: `pnc_text`, `llm_language_prediction`,
`tn_raw`, `captioning_text`, `code_switched_text`, `speech_qa_text`, `itn_raw` and `itn_clean`. The clips are not
copied, and `audio_filepath` stays the clip's absolute path. The shard reader decodes each clip although the text
operations use no audio, so the clips must be reachable from this job.

A row whose `_skipme` is set (a clip the ASR example did not transcribe, or flagged) gets no text request. It is
written with `read_error: true`, an empty `audio_filepath` and empty text columns; `_skipme` and the row's other
columns keep their values. The rows keep the ASR shard manifest's order, so its clip path is on the same row there.

To resume or extend a run, repeat both commands with the same `output_dir`, as for the metadata example. A rerun of
finished shards sends no text request.

Limits of this example:

- Publishing is all or nothing, as for the metadata example. A text request that still fails after its retries stops
  the run before anything is published, and the rerun repeats every shard of that run.
- `text_pipeline/pipeline.yaml` is not a substitute on this data: given the ASR `output_dir` as `manifest_path`, it
  also reads that run's receipt files as rows.
