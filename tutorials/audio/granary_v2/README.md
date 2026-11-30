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

Every stage in a stage YAML's `stages` list runs, in order; the YAMLs have no switch to turn a stage off. To skip a
stage, remove it from the list, after checking that no later stage reads the keys it writes.

Run commands from the repository root. Every stage YAML runs through `nemo_curator/config/run.py`; the text stage uses
a server started from its YAML's `inference_server` block, as the README shows. The
[stage benchmarks](../../../benchmarking/README.md#granary-stage-benchmarks) run the same YAMLs on larger cohorts.
