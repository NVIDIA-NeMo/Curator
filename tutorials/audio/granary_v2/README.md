# Granary v2 audio tutorials

These pipelines split recordings into speech clips with speaker, sound-event and language metadata; transcribe each
clip with a language-dependent *primary* and *recovery* model and flag transcripts that look hallucinated; then derive
punctuated, normalized, inverse-normalized and disfluency-free text, code-switched text, captions and question-answer
pairs. The 22 Indic languages have their own pipelines in [Granary v3 Indic](../granary_v3_indic/README.md).

Each language group is one ASR group. A group runs three stage YAMLs in order, each as its own job with Curator's
shared runner (`nemo_curator/config/run.py`), in one output directory. Each tutorial documents its environment, sample
data, commands, output fields and observed throughput:

| Step | Tutorial | Result |
| --- | --- | --- |
| Prepare recordings | [Metadata](metadata/README.md) | Opus speech clips with speaker, sound-event and language metadata (`metadata.jsonl`); every group runs the same YAML |
| Transcribe a group's clips | [ASR](asr_pipeline/README.md), one YAML per ASR group | The group's languages, transcribed by a primary and a recovery model, the better transcript selected and cleaned (`<stem>_asr.jsonl`) |
| Process transcripts | [Text](text_pipeline/README.md) | Punctuation, language check, normalization, captions, code switching, speech QA, ITN and disfluency removal (`<stem>.jsonl`) |

Follow the tutorials in order: each reads the manifest the one before it wrote. The metadata tutorial builds the image
and prepares the models all three use, and downloads a group's sample clips; choose the
[ASR group](asr_pipeline/README.md) that matches your languages. Each stage folder's `common.yaml` holds the stages
and settings its YAMLs run. Each ASR group's folder holds its `pipeline.yaml` and a README that lists its languages,
what each model gets (prompt, language name or code) and its stages in order; the two Qwen3-Omni groups keep their
prompts in their own `prompts/`. [asr_pipeline/prompts/regex.yaml](asr_pipeline/prompts/regex.yaml) holds the ASR
text-cleanup rules and [text_pipeline/prompts/](text_pipeline/prompts) the text prompts.

Not yet covered (follow-ups): translation, contextual-ASR distractors chosen by sound similarity, and modes for
corpora that already carry human transcripts (these pipelines start from whole recordings; only the ASR stage has
[a YAML for such clips](asr_pipeline/README.md#clips-with-human-transcripts)). The `high_quality` flag, the
contextual-ASR context and `preference_instructions` are optional stages of the
[text tutorial](text_pipeline/README.md), off by default.

Run commands from the repository root. Every stage YAML runs as its own job through `nemo_curator/config/run.py`; the
text stage uses a server started from its YAML's `inference_server` block, as its tutorial shows. Every stage in a
stage YAML's `stages` list runs, in order; the YAMLs have no switch to turn a stage off. To skip a stage, remove it
from the list, after checking that no later stage reads the keys it writes.

The [stage benchmarks](../../../benchmarking/README.md#granary-stage-benchmarks) run the same YAMLs on larger cohorts.

## Observed throughput

The 2026-12-19 stage benchmarks ran each group's metadata, ASR and text YAMLs one after another on the group's cohort,
on one node with eight NVIDIA H100 80 GB GPUs per run, in the `curator-granary-full` image. Each tutorial's throughput
section gives its command, clocks and rates per GPU hour: [metadata](metadata/README.md#observed-throughput),
[ASR](asr_pipeline/README.md#observed-throughput) and [text](text_pipeline/README.md#observed-throughput). Each
stage's throughput, Ray Data / Xenna, in audio hours per GPU hour (audio-h/GPU-h) on NVIDIA H100 80 GB GPUs:

| ASR group (cohort) | Metadata | ASR | Text |
| --- | ---: | ---: | ---: |
| `en_qwen_omni_qwen_asr` (370 h, LibriSpeech `train.other.500`) | 29.5 / 57.7 | 38.9 / 52.8 | 12.3 / 11.7 |
| `european_qwen_omni_qwen_asr` (600 h, MLS Italian, Spanish and French) | 21.4 / 71.0 | 38.4 / 57.2 | 16.3 / 15.3 |
| `european_parakeet_v3_whisper` (226 h, MLS Polish, YODAS-Granary Polish and Hungarian) | 33.9 / 59.1 | 24.2 / 25.8 | 14.5 / 12.6 |
| `european_whisper_parakeet_v3` (230 h, YODAS-Granary Ukrainian, Liepa-3 Lithuanian) | 18.2 / 43.7 | 17.3 / 20.5 | 9.9 / 9.0 |
| `th_fa_qwen_asr_whisper` (196 h, Porjai Thai, Neyshekar Persian) | 16.7 / 42.2 | 13.3 / 13.6 | 8.4 / 9.4 |
| `ms_tl_whisper_qwen_asr` (48 h, FLEURS Malay and Filipino, YODAS2 Malay) | 28.4 / 40.3 | 19.0 / 19.1 | 7.7 / 6.6 |

Each rate is the stage's input audio hours divided by eight GPUs times its `time_taken_s`; the text rate excludes the
text server's start-up. Where a group has a text cap, the text stage ran on that sample of the ASR output.

Each ASR group's sample clips passed the tutorials' download, run and check steps as written, one job per stage, on
the same kind of node (2026-12-19). CPU tests build every stage YAML and check that each reads the manifest the
previous one writes. Multi-node scaling and transcript quality remain unverified.
