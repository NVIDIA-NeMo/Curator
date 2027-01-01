# 14 languages: Qwen3-Omni → Qwen3-ASR

[pipeline.yaml](pipeline.yaml) is the ASR stage for 14 languages. It reads the metadata stage's `metadata.jsonl`, keeps
the clips whose selected `source_lang` is one of them, transcribes them with Qwen3-Omni and recovers them with
Qwen3-ASR, and writes `european_qwen_omni_asr.jsonl`, which
[../../text_pipeline/pipeline.yaml](../../text_pipeline/pipeline.yaml) enriches. [../README.md](../README.md) has the
commands that run this stage, after the [metadata stage](../../metadata/README.md) and before the
[text stage](../../text_pipeline/README.md).

[pipeline_sharded.yaml](pipeline_sharded.yaml) runs stages 3 to 10 between a shard reader and a per-shard writer; see
the [sharded ASR example](../README.md#sharded-asr-example).

## Languages and what each model gets

| Languages | Qwen3-Omni (primary) | Qwen3-ASR (recovery) |
| --- | --- | --- |
| German (`de`), Spanish (`es`), French (`fr`), Italian (`it`), Portuguese (`pt`), Russian (`ru`), Dutch (`nl`), Chinese (`zh`), Japanese (`ja`), Korean (`ko`), Arabic (`ar`), Indonesian (`id`), Vietnamese (`vi`), Turkish (`tr`) | [prompts/omni_asr.yaml](prompts/omni_asr.yaml), with `{language}` replaced by the language name: "Transcribe the German audio into text exactly as the speaker says it. Write numbers as spoken words." | The language name, e.g. `German`; no prompt |

[prompts/omni_reference_improvement.yaml](prompts/omni_reference_improvement.yaml) is not used by `pipeline.yaml`: it is
the prompt these languages get when Qwen3-Omni revises existing human transcripts; see
[Clips with human transcripts](../README.md#clips-with-human-transcripts).

## Stages

1. `ManifestReader` reads the metadata stage's `metadata.jsonl` from `output_dir`.
2. `PreserveByValueConditionsStage` keeps the clips whose `source_lang` is one of the 14 languages; the others stay only
   in `metadata.jsonl`.
3. `ResampleClip` decodes each Opus clip once and keeps its 16-bit samples in the task for both ASR models.
4. `QwenOmni_primary` (Qwen3-Omni-30B-A3B-Instruct, two GPUs) sends each whole clip with its prompt and writes
   `primary_model_prediction`; a transcript that reaches the 256-token cap (`max_output_tokens`) is discarded and
   flagged `Hallucination:output_truncated`.
5. `WhisperHallucination_primary` flags a transcript with looping repeated words, an over-long word, a known
   hallucination phrase ([phrases.txt](../../../whisper_hallucination/phrases.txt)) or more than 40 characters per
   second.
6. `QwenASR_recovery` (Qwen3-ASR-0.6B) transcribes every clip into `fallback_model_prediction`, then releases the clip's
   samples.
7. `WhisperHallucination_asr` checks the recovery transcript the same way; a clean one clears the primary's
   hallucination flag (note `recovered:asr`).
8. `SelectBestPredictionStage` writes `best_prediction`: the primary, or the recovery when it cleared the primary's flag
   or the primary is empty. A clip still flagged keeps the primary, unflagged, when the two transcripts agree to 80% or
   more (`min_agreement_pct`; see **Selection** in [../README.md](../README.md#what-each-stage-does)).
9. `RegexSubstitutionStage` applies the `default` rule set of [../prompts/regex.yaml](../prompts/regex.yaml) to
   `best_prediction`, into `cleaned_text`.
10. `AbbreviationConcatStage` joins spaced single-letter abbreviations, from `cleaned_text` into `abbreviated_text`.
11. `ManifestWriterStage` writes `european_qwen_omni_asr.jsonl` in `output_dir`; it refuses to overwrite an existing
    file.
