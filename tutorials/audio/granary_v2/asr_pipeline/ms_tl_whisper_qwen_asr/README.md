# Malay and Filipino: Whisper → Qwen3-ASR

[pipeline.yaml](pipeline.yaml) is the ASR stage for Malay and Filipino. It reads the metadata stage's `metadata.jsonl`,
keeps the clips whose selected `source_lang` is one of them, transcribes them with Whisper large-v3 and recovers them
with Qwen3-ASR-1.7B, and writes `whisper_qwen_asr_asr.jsonl`, which
[../../text_pipeline/pipeline.yaml](../../text_pipeline/pipeline.yaml) enriches. [../README.md](../README.md) has the
environment, the models and the commands that run the metadata, ASR and text stages in order.

## Languages and what each model gets

| Languages | Whisper (primary) | Qwen3-ASR (recovery) |
| --- | --- | --- |
| Malay (`ms`), Filipino (`tl`) | The language code, e.g. `ms`; no prompt | The language name, e.g. `Malay`; no prompt |

Filipino keeps the language ID's code, Tagalog (`tl`); its language name is `Filipino`. This group's recovery model is
Qwen3-ASR-1.7B, set by `recovery_model_id` in [pipeline.yaml](pipeline.yaml); the other groups use the 0.6B model of
[../common.yaml](../common.yaml).

## Stages

Every stage in the YAML's `stages` list runs, in this order; the YAML has no switch to turn a stage off. To skip a
stage, remove it from the list, after checking that no later stage reads the keys it writes.

1. `ManifestReader` reads the metadata stage's `metadata.jsonl` from `output_dir`.
2. `PreserveByValueConditionsStage` keeps the clips whose `source_lang` is `ms` or `tl`; the others stay only in
   `metadata.jsonl`.
3. `ResampleClip` decodes each Opus clip once and keeps its 16-bit samples in the task for both ASR models.
4. `Whisper_primary` (Whisper large-v3, faster-whisper) writes `primary_model_prediction`.
5. `WhisperHallucination_primary` flags a transcript with looping repeated words, an over-long word, a known
   hallucination phrase ([phrases.txt](../../../whisper_hallucination/phrases.txt)) or more than 40 characters per
   second.
6. `QwenASR_recovery` (Qwen3-ASR-1.7B) transcribes every clip into `fallback_model_prediction`, then releases the
   clip's samples.
7. `WhisperHallucination_asr` checks the recovery transcript the same way; a clean one clears the primary's
   hallucination flag (note `recovered:asr`).
8. `SelectBestPredictionStage` writes `best_prediction`: the primary, or the recovery when it cleared the primary's flag
   or the primary is empty. A clip still flagged keeps the primary, unflagged, when the two transcripts agree to 80% or
   more (`min_agreement_pct`; see **Selection** in [../README.md](../README.md#what-each-stage-does)).
9. `RegexSubstitutionStage` applies the `default` rule set of [../prompts/regex.yaml](../prompts/regex.yaml) to
   `best_prediction`, into `cleaned_text`.
10. `AbbreviationConcatStage` joins spaced single-letter abbreviations, from `cleaned_text` into `abbreviated_text`.
11. `ManifestWriterStage` writes `whisper_qwen_asr_asr.jsonl` in `output_dir`; it refuses to overwrite an existing file.
