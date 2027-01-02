# English: Qwen3-Omni → Qwen3-ASR

[pipeline.yaml](pipeline.yaml) is the ASR stage for English. It reads the metadata stage's `metadata.jsonl`, keeps the
clips whose selected `source_lang` is `en`, transcribes them with Qwen3-Omni and recovers them with Qwen3-ASR, and
writes `english_asr.jsonl`, which [../../text_pipeline/pipeline.yaml](../../text_pipeline/pipeline.yaml) enriches.
[../README.md](../README.md) has the commands that run this stage, after the
[metadata stage](../../metadata/README.md) and before the [text stage](../../text_pipeline/README.md).

[models.yaml](models.yaml) holds the two model stages. [pipeline_sharded.yaml](pipeline_sharded.yaml) runs stages 3 to
10 between a shard reader and a per-shard writer; see the
[sharded ASR example](../README.md#sharded-asr-example).

Two more YAMLs are opt-in. [pipeline_human_transcripts.yaml](pipeline_human_transcripts.yaml) has Qwen3-Omni revise
the human transcripts of your own clips, in any of its languages, with
[prompts/omni_reference_improvement_english.yaml](prompts/omni_reference_improvement_english.yaml) for English rows;
see [Clips with human transcripts](../README.md#clips-with-human-transcripts).
[pipeline_second_turn.yaml](pipeline_second_turn.yaml) adds a second Qwen3-Omni turn to the stages below, with
[prompts/omni_followup.yaml](prompts/omni_followup.yaml); see
[Second Qwen3-Omni turn](../README.md#second-qwen3-omni-turn).

## Languages and what each model gets

| Language | Qwen3-Omni (primary) | Qwen3-ASR (recovery) |
| --- | --- | --- |
| English (`en`) | [prompts/omni_asr_english.yaml](prompts/omni_asr_english.yaml): transcribe verbatim, keeping fillers and disfluencies | The language name, `English`; no prompt |

English has its own Qwen3-Omni prompt; the other Qwen3-Omni languages use the generic prompt of
[european_qwen_omni_qwen_asr](../european_qwen_omni_qwen_asr/README.md).

## Stages

1. `ManifestReader` reads the metadata stage's `metadata.jsonl` from `output_dir`.
2. `PreserveByValueStage` keeps the clips whose `source_lang` is `en`; the others stay only in `metadata.jsonl`.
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
11. `ManifestWriterStage` writes `english_asr.jsonl` in `output_dir`; it refuses to overwrite an existing file.
