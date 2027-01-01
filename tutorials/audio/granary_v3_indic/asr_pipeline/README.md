# 22 Indic languages: Indic Transcribe → Parakeet-Riva or IndicConformer

[pipeline.yaml](pipeline.yaml) is the ASR stage for the 22 Indic languages. It reads the metadata stage's
`metadata.jsonl`, keeps the clips whose selected `source_lang` is one of them, transcribes them with Indic Transcribe
and recovers them with Parakeet-Riva (Hindi) or IndicConformer (the other 21 languages), and writes `indic_asr.jsonl`,
which [../text_pipeline/pipeline.yaml](../text_pipeline/pipeline.yaml) enriches. [../README.md](../README.md) has the
environment, the models and the commands that run the metadata, ASR and text stages in order.

[pipeline_sharded.yaml](pipeline_sharded.yaml) runs stages 3 to 11 between a shard reader and a per-shard writer; see
the [sharded example](../README.md#sharded-example).

## Languages and what each model gets

No model in this stage takes a prompt.

| Languages | Indic Transcribe (primary) | Recovery |
| --- | --- | --- |
| Hindi (`hi`) | The language code, `hi` | Parakeet-Riva, a Hindi model on the TensorRT engine of the Indic Parakeet bundle that [../README.md](../README.md) builds |
| Assamese (`as`), Bengali (`bn`), Bodo (`brx`), Dogri (`doi`), Gujarati (`gu`), Kannada (`kn`), Konkani (`kok`), Kashmiri (`ks`), Maithili (`mai`), Malayalam (`ml`), Manipuri (`mni`), Marathi (`mr`), Nepali (`ne`), Odia (`or`), Punjabi (`pa`), Sanskrit (`sa`), Santali (`sat`), Sindhi (`sd`), Tamil (`ta`), Telugu (`te`), Urdu (`ur`) | The language code, e.g. `ta` | IndicConformer: the language's own checkpoint, `ai4bharat/indicconformer_stt_<code>_hybrid_ctc_rnnt_large`, at the revision `pipeline.yaml` pins for it, on the TensorRT encoder bundle that [../README.md](../README.md) builds from it |

## Stages

1. `ManifestReader` reads the metadata stage's `metadata.jsonl` from `output_dir`.
2. `PreserveByValueConditionsStage` keeps the clips whose `source_lang` is one of the 22 languages; the others stay only
   in `metadata.jsonl`.
3. `ResampleClip` decodes each Opus clip once and keeps its 16-bit samples in the task for the ASR models.
4. `IndicTranscribe_primary` (Indic Transcribe on its TensorRT-LLM engine, one GPU, beam search without punctuation)
   writes `primary_model_prediction`, which can end in the model's `<unk>` marker.
5. `WhisperHallucination_primary` flags a transcript with looping repeated words, an over-long word (the bar is 35
   characters for Malayalam and 50 for Sanskrit, whose long compounds are legitimate), a known hallucination phrase
   ([phrases.txt](../../whisper_hallucination/phrases.txt)) or more than 40 characters per second; neither count
   includes combining marks such as vowel signs.
6. `ParakeetRiva_recovery` transcribes the Hindi clips into `fallback_model_prediction`; clips in other languages pass
   through it unchanged.
7. `IndicConformer_recovery` transcribes the clips in the other 21 languages into `fallback_model_prediction`, one
   checkpoint and TensorRT encoder per language on a whole GPU (Malayalam and Tamil keep the PyTorch encoder), then
   releases the clips' samples.
8. `WhisperHallucination_asr` checks the recovery transcript the same way; a clean one clears the primary's
   hallucination flag (note `recovered:asr`).
9. `SelectBestPredictionStage` writes `best_prediction`: the primary, or the recovery when it cleared the primary's flag
   or the primary is empty. A clip still flagged keeps the primary, unflagged, when the two transcripts agree to 80% or
   more (`min_agreement_pct`).
10. `RegexSubstitutionStage` applies the `indic` rule set of [prompts/regex.yaml](prompts/regex.yaml) to
    `best_prediction`, into `cleaned_text`; the rules delete `<unk>`.
11. `AbbreviationConcatStage` joins spaced single-letter abbreviations, from `cleaned_text` into `abbreviated_text`.
12. `ManifestWriterStage` writes `indic_asr.jsonl` in `output_dir`; it refuses to overwrite an existing file.
