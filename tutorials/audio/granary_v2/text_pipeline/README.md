# Granary v2 text stage

[pipeline.yaml](pipeline.yaml) is the text stage of the Granary v2
English and European pipelines. It enriches one ASR group's output with eight
operations (PnC, language ID, text normalization, captioning, code switching,
speech QA, ITN and disfluency removal) on the Qwen3.6-27B-FP8 server its
`inference_server` block defines in [common.yaml](common.yaml); it has no
entity-recovery step. See [asr_pipeline/README.md](../asr_pipeline/README.md) for
the commands that start the server and run it after the metadata and ASR stages.
