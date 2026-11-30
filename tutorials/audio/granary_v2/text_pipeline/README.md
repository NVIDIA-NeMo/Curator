# Granary v2 text stage

[pipeline.yaml](pipeline.yaml) is the text stage of the Granary v2
English and European pipelines. It enriches one ASR group's output with eight
operations (PnC, language ID, text normalization, captioning, code switching,
speech QA, ITN and disfluency removal) on the Qwen3.6-27B-FP8 server its
`inference_server` block defines in [common.yaml](common.yaml): four NVIDIA Dynamo
replicas of two GPUs each. It has no entity-recovery step. See
[asr_pipeline/README.md](../asr_pipeline/README.md) for the commands that start the
server and run this stage as its own job after the metadata and ASR stages.
[pipeline_sharded.yaml](pipeline_sharded.yaml) runs the same operations on sharded input and writes one manifest per
shard; see the [sharded text example](../README.md#sharded-text-example).

## Observed throughput

The 2026-12-09 stage benchmarks ran this YAML on each English and European ASR group's ASR output, on one node with
eight NVIDIA H100 80 GB GPUs per run, in the `curator-granary-full` image. Each run used the group's text command from
[benchmarking/README.md](../../../../benchmarking/README.md#granary-stage-benchmarks), as written on Ray Data and with
`--executor=xenna` added on Xenna; `<ASR_FILE>` is the group's ASR output
([asr_pipeline/README.md](../asr_pipeline/README.md) section 2) and `<text cap>` its text cap from that README's table
(`th_fa_qwen_asr_whisper` and `ms_tl_whisper_qwen_asr` have none):

```bash
python benchmarking/scripts/audio_text_llm_benchmark.py \
  --yaml-config=tutorials/audio/granary_v2/text_pipeline/pipeline.yaml \
  --benchmark-results-path=/results/<group>_text --model-dir=/models --cache-root=/cache/compilation \
  --max-input-hours=<text cap> --input-manifest=/results/<group>_asr/results/<ASR_FILE>
```

| ASR group | Rows (audio) | Requests (fallbacks) | Ray Data | Xenna |
| --- | ---: | ---: | ---: | ---: |
| `en_qwen_omni_qwen_asr` | 46,448 (130.0 h) | 371,490 (554) | 79.2 min, **12.3** | 74.0 min, **13.2** |
| `european_qwen_omni_qwen_asr` | 34,308 (127.0 h) | 274,380 (696) | 77.0 min, **12.4** | 70.5 min, **13.5** |
| `european_parakeet_v3_whisper` | 46,308 (153.0 h) | 370,057 (2,693) | 86.7 min, **13.2** | 92.6 min, **12.4** |
| `european_whisper_parakeet_v3` | 52,273 (122.0 h) | 417,895 (4,048) | 89.1 min, **10.3** | 110.1 min, **8.3** |
| `th_fa_qwen_asr_whisper` | 45,435 (86.5 h) | 360,143 (6,530) | 77.6 min, **8.4** | 77.2 min, **8.4** |
| `ms_tl_whisper_qwen_asr` | 8,324 (29.3 h) | 61,804 (390) | 26.5 min, **8.3** | 27.4 min, **8.0** |

Times are `time_taken_s`, which covers the reader, the eight operations and the writer. Throughput is in audio hours per
GPU hour: the rows' audio hours (their clips' durations) divided by eight GPUs times `time_taken_s`. The rows are the
Ray Data run's; each executor drew its capped sample from its own ASR output. The server's start-up (0.8 to 2.5 minutes)
is reported separately and excluded; counting it lowers these rates by at most 3.2%. These runs used the YAML's earlier
Ray Serve server block, which added replicas (two GPUs each, up to four) while the stage ran, so their start-up fell
inside the timer. The YAML now starts four Dynamo replicas before the stage; that setup has not been measured yet.
Requests and fallbacks are the Ray Data run's. Main's text benchmark did not record its rows' audio hours, so it has no
rate in this unit: it measured 1.53 (Ray Data) and 3.79 (Xenna) rows per GPU-second on 14,290 English rows (2026-10-20),
with Gemma-4-31B and four replicas up before the timer. On LibriSpeech this YAML runs at 1.22 and 1.30 rows per
GPU-second with Qwen3.6-27B-FP8. The model, the rows and when the replicas start differ, so the gap is not attributed to
any one of them.
