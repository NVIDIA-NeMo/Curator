# Generate meeting audio for speaker diarization

Speaker diarization tracks when each person speaks in a recording. Training a model to do this takes many hours of conversations labeled with the start and end of each speaker’s turns. This pipeline lets you build that training data from text and short voice recordings. The simulator tracks where it places each voice, so you get labels even when two people speak at once.

Chatterbox text-to-speech (TTS) reads each English utterance in the voice of its reference speaker. Montreal Forced Aligner (MFA) marks when each word is spoken. FastMSS then mixes the aligned utterances into one- to four-speaker meetings and can add background noise and room reverberation. Each meeting comes with a mono 16 kHz WAV and an RTTM file containing the speaker ID, start time and duration of each speech interval.

You can pair the same English text with different voices. Use the original narrator to expand an existing corpus, multilingual speakers to introduce accent variation, or speakers from your target meetings to generate more speech in those voices. Mix the generated utterances with real recordings or use them on their own to compare how each choice affects diarization accuracy.

![Text and speaker references feed Chatterbox, aligned utterances feed FastMSS, and labeled meetings feed Sortformer training.](figures/pipeline_figure4.png)

## The three generation strategies

Choose a strategy by deciding whose voices you want to hear. All three generate English speech.

| Strategy | Text | Voice reference | Jobs generated |
|---|---|---|---|
| `direct` | Each LibriSpeech utterance | A clip from the same LibriSpeech speaker | One per text row |
| `cross-lingual` | Random English LibriSpeech utterances | Multilingual LibriSpeech or RuLS speakers | 125 per reference speaker |
| `target-domain` | Random English LibriSpeech utterances | Non-overlapping, single-speaker regions from AMI or AliMeeting | 500 per reference speaker |

For cross-lingual generation, **MLS3** uses 404 French, German and Spanish speakers. **CL8** uses 567 speakers across Dutch, Italian, French, German, Polish, Portuguese, Spanish and Russian. The Russian clips come from RuLS.

For target-domain experiments, supply the full reference catalog with split and microphone channel. If a speaker has any test clip, the default job builder excludes all clips from that speaker, including train and dev clips. It checks speaker IDs before applying the language filter. Use `include_test_references=true` to include those speakers in a test-inclusive experiment.

## Set up

Run the commands from the Curator repository root on Linux. Chatterbox requires a CUDA GPU. Install FFmpeg and make your checkout, models, input audio and output directory visible at the same paths on all workers.

```bash
uv sync --extra audio_cuda13 --extra audio_simulation
source .venv/bin/activate
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export MFA_ROOT_DIR=/data/mfa
MFA=/path/to/mfa/env/bin/mfa
"$MFA" model download acoustic english_us_arpa
"$MFA" model download dictionary english_us_arpa
```

Use the MFA executable from its own environment. Curator loads Chatterbox in a separate Ray runtime. The `audio_simulation` extra uses the upstream FastMSS revision recorded in the checkout's lockfile.

## 1. Pair text with voices and synthesize speech

Create two JSONL files with one record per line. In `texts.jsonl`, provide a unique utterance ID and its text. Direct cloning also requires the speaker ID. Original audio, duration, split and chapter can travel with the utterance as provenance.

```json
{"utterance_id":"ls_123_456_0001","speaker":"ls_123","text":"The afternoon was quiet.","audio_filepath":"/data/LibriSpeech/123/456/0001.flac","duration":6.3,"split":"train","chapter_id":"456"}
```

In `references.jsonl`, give each speaker a clean, single-speaker clip of at least five seconds. Paths in these two catalogs can be absolute or relative to the catalog file. Use distinct speaker IDs across corpora, and reuse the original speaker ID for a direct clone.

```json
{"speaker":"mls_fr_142","reference_audio":"/data/references/mls_fr_142.wav","language":"fr","split":"train","channel":"close-talk"}
```

This example draws 125 distinct texts per eligible reference speaker. For a smaller experiment, pass `utterances_per_speaker` with a value no larger than your text pool. Use a fresh run directory.

```bash
RUN="$PWD/run/mls3"
CONFIG=../../tutorials/audio/tts_diarization/configs

python nemo_curator/config/run.py --config-path "$CONFIG" --config-name jobs \
  texts=/data/texts.jsonl references=/data/references.jsonl \
  strategy=cross-lingual 'languages=[fr,de,es]' seed=42 \
  output="$RUN/jobs.jsonl"

python nemo_curator/config/run.py --config-path "$CONFIG" --config-name tts \
  input_manifest="$RUN/jobs.jsonl" output_dir="$RUN/tts"
```

Chatterbox writes a 24 kHz WAV per utterance, normalized to −20 dB. Sampling temperature is 0.8 and classifier-free guidance is 0.5. Exaggeration is sampled per utterance from 0.5–1.0. For direct cloning, use a matching speaker catalog, select `strategy=direct`, omit the language filter, and pass `'exaggeration=[0.5,0.7]'` to the TTS command.

## 2. Align each utterance with its text

```bash
python nemo_curator/config/run.py --config-path "$CONFIG" --config-name align \
  input_manifest="$RUN/tts/utterances.jsonl" output_dir="$RUN/aligned" \
  mfa_command="$MFA" mfa_root_dir="$MFA_ROOT_DIR" num_jobs=4
```

MFA aligns the transcript to the generated WAV. Its TextGrid contains word boundaries. CTM stores those timings in seconds. RTTM groups neighboring speech intervals across gaps shorter than 0.2 seconds and omits silence labels. Check `aligned.jsonl` for `mfa_skipped` if an utterance fails alignment. Export requires successful word alignments for every input.

## 3. Export 16 kHz sources and mix meetings

```bash
python nemo_curator/config/run.py --config-path "$CONFIG" --config-name export \
  synthetic="$RUN/aligned/aligned.jsonl" output_dir="$RUN/corpus"

python nemo_curator/config/run.py --config-path "$CONFIG" --config-name recipes \
  corpus_dir="$RUN/corpus" output_dir="$RUN/recipes" \
  musan_root=/data/musan count_unit=4000 seed=42

python nemo_curator/config/run.py --config-path "$CONFIG" --config-name simulate \
  recipes_dir="$RUN/recipes" output_dir="$RUN/simulated" \
  python_executable="$VIRTUAL_ENV/bin/python" jobs_per_config=8
```

The export command uses Curator's `ResampleAudioStage` on each mono source whose rate differs from 16 kHz. The Lhotse cuts point to the converted samples, and CTM boundaries keep their original times in seconds. Already-aligned mono 16 kHz sources can be used directly.

For real speech plus TTS, convert the original recordings to mono WAV, run step 2 on their transcripts, and add `real=/data/real_aligned.jsonl` to the export command. If the real manifest contains WAV paths relative to the directory where you launched MFA, pass that directory as `real_audio_base_dir`. For example, if MFA ran in `/data/librispeech` and aligned `train/123.wav`, use `real_audio_base_dir=/data/librispeech` even when `aligned.jsonl` and the CTMs are stored elsewhere. You can omit this option if the WAV paths are absolute or relative to `aligned.jsonl`.

The simulator selects eligible speakers uniformly and samples their cuts. The proportion of real and synthetic turns depends on your speaker and utterance pools.

**Meeting duration is a target.** FastMSS aims for 90 seconds, finishes the current utterance, and continues until every selected speaker has appeared. A meeting can exceed 90 seconds. Use the measured `duration` in the output manifest for cropping or budgeting.

The four recipes generate one-, two-, three- and four-speaker meetings in a **1:3:6:10** ratio. Multi-speaker recipes use the CALLHOME hold, switch, interruption and backchannel probabilities of 0.15, 0.21, 0.44 and 0.20. Single-speaker turns always stay with the same voice. FastMSS samples utterances to build each meeting, so the final turns can repeat and differ from input order. MUSAN noise or music and simulated room reverberation each have an independent 50% chance of being applied.

With `count_unit=4000`, the four shards request 4,000, 12,000, 24,000 and 40,000 meetings, or 2,000 nominal hours at the target duration. For a first run, replace the recipe options `musan_root=/data/musan count_unit=4000` with `count_unit=1 duration=2 augment=false min_utterances=1`. This makes 20 short meetings and requires at least four eligible speakers. For a two-speaker-only run, set `"stages.0.config_paths=$RUN/recipes/2spk.yaml"` on the simulation command. Save the effective configurations with your output because FastMSS also uses process IDs when seeding workers.

## Outputs and handoff to training

| Path under `$RUN` | What you can use it for |
|---|---|
| `jobs.jsonl` | Trace each generated utterance back to its text, speaker and voice reference. |
| `tts/utterances.jsonl` | Listen to the original 24 kHz synthesis and check its duration. |
| `aligned/aligned.jsonl` | Inspect alignment status and locate each TextGrid, word CTM and speaker RTTM. |
| `corpus/audio_16k/` | Inspect the resampled mono source WAVs used for mixing. |
| `corpus/paper_train.jsonl.gz` and `corpus/sources.json` | Load word-aligned Lhotse cuts and inspect the real/TTS source counts. |
| `simulated/mixtures.jsonl` | Load each meeting's WAV, actual duration, transcript, speaker count and RTTM. |
| `simulated/runs/fastmss-*/` | Find meeting audio, labels, Lhotse manifests, the effective configuration and worker log. |

Use the meeting WAV and RTTM together when preparing speaker activity targets. The offline four-speaker Sortformer experiments used random 60-second training crops, a 109M-parameter NEST encoder initialization and no additional transformer layers.

## Diarization results

The following benchmark results average three Sortformer training seeds. Diarization error rate (DER) is a percentage measured with a zero-second collar. Lower is better. AMI and AliMeeting evaluations use 180-second chunks. **LS** means real LibriSpeech and **CB** means Chatterbox.

### Table I. Direct LibriSpeech voice cloning

| Source | NSF1 MHM | NSF1 SC | AMI MHM | AMI SDM | AliMeeting Near | AliMeeting Far | DIHARD-III | MSDWild | Macro avg. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LS | 20.7 | 25.9 | 22.0 | 23.9 | 21.5 | 22.9 | 16.3 | 24.3 | 22.2 ± 0.2 |
| CB TTS | 19.3 | 27.4 | 21.5 | 24.7 | 18.6 | 22.5 | 17.2 | 28.6 | 22.5 ± 0.3 |
| Qwen TTS | 18.8 | 27.3 | 22.1 | 26.2 | 18.3 | 22.1 | 18.2 | 28.8 | 22.7 ± 0.2 |
| LS+CB TTS | 19.3 | 26.2 | 22.6 | 24.8 | 20.5 | 21.9 | 17.0 | 25.4 | 22.2 ± 0.1 |
| LS+Qwen TTS | 20.0 | 26.4 | 22.4 | 24.6 | 22.0 | 21.9 | 17.5 | 25.5 | 22.6 ± 0.2 |
| LS+Qwen & CB TTS | 19.4 | 25.3 | 21.9 | 25.0 | 20.3 | 22.7 | 17.0 | 26.1 | 22.2 ± 0.2 |

### Table II. Cross-lingual voice cloning

| Source (exaggeration) | Reference pool | NSF1 MHM | NSF1 SC | AMI MHM | AMI SDM | AliMeeting Near | AliMeeting Far | DIHARD-III | MSDWild | Macro avg. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LS | – | 20.7 | 25.9 | 22.0 | 23.9 | 21.5 | 22.9 | 16.3 | 24.3 | 22.2 ± 0.2 |
| CB TTS (0.5–0.7) | MLS3 (404 spk) | 17.3 | 24.6 | 21.5 | 26.0 | 18.1 | 21.1 | 17.5 | 29.3 | 21.9 ± 0.2 |
| CB TTS (0.8–1.0) | MLS3 (404 spk) | 18.0 | 25.5 | 20.9 | 25.7 | 17.3 | 20.2 | 17.1 | 26.8 | 21.4 ± 0.2 |
| LS+CB TTS (0.5–0.7) | MLS3 (404 spk) | 19.1 | 25.7 | 21.7 | 24.3 | 18.8 | 21.8 | 16.6 | 24.7 | 21.6 ± 0.1 |
| LS+CB TTS (0.8–1.0) | MLS3 (404 spk) | 17.8 | 25.4 | 20.9 | 24.2 | 18.1 | 20.5 | 16.2 | 25.0 | 21.0 ± 0.2 |
| LS+CB TTS (0.5–1.0) | MLS3 (404 spk) | 16.5 | 25.8 | 21.4 | 24.1 | 17.8 | 20.1 | 15.9 | 24.7 | **20.8** ± 0.2 |
| LS+CB TTS (0.5–1.0) | CL8 (567 spk) | 18.4 | 25.5 | 22.0 | 24.8 | 17.5 | 20.4 | 16.0 | 26.1 | 21.4 ± 0.2 |

### Table III. AMI reference speakers

| Source | NSF1 MHM | NSF1 SC | AMI MHM | AMI SDM | AliMeeting Near | AliMeeting Far | DIHARD-III | MSDWild | Avg. excl. AMI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LS | 20.7 | 25.9 | 22.0 | 23.9 | 21.5 | 22.9 | 16.3 | 24.3 | 21.9 ± 0.3 |
| +TTS w/o test | 18.3 | 26.0 | 20.1 | 23.1 | 18.3 | 22.0 | 16.5 | 24.3 | **20.9** ± 0.4 |
| +TTS all | 17.8 | 26.3 | 19.9 | 23.4 | 18.6 | 22.1 | 15.4 | 24.0 | **20.7** ± 0.2 |

### Table IV. AliMeeting reference speakers

| Source | Reference split | Channel | NSF1 MHM | NSF1 SC | AMI MHM | AMI SDM | AliMeeting Near | AliMeeting Far | DIHARD-III | MSDWild | Avg. excl. AliMeeting | AliMeeting avg. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LS | – | – | 20.7 | 25.9 | 22.0 | 23.9 | 21.5 | 22.9 | 16.3 | 24.3 | 22.2 ± 0.3 | 22.2 ± 0.5 |
| +TTS | test | IHM | 17.3 | 26.3 | 21.4 | 24.1 | 15.8 | 20.4 | 16.6 | 24.3 | 21.7 ± 0.2 | 18.1 ± 0.2 |
| +TTS | test | SDM | 18.6 | 26.7 | 21.1 | 24.7 | 17.7 | 20.6 | 16.5 | 24.2 | 22.0 ± 0.3 | 19.1 ± 0.2 |
| +TTS | train | IHM | 17.1 | 26.3 | 20.9 | 24.4 | 15.7 | 20.1 | 16.7 | 24.9 | 21.7 ± 0.3 | 17.9 ± 0.2 |
| +TTS | train | SDM | 18.8 | 26.5 | 21.4 | 23.9 | 18.1 | 20.9 | 16.1 | 23.7 | 21.7 ± 0.3 | 19.5 ± 0.3 |
| +TTS | all | IHM | 16.7 | 27.0 | 21.5 | 24.4 | 16.1 | 20.7 | 16.5 | 24.1 | 21.7 ± 0.3 | 18.4 ± 0.2 |
| +TTS | all | IHM,SDM | 17.3 | 26.1 | 20.1 | 23.6 | 16.2 | 20.1 | 16.5 | 24.1 | **21.3** ± 0.3 | **18.2** ± 0.1 |

MLS3 with real LibriSpeech and CB exaggeration 0.5–1.0 achieved 20.8% macro DER, compared with 22.2% for real LibriSpeech alone. For AliMeeting, train-only headset references (IHM) achieved 17.9% on the two AliMeeting conditions. The final columns in Tables III and IV identify which benchmarks each average includes.

The values in Tables I–IV are also available as [machine-readable results](results.json).

## References

- Sofia Kostandian, Tatiana Timofeeva, Ivan Medennikov, Taejin Park, Nikolay Karpov, Jagadeesh Balam and Boris Ginsburg (2026). Source of the pipeline figure and Tables I–IV. [*Exploring Text-to-Speech as a Data Source for Speaker Diarization*](https://arxiv.org/pdf/2612.01804)
- Alexander Polok et al. (2026). FastMSS and the meeting simulation protocol. [*Mind the Gap: Impact of Synthetic Conversational Data on Multi-Talker ASR and Speaker Diarization*](https://arxiv.org/abs/2605.15442)
- Speech synthesis and word alignment. [Chatterbox](https://github.com/resemble-ai/chatterbox) · [Montreal Forced Aligner](https://montreal-forced-aligner.readthedocs.io/)
- Meeting simulation. [FastMSS source](https://github.com/popcornell/FastMSS) · [Pinned diarization recipes](https://github.com/popcornell/FastMSS/tree/43cdb64fe9ffd2b1b844009ab8ad7eaf7cd1fd80/fastmss/recipes/paper/diarization) · [Curator integration #2524](https://github.com/NVIDIA-NeMo/Curator/pull/2524)
- Speech corpora. [LibriSpeech](https://www.openslr.org/12/) · [Multilingual LibriSpeech](https://www.openslr.org/94/) · [Russian LibriSpeech](https://www.openslr.org/96/)
- Background noise and music. [MUSAN](https://www.openslr.org/17/)
