# Historical migration evidence

## Reproduce and interpret the comparisons

The public comparisons below use each landed squash commit and its parent.
When the original PR base and head are available, record those revisions and
distinguish that comparison from the landed diff.

For each row, `git rev-parse POST^` recovers the full pre-change revision. Inspect
`git diff POST^ POST -- PATH`, then `git show DESTINATION:PATH` and
`git log POST..DESTINATION -- PATH` where ancestry permits. For a divergent
destination compare objects directly and do not label differences as subsequent
changes without ancestry evidence. PR links below identify provenance; source
diffs and consuming code establish the conclusions.

| Area / reference | Integrated parent and squash commit |
| --- | --- |
| Foundation [#2332](https://github.com/NVIDIA-NeMo/Curator/pull/2332) | `9f08ffaa` -> `2e2c88c376aac96b8d5c573baa0066d11a4720d8` |
| IO [#2333](https://github.com/NVIDIA-NeMo/Curator/pull/2333) | `40273e45` -> `e7b6e57338946af1e94cd681efe869079e2d2272` |
| Postprocessing [#2334](https://github.com/NVIDIA-NeMo/Curator/pull/2334) | `331e006e` -> `ce1bd1d46b97216579b466e971babd2f715979e1` |
| Filtering [#2335](https://github.com/NVIDIA-NeMo/Curator/pull/2335) | `c0154ce0` -> `53986092d3c079b941efbb3c85e5df7761b2c535` |
| Metrics [#2336](https://github.com/NVIDIA-NeMo/Curator/pull/2336) | `864e722a` -> `e19cad4629d20558100adc85a59d9cfd26cf9da3` |
| Inference [#2337](https://github.com/NVIDIA-NeMo/Curator/pull/2337) | `87d4a174` -> `4ce72669fcb1c6cbccbd01569699a9a6fe9f1920` |
| Segmentation [#2338](https://github.com/NVIDIA-NeMo/Curator/pull/2338) | `b8eebc78` -> `40273e45eb14ed38f730ffb2389fe07fe6b195a2` |
| Tagging [#2339](https://github.com/NVIDIA-NeMo/Curator/pull/2339) | `e38c24ad` -> `864e722a19dee929ebf2814265e40d10027a0bb9` |
| ALM [#2340](https://github.com/NVIDIA-NeMo/Curator/pull/2340) | `b73a402c` -> `e38c24add0fe2ad5719ce718a3787dc9f0aa5b3f` |
| Datasets [#2341](https://github.com/NVIDIA-NeMo/Curator/pull/2341) | `4ce72669` -> `331e006e2f1ea2baa0ecc334ea527bc519bfd7f3` |
| Advanced pipelines [#2342](https://github.com/NVIDIA-NeMo/Curator/pull/2342) | `13d1d71a` -> `16d22422eff940073f2f7a2ea7b4ba7f4f67d625` |
| Agent implementation [#2482](https://github.com/NVIDIA-NeMo/Curator/pull/2482) | `fdee8f88` -> `166c1c676af8360f2e3f151e9482a001da326ea1` |

All module paths below are relative to `nemo_curator/stages/audio/`. Tests are
under matching `tests/stages/audio/` directories unless specified otherwise.

## What the module diffs actually teach

### Foundation #2332

- Required declarations: `preprocessing/mono_conversion.py::MonoConversionStage`
  adopts `AgentReady`, configurable keys and configured `describe` with alternatives,
  conditional path output, carrier removals, gates and truthful filtering cardinality
  for strict sample-rate rejection.
- Optional functionality: waveform/auto inputs, disk output, resident audio retention,
  output-path repointing. Preserve module-specific defaults and legacy positional
  slots (`KW_ONLY` additions). These features are not the definition of readiness.
- Supporting framework creation: `_agent/_agent_ready.py`, `_agent_registry.py`,
  `_catalog.py`, `_roles.py`, `_conformance.py`, audio `_residency.py` and public
  `agent.py`. Shared-package reorganization and Fern documentation are accompanying
  changes, not a per-module prescription to recreate the framework.

### IO #2333

- Required: `io/convert.py::AudioToDocumentStage.describe` declares `AudioTask` ->
  `DocumentBatch`, N:1/batch dispatch, projection and serialization gates.
- Optional: projection/serialization controls, `DocumentBatchJsonlWriterStage`, and
  `io/group_export.py::ManifestGroupExportStage` introduce useful export capabilities.
  Their lifecycle implementations are required for those selected capabilities,
  not baseline requirements for every migrating module.
- Compatibility facts: `strict_json=False` preserves legacy values. Ordinary JSONL
  pipeline writes append; explicit driver preparation replaces once. The writer
  declares `is_resumable=False`. Never equate serialization with checkpoint support.
  Segment extraction includes interval/precision/retry fixes beyond declarations.
- Evidence: `test_convert.py`, `test_document_writer.py`, `test_group_export.py`,
  `test_extract_segments.py`, `test_resumability_guard.py` exercise these boundaries.

### Postprocessing #2334

- Required: `postprocessing/timestamp_mapper.py::TimestampMapperStage.describe`
  declares configured keys, conditional scopes, provenance and gates.
- Optional: `sanitize_output=True`; default False must not promise JSON-safe output.
- Compatibility repairs: `_segment_bounds`, `_ordered_segments`, `_numeric_key`
  accept diarizer dict turns and pair turns, skip malformed turns and preserve
  timestamps/speaker labels. These address actual producer/consumer shapes.
- Evidence: `test_dict_segments_from_a_diarizer_do_not_crash`,
  `test_pair_segments_still_work_unchanged`,
  `test_default_contract_does_not_overclaim_sanitization`,
  `test_default_passthrough_preserves_legacy_values_and_types`.

### Filtering #2335

- Required: `filtering/{band,sigmos,utmos}.py` add keys and scope/configuration-specific
  contracts, honest score availability, cardinality, model/resource/download gates.
- Optional: annotate versus filter action, explicit task/segment mode and residency.
  Defaults remain historical filter/auto behavior; annotate may retain unscorable
  rows and must not guarantee a score. Waveform-first auto here differs from the
  file-default mono/bandwidth stages.
- Support/correctness: predictor adaptation, key collision validation, clearing stale
  scores, resident normalization and shape validation. Do not silently import these
  as optional behavior under a label of mandatory readiness.
- Evidence: `test_native_defaults_remain_filter_auto_and_two_thresholds`,
  `test_auto_contract_rejects_parent_audio_for_unhydrated_segments`,
  `test_annotate_keeps_bad_scores`, `test_sigmos_agent_conformance_covers_all_scopes`.

### Metrics #2336

- Required: `metrics/{bandwidth,squim,wer}.py` declare configurable keys and actual
  task/segment/conditional scopes. `metrics/_common.py` validates/augments mappings.
- Optional: resident waveform alternatives for file-based metrics.
- Correctness: `ComputeWERStage.validate_input` fixes dict membership checks;
  `_segments_for_entry` distinguishes missing, null/empty and malformed containers.
  Nested scoring cannot borrow unrelated task-level text. Output mapping lineage
  uses `augments_upstream_same_key`; diagnostics do not guarantee numeric scores.
- Evidence: `metrics/test_wer.py::{test_nested_wer_cannot_use_unrelated_top_level_text,
  test_nested_wer_accepts_text_in_selected_scope,
  test_task_wer_accepts_top_level_text_without_segment_container}`.

### Inference #2337

- Required: `inference/asr/stage.py::ASRStage.describe` and speaker diarization
  contracts describe inputs, conditional products, configured cardinality and gates.
- Optional: diarization fan-out (default False), residency, speaker count and output
  controls. Fan-out children preserve metadata/performance and slice the right audio.
- Support: `inference/base.py::_inference_audio_read_specs`, input validation and
  fan-out helpers; collision/channel/PCM repairs are implementation-specific.
- Evidence: ASR `test_fanout_children_feed_asr_exact_slices` and diarization
  `test_fanout_contract_matches_execution_and_rejects_file_only_asr`.

### Segmentation #2338

- Required: `segmentation/speaker_separation.py::SpeakerSeparationStage` adds
  readiness/configurable keys; `vad_segmentation.py::VADSegmentationStage.describe`
  improves scope/carrier/removal/conditional contracts. VAD already inherited
  `AgentReady` in PRE: do not misattribute its entire readiness to this PR.
- Optional: VAD resident handoff/retention and speaker disk/output controls.
- Repairs: `_audio_cleanup_keys` respects remapped inputs;
  `_overlapping_speaker_count` handles malformed intervals. Tests cover remapped
  keys, metadata-only output, nested/fan-out forms and exact speech slices.

### Tagging #2339

- Required: configured contracts in `tagging/{resample_audio,split,
  prepare_module_segments,merge_alignment_diarization}.py` and
  `tagging/text/{chinese_conversion,itn}.py`. Join products are conditional and
  stale split metadata invalidated.
- Optional: resampling residency/disk/path controls, split output dirs and text
  output suffixes. Preserve legacy positional slots via keyword-only additions,
  no-split sentinel behavior, cache/output identity safeguards.
- Accompanying test restructuring (including removing old `test_text.py`) is not
  a requirement for migrations.

### ALM #2340

- Required: `alm/{alm_data_builder,alm_data_overlap}.py`,
  `alm/pretrain/{io,planning,extraction}.py` declare keys/contracts and metadata
  dependencies. `_PRETRAIN_META_KEY` diagnostics flow into the aggregator.
  `SnippetExtractionStage` models fan-out, passthrough, replaced fields and disk
  gates; `_make_snippet_task`/`_make_stub_task` preserve copied metadata/performance.
- Optional: `ReadLongFormManifestStage.strict_schema`, default False preserves
  permissive behavior; strict mode establishes stronger segment guarantees.
- Support: key forwarding/reconciliation and archive robustness. Those fixes do
  not imply every module needs an archive layer or strict-schema mode.

### Datasets #2341

- Required: FLEURS/ReadSpeech `create_initial_manifest.py` stages gain readiness,
  configurable output keys and conditional download/disk gates. FLEURS uses
  `metadata={"agent_required": True}` on empty-default required inputs because
  construction needs explicit values. Preserve source parsing conventions.
- No optional new behavior is necessary beyond exposing existing outputs.
  `per_row_independent=self.max_samples <= 0` is configuration-dependent: a bounded
  sorted prefix is not delta-independent. Tests cover real parsing, remapping and gates.

### Advanced pipelines #2342

- Required: `advanced_pipelines/audio_data_filter/audio_data_filter.py` makes the
  composite agent-ready with typed tasks and configuration-dependent declarations.
  Its `describe` has `wrappable=False`; inspect actual decomposed leaves.
  `_agent/_composite.expand_composites` and `checks` validate those leaves.
- Optional functionality is not required just because a wrapper is migrated.
  Benchmark preparation and Fern examples are supporting material outside the
  intrinsic integration contract.

### Agent-only implementation #2482

The landed diff adds the host-facing knowledge, CLI/MCP, planning, validation,
smoke/run, resource, artifact/reuse and reporting machinery (233 files), with
supporting tests. It also refines `_agent` contracts and filter score invalidation.
Read [integration-map.md](integration-map.md) for actual consumers and allowed
declarations. **Do not repeat these core changes during a module migration.**

## Changes to recheck at the destination

- Source and configured contracts can change after a module's original migration.
  Check the destination's reads, writes and supported parameters before reusing
  a historical example.
- #2482 adds `StageContract.invalidates_prior_writes` and planner support. Current
  filter contracts use it to retract stale guaranteed scores before conditional
  replacements. This is an existing API to use, not machinery to reimplement.
- Tagging resampling later gains optional `target_codec` in `836c3404` (#2506),
  default `pcm_s16le`, with float PCM support and cache checks. Verify the
  destination supports the option before documenting it.
- The UTMOS torch.hub cache-path behavior changed in `56aa794c`. Verify actual
  runtime loading before promising offline use.
- Upstream's generic card protocols and decision declarations supersede some old
  core allowlists/class-name handling. Use destination consumers, not a historical
  helper or this evidence table, as the integration contract.

## Transferable conclusions

General: explicit truthful contracts, discoverability, configurable existing keys,
legacy behavior preservation, metadata/identity continuity, tested composition,
owner-approved enhancements, and evidence-backed cards. Audio-specific: carrier
residency, waveform slicing, sample-rate/channel semantics, diarization, ALM windows
and audio-package scanning. Neither the feature count nor the diff size measures
readiness. Distinguish declarations from optional new behavior and framework work.
