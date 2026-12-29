# Evidence-based capability cards

Read the destination's schema **and its consumers**. Check the required and
allowed fields in card conformance, use the actual taxonomy, and declare the
exact `stage_id`. Verify that the agent retrieves the card for that stage.
Use `io` and `planning` only where the destination supports those declarations.

## Authoring checks

| Claim group | Verify from | Selection/configuration risk to prevent |
| --- | --- | --- |
| Summary, category, use cases, exclusions | Processing branches and real call sites | Name-based overgeneralization; recommendation presented as capability |
| Inputs and outputs | Reads, mutations, rebuilds, returned tasks, metadata, configured contract | Treating missing/conditional/nested data as guaranteed flat output |
| Parameters/defaults | Constructor, post-init normalization, downstream use | Documenting an accepted parameter whose value is ignored or rejected later |
| Formats/models/dependencies | Actual loader/adapter/dispatch, extras, authoritative model docs | Promising arbitrary model interchangeability or optional dependencies always present |
| Failures and constraints | Validation guards, exception handlers, drops, missing-key branches | Claiming every row receives a score or treating sentinel/error as quality |
| Metrics | Calculation and downstream comparison | Wrong unit, direction, range, nesting, threshold, or null behavior |
| Resources and performance | Contract/resources plus identified measured runs | Invented GPU memory, throughput, determinism, or CPU equivalence |
| Composition | Both configured ends and validator/executor | An idiomatic adjacency mistaken for a mechanically/semantically valid pipeline |
| Disk/reuse/decision declarations | Existing supported protocol and behavior tests | A card enabling unsafe sandboxing, relocation, publication, or selection |

For every externally interpreted output document meaning, unit/range, provenance,
entity/scope, propagation through filtering/fan-out/nesting/aggregation, and a
material counterexample. Use supported `semantic_facts` where available, otherwise
the destination's consumed prose fields. These are semantic evidence for reasoning;
do not invent a new deterministic ontology.

Maintain the ledger in [work-record.md](work-record.md). Link executable claims to
implementation and tests. Authoritative docs can support model limitations;
owner clarification can settle intent. Neither turns unimplemented behavior into
an executable capability. Mark actual measurements with hardware/configuration/data
context. At the recorded audio revision, non-null `semantic_facts` requires a
supported `verified.semantic_facts` tier. Existing `verified` tiers are provenance
labels, not proof or permission to publish unsupported claims. Omit unknown values
or use null only where supported; put decision-relevant uncertainty in consumed
notes/caveats.
For operational fields, inspect the consumer's missing/null defaults as well as
the schema. An omitted field can enable a guarantee rather than mean unknown.
Verify each independent trust, reuse and execution channel; free-text caveats and
contract gates do not replace fields read by other consumers. Use conservative
supported values when a static declaration cannot represent all configured modes.

Also inspect what omission disables. Inventory applicable existing protocols for
the module's outputs, including selection and reusable decision composition when
supported. Check their eligibility rules and demonstrate that the consumer can
recognize the declaration; a valid standalone stage or direct adjacency is a
different boundary. Record why a protocol does not apply instead of treating an
optional card field as irrelevant by default. Keep declarations bounded to the
existing implementation and policy. Semantic fit, a passing fixture or ordinary
module-owner approval does not authorize expanding a closed core eligibility
gate. Use an existing declarative interface, or cite the governing task's explicit
scope for identified target-owned integration facts with ownership evidence and
unchanged consumer rules. Otherwise record separate framework work; a card cannot
create permission or support.
Derive selection tags from the taxonomy's operation scope, independently of task
cardinality: filtering nested items can preserve every parent row. Check that the
index exposes applicable capabilities; passing a one-way conformance check can
still miss an omitted valid tag.

## Findings from existing cards to learn from

These examples are revision-specific and must be rechecked before reuse:

- `knowledge/cards/compute_wer.yaml` describes that WER needs reference
  text, can exceed 1.0, is lower-better, and is nested (`metrics.wer.wer`). Its notes
  describe skipped scoring and null scores after an empty normalized reference.
  Verify these against `metrics/wer.py::ComputeWERStage.process` and metric helpers.
  A flat-key selector cannot consume the nested metric by merely naming `wer`.
  If a comparison mentions a threshold, verify whether it is a stage parameter
  or belongs to a downstream filter.
- `knowledge/cards/audio_data_filter.yaml` describes configuration-dependent
  children and resource needs. `AudioDataFilterStage.decompose` is the relevant
  evidence; the wrapper alone does not establish every enabled model or policy.
  Its null GPU-memory entry and best_guess labels do not constitute a measurement.
- `knowledge/cards/chinese_conversion.yaml` must be read with
  `tagging/text/chinese_conversion.py::ChineseConversionStage.process`: conversion
  is per segment, the output key includes a configurable suffix, and a conversion
  exception preserves original text in that output. Do not infer top-level text
  processing or universal language support from the class name.
- YAML comments (including placeholders in resource fields) disappear from
  `KnowledgeIndex` responses. Facts needed by the selecting agent belong in parsed
  fields. A card that parses can still be stale; `_load_dir` also skips malformed
  YAML, so retrieval absence must not be interpreted as successful validation.

## Review pass

- Check stage IDs, parameter names **and values**, defaults, presets, model choices,
  tag/gate alignment, composition references, metrics, and every nonempty claim.
- Reconcile constructor schema, dynamic contract, process behavior and card. Static
  discovery has unresolved reads/writes; it cannot prove runtime input sufficiency.
- Do not add `decision`, `io`, `planning`, adapter or checkpoint declarations just
  because they are syntactically allowed. Trace their consumers, constraints, and
  tests. For example upstream manifest `relocatable`/`per_item` claims affect reuse
  and acceptance, and require real serializer/accounting evidence.
- Ask whether a reader could select this module for a task it cannot do, configure
  an invalid combination, or miss required references, credentials, assets, or
  setup. Correct that wording, not merely the conformance error.
- Run the actual card audit and targeted tests, then separately review prose and
  integration. If a shared blocker prevents the audit, identify its unreached rules.
  Run available independent checks with their existing helpers and statically
  assess pure declarations where possible. Do not replace the blocked gate or
  treat a reduced check as full conformance. Report remaining blocked or unverified
  coverage and global pre-existing violations.
