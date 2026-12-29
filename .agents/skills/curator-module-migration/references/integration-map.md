# Integration mechanisms and edit boundaries

Verify the paths, symbols and supported declarations against the destination
revision. Audio paths below start at `nemo_curator/stages/audio/` unless stated
otherwise.

## Actual layout and execution chain

`_agent/` and `audio_agent/` are **siblings**. Both contain executable framework
logic. Neither is a directory of automatically permissible migration metadata.

| Step / files and symbols | Responsibility and migration implication |
| --- | --- |
| `nemo_curator/stages/base.py::StageMeta` and `_STAGE_REGISTRY` | Generic processing-stage registration happens when classes are imported. Do not create a second stage registry. |
| `_agent/_catalog.py::_ensure_audio_stages_imported`, `_agent_ready_registry`, `unavailable_modules` | Walks the audio package, reports failed optional imports, selects `AgentReady` classes defining their own `describe` in `cls.__dict__`. A missing optional dependency can hide a stage; inherited `describe` alone does not enroll a subclass. |
| `agent.py` | Public foundation facade for contracts, discovery, role queries, conformance and pipeline validation. Verify reachability through it. |
| `_agent/_agent_ready.py::{AgentReady,StageContract,IOSpec,ConditionalRead,ConditionalWrite,Gates,StaticHints}` | Contract schema and mixin. Reuse existing supported fields; schema changes are framework work. |
| `_agent/_agent_ready.py::Gates.runtime_secrets`; `audio_agent/checks.py`, `audio_agent/diagnostics.py` | Declares credential names required at runtime. Compare static and configured gates with the actual diagnostics for missing credentials and supported modes that do not require them. |
| `_agent/_agent_registry.py::{stage_params,static_contract,build_contract}` | Derives constructor parameters, documented descriptions, roles, dispatch and hints. Static discovery does not resolve I/O. Instance contracts reflect configuration. This file is executable derivation logic, not a manual registration list. |
| `audio_agent/index.py::KnowledgeIndex` | Loads cards and taxonomy, retrieves category -> summary -> full card. `stage_names` comes from the catalog; YAML alone never registers executable code. |
| `audio_agent/_resolve.py::{resolve_stage_class,resolved_contract_for}` | Resolves registered names, constructs configured instances, explicitly reports unresolved contracts/required parameters. Never treat a fallback's empty reads as proof no input is needed. |
| `audio_agent/recipe.py::{Recipe,StageRef,build_stages}` | Resolves classes, constructs with real params, separates execution knobs and applies `.with_()`. Reports unknown-stage, bad-parameter and construction issues. |
| `audio_agent/checks.py`, `_agent/_planning.py`, `_agent/_composite.py::expand_composites` | Validates configured dataflow, task compatibility, gates and concrete composite expansion. Configured children determine a composite's requirements; `wrappable=False` on the wrapper is not alone a rejection. |
| `audio_agent/semantic_review.py::build_semantic_review`; `audio_agent/_semantic_lineage.py` | Builds advisory dependency and provenance evidence. Check which input scopes, conditional reads and output origins the actual packet represents, and compare them with planner acceptance and native validation. |
| `audio_agent/planner.py::pin_cpu_model_workers`; `AdapterInferenceStage.MODEL_RESIDENT_PER_WORKER`; `ProcessingStage.num_workers/with_` | Unsized CPU model stages are pinned to one worker only when their consumed model-residency trait is present; an explicit worker request remains authoritative. Trace where each worker owns loaded state, including modules that keep their own loader instead of inheriting the adapter base. Constructor compatibility, GPU gates and card resource hints do not supply this separate worker-sizing declaration. Verify the actual configured policy without launching an executor. |
| `audio_agent/planning_advisory.py::build_planning_advisories` | Determines which producers can provide planning advice with the required scope, selector and checkpoint evidence. Verify the actual advice for the configured module separately from discovery and card retrieval. |
| `audio_agent/verbs.py::{validate,smoke,run}`; `audio_agent/_verb_runtime.py::_run_pipeline` | Builds/checks the recipe, plans resources, builds `Pipeline`, invokes driver prepare, execution and finalize/abort hooks. These are core behavior. |
| `audio_agent/_verb_evidence.py::_terminal_evidence_outputs` | Selects artifacts for reporting and separately determines whether logical-row completeness is proved. Follow both decisions and their consumed facts; path discovery or contract cardinality alone does not establish either. These algorithms remain core behavior; any target-owned fact requires supported semantics and the governing scope described below. |
| `audio_agent/continuation.py::materialize` | Reconstructs a recipe from a persisted artifact using separately consumed artifact-kind, source-stage and location-parameter information. Ordinary source discovery and dataset identity binding do not establish this ingress route. Inspect the destination's actual declarations or enrollments and a reconstructed recipe, including retained suffix and physical input metadata; distinguish reconstruction from reuse eligibility and resumed execution. The selection algorithm remains core logic. |
| Upstream `audio_agent/_verb_validation.py`, `_verb_smoke.py`, `_verb_run.py`, `_verb_runtime.py` | #2482 separates the above implementations into these files; `verbs.py` remains the public/compatibility surface. Follow imports at the destination. |
| `audio_agent/card_conformance.py::{check_card,audit}` | Checks recognized card fields, stage/parameter references and some mechanical facts. Does not prove semantic prose, model accuracy or general parameter-value validity. |
| `_agent/_conformance.py::{assert_contract_wellformed,assert_agent_ready}` | Static contract checks and fixture-driven execution. No fixture or `run=False` is not execution validation. Metadata/performance propagation and branch coverage need additional evidence. |

`ProcessingStage.input_spec_for_task` selects an
`inputs()` declaration and calls the effective `_validate_input_spec(spec, source)`.
That helper returns a `StageInputSpec` tuple; `validate_input(task)` consumes
those requirements and returns a boolean. A validation-related name or changed
identity does not establish a task-value predicate. Trace the actual returned
requirements and reachable calls, then verify this protocol at the destination.

Native `ProcessingStage.process_batch` calls its receiver's
`validate_input` before its configured `process`. Rebinding `process` does not
automatically call the delegate's validator. Trace additional calls in the
effective body and keep caller output declarations in the contract analysis.

For foundation `PipelineReport`, `ok` means no error-severity issues; `keys_ok`
checks dangling-key warnings only and can remain true despite other errors.
Audio-agent checks add independent issues. Use final `Verdict.runnable`/`status`
for mechanical execution and inspect the actual rejecting issue at each tested
boundary; semantic intent approval remains separate.

## Decide edits by effect, not directory or line count

| Proposed change | Treatment |
| --- | --- |
| Module inherits existing readiness mixin, declares configured contract, exposes existing task keys | Required module work when needed by the target framework; preserve defaults and positional arguments. |
| Stage-local `KEY_ROLE_OVERRIDES` mapping to an existing role; `INTERNAL_KEY_FIELDS` for real bookkeeping | Prefer when sufficient. `_roles.field_has_declared_role`, `role_overrides_for`, `internal_key_fields_for` support these already, including inherited internal fields. |
| Shared `_agent/_roles.py::KEY_ROLES` factual entry | Potential minimal declarative integration addition. Prove shared cross-stage need, supported role vocabulary, consumers and tests; include exact addition in approved scope. No resolver changes. |
| New semantic role requiring vocabulary/schema/interpretation changes | Separate framework work. A mapping to an invented role is not a workaround. |
| Extra imports/exports | Check existing package scanning and dependency failure first. A public module export may be legitimate; changing scanner traversal or import failure semantics is core work. |
| `_agent` algorithm, conformance exemption, dispatch rule, residency policy or compatibility change | Prohibited during migration. Report separately; never weaken a gate to make a test pass. |
| Card under `audio_agent/knowledge/cards` using supported declarative fields | Permitted, evidence-backed integration information. Parser/schema changes and new executable YAML are prohibited. |
| Target-owned fact through an existing declarative enrollment interface or explicitly within the governing task's integration-data scope | Cite the interface or governing authorization and ownership evidence, then verify the unchanged mechanism supports the semantics. Generic fit and ordinary module-owner approval alone do not authorize editing a closed support gate. No new kind, rule, exemption or interpretation; precise scope still applies. Static eligibility does not establish successful execution of the consumer. |
| Policy allowlist expansion admitting unsupported behavior, special-case planner branch, altered orchestration | Prohibited core behavior even when only one line or a collection entry. A collection is not automatically migration data. |

Older `AGENT_READY.md`/stage-authoring prose suggests every new key needs a shared
table addition. Inspect the current resolver: module-local declarations often
avoid that edit. Conversely, do not mark externally composable outputs internal
to evade a missing vocabulary/framework decision.

`_agent_registry._resolve_key_roles` derives roles
from instance `*_key` field names and class overrides. `build_contract`
then overlays explicit `StageContract.key_roles`, including `"unknown"`.
Calling `_roles.role_for_value` without a field name uses only the literal
fallback table. Verify the owner and precedence of these distinct resolution
steps when carrying native declarations into a configured contract.

Compare the declaration sources used by these role channels:

| Consumer | Actual role source |
| --- | --- |
| `stage_params` and `static_contract.params` | `_dataclass_params` / `_init_params` use shared `role_for_field`; class overrides are not consulted. |
| `to_json_schema` | Copies `ParamSpec.role` into `x-role`; it does not resolve roles again. |
| `static_contract.key_roles` and configured `build_contract.key_roles` | Class overrides participate in literal-key role derivation; configured explicit roles can then overlay it. |
| Role conformance | `field_has_declared_role` accepts a local override; this does not verify the parameter/schema channel above. |

Recheck these sources at the destination. For each newly composable selector,
compare expected meaning with the actual emitted parameter, schema and resolved
literal roles. Record the values, not just successful serialization or conformance.
If one declaration cannot reach a required consumer, propose the smallest supported
declarative addition with its evidence and scope amendment; do not change a builder
or reinterpret an unknown role as successful recovery.

## Revision-dependent extensions

Check how the destination enrolls decision producers. Use class-local
`SEPARABLE_DECISION_*` declarations where supported. If a destination instead
uses closed eligibility gates such as `_DECISION_PRODUCERS` or `_DECISION_KINDS`,
treat a policy change as framework work. An explicitly authorized, target-owned
integration fact still needs evidence of its consumer and ownership. Preserve
existing decision and selector rules.

Where supported, `audio_agent/_capabilities.py` consumes card `io` and `planning`
declarations. Verify each declaration through the route that uses it.

- `io.source` binds one supported manifest file of object rows or a sorted audio-folder
  source to actual constructor parameter names. Audio folders require the supported
  limit protocol; arbitrary archives, remote selectors or config-file sources do
  not qualify merely because a parameter is called `path`.
- `io.outputs` describes supported artifact kinds and optional primary/per-item/
  relocation properties. Resolved gates still determine enabled writes and
  sandboxable paths. Constructor bindings do not create lifecycle guarantees.
- `io.dependency_params` identifies actual local dependencies, excludes credentials,
  and is used in artifact identity. `verified.io: mechanical` is required.
- `planning` expresses bounded existing facts, such as sample-rate verification or
  restored continuity under literal configuration preconditions. It needs behavior
  evidence and `verified.planning: mechanical`.

Check checkpoint eligibility through the destination's decision metadata,
configured contracts and lifecycle behavior. Verify resumability and delta
safety separately from ordinary execution.

Trace these to `_capabilities.io_violations/io_for/planning_for`,
`input_identity.resolve_dataset_binding`, `_verb_smoke_inputs`, `_verb_evidence`,
`artifacts`, `delta`, `continuation`, `config_strategy`, and `checks` in the
destination. Use only declarations those consumers accept and interpret.

Module-local `AGENT_ATOMIC_OUTPUT_PARAMS` can opt a compatible sink into existing
driver publication hooks; the actual reservation/finalization behavior must exist
and be tested. Do not claim safe overwrite, append, or resume semantics from the
declaration alone.

## Contract decisions that commonly matter

- Keys and scopes: top-level, segment items, metadata; alternatives, optional and
  branch-specific reads; guaranteed versus conditional writes. Protocol-owned
  adapter payload fields are not automatically configurable task keys.
- Input/output forms (`reads.accepts`, `writes.produces` and conditional forms)
  are separate from key guarantees, dependency gates and output paths. Trace each
  form's actual consumers and reachable native modes; a side-effect gate does not
  supply a form declaration. A persisted form alone does not prove atomic
  publication, checkpoint completeness or safe continuation.
- `ConditionalWrite.value_origin` distinguishes new values, same-key passthrough,
  augmentation and transformation. `invalidates_prior_writes` retracts stale
  guarantees before conditional replacements; `invalidates_keys` and actual key
  removal are different facts. Reuse the implemented semantics, never recreate them.
- Cardinality, task conversion and copied metadata/performance history must agree
  with every emitted child/aggregate. A batch-only or composite module needs its
  real dispatch/expansion path tested.
- Gates describe actual dependencies, disk paths, serialization, stable task-ID
  needs and lifecycle effects. `per_row_independent` is configuration-specific;
  1:1 cardinality does not prove delta safety. Bounded sources, shared filenames,
  corpus statistics or batch padding can violate it.
- Audio residency, sample rates, waveform/file fallback and channel policies are
  audio-specific. Preserve each module's historic defaults rather than imposing
  one default on the modality.

## Useful validation surfaces

Use the already installed Curator interpreter (substitute its absolute path for
`python`); do not create/sync an environment as part of migration.

```text
python -m nemo_curator.stages.audio.audio_agent discover
python -m nemo_curator.stages.audio.audio_agent describe StageName --params '{...}'
python -m nemo_curator.stages.audio.audio_agent.card_conformance
python -m pytest tests/stages/audio/<changed-module-test> -m "not gpu" -q
```

Verify public `agent.list_agent_ready_stages()` and both static and configured
`agent.describe_stage`. Import the fixture-driven `assert_agent_ready` test
utility from its definition in `_agent/_conformance.py`. The stage metaclass can
make class-callable signature inspection variadic. Use `stage_params`, the
actual initializer and legacy constructor calls to verify configuration
compatibility.
A global audit also reports orphan/uncarded stages and
`gate_unverified`; configured required-arg cases need explicit tests. WIP
`--allow-uncarded` is not completion evidence.

Reference tests include `_agent/test_catalog.py`, `_agent/test_conformance.py`,
`audio_agent/test_contract_resolution.py`, `test_card_semantics.py`,
`test_catalog_coupling.py`, `test_validate.py`, `test_scoped_quality_contracts.py`,
and upstream `test_capabilities.py`, under `tests/stages/audio/`.
Do not change coupling/baseline tests merely to admit unsupported behavior.

## Beyond audio

The evidence/approval/default-preservation/card-review process generalizes.
Audio package walking, `AudioTask`, the audio role vocabulary, residency and source
protocols do not. For example `text/filters/score_filter.py::Score` consumes and
returns `DocumentBatch`, exposes callable/DocumentFilter configuration, and has
model setup hooks. Its row scoring is not a waveform stage. An audio card and
borrowed mixin cannot establish discovery or callable serialization support for
that module. Assess the actual modality's entry points; if support is missing,
record framework work and pause affected integration instead of changing core.
