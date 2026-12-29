---
name: curator-module-migration
description: Help NeMo Curator module owners migrate existing modules into an agent framework through code and history analysis, owner-approved readiness changes, accurate capability cards, and integration validation. Accepts a PR, branch, commit, repository path, or supplied code. Use for module migration and assessment, not dataset curation or agent-core development.
---

# Curator module migration

Turn an existing module into a discoverable, configurable, validated, executable
agent capability while preserving the agent core. The complete audio implementation
is a worked reference, not a framework assumed to support every modality.

## 1. Establish the destination and evidence

- Resolve the supplied PR, branch, commit, path, or code to concrete files and an
  immutable source revision. Record the destination checkout revision separately.
  For supplied code, preserve an identified snapshot; ask where it belongs before
  implementation. For a bare commit, clarify whether it identifies a module or a
  change when the distinction affects scope.
- Read applicable repository instructions and inspect the working tree. Preserve
  unrelated work. Use read-only Git views or an isolated checkout for comparison;
  do not switch/reset the owner's working tree merely to inspect history.
- Resolve actual definitions and ownership through imports and source, including
  renamed/split files and re-exports. Runtime `__module__` can be a compatibility
  identity rather than the implementation location. A historical file can contain
  several independently owned stages; do not restore or replace its unrelated
  classes/helpers along with the target.
- Locate existing implementations, public agent entry points, `_agent`, cards,
  schemas, tests, and their consumers. Follow their actual imports and call sites.
  Read [integration-map.md](references/integration-map.md) for the audio reference
  and its revision-dependent boundaries. Inspect those source files before
  proposing changes; paths and prose alone are insufficient.
- Read [migration-evidence.md](references/migration-evidence.md) for historical
  comparisons. For relevant migrations inspect the recorded pre/post objects and
  the destination implementation. Obtain PR base/head SHAs when available; otherwise
  explicitly label landed squash parent-to-commit comparisons or equivalent local
  commits. A branch name, PR description, or cached status is not a historical diff.
  Do not fetch/reset/merge unrelated branches or assume this skill's snapshots are
  current. Record unavailable history and its effect on conclusions.
  In an explicitly blind reconstruction test, honor the evidence boundary: use
  the supplied original and shared consumers, and defer target post-change history,
  cards, tests and worked answers until the independent comparison. Do not retrieve
  the withheld solution through this skill's research references.
- Reuse the existing installed Curator environment or project image. Do not create
  or sync an environment without authorization. Scope this job as module development;
  any actual audio-corpus work must follow the checkout's audio-curation workflow.

## 2. Assess the module and integration gaps

Separate native compatibility from managed support before tracing extensions.
Record the native APIs to preserve, then the actual discovery, configuration,
contract, execution and result-verification routes establishing each managed promise, with source,
documentation or an explicit owner decision. Apply extension and composition
controls within that evidenced scope. Native Python callability or a representable
requirement alone does not promise automatic agent support for every wrapper,
rebinding or instance mutation. Preserve ordinary and inherited declarations
already supported by an agreed managed route; assess additional managed extensions
as optional scope rather than build generic contract-recovery machinery. Once a
positive is agreed, an absent mechanism leaves it unresolved: never narrow an
existing agreement or reinterpret a failed test to obtain a passing result.

Trace constructor validation, setup, processing, teardown, and composite expansion.
For stateful modules, trace each supported entry point's driver preparation,
worker setup/restarts, publication and cleanup separately. Inspect actual caller
arguments and ownership transfer; a convenience facade can prepare state that
ordinary execution never initializes. Check inherited operational capability
defaults at their consumers as well as module-owned declarations.
Identify which terminal operations are required for completion and how their
failures reach the actual caller. A successful write does not establish successful
finalization, publication or release of owned state.
Where persisted state authorizes continuation or reuse, follow the actual
consumer's completion semantics, not only file existence or snapshot equality.
Distinguish absent, malformed or empty state from valid completion, and a
legitimate empty result from a nonempty artifact lacking proof. Trace how
initialization, active work, finalization and abort establish or invalidate that
authority before promising continuation.
Follow inherited and overridden hooks as part of the public behavior. Generated
initializers can start calling an existing descendant hook when a parent gains
that hook; check callback timing and multiplicity as well as positional fields.
New contract
resolution and mode-specific validation must retain additional required inputs and
declared output guarantees from base classes and supported subclasses, across data fields,
task attributes and task-type dispatch. Rebuilding a specification from only the
module's known carrier keys can silently discard those declarations even when the
unextended stage works.

Resolve contracts against the effective configured instance, including supported
changes after construction. A trusted declaring class or constructor state does
not establish that later runtime requirements or validation still match a delegated
contract. Trace native validation and execution from each supported entry point.
Carry caller-enforced requirements through delegation and assess output guarantees
on every return path, including rows retained after a delegated failure.
Trace each invoked operation through its actual lookup, binding and call
implementation. Stored target attributes or wrapper labels do not establish
which code executes around that target. For material delegation, record the call's
role, effective function/receiver/arguments, and how the native caller uses its
result. Resolve recoverable declarations at their
actual provider; assess validation and execution ownership at their own calls.
A declaration provider may differ from the instance performing the processing.
Where admission accepts a base task family, treat that type as an upper bound
over supported concrete contexts. Its own resolution order or pairwise ancestry
does not establish which declared provider can win in a composed subtype. Trace
material supported contexts through the native dispatcher. A wider bound does
not make every declared alternative reachable; retain exclusions established
by the actual dispatcher and admission before combining requirements. Carry
effective requirements and effects into admission, or state the exact unsupported subset.
Use existing scope mechanisms rather than a general type analyzer or substituted
probe tasks.
Distinguish caller-enforced requirements and output declarations from hooks merely
present on a delegate. Matching configuration, class or entry-point identity does
not transfer native outputs or effects to changed execution.
Follow supported compositions of binding, callable wrapping and
delegation to the effective function, receiver and arguments; inspecting one stored
layer is not enough. A native function bound to another instance can use different
configuration. Distinguish I/O declarations from added validation conditions. A
changed callable identity alone does not demonstrate additional requirements. Use
supported spec-returning declaration hooks and their returned requirements in the
actual task contexts, including representable owner-defined implementations.
Assess boolean validators and execution overrides separately; declaration-hook
identity alone does not establish unsupported behavior. Report data-dependent or
scoped requirements that cannot be represented rather than silently dropping them.
Separate expressibility from recovery: an equivalent hand-authored contract
proves the requirements fit the schema, not that configuration-time description
can recover an arbitrary task-dependent hook without a task. Establish an existing
declaration provider or task-aware consumer that exposes the requirement's supported
scope; otherwise keep that recovery obligation unresolved.
Distinguish field presence, declared types and value conditions before treating
a requirement as established. Schema membership does not establish presence, and
a read set or compatible type does not establish a condition on the supplied value.
A returned declaration for a probe task establishes that observation, not its scope
over admitted native inputs. Default, fabricated or substituted carriers can change
native access, type or identity branches; a probe returning without error does not
prove that other requirements are absent. Trace the actual declaration rules and
how construction, execution, transfer and consumer-enforced admission establish
each requirement. Represent it or refuse the affected resolution without changing
native behavior. If no existing mechanism establishes the required scope, record
the unmet owner requirement and pause that step. Do not turn the migration into a
general code-analysis or synthetic-execution engine, or count an unresolved step
as successful integration.
Exercise the module's supported delegation path through actual native validation
and consumers, with positive and negative controls; represent changed requirements
or refuse the affected resolution without tightening native behavior. Preserve
truthful explicit declarations, their supported unchanged descendants and
behaviorally equivalent forms accepted by native execution. Inspection added for
integration must preserve native construction and execution, rather than introduce
restrictions unrelated to the contract. Do not require forwarding code merely to
recover representable behavior. Distinguish this from an independently authored
contract that never delegates to the module.

An output guarantee is not proof of a new write. Check unconditional field
presence separately from conditional value and producer alternatives at their
actual consumers. Keep those guarantees separate from possible output forms and
operational effects. Determine each declaration's certainty from its independent
consumers, including what absence permits or bypasses. A possible-effect marker
need not promise a new value on every row. Correcting field provenance must not
erase an independently required effect or representation declaration. Verify both
the supported route and a relevant refusal at the consuming boundary. Omission from required inputs does not establish absence.
For optional/defaulted fields, trace supplied and
absent cases separately, then combine effects across admitted paths. An
initialization branch must not erase a retained value's upstream meaning. Compare
type, role and producer at actual consumers, including a wrong-consumer negative
for a supplied value. Use existing passthrough mechanisms; report unresolved
guarantees rather than assign new writers, invent roles or hide outputs.

Separate a field's active read requirements from its retention effects. An
unchanged value may still be consumed by an operation that requires a known
meaning; suppressing an inferred output role must not erase that input constraint.
Derive requirements at the effective reader, then preserve upstream meaning and
producer within the compatible admitted cases. If the existing contract cannot
express both the required input meaning and the final value, report or refuse the
affected resolution without weakening admission or relabelling the output.

Use the actual supported scope model; if it cannot express an attribute or other
scope, report that framework limit instead of relabelling it as metadata or data.
Map task types, all input/output scopes, key remapping, metadata, cardinality,
optional branches, errors/drops, external dependencies, resources, and side effects.
Review the formats used by likely upstream and downstream stages in
[Compatibility with other Curator stages](#compatibility-with-other-curator-stages).

For support spanning adapters or schema families, inspect the actual metadata and
value forms carrying the promised guarantee. A whitelist of familiar field names
does not establish support for the family. Use adapter source or authoritative
documentation to distinguish equivalent strong identifiers from weaker lookalikes;
preserve justified safe forms or resolve a narrower scope with the owner. Keep
unexecuted provider/runtime checks separate from known representation omissions.
Include required args, supported values, defaults, positional compatibility,
output identity, file overwrite/append behavior, and configuration-dependent gates
where material. Inspect implementation logic and tests, not names/docstrings alone.

For remappable keys, map reads, writes and removals in their actual order for each
mode. Derive activation from the full configured branch conditions; an enabled
option may be inert under another setting. Check aliases across active inputs,
retained carriers, metadata and output paths, including configurations that make
keys inactive. Include conventional carriers retained alongside remapped ones.
A transform can preserve their physical values while invalidating their meaning
as current outputs. Check each spelling at its consumer; retract stale guarantees
without deleting legitimate source provenance. If replacing a nested container,
check a surviving sibling with the same leaf name. Verify that admission and
lineage distinguish the two parents before claiming selective invalidation. Check final consumer-visible
metadata after parameter inference or enrichment. Check parameter roles in static
discovery and emitted configuration schemas separately from configured literal-key
roles because those builders may consume different declarations. If a supported
descendant overrides some roles, follow the actual lookup and fallback rules.
Use the same effective declaration for selecting and reading entries and check
an unaffected inherited parameter through the final schema. For active declared
inputs, carry known field roles and local overrides from the effective declaration
provider along with its recovered requirements, including inherited and remapped
fields. The caller need not expose that provider's selectors. A missing literal fallback is not evidence that
this meaning is unknown; an explicit placeholder can override stronger derived
metadata. An inactive selector must not overwrite an active aliased field's
meaning. A parameter can be valid individually yet destructive in
combination. Preserve working legacy remappings; use existing configuration
validators where appropriate rather than reject all aliases.

Before declaring a configuration unrepresentable, keep each native alternative's
guard with its requirements and effects. Derive a useful admitted subset from
the supported contexts and preconditions existing consumers can enforce. Select
those conditions before combining alternatives: prune paths they exclude, then
combine remaining requirements and evaluate guarantees across the paths still
reachable. A common valid subset need not express every branch distinction, and
its preconditions need not already be required by a native input hook. Preserve
native validation. Recompute reachability after all admission conditions are
chosen. Retain output and effect guarantees only when every remaining output path
establishes them, and check roles and producer lineage at each independent
consumer. Exercise a native positive member and an unmet-condition negative through
the actual consumers. Field presence alone does not establish a value condition.
Keep the full approved runtime scope and report partial integration explicitly.

Review output, conditional-effect and provenance declarations across all paths
remaining under configured admission. Retract upstream guarantees for any field
that a reachable admitted path can remove or repurpose. Distinguish possible from
unconditional removal using existing consumer mechanisms. For fields common to
several paths or effective owners, compare final scope, value/type, role and producer
after ordered assignments; matching key names alone do not establish common meaning.
Independent interpreters may not apply another consumer's input preconditions.
Branches supported only by the broader native API must not declare new writes or
producers for retained values in the admitted subset. Preserve the full native API
and prove actual producer identity at each independent consumer.

Trace an actual proposed configuration through discovery -> constructor/schema ->
resolved contract -> compatibility checks -> executor. Check optional dependency
import failures, public exports, serialization, and model loading boundaries.
Classify native constructor arguments through their actual configuration,
serialization and lifecycle consumers. Preserve native injection and supported
serialization or reconstruction routes; use existing module-local declarations
to keep runtime-only state and collaborators out of emitted parameters, schema
and card parameter lists.
For composites, inspect configured leaves and determine whether each consumer reads
the wrapper, expanded delegates, or both. Assurance at one boundary does not
establish guarantees at another.
For another modality, identify its actual task/executor/registry support first;
do not rename text/image/video payloads into audio or import audio-only conventions
to make a missing integration appear supported.

For optional enhancements, inspect useful results already computed but only
logged or discarded, fixed processing choices, and the fit between emitted forms
and likely downstream inputs. Trace existing conversions and shared helpers.
When annotations leave a useful consuming step unavailable, assess a conversion
route or an option to emit consumable items, or explain its exclusion. Check actual
meaning, scope and compatibility before proposing exposure; changed cardinality,
identity and lifecycle remain separate owner decisions. Include relevant
opportunities alongside new modes without exposing every intermediate or constant.

Report findings using the compact [work record](references/work-record.md). Attach
file/symbol/revision evidence to material claims and classify each proposed change:

- **Required readiness:** declarations, configuration exposure, accurate contracts,
  supported integration metadata, and tests needed by existing consumers.
- **Optional enhancement:** new input forms, annotate/filter modes, fan-out, output
  controls, or other behavior beyond the existing module.
- **Supporting integration:** necessary declarative additions and public exposure,
  with the consumer and reason a module-local solution cannot suffice.
- **Unrelated/framework work:** exclude from migration implementation; describe
  separately when it blocks integration.

Do not classify a historical refactor or feature as required simply because it
landed in a migration PR. Explain the minimum useful migration if all optional
enhancements are declined. Ask focused questions about correctness gaps; owner
expectations that conflict with executable behavior must be resolved explicitly.

### Compatibility with other Curator stages

Trace a representative existing producer for the inputs and an existing
consumer for the outputs, where applicable. Use their configured code and
tests to establish which formats they emit and accept. Prefer shared formats
already used by those stages when the module was designed for a specific use case.

- Compare the task or carrier type, fields and nested shape, value types, units,
  encoding or layout, and required metadata. Include missing and empty values,
  identity and provenance when they affect consumption. Assess input selectors
  and output formats independently. Check that path or identifier conversions
  preserve their meaning.
- Recommend the smallest change that enables the intended composition. Use
  existing configuration or remapping when the values already match. For a
  genuine representation mismatch, prefer an existing Curator conversion or
  propose a narrow adapter or explicit opt-in format. If the receiving operation
  yields an empty result, assess whether an established conversion would make
  the composition useful. Record what already composes, the concrete mismatch,
  and any loss or change in meaning.
- When a native source cannot bind directly, consider an explicit step that
  prepares raw records in a supported format and a stage-owned wrapper that
  reuses the native transformation in the recipe. Record which work still
  runs inside the agent. If only precomputed results enter the recipe, report
  that narrower workflow. Compare the adapted route with the native outputs
  and a representative invalid input.
- Treat format changes as owner decisions. Preserve existing defaults, native
  behavior, and purpose-specific payloads. Make conversion, failure handling,
  and backward compatibility explicit in the proposal. In a recommendation-only
  assessment, document the proposal and its verification needs. When validating
  the proposed path, run a representative produced value and a relevant
  incompatible shape or unit through the actual receiving operation. Show
  evidence beyond field names or planner admission. Identify any source-only
  assessment and record declined options or remaining limits.

## 3. Agree on the implementation scope

Present optional enhancements individually: benefit, affected behavior/files,
default and compatibility impact, validation, and the limitation if declined.
When an enhancement introduces a new input/output form, specify the accepted
representations and conversion/error policy in its scope before implementation.
Record public input-validation outcomes separately from direct and batch processing.
Use the same valid and key-complete invalid values at these boundaries: a later
processing exception does not establish that a validator rejects the input.
Make a change in rejection behavior or failure timing explicit in the owner decision;
do not infer that exception-policy approval also waives a validation difference.
Ask the owner to approve or decline them. Present the mandatory readiness scope
and each necessary `_agent` addition, with its consumer and boundary rationale,
and obtain implementation approval. These decisions can be collected together.
Record the owner's actual answer and approved file/symbol scope before editing
module or integration files. Analysis and preparing this proposal need no new
approval. Reuse explicit decisions already given; a broad migration request alone
does not select optional features or approve an unspecified scope.

Pending answers are not approval. Continue independent analysis while waiting.
If an owner delegates optional choices explicitly, record that delegation and
the choices it authorizes. Reopen approval only for a material scope change.

## 4. Implement within the boundary

Prefer module files, their tests, and cards. Preserve legacy defaults and positional
slots; use the established keyword-only pattern for new dataclass knobs where
needed. Keep optional dependencies optional and avoid import-time model execution.
Use existing contract helpers rather than duplicate core inference logic.
Resolve source identity, provenance and output naming before repurposing their
input keys. Check that later cleanup cannot remove a newly produced field and
that failure paths match the declared behavior. Reusing an output helper does not
prove the caller supplied the right source value or ordered its mutations correctly.
Before declaring disk outputs redirectable, trace the final destination, including
names derived from rows, metadata or delegated helpers. A configured directory
inside an isolated root does not prove containment when later path components can
override or escape it. Check admitted ordinary and escaping names through the
actual isolation consumer and destination construction; intercept the final write
boundary when needed. Preserve native behavior and declare uncertainty or refuse
the affected managed route when existing admission cannot establish containment.

Assess reuse and independence for existing and new effects in each materially
different configured mode. Include constructor-injected collaborators in that
configuration inventory. For a positive operational gate, establish the relied-on
collaborator behavior, use an existing narrower admission/uncertainty declaration,
or leave that guarantee unresolved; native injection support alone is not proof.
Trace output materialization, setup-only effects,
identity, randomness, shared state and bounded selection at their actual consumers.
Separate row independence within a configured run from lifecycle ownership and
repeatability across runs or assets. A per-worker resource, cache or mutable
identifier alone does not establish inter-row dependence; trace whether one row
reads state or data changed by another. Where a supported guarantee is established,
check consumers that require its explicit declaration as well as consumers that
infer it when absent. A passing inference path does not establish that both expose
the same useful capability.
Establish dependence separately for modes that omit a shared-state branch. Check
useful positive eligibility alongside refusals, and record unresolved guarantees
per mode. Row-local math alone does not establish identical logical output rows
across batch/corpus membership. A card warning cannot supply a gate another
consumer trusts; support equivalence claims with repeated configured execution.

An inherited capability default can allow an unsupported route independently of
a contract gate or card. Preserve valid legacy entry points, but do not transfer
their destructive lifecycle policy into a new managed route without approval.
For unsupported routes, use supported module mechanisms to refuse before
destructive work, or report an unresolved readiness block. A prose caveat cannot
disable an operational opt-in; do not assert support just to satisfy a consumer.

Distinguish required terminal work from nonessential best-effort cleanup. If a
required step fails, preserve committed data and enough owned authority for safe
cleanup; do not discard that authority or claim successful completion while the
required protocol remains incomplete. Surface the failure, or expose an incomplete
state that the actual caller consumes. Logging a warning alone does not supply
that signal. This does not require making every cleanup error fatal.

Minimal additions in `_agent` or sibling integration files are allowed only for
required integration information supported by an existing consumer and included
in the approved scope. A Python file may contain both data and logic: judge the
exact symbol and its downstream effect. A new mapping to an existing semantic
role may be declarative; changing
discovery traversal, validation rules, role interpretation, wrapping, or execution
is core behavior. Prefer existing module-local declarations when they suffice.
Check independent enrollment consumers as well as discovery and cards. Trace
backward from public result selection and acceptance to the artifact/source and
the proofs those consumers require. Recognizing an output path, selecting a
per-item result and proving its completeness can be separate decisions. Where
applicable, check a supported recipe with another output-producing stage; successful
local execution alone does not establish which result reporting will use. Exercise
metadata-only consumers separately when full execution is unavailable. For sources,
also trace supported reconstruction from a persisted artifact or saved state:
ordinary construction and dataset binding do not establish which reader and
location parameter that route selects. A reader can consume an artifact it never
writes. Check the reconstructed recipe and an unsupported-form control; keep
eligibility for reuse and full resumed execution as separate claims. Use an
existing declarative extension interface, or the governing task's explicit scope
for target-owned integration facts, and record that authority and ownership.
A closed core support-policy gate is otherwise separate framework work. Generic
semantic fit, passing fixtures and ordinary module-owner approval alone do not
authorize changing it. Any permitted fact still needs supported semantics and
precise implementation scope; collection syntax is not evidence of permission.
Do not add meaningless roles or mark composable outputs internal to silence a check.

**Never modify core Python implementation logic, including orchestration,
planning, execution or validation rules inside `audio_agent` or elsewhere.** Do not broaden
a support policy, add unsupported membership or special-case behavior, weaken a
check, monkeypatch a consumer, or use a card to claim unsupported behavior.
Declarative cards under `audio_agent/knowledge/cards` are allowed; changing their
schema/parser is not.
Historical #2482 core changes explain the framework and do not authorize new ones.

When existing mechanisms cannot express or execute the module, pause that affected
integration step. Report the missing framework capability, failing consumer, and
required separate work. Continue independent approved module work where useful;
do not claim the blocked module is integrated.

## 5. Author the card from the final implementation

Read [card-review.md](references/card-review.md) and the destination's actual schema
and conformance implementation. Produce one card per discoverable stage as required
by that consumer; a module with multiple stages may need several cards. Use only
recognized fields and truthful supported declarations.

Maintain a claim-to-evidence ledger in the work record, outside the card unless
the schema supports it. Verify input/output shapes and units, defaults, parameter
values and interactions, constraints, missing/error behavior, dependencies,
resources, composition, and meaningful exclusions. Include output meaning and
scope across nesting/fan-out/aggregation. Unknowns stay omitted/null with visible
caveats in consumed fields; never hide limitations only in YAML comments.
Check how operational consumers interpret omitted and null fields before using
them for uncertainty: absence can grant positive trust. Trace each independent
contract and card declaration to its consumer; one correct gate or prose caveat
does not supply another consumer's missing declaration. Where a static field
cannot express configuration-dependent behavior, use a truthful conservative
declaration and explain the narrower cases.
Distinguish observed capabilities from proposals and unresolved expectations.
Schema honesty labels do not establish evidence. Do not invent confidence scores,
benchmarks, supported models, presets, or guarantees.

Check completeness as well as unsafe claims: omitting a declaration can hide an
otherwise supported capability from selection, composition or lifecycle consumers.
For material outputs, determine whether existing consumer protocols apply and
record either the evidence-backed declaration or the reason for ineligibility.
Successful direct producer/consumer execution does not prove that a higher-level
consumer recognizes the pair. Declining an inline feature does not settle the
readiness declarations needed to expose existing behavior through composition.

## 6. Validate, critique, and correct

Start with ordinary supported modes at their actual consuming workflows, then
extend meaningful checks to material representations, remaps and supported
customizations. Select branch distinctions relevant to the approved behavior,
without an exhaustive parameter product. Record a compact map from those modes,
representations and key mappings to effective inputs, produced format, independent
interpreting consumers, and validation evidence. Inspect their resulting dependencies and
producer provenance as well as admission. Check final emitted meanings after
aliasing and overwrites. Preserve native branch-specific data defaults and verify
relationships between converted values. Reuse representative branch-discriminating
accepted and rejected carriers through native entry points and each independent
configured consumer; separate native negatives and consumer positives can miss an
admission mismatch. For ordered alternatives, derive these carriers from the actual
precedence and guards, including a conflicting or incomplete preferred alternative
alongside a usable fallback. Compare outcomes at each boundary; a preference hint
does not establish guarded admission. Record value conditions that the consumer
cannot check rather than imply complete validation. A default-only composition or generic
serializer does not validate a changed layout. Record explicit limits where the
intended consumer cannot support it:

1. Compare baseline and final defaults, positional calls, outputs, and error/drop
   behavior through actual constructor calls and execution. A metaclass or wrapper
   can make a class's inspected signature variadic; use the framework's parameter
   schema and the actual initializer for diagnostics rather than changing code or
   weakening compatibility checks to satisfy misleading introspection. Test custom
   key mappings and relevant mode/branch combinations.
   Include representative active/inactive key aliases, output-removal interactions
   and source-identity preservation across in-place transforms. Check these through
   actual stage behavior, not only constructor acceptance or default contracts.
   Where the API exposes extension hooks, exercise a small subclass/override with
   additional input and output data/attribute declarations across the new routes;
   compare the resolved contract and runtime validation, not only the base stage.
   Include an unchanged descendant of a truthful declaration for behavior installed
   during construction, alongside changed hooks and correctly declared customizations.
   Where native entry points delegate to overridable helpers, include unchanged
   and changed-helper controls even when the entry-point bindings still match.
   Compare these controls through native validation and each actual configured consumer.
   Exercise a material composition of otherwise supported mechanisms as well as
   its parts. Where material, use an equivalent native route as a control; compare
   returned requirements, final value meanings and possible deletions through the
   configured consumers. Separately passing parts do not establish the composed path.
   Keep these controls bounded to actual source and approved scope.
   Verify approved compatibility promises with positive controls as well as rejection
   controls. A conservative refusal remains a coverage gap when that native form was
   approved for agent use.
   For newly inferred or changed requirements on values, compare representative native
   accepted and rejected rows sharing keys and value types through the actual
   configured consumer. Use an existing consumed mechanism or refuse the affected
   resolution when the added requirement is unexpressible; do not reduce it to field
   presence.
   Trace the normal execution entry point and supported inherited batch/dispatch
   wrappers. Compare missing/invalid-row outcomes through those paths: a wrapper
   may validate before calling the processing method and turn a legacy drop or
   sentinel into an exception. A stronger planning contract does not authorize
   tightening runtime validation, and direct-method success alone does not prove
   lifecycle compatibility.
   For stateful changes, check the supported caller -> driver -> serialized worker
   -> finalize/abort flow and inherited capability gates. Verify that unsupported
   configurations refuse before destructive work; a working facade alone does not
   establish the ordinary entry point's safety.
   Exercise a representative required terminal-step failure as well as the happy
   path. Check retained outputs, caller-visible outcome, completion state and owned
   cleanup authority together; a caught exception can otherwise conceal failure.
   For sinks that defer publication, trace the agent's post-run call to the
   native finalizer and check for the promised artifacts or completion state.
   Reuse an existing stage hook where it fits. A worker receipt or a successful
   manual finalizer call alone does not verify agent publication.
2. Verify public discovery, constructor schema, configured contract, required args,
   and dependency-unavailable diagnostics. Static metadata is not resolved I/O.
   Inspect accepted and produced task families in the final public static and
   configured contracts. Where native entry/exit flow establishes those types,
   carry them through the existing declaration mechanism even when a legacy
   generic base is unparameterized. Give an evidence-backed reason for unknown
   types. Check wrapper and leaf declarations separately: rejection after
   composite expansion does not establish the wrapper's metadata. Preserve
   native admission and configuration behavior.
   For execution settings such as batch size or worker count that the agent
   applies after construction, check the effective values on the built stage.
   Compare a supported setting and a representative invalid override with
   native validation or limits. Report any bypass as a managed configuration gap.
   For source stages, validate one recipe per materially different selector form
   through the public agent entry point. Follow native parsing, including any
   deferred expansion or precedence, and compare the actual selected inputs
   with the agent binding. If the binding cannot represent that selection,
   report the managed route as blocked and preserve the native configuration.
   Check module-first and public-entry-first imports in separate fresh processes
   where both are supported. Preloaded modules can mask a new circular dependency;
   trace package initialization and export edges as well as the direct imports.
3. Run the existing conformance/contract and card gates plus targeted module tests.
   Include real configured producer/consumer composition, task compatibility,
   metadata and file side effects. Use the checkout's GPU markers separately.
   Distinguish accepted input alternatives from actual produced or retained task
   types and verify those declarations through actual downstream consumers;
   stage-alone admission does not establish composition.
   Include a negative composition that must remain rejected after a field is
   retained. Check its type/role and producer provenance, not only key availability
   or a successful chain; retained known meaning must not become unknown and
   silently allow a wrong consumer.
   Derive rejection controls from each consumer's actual compatibility relation,
   including its direction and accepted specializations. When a provider and an
   active native reader both constrain the same field in the same scope, test
   their requirements together. A narrower role can supply the combined
   requirement when it satisfies both under the actual consumer relation. Verify
   the compatible, broader-only and unrelated inputs through the configured
   consumer. Trace which reads are active before combining them, and preserve
   independently established write meanings. Keep compatible variants
   as positive controls; different declarations alone do not establish incompatibility.
   Verify the validation helpers' actual exports before using them: a public
   discovery facade need not re-export developer-only fixture/conformance helpers.
   Use their existing definitions; do not add facade aliases or core changes to
   repair a test's mistaken API assumption.
4. Where feasible, execute a bounded representative pipeline in the approved
   environment through the real agent/executor. Isolate outputs; follow any corpus,
   smoke, resource, and execution approval requirements. A fake-model contract test
   can validate structure but does not prove model correctness or production execution.
5. Perform a **separate critique pass** over the final diff, approved scope, card
   ledger, and configured flow. Check defaults, compatibility, incorrect selection
   risks, missing limitations, unnecessary complexity, every `_agent` edit, and
   unchanged core Python logic. For material contract, compatibility or lifecycle
   changes, delegate this review to someone who did not author the change; use a
   fresh read-only subagent when available. Provide a fixed revision/diff, original
   behavior, approved scope, source/tests/card ledger, actual consumers and raw
   validation evidence, without the author's self-assessment or intended fixes.
   Pause author edits and runtime during review. Challenge new integration
   restrictions with compatibility cases derived independently from the native
   caller, beyond the author's examples. For a refused form covered by the agreement
   and accepted by native execution, check whether refusal follows from an actual
   framework limit or the new integration check. Use an equivalent truthful
   consumer control where feasible; a local resolver error alone does not
   establish a framework limitation. An unrecovered approved positive stays
   open even if a useful subset passes. Correct substantiated issues
   within approved scope, repeat affected checks and have the reviewer assess the
   corrected delta and evidence before calling findings resolved. Obtain a scope
   amendment before expanding the agreement. If independent review or recheck is
   unavailable, retain the separate critique and record that limit; do not claim
   the independent gate completed.
   In an explicitly blind evaluation, this reviewer has the author's evidence
   boundary. Keep external evaluator findings and withheld target-ready artifacts
   outside this correction loop. A later material external finding remains a failed
   attempt; refine generically when warranted and rerun from the pristine original.

Never report runtime success from static inspection. Distinguish passed, failed,
blocked, skipped, and not-run checks with commands/configuration/revisions and
reasons. Attribute pre-existing global audit failures rather than silently waiving
them or changing unrelated modules. Run applicable repository hooks before a
commit/PR submission. Use [validation-cases.md](references/validation-cases.md)
when evaluating changes to this skill itself.

## Completion

Use the final section of the work record: what changed and why; owner decisions;
module/card/integration paths; validation evidence and limits; unresolved claims;
and separate framework work, if any. Mark readiness only to the level demonstrated
(assessed, implemented, mechanically validated, execution verified, or blocked).
The final diff must match approved scope, cards must match final behavior, and no
material review gap may be described as resolved without evidence.
