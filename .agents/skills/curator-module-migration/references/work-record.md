# Module migration work record

Keep one compact record per migration. Combine sections for simple modules; use
only rows relevant to the change. This record supports collaboration and review,
and does not add fields to the agent's card schema.

## Assessment

- Module/stages and owner goal:
- Input form (PR/branch/commit/path/supplied snapshot):
- Immutable source revision; destination revision; clean/unrelated working changes:
- Relevant historical pre/post revisions and comparison method; unavailable evidence:
- Public entry points and actual discovery -> configuration -> contract -> check -> executor -> result selection/verification chain:
- Native APIs to preserve; separately, managed routes/configurations and the source, documentation or explicit owner decision establishing each support promise:
- Implementation findings (file, symbol, revision, test/doc where relevant):

| Concern | Verified behavior | Evidence | Gap or owner question |
| --- | --- | --- | --- |
| Purpose and selection boundaries | | | |
| Native task families and public static/configured declarations; data/segment/metadata scopes and input alternatives | | | |
| Output guarantees, actual writes, retained fields, units, cardinality and provenance | | | |
| Adapter/schema families and identity/provenance representations | | | |
| Actual upstream emitted forms versus native reads, combined defaults and useful-result conditions | | | |
| Configuration, defaults, required args, supported values | | | |
| Useful computed/discarded results, fixed controls and emitted forms versus downstream requirements | | | |
| Lifecycle entry points, inherited capabilities, dependencies, model ownership, resources and worker sizing | | | |
| Errors, missing data, drops, side effects and paths | | | |
| Public discovery, contracts, cards, execution | | | |
| Independent eligibility, result-selection, completeness-proof and source-reconstruction consumers; required declarations beyond discovery/cards | | | |

For mode-dependent effects, use the assessment table to record each material
mode's active effects, configured declarations, interpreting consumers and useful
positive/refusal evidence. Keep mode-specific unresolved guarantees visible.

For nontrivial contract resolution, keep relevant rows of these short traces
before merging declarations. Record actual source and consumer evidence; the
traces add no agent schema fields or general inference machinery.

| Native call and role | Actual invocation and binding, function, receiver and arguments | Result actually consumed/enforced | Source evidence |
| --- | --- | --- | --- |

| Native alternative and guard | Consumer-enforced admission | Remaining requirements/effects | Native and consumer checks |
| --- | --- | --- | --- |

## Proposal and decision record

| ID | Required / optional / supporting / framework | Proposed change and benefit | Files/symbols and consumer | Default/compatibility impact; validation | Limitation if declined | Owner decision and answer reference |
| --- | --- | --- | --- | --- | --- | --- |

- Approved implementation scope (specific files/symbols or bounded areas):
- Every supporting integration addition, including facts outside `_agent`: consumer, why needed, why module-local information is insufficient, supported declarative interface or explicit governing authorization and target ownership, unchanged mechanism support, and why this is data rather than changed policy or logic:
- Core Python/framework work excluded from this scope:
- Optional items approved/declined/pending; delegated decisions, if explicit:
- Open correctness questions and affected work that must wait:
- Owner approval answer/reference and scope amendments:

Do not populate an approval from an assumption, elapsed time, or a generated token.
Show the proposal before asking for the decision, then record the actual answer.

## Card evidence ledger

| Card field / precise claim | Final implementation evidence at revision | Test / authoritative documentation / clarification | Limit or unresolved conflict | Card action |
| --- | --- | --- | --- | --- |

Omit unsupported claims or expose material uncertainty in a consumed caveat.
An owner's intended behavior does not override the executable implementation;
resolve the discrepancy through clarification or an approved change.

## Readiness and review

- [ ] Public discovery and unavailable-import reporting are verified; supported module-first and public-entry-first imports work in separate fresh processes without preloaded modules masking a cycle.
- [ ] Actual constructor configuration, non-default keys, branch-specific contracts and task types agree. Final public static/configured accepted and produced task families are recorded, with reasons for unknowns; wrapper metadata is checked separately from expanded leaves. Accepted input alternatives are distinguished from actual produced or retained task types with actual downstream consumer evidence; stage-alone admission does not establish composition.
- [ ] For newly composable key selectors, expected roles and actual emitted parameter, configuration-schema and resolved literal roles are recorded separately with their declaration sources. Passing conformance, serialization or one role channel does not close the others; unknown or conflicting meanings remain explicit gaps.
- [ ] Active/inactive key aliases preserve valid legacy behavior; writes/removals cannot destroy configured outputs or source identity. Final inferred/enriched roles retain the active field meaning when inactive selectors share its spelling; conventional carriers retained beside remapped ones do not authorize stale current-output reads.
- [ ] Cardinality, conditional/optional reads/writes, metadata and provenance agree with runtime logic. Guaranteed field presence remains usable at composition consumers even where values or producers are conditional, or the exact limitation is recorded.
- [ ] Retained/output-guaranteed fields are distinguished from actual writes across modes/subclasses/scopes, including supplied versus absent optional/defaulted fields; their type, role and producer provenance survive. A retained field that is also actively read keeps its required input meaning; compatible and wrong-role producers of the same representation are checked through actual admission and provenance consumers.
- [ ] Supported adapter/schema forms have source or authoritative-documentation evidence; omissions have an explicit semantic/safety reason or owner decision, distinct from unexecuted provider checks.
- [ ] Side effects, redirectable outputs, dependencies and resource facts are honest. Final destinations, including row/metadata/helper-derived names, remain contained under actual admission; an inside-root base directory alone is not proof. Native positive/escaping controls and the actual isolation consumer support the claim, or the affected managed route remains explicitly unproved/refused.
- [ ] Inherited capability and worker-sizing defaults agree with actual caller/driver/worker model ownership and lifecycle support; explicit worker requests retain their meaning, and unsupported routes refuse before destructive work.
- [ ] Where persisted state grants continuation/reuse authority, its semantic content satisfies the actual consumer; absent/empty/malformed state and legitimate empty results are distinguished across initialization, finalization and abort.
- [ ] Required terminal failures preserve committed output and owned cleanup authority, and reach the actual caller as failure or consumed incomplete state; nonessential best-effort cleanup is distinguished from required completion.
- [ ] Mode-dependent output, lifecycle, reuse and independence declarations follow active native branches at independent consumers. Useful ordinary modes have positive eligibility evidence alongside refused cases; unresolved guarantees remain scoped to their modes. Identity, randomness, state and repeated configured execution support equivalence claims; composite wrapper/leaf consumption is verified.
- [ ] Existing defaults and positional calls retain their behavior, including generated initializer callback timing/multiplicity for existing descendants.
- [ ] Normal execution and supported inherited batch/dispatch paths preserve missing/invalid-row errors, drops and sentinels; direct-method checks are not the only execution evidence.
- [ ] Public validation return/error outcomes and direct/batch processing are checked separately on the same valid and key-complete invalid values. Later processing rejection is not validator equivalence; changed rejection behavior or failure timing has an explicit decision, and unreached assertions remain visible.
- [ ] Within established managed scope, base/subclass input/output hooks, data/attribute scopes and task-type dispatch survive contract resolution and every new validation route. An admitted base type bounds supported concrete contexts; provider reachability is checked against material supported subtype compositions, not only the base's ancestry.
- [ ] Effective configured instances and agreed managed changes after construction match delegated contracts, actual native validation/execution and consumer admission; native mutation alone does not establish managed support.
- [ ] For in-scope delegation, effective declaration, construction and binding owners and helper results are traced. Relevant unchanged/changed-helper and composed controls agree with native validation and consumers; separately passing parts do not establish the combination. Actual invocation, rather than stored target metadata alone, establishes equivalence.
- [ ] Truthful declarations, unchanged descendants and equivalent forms already in managed scope remain supported; independently authored declarations are distinguished. Native compatibility does not automatically enroll additional customizations. Unmet approved positives remain open.
- [ ] Integration inspection preserves native construction and execution.
- [ ] Presence and value conditions are established for admitted native inputs through actual configured consumers. Probe returns/defaults or substituted carriers are not a scope proof; native accepted/rejected rows with equal keys/types are checked, and unmet requirements remain explicit.
- [ ] Approved enhancements are implemented; declined/pending ones are not smuggled in.
- [ ] Cards use the consumer's schema and all material claims have evidence.
- [ ] Operational card fields, including omitted/null defaults, are checked at each consumer independently of contract gates and prose caveats.
- [ ] Applicable output protocols are declared with consumer-recognition evidence, or have an explicit ineligibility reason; direct adjacency is not substituted for higher-level composition support.
- [ ] Independent enrollment/eligibility consumers are accounted for. For sources, supported artifact/saved-state reconstruction selects the correct reader, location and downstream suffix independently of ordinary binding; a source need not write that artifact itself. Necessary declarative facts match the approved scope and existing supported semantics; absent, blocked and untested paths are explicit. Reconstruction, reuse eligibility and resumed execution are recorded separately; core Python logic is unchanged.
- [ ] Claimed framework limits account for operational configured preconditions and useful supported subsets; effective requirements are compared under the configured policy, including equivalence across distinct raw declarations; actual admission fails closed without tightening legacy runtime validation.
- [ ] Output, conditional-effect and provenance declarations describe reachable behavior within admitted subsets; independent consumers preserve actual upstream producer identity.
- [ ] Separate critique records its reviewer and fixed snapshot; material findings have corrections, affected checks and reviewer recheck evidence, or remain explicitly unresolved.

## Validation and handoff

| Check and exact command/configuration | Revision/environment | Result (pass/fail/blocked/skipped/not run) | Evidence / remaining limit |
| --- | --- | --- | --- |

- Changes and reason, with file links:
- Approved/declined decisions and compatibility implications:
- Critique reviewer, fixed snapshot and evidence boundary; findings, corrections, affected checks, reviewer recheck and unresolved limits:
- Readiness level actually established:
- Runtime/model/scale behavior not verified and why:
- Remaining limitations and evidence gaps:
- Separate framework work required (consumer, missing mechanism, affected step):
- Owner's next action, only if needed:
