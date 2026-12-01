# Rebuilding the Preprocessing Module

Status: ready-for-agent

## Problem Statement

The preprocessing design spans several partially overlapping contracts for
configuration, preparation stages, policy decisions, signal metadata, feature
layout, source lineage, and validation folds. This makes it difficult to
implement or test preprocessing as one reliable workflow. In particular,
users need explicit and validated declarations; fitting decisions must not
silently use held-out observations; gaps and measurement-segment boundaries
must not be crossed when creating lags; and categorical channels must retain
the identity of their original cause.

The current implementation and existing public contracts do not yet express
all of the agreed target behavior consistently. This specification consolidates
the resolved preprocessing-rebuild decisions into one implementation target.

## Solution

Provide one high-level preparation workflow with an explicit fit/transform
lifecycle and a functional `prepare_data(...)` entry point. The workflow
normalizes user declarations, applies transformations in a defined order,
records removals and source lineage, and produces prepared matrices and
metadata that preserve each original signal's analytical identity.

Preparation must fit data-dependent decisions only within the configured fit
scope, never infer signal types or process relations, and never carry lag
history across measurement segments or dropped-row gaps. It must expose
preparation folds and scopes to optimization without owning the optimization
loop.

## User Stories

1. As an analyst, I want to declare a value type for every signal, so that
   preprocessing never silently guesses a signal's meaning.
2. As an analyst, I want to declare one value type for all signals or map
   types to signal lists, so that I can express homogeneous and heterogeneous
   datasets clearly.
3. As an analyst, I want incomplete, overlapping, or unknown signal-type
   declarations rejected, so that every signal has exactly one explicit type.
4. As an analyst, I want process roles declared independently from analytical
   causes and effects, so that process meaning is not confused with model
   participation.
5. As an analyst, I want to assign multiple process roles to a signal and
   default omitted roles to `process_variable`, so that role metadata supports
   real process descriptions without changing analytical roles.
6. As an analyst, I want continuous, binary, and count values validated
   against their declared type, so that invalid data is caught before model
   preparation.
7. As an analyst, I want mixed target types rejected, so that one multi-output
   model has a well-defined target family.
8. As an analyst, I want non-continuous targets to use identity scaling by
   default, so that scaling does not change their value semantics.
9. As an analyst, I want categorical predictors explicitly one-hot encoded,
   so that category codes are never treated as numeric measurements by
   default.
10. As an analyst, I want missing categorical values and categories unseen
    during fitting to fail clearly, so that the fitted feature schema remains
    valid and predictable.
11. As an analyst, I want all channels of a one-hot signal treated as one
    original cause, so that its source-to-target Granger effect is tested
    jointly rather than as unrelated category effects.
12. As an analyst, I want continuous signals stationarized before categorical
    encoding and lag preparation, so that each transformation receives the
    intended representation.
13. As an analyst, I want non-continuous signals and one-hot indicators kept
    out of continuous scaling, so that transformations preserve their
    semantics.
14. As an analyst, I want one ordered preparation pipeline for fitting and
    transforming, so that stage execution and fitted state cannot diverge
    between a unified and a legacy staged workflow.
15. As an analyst, I want configured process and algebraic relations kept
    separate from model weight constraints, so that declarations have
    unambiguous meaning.
16. As an analyst, I want relations declared in configuration rather than
    inferred, so that the analysis does not present unverified relationships
    as facts.
17. As an analyst, I want policies to propose role and lag-search changes
    without mutating preparation state, so that policy decisions can be
    checked before application.
18. As an analyst, I want policies applied in configured order, user overrides
    to win with warnings, and contradictory policy proposals to fail before
    application, so that preparation changes are deterministic and atomic.
19. As an analyst, I want policy removals reflected in applicable analytical
    roles and recorded with removal metadata, so that downstream results
    explain which signals were excluded and why.
20. As an analyst, I want removed signals restored using the established
    reason-based behavior, so that output shapes remain complete without
    inventing results.
21. As an analyst, I want duplicate and redundant signals copied only from an
    explicit representative, so that restoration cannot choose a substitute
    silently.
22. As an analyst, I want Granger metrics never synthesized from relations or
    other signals' results, so that reported effects remain grounded in
    tested model outputs.
23. As an analyst, I want complete rows separated into contiguous runs after
    row dropping, so that lag history never crosses a missing-data gap.
24. As an analyst, I want each prepared run linked to its original measurement
    segment, row positions, and index labels, so that split membership and
    result provenance remain traceable.
25. As an analyst, I want runs too short for lag history to be skipped while
    usable runs continue, so that one short fragment does not invalidate
    otherwise usable data.
26. As an analyst, I want preparation to fail only when no usable rows remain,
    so that the error reflects whether analysis can actually proceed.
27. As an analyst, I want whole-measurement-segment holdout retained and
    expanding chronological folds added within segments, so that validation
    respects time order and segment boundaries.
28. As an analyst, I want preprocessing fitted separately inside each
    training fold, so that validation observations do not influence
    preprocessing decisions.
29. As an analyst, I want original fold assignments preserved when rows are
    dropped, so that preprocessing does not redefine the validation design
    to compensate for data loss.
30. As an analyst, I want prepared-row random splitters and their aliases
    removed, so that the supported validation options do not encourage
    leakage-prone random splitting.
31. As an optimization workflow, I want immutable preparation folds and fit
    scopes, so that I can own model fitting, prediction, and metric evaluation
    without preprocessing owning the optimization loop.
32. As an analyst, I want optimization to use predictive validation metrics
    rather than Granger p-values or graph recovery, so that model selection
    measures predictive performance rather than causal claims.
33. As an analyst, I want validation metrics averaged equally across targets
    and walk-forward folds by default, with the configured objective able to
    define aggregation, so that reported optimization scores have explicit
    aggregation semantics.
34. As an analyst, I want a final fit on all available data clearly identified
    as a final fit rather than independent validation, so that fit and
    evaluation results are not conflated.

## Implementation Decisions

- Keep one high-level `DataPreparer.fit/transform` workflow and the
  `prepare_data(...)` convenience entry point. Transform each stage in order
  as the pipeline proceeds; remove the duplicate legacy staged executor.
- Use this preparation order: align inputs; impute; perform checks and policy
  decisions; apply the decisions; remove remaining constants and exact
  duplicates; stationarize continuous signals; one-hot encode categorical
  predictors; then fit or construct lags. Imputation precedes checks.
  Stationarization precedes one-hot encoding and lag-selection fitting.
- Accept exhaustive `signal_types` declarations either as a single type
  applying to every signal or as a type-to-signal-list mapping. Do not infer
  types. Validate continuous values as finite, non-boolean numeric values;
  binary values as booleans or exact `0`/`1`; and count values as
  non-negative integers. Reject mixed target types.
- Accept `process_roles` as `{role: [signals]}`. Signals may have multiple
  process roles; omitted signals default to `process_variable`. Keep process
  roles distinct from analytical `VariableRoles`.
- Normalize signal types and process roles for `PreparedData` and
  `ModelInputSpec`. Keep `PreparationContext` data-only in `core`. Retain
  `PreparedData` fields only when downstream consumers use them.
- Use a separate fitted one-hot encoder with full encoding (no dropped
  reference category). Missing values and unseen categories are errors.
  Identify encoded channels through `FeatureIdentity.component` while
  retaining the original signal as the source. Keep one cause slice per
  original signal so all encoded channels are tested jointly; lag selection
  may remain independent per channel.
- Stationarize continuous source data only. Do not scale non-continuous
  predictors or one-hot indicators. Non-continuous missing values are errors.
- Keep configured lag-selection relations separate from weight constraints.
  Use the flat user-facing declarations `lag_relations` and
  `weight_constraints`, mapped respectively to preparation and modeling, and
  provide correspondingly named fluent-builder methods.
- Resolve strict `type`/`params` relation declarations in preprocessing.
  Support the registered process-relation forms `general`, `no_relation`, and
  `regulator`; keep `AlgebraicRelation` a separate type. Validate basic
  structure during resolution and relation-specific details when a policy
  uses that relation type. Signal-existence and process-role checks are
  policy-scoped. Do not infer relations or infer unspecified algebraic
  coefficients in the generic resolver.
- Keep process relations as declarations, not policy actions or verified
  Granger effects. Keep algebraic configuration structured; string-based
  equation syntax is deferred.
- Make policies pure proposers. Each proposal can describe role changes,
  structural lag-constraint changes, and removals. A separate executor
  validates and applies proposals atomically in configured order.
  `StructuralLagConstraints` consists of `base_lags`, `required_lags`, and
  `forbidden_lags`; allowed lags are derived. Contradictions fail before
  application. User lag overrides remain separate and win with warnings.
- Ship no concrete policies and remove `ProcessGraphPolicy`. Policy behavior
  must not drive regularization or constraint construction.
- Record policy removals through the policy base class's removal-preparation
  helper, including reason, applicable removed roles, retained representative
  when relevant, and immutable `policy_info` keyed by policy name. When
  several policies remove roles of one signal, union the removed roles and
  preserve one metadata entry per policy.
- Preserve reason-based restoration: reasons other than `duplicate` and
  `redundancy` use each metric's configured removed-signal value. Treat
  `redundancy` like `duplicate` and copy only from an explicit retained
  representative. Restoration does not interpret `policy_info` or
  synthesize Granger metrics. Preserve the explicit `no_selected_lags`
  overwrite.
- When complete-row dropping creates gaps, produce immutable `SourceRun`
  lineage containing source-frame identity, original row positions, and
  index labels. Build fit scopes from these runs and refer to them from lag
  segments, split membership, and result provenance. Never stitch runs or
  carry lag history across a gap or measurement-segment boundary. Record
  skipped runs with a reason and warning; fail only if no usable rows remain.
- Expose immutable `PreparationFold` values containing a fold identifier,
  fit scope, and validation scope. Support whole-measurement-segment holdout
  and expanding chronological folds within each segment. Use fixed
  `validation_rows` and `step`; derive the number of folds from available
  data and reject folds below `min_train_rows`. Preserve original group
  assignment after row dropping and warn when row dropping affects folds.
- Keep optimization orchestration, metric evaluation, and aggregation outside
  preprocessing. The optimization workflow fits preparation within each
  training fold and evaluates predictive metrics; default aggregation is the
  equal arithmetic mean across targets and folds. A final fit on all data is
  not independent validation.
- Use immutable `SignalMetadata` built from prepared signal descriptions for
  the shared component/constraint boundary. Pass it through
  `RegularizationLayout` and `PreparedConstraintData` without letting
  policies interpret it or change model construction.
- Treat changes to configuration keys, root exports, shared data contracts,
  registry names, and `StructuralLagConstraints` as public-contract changes.
  Update producers, consumers, boundary tests, and documentation together;
  define any required configuration migration/versioning before shipping
  incompatible changes.

## Testing Decisions

- Prefer one high-level behavioral seam: exercise the public preparation flow
  through `DataPreparer.fit/transform` and `prepare_data(...)` where it is the
  public convenience entry point. Assert externally visible prepared data,
  normalized metadata, feature/lag layout, source lineage, and fit-scope or
  fold behavior. This seam was confirmed during spec review.
- Add focused contract tests only where behavior cannot be observed reliably
  through the high-level seam, such as malformed relation declarations,
  incompatible value declarations, atomic policy-proposal conflicts, and
  reason-based restoration rules.
- Test ordering and leakage behavior through outcomes: validation values must
  not affect fitted preprocessing; transformations must preserve the declared
  stage semantics; dropped-row gaps and measurement-segment boundaries must
  not contribute cross-boundary lag history.
- Test one-hot behavior by checking externally visible feature identities,
  stable fitted categories, errors for missing or unseen categories, and one
  cause-level joint slice for all channels.
- Test source lineage and folds with multiple segments, missing-row gaps,
  short runs, and folds that lose rows. Confirm assignments remain based on
  the original grouping and an error occurs only when no usable rows or folds
  remain.
- Test unchanged intended behavior where no split or new declaration is
  supplied, and test that prepared-row random splitting is no longer
  available.
- Existing prior art includes the preprocessor lifecycle tests,
  shared-preprocessing-contract tests, preparation regression tests,
  stationarity tests, and scaler tests. Add new tests under
  `enhanced_granger_analysis/tests/` using the current package major/minor
  suffix.

## Out of Scope

- Implementing concrete policy behavior, including correlation- or
  linear-fit-based removal policies.
- Policy-driven regularization or weight-constraint behavior.
- Inferring process relations or synthesizing Granger metric values from
  process relations or other signals' results.
- Implementing binary or count model families, ordinal predictors, or
  categorical/ordinal targets. Categorical predictors are in scope only with
  the explicit one-hot behavior described above.
- Implementing the optimization runner or its model-fitting loop. This spec
  defines the preparation fold/scope boundary and validation principles only.
- Implementing string-based algebraic-relation equation syntax.

## Further Notes

- This is a design specification for later ticket breakdown; it does not
  authorize implementation or public-contract changes by itself.
- Two existing descriptions need reconciliation when tickets are prepared:
  the map and project context describe transporting namespaced
  `component_info`, while the more specific resolved shared-metadata decision
  replaces it with `SignalMetadata`; this spec follows the latter.
- The project structure documentation describes diagnostics observations as
  separate from policy decisions, while the resolved policy protocol says
  checks and policy decisions belong to the preparation/policy phase rather
  than a standalone diagnostics component. Tickets should preserve the
  observation-versus-decision distinction while clarifying module ownership.
- Configuration migration/versioning was explicitly left unspecified in the
  rebuild notes. Decide it after the final public contract shapes are agreed
  and before shipping incompatible configuration changes.
