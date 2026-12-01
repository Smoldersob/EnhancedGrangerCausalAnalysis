# Rebuilding the Preprocessing Module

## Destination

A decision-ready, implementation-oriented specification for rebuilding the preprocessing module in line with current project rules. This effort plans the design only; implementation issues will be prepared later.

## Notes

- Scope is preprocessing and its necessary shared contracts. Follow the validated domain model in [Project Context](../../docs/agents/project-context.md) and package boundaries in [Project Structure](../../docs/project_structure.md).
- Keep current behavior distinct from planned behavior while resolving the open contracts. Do not implement changes while charting this map.
- The following baseline constraints were confirmed in the initial planning discussion; the open tickets refine the remaining contracts. The full record is in [Confirmed preprocessing design direction](../../docs/agents/project-context.md#confirmed-preprocessing-design-direction-planned):
  - Keep one high-level `DataPreparer.fit/transform` pipeline and `prepare_data(...)`; remove the duplicate legacy staged executor. Fit and transform each stage in order, rather than fitting all stages separately from execution.
  - Order preparation as alignment, imputation, policy/checks and decisions, constant/duplicate removal, continuous-only stationarization, categorical predictor one-hot encoding, then lag preparation. Imputation precedes checks; stationarization precedes one-hot encoding and lag-selection fitting.
  - Users declare signal types either as one type for all signals or as a type-to-signal-list mapping; coverage is exhaustive and types are never inferred. They declare process roles as `{role: [signals]}`; multiple roles are allowed, omitted signals default to `process_variable`, and process roles remain distinct from analytical `VariableRoles`.
  - Validate continuous, binary, and count values; reject mixed target types. Keep non-continuous signals and one-hot indicators out of scaling.
  - Use explicit one-hot encoding for categorical predictors; missing values and unseen categories error. All encoded channels remain one original cause and must be tested jointly, with cause slices adjusted accordingly.
  - Relations are declared in configuration, not inferred, and remain separate from policy actions. Policies run in configured order; user overrides win with warnings; conflicting policy outputs fail before application. Ship no concrete policies and remove `ProcessGraphPolicy`.
  - Policy removals update applicable analytical roles. Restoration uses metric-specific removed-signal values; duplicate copying requires an explicit representative; do not synthesize Granger metrics. Preserve the `no_selected_lags` overwrite behavior.
  - Normalize types and process roles for `PreparedData` and `ModelInputSpec`; keep `PreparationContext` data-only in `core`. Pass namespaced `component_info` through to constraint preparation without interpreting it.
  - `DropRowsImputer` splits complete rows into contiguous runs and preserves original source lineage; never carry lag history across gaps. Short runs may yield no rows; fail only if no usable rows remain.
  - Keep whole-segment holdout and add expanding chronological folds within each segment, fitting preprocessing inside each training fold. Remove prepared-row random splitters and aliases; optimize predictive metrics, not p-values or graph recovery.

## Decisions so far

- [Defining Configuration-Backed Relation Declarations](./issues/01-defining-relation-declarations.md): Separate lag-selection relations from weight constraints; define registered process forms, structured algebraic declarations, and policy-scoped validation.
- [Defining the Ordered Policy Change Protocol](./issues/02-defining-the-policy-change-protocol.md): Policies only propose; an executor merges and applies atomically. Simplify `StructuralLagConstraints` to base, required and forbidden lags; overrides stay separate.
- [Defining Removal and Restoration Metadata](./issues/03-defining-removal-and-restoration-metadata.md): Add `policy` reason and `policy_info` keyed by policy; restoration ignores it.
- [Defining Shared Signal Metadata Contracts](./issues/04-defining-shared-signal-metadata.md): `signal_types`, `process_roles`, `lag_relations` in `PreparedData`, `value_types` in `ModelInputSpec`, `SignalMetadata` replaces `component_info`.
- [Defining One-Hot Feature Layout](./issues/05-defining-one-hot-feature-layout.md): Separate fitted encoder, full encoding, channel as `component`, one cause slice per signal.
- [Preserving Fragment Source Lineage](./issues/06-preserving-fragment-source-lineage.md): `SourceRun` links fit scope, split and provenance.
- [Defining Walk-Forward Preparation Folds](./issues/07-defining-walk-forward-preparation-folds.md): `PreparationFold`, two fold modes, original assignment preserved with a drop warning.
- [Defining String-Based Algebraic Relation Syntax](./issues/08-defining-string-based-algebraic-relation-syntax.md): Deferred; idea recorded.

## Not yet specified

- Configuration-file migration and versioning for the redesigned relation, policy, and component metadata contracts; revisit after their shapes are decided.

## Out of scope

- Implementing concrete policy behavior, including correlation- or linear-fit-based removal policies; this effort defines the policy framework only and removes the existing `ProcessGraphPolicy`.
- Policy-driven regularization or constraint behavior; `component_info` is transported for future use only.
- Synthesizing Granger metric values from process relations or other signals' results; future postprocessing must remain distinct from tested results.
- Implementing binary/count model families, ordinal predictors, or categorical/ordinal targets.
