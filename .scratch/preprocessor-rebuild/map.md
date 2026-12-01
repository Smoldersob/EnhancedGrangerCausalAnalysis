# Rebuilding the Preprocessing Module

## Destination

A decision-ready specification and implementation tickets for rebuilding the preprocessing module in line with current project rules.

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
  - Policy removals update applicable analytical roles and retain policy metadata. Non-duplicate/non-redundancy removals use configured metric values; `duplicate` and `redundancy` copying requires an explicit representative. Do not synthesize Granger metrics; preserve the `no_selected_lags` overwrite behavior.
  - Normalize types and process roles for `PreparedData` and `ModelInputSpec`; keep `PreparationContext` data-only in `core`. The resolved shared-metadata decision replaces `component_info` transport with immutable `SignalMetadata`.
  - `DropRowsImputer` splits complete rows into contiguous runs and preserves original source lineage; never carry lag history across gaps. Short runs may yield no rows; fail only if no usable rows remain.
  - Keep whole-segment holdout and add expanding chronological folds within each segment, fitting preprocessing inside each training fold. Remove prepared-row random splitters and aliases; optimize predictive metrics, not p-values or graph recovery.

## Decisions so far

- [Defining Configuration-Backed Relation Declarations](./issues/01-defining-relation-declarations.md): Separate lag-selection relations from weight constraints; define registered process forms, structured algebraic declarations, and policy-scoped validation.
- [Defining the Ordered Policy Change Protocol](./issues/02-defining-the-policy-change-protocol.md): Policies only propose; an executor merges and applies atomically. Simplify `StructuralLagConstraints` to base, required and forbidden lags; overrides stay separate.
- [Defining Removal and Restoration Metadata](./issues/03-defining-removal-and-restoration-metadata.md): Add policy removal metadata; the implementation spec further refines restoration with the `redundancy` reason.
- [Defining Shared Signal Metadata Contracts](./issues/04-defining-shared-signal-metadata.md): `signal_types`, `process_roles`, `lag_relations` in `PreparedData`, `value_types` in `ModelInputSpec`, `SignalMetadata` replaces `component_info`.
- [Defining One-Hot Feature Layout](./issues/05-defining-one-hot-feature-layout.md): Separate fitted encoder, full encoding, channel as `component`, one cause slice per signal.
- [Preserving Fragment Source Lineage](./issues/06-preserving-fragment-source-lineage.md): `SourceRun` links fit scope, split and provenance.
- [Defining Walk-Forward Preparation Folds](./issues/07-defining-walk-forward-preparation-folds.md): `PreparationFold`, two fold modes, original assignment preserved with a drop warning.
- [Defining String-Based Algebraic Relation Syntax](./issues/08-defining-string-based-algebraic-relation-syntax.md): Deferred; idea recorded.

## Not yet specified

- Configuration-file migration and versioning for the redesigned relation, policy, and component metadata contracts; revisit after their shapes are decided.
- Reconcile the diagnostics-observation ownership described in project structure with the resolved policy protocol's preparation-phase ownership.

## Specification and implementation tickets

- [Rebuilding the Preprocessing Module](./spec.md)
- Implementation tickets are numbered `09`–`18` because resolved design issues `01`–`08` already use those identifiers:
  - [09: Unifying the Ordered Preparation Lifecycle](./issues/09-unifying-ordered-preparation-lifecycle.md)
  - [10: Normalizing Explicit Signal Types and Process Roles](./issues/10-normalizing-signal-metadata.md)
  - [11: Declaring Lag Relations Separately from Weight Constraints](./issues/11-declaring-lag-relations.md)
  - [12: Encoding Categorical Predictors with Cause-Level Identity](./issues/12-one-hot-categorical-predictors.md)
  - [13: Sharing Signal Metadata with Constraint Preparation](./issues/13-sharing-signal-metadata-with-constraints.md)
  - [14: Applying Policy Proposals Atomically](./issues/14-applying-policy-proposals.md)
  - [15: Recording and Restoring Policy-Removed Signals](./issues/15-restoring-policy-removed-signals.md)
  - [16: Preserving Source Lineage Across Dropped-Row Fragments](./issues/16-preserving-source-run-lineage.md)
  - [17: Adding Walk-Forward Preparation Folds](./issues/17-adding-walk-forward-preparation-folds.md)
  - [18: Retiring Prepared-Row Random Splitters](./issues/18-removing-prepared-row-random-splitters.md)

## Out of scope

- Implementing concrete policy behavior, including correlation- or linear-fit-based removal policies; this effort defines the policy framework only and removes the existing `ProcessGraphPolicy`.
- Policy-driven regularization or constraint behavior; `SignalMetadata` is transported for future use only.
- Synthesizing Granger metric values from process relations or other signals' results; future postprocessing must remain distinct from tested results.
- Implementing binary/count model families, ordinal predictors, or categorical/ordinal targets.
