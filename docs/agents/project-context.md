# Project Context

## Purpose

EnhancedGrangerCausalAnalysis analyzes predictive dependencies among variables measured over time. Its Granger effects describe whether a variable's past adds predictive information about another variable, conditional on other included variables. They are not proof of intervention-level causality.

The standard workflow is multivariate and multi-output: it tests one source variable at a time across the configured output variables. For each source-to-output effect, the selected lags are tested jointly. `SimpleGrangerAPI` is a separate pair-wise statsmodels reference, not a substitute for the conditional multivariate workflow.

## Measurement data

A **measurement segment** is a regular, time-ordered recording window of the same object. Multiple DataFrames may represent non-contiguous windows, with unobserved time between them. Treat each frame as a separate sequence: construct lags within its own rows and never carry lag history across frame boundaries.

Validation can hold out whole measurement segments or split every segment into time-ordered training and validation portions. The selected method determines which approach applies. Do not shuffle prepared rows for validation.

## Current implementation and intended direction

Keep current behavior distinct from project direction:

- The standard workflow does not currently run automatic hyperparameter optimization.
- The built-in preparation/model path is currently numeric and continuous-target oriented; binary and count target families are future work. Categorical and ordinal targets, and native categorical-predictor encoding, are deferred.
- Current source-level splitters provide whole-segment holdout and a temporal block split; prepared-row random splitters also still exist. The intended HPO direction is to keep whole-segment holdout, add expanding walk-forward folds within every segment, and remove prepared-row random splitting.
- Test metrics can produce p-values, but their calibration is not verified for every fit. The core result path uses raw p-values and does not apply false-discovery-rate correction.
- The intended next modeling direction is to develop linear methods first, with explicit target types and target-specific linear equations. See [AGENTS.md](../../AGENTS.md) for the agreed development requirements.

## Confirmed preprocessing design direction (planned)

The following target design was confirmed during preprocessing rebuild planning. It describes planned behavior, not the current implementation; exact shared field contracts and component layout remain open in the [preprocessor rebuild map](../../.scratch/preprocessor-rebuild/map.md).

### User declarations and normalized metadata

- Require users to declare value types exhaustively. Accept either one type applying to every signal or a mapping from each type to its signal list; do not infer types silently.
- Validate continuous values as finite, non-boolean numeric values; binary values as booleans or exact `0`/`1`; and count values as non-negative integers. Reject mixed target types early. Binary/count targets default to identity scaling.
- Require categorical predictors to be explicitly one-hot encoded. Do not pass category codes through as numeric by default. Missing categorical values and categories unseen during fitting are errors. Ordinal predictors and categorical/ordinal targets are deferred.
- Declare process roles as `{role: [signals]}`. A signal may have multiple process roles; omitted signals default to `process_variable`. Keep these process roles distinct from analytical `VariableRoles`.
- Normalize declared types and process roles for `PreparedData` and `ModelInputSpec`. Keep `PreparationContext` data-only and move it to `core`; retain `PreparedData` fields only when downstream consumers use them.
- Carry namespaced `component_info` from component/model configuration through `RegularizationLayout` and `PreparedConstraintData`. It is transport-only in this effort: no policy interprets it, mutates it, or changes model construction.

### Preparation order and transformations

- Keep one high-level `DataPreparer.fit/transform` pipeline and `prepare_data(...)`; remove the duplicate legacy manual-stage executor. Fit and transform stages in order, rather than doing all fitting before any transformation.
- Preserve the order: align inputs; impute; run checks and policy decisions; apply those decisions; remove remaining constants and exact duplicates; stationarize continuous signals; one-hot encode categorical predictors; then fit/construct lags. Imputation precedes checks; stationarization precedes one-hot encoding and lag-selection fitting. Non-continuous missing values error.
- Stationarize continuous source data only. Do not scale non-continuous predictors or one-hot indicators.
- Keep each one-hot signal's channels under its original cause and merge their cause-slice information so the source-to-target effect is tested jointly across all channels.

### Policy, relations, and restoration

- Relations are declared in configuration, not inferred, and are a general relation contract separate from policy actions. There is no standalone diagnostics component: checks and policy decisions belong to the preparation/policy phase.
- Apply configured policies in order. Policies see accumulated role and lag decisions; user overrides win with warnings. Contradictions among policy outputs fail before any changes are applied. Ship no concrete policies and remove the existing `ProcessGraphPolicy`.
- A policy removal updates applicable analytical roles and records a policy-removal reason plus policy/postprocessing metadata. Restore removed signals with each metric's configured removed-signal value. Copying duplicate results requires an explicit representative; do not synthesize Granger metrics from relations or other signals. Preserve the explicit `no_selected_lags` overwrite.

### Missing rows and validation folds

- `DropRowsImputer` splits complete rows into contiguous runs and preserves original source-frame and row lineage. Never stitch across gaps or carry lag history across a gap. Runs too short for lag history may contribute no rows; fail only if no usable rows remain.
- Keep whole-measurement-segment holdout and add expanding chronological folds within each segment. Fit preprocessing within each training fold, remove prepared-row random splitters and aliases, and never carry lag history across segment boundaries.
- Optimize predictive validation loss/metrics, not Granger p-values or graph recovery. The configured objective controls aggregation; defaults are equal arithmetic means across targets and walk-forward folds. A final fit may use all data, but is not independent validation.

## Where to look next

- [Project structure](../project_structure.md) for package responsibilities and shared contracts.
- [Model contract](../model_contract.md) for predictor and fit boundaries.
- [Data preprocessing](../data_preprocessing.md) and [data splitting](../data_splitting.md) for preparation and validation details.
- [Results and metrics](../results_and_metrics.md) for statistic availability, p-values, and interpretation limits.
- [Classical Granger models](../classical_granger_models.md) for the reference linear model family.
