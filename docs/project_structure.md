# Project Structure

The installable source package is `enhanced_granger_analysis/`.

```text
enhanced_granger_analysis/
├── api/
│   ├── builder.py
│   ├── orchestrator.py
│   ├── simple_granger.py
│   └── config_loader.py
├── configuration/
│   ├── analysis_spec.py
│   ├── modeling_spec.py
│   └── loader.py
├── modeling/
│   ├── assembler.py
│   ├── initialization.py
│   ├── executor.py
│   └── artifacts.py
├── execution/
│   ├── runner.py
│   └── granger_trainer.py
├── experiments/
│   └── config_iterator.py
├── backends/
│   ├── backend_factory.py
│   ├── base_backend.py
│   ├── keras/
│   ├── pytorch/
│   └── numpy/
├── core/
├── initializers/
├── preprocessing/
├── results/
├── hiperopt/
├── scripts/
├── tests/
└── utilities/
```

## Responsibilities

| Package | Responsibility |
| --- | --- |
| `api` | Fluent builder, one-call orchestrator, independent baseline, compatibility imports |
| `configuration` | Configuration sections and document/reference reading; no backend component construction |
| `modeling` | Assembly, initializer execution, one fit, and its artifacts |
| `execution` | Full workflow coordination, standard Granger fitting, outcome-to-snapshot conversion |
| `experiments` | Explicit test-case expansion, separate from HPO |
| `backends` | Strategy selection, native model adapters/networks, existing resolvers and component registries |
| `core` | Model protocols, structural metadata, registry infrastructure, shared component data, exceptions |
| `initializers` | Existing initializer class registry and implementations |
| `preprocessing` | Alignment, imputation, cleanup, stationarity, lag preparation, scaling, sampling |
| `results` | Snapshots, preparation context, metrics, restoration, labelled matrices |
| `hiperopt` | Existing optimization subsystem; not active in the standard runner |
| `scripts` | Group experiments, export, timing, and ground-truth reporting |
| `utilities` | Shared helpers including ground-truth metric calculation |

`configuration/legacy.py` has been removed. `api/config_loader.py` only exposes compatibility imports. Removed shared `backends/models`, `backends/object_loaders`, and `backends/scikit` packages are not restored.

## Rules for module boundaries

Use the package responsibilities above to decide where code belongs, and
[Execution Architecture](execution_architecture.md) for the standard workflow's
concrete service flow. These rules guide new production code; existing modules
may not all conform. Preserve existing behavior and avoid unrelated refactors;
report relevant legacy violations to the user. For new code, follow these
dependency rules:

- Keep each capability with its owning package. In particular,
  `configuration` describes and reads configuration but does not construct
  backend components; `core` defines shared contracts and data but does not
  coordinate analysis; `preprocessing` prepares data but does not build models
  or evaluate results; `modeling` assembles and fits one model; `execution`
  coordinates the workflow; and `results` owns snapshots and result evaluation,
  not fitting.
- Only `api` and `scripts` may import across package boundaries freely.
  `execution` may import the packages needed to connect the documented standard
  workflow. Other production packages may import their own submodules and
  components from `core` and `utilities`, but must not import sibling packages.
  Test modules may import the code under test. Keep dependencies acyclic;
  shared contracts and implementations must not import their consumers.
- Extend the existing shared contract or registry when it owns the behavior.
  Reuse the contracts listed below and existing resolvers/registries; do not
  create parallel model protocols, data artifacts, component registries, or
  result containers for the same responsibility. Put a contract in `core`
  only when it is genuinely shared across package boundaries.
- Keep adjacent responsibilities distinct: `experiments` expands explicit
  test cases and is not HPO; `hiperopt` remains separate from the standard
  runner; backend packages implement the existing backend/model seams rather
  than introducing another orchestration layer.
- Before adding a cross-package dependency, identify the owning package and
  contract on both sides. If the connection needs a new public contract, import
  path, configuration field, or registry name, get approval first and update
  its producers, consumers, boundary tests, and documentation together.

## Implementation guidance

- Keep configuration declarative and separate from runtime execution state for
  substantial processes. Configuration describes choices and parameters;
  execution objects own the work and its changing state. Avoid splitting
  trivial behavior into paired objects without a clear responsibility.
- Follow established ML-library conventions where applicable instead of
  reimplementing common behavior. For scikit-learn-compatible components, use
  its [estimator development conventions](https://scikit-learn.org/stable/developers/develop.html).
  Prefer the selected backend's native objects and supported APIs; avoid
  unnecessary dependencies on other ML libraries. Keep component boundaries
  replaceable so standard implementations (for example, scalers) can be used
  where they satisfy the existing contract.
- When a capability has multiple interchangeable implementations (for
  example, lag selectors or scalers), use the owning package's registry and
  resolver pattern. Configuration should be able to select a registered
  implementation by name and provide its parameters as data; do not require a
  preconstructed implementation object when a name-and-parameters
  configuration is sufficient. Extend an existing registry rather than
  creating a parallel selection mechanism.
- Prefer focused modules. Aim for fewer than 800 lines per source file; when a
  file exceeds 1000 lines, consider splitting it along cohesive
  responsibilities. These are review thresholds, not a reason to fragment
  cohesive code or change unrelated legacy files.

## Existing shared contracts

- `core/models/input_spec.py`: `ModelInputSpec`.
- `core/models/protocol.py`: `GrangerModelProtocol` and related types.
- `core/models/training_result.py`: `TrainingResult`.
- `core/initialization/context.py`: `InitializationContext`.
- `core/initialization/protocol.py`: initializer protocol.
- `core/components/`: constraints, regularizers, and callback registries/contracts.
- `core/lags/specification.py`: complete selected-lag specs and partial structural lag constraints.
- `core/data/variables.py`: value types and process roles.
- `core/data/analysis_roles.py`: causes, effects, and tested causes.
- `core/data/provenance.py`: removed-variable and source correspondence metadata.
- `core/data/feature_layout.py`: shared feature-block layout and feature identity.
- `core/data/prepared.py`: `PreparedData` and target-scale inverse contract.
- `core/data/relations.py`: signal relations, evidence and decisions.
- `core/data/split.py`: final-row `DataSplit` contract.
- `preprocessing/scaling/protocol.py`: scaler protocol.
- `configuration/training_spec.py`: training configuration.
- `api/outputs.py`: API-owned `SimpleGrangerOutput`.
- `preprocessing/pipeline.py`: `DataPreparer`.
- `preprocessing/configuration/preparation.py`: `DataPreparationConfig`.
- `preprocessing/configuration/plan.py` and `preprocessing/planning.py`:
  schema-bound, value-independent preparation plans.
- `preprocessing/fitting.py` and `preprocessing/fitted.py`: fit coordination,
  explicit `FitScope`, fitted components, and transform-only execution.
- `preprocessing/diagnostics.py` and `preprocessing/policies/`: observations
  separated from representation and process-policy decisions.
- `preprocessing/lag/space.py`: resolved lag-search constraints supplied to
  selectors and lag construction.
- `preprocessing/artifacts.py`: private mutable fit workspace, distinct from
  the final immutable `PreparedData`.
- `preprocessing/prepare_data.py`: functional preparation entry point.

Do not introduce parallel versions of these contracts in the new packages.

## Results and execution artifacts

`modeling/artifacts.py` defines `FitOutcome`; it is not a causal result container. `execution/runner.py` defines internal `AnalysisRunProgress`; it is not a public session. Final snapshot evaluation remains in `results/`.

## Repository-level documentation

`README.md` provides navigation and quick start; `Changelog.md` records changes. `docs/execution_architecture.md` describes responsibilities and data flow; `docs/api_refactor_migration.md` describes migration.

The detailed preprocessing, lag-selection, model-contract, result-metric, NumPy-solver, and ground-truth pages retain their subsystem scope. Future sessions/procedures are not part of the tree above.

## Backend-local Linear Model Families

Each built-in backend uses the following model-package organization:

```text
models/
├── conditional.py
├── classic.py
├── network_parts.py
├── registry.py
└── __init__.py
```

- `conditional.py` defines the unrestricted-baseline adapter and reusable
  training lifecycle.
- `classic.py` defines the restricted autoregressive-baseline adapter.
- `network_parts.py` defines predictor architectures and input-control
  helpers.
- `registry.py` uses the existing registry infrastructure for model
  selection.
- `__init__.py` imports model implementations so registration is executed.

Classical adapters specialize predictor construction through
`_build_network()`. NumPy additionally specializes training-design and
gradient calculations while preserving its existing solver framework.

No new backend strategy, component resolver, preprocessing contract, or
result-container type is introduced.

See [Classical Granger models](classical_granger_models.md).

## Variable descriptions and future interpretation

`core.data.variables` is the shared description boundary:

- `ValueType` describes continuous, binary, categorical, ordinal, or count
  values.
- `ProcessRole` describes physical/process meaning. Multiple roles are
  allowed on one `VariableDescription`.
- `VariableRoles`/`AnalyticalRoles` describes causes, effects, and tested
  causes for a concrete analysis.
- `domain_constraints` is reserved for later value-domain metadata; it is
  not process-role semantics.

These descriptions are metadata only. They do not alter preprocessing,
lags, masks, models, or Granger tests. Future role interpretation policies
should be placed in `preprocessing/` and use the existing registry
infrastructure. Algebraic, loop, origin, and temporal relationship
metadata is intentionally outside this initial description boundary.
