# Defining the Ordered Policy Change Protocol

Type: grilling
Status: resolved
Blocked by: 01, 04

## Confirmed constraints

- Apply configured policies in selection order. User overrides win over policy proposals with warnings; contradictions among policy outputs fail before any changes are applied.
- There is no separate diagnostics component: checks and policy decisions belong to the preparation/policy phase. Configured relations are inputs, not policy actions.
- Ship no concrete policies and remove the existing `ProcessGraphPolicy`.
- `component_info` is namespaced configuration passed through to constraint preparation. It is not a policy output or mutation target in this effort, and it does not change model construction.

## Question

What exact base policy interface and result contract should carry the agreed policy decisions through preparation?

Define the input context (current analytical roles, typed process-role metadata, configured relations, and accumulated lag constraints), the changes a policy may propose to roles and lag constraints, and how proposals are validated and applied.

## Answer

### Roles of policy and executor

A policy is a pure proposer. It receives data-related context (analytical roles, process roles and types, resolved `lag_relations`), the prepared data (so it can verify relations), and the current `StructuralLagConstraints`. It returns proposals only; a separate executor object validates and applies them.

A proposal contains: changes to structural lag constraints, a mapping describing the changes, and removals (with reason and policy information, see issue 03). Policies do not drive regularization or constraint components, and `PreparationContext` is not modified by policy output; components receive role and relation information instead (see issue 04).

### Structural lag constraints

`StructuralLagConstraints` is simplified to:

- `base_lags`: the baseline search range for all signals;
- `required_lags`: lags forced into the model;
- `forbidden_lags`: lags skipped in search and therefore absent from the model.

Allowed lags are derived (`base_lags` minus forbidden). A lag of a signal in both `required_lags` and `forbidden_lags` is a contradiction. This changes the public `core/lags` contract and needs explicit approval before implementation.

### Combining proposals

The executor processes policies in configured order and combines all proposals before applying anything: `forbidden_lags` is the union of all forbidden proposals and `required_lags` the union of all required proposals. Contradictions fail before any change is applied; application is atomic. A user-supplied constraint wins over a policy proposal with a warning.

### Overrides

User overrides (`predictor_overrides` for one input signal, `pair_overrides` for one output/input pair) already exist in `preprocessing/lag/lag_engine.py` and `preprocessing/lag/configuration.py`. They replace the lag range of an input or pair after selection, are stored separately from structural constraints, and may contradict them. They are not search control.
