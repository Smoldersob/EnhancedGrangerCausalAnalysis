# Defining Shared Signal Metadata Contracts

Type: grilling
Status: resolved

## Confirmed constraints

- Users declare value types either as one type applying to every signal or as a type-to-signal-list mapping, with exhaustive coverage and no silent inference.
- Users declare process roles as `{role: [signals]}`. A signal may have multiple process roles; omitted signals default to `process_variable`. Process roles are distinct from analytical `VariableRoles`.
- Normalize declared types and process roles for `PreparedData` and `ModelInputSpec`. Keep `PreparationContext` data-only and move it to `core`.
- Pass namespaced `component_info` from component/model configuration through `RegularizationLayout` and `PreparedConstraintData`; it is transport-only in this effort.

## Question

What exact public configuration keys and normalized field names should represent these agreed declarations, and which component owns each field as it moves through preprocessing, modeling, and results?

Audit downstream consumers before removing unused `PreparedData` fields. Define the ownership boundary for `PreparationContext` in `core` and confirm how `component_info` reaches constraint preparation without being interpreted or changing model construction.

## Answer

### Configuration keys

Flat keys `signal_types` (one type for all signals, or a type-to-signal-list mapping, exhaustive) and `process_roles` (`{role: [signals]}`), with fluent-builder methods of the same names. Types are never inferred.

### Normalized fields and ownership

- `PreparedData` keeps `variable_descriptions` (type and process roles) as the source of truth and gains an immutable `lag_relations` field holding the resolved relation objects from issue 01.
- `ModelInputSpec` receives only value types (`value_types`); modeling and result evaluation need only types.
- `PreparationContext` moves to `core` as a data-only object (re-exported from `results` to keep import paths) and exposes the resolved `lag_relations` through `PreparedData`. Its generic `metadata` field is removed if the consumer audit finds no use.
- `component_info` is removed. `RegularizationLayout` and `PreparedConstraintData` receive an immutable `SignalMetadata` in `core` (value types, process roles, resolved `lag_relations`), built from `PreparedData`. Component-specific parameters stay in component configuration.
- A categorical signal as a model output is an error; categorical targets remain deferred.
- Audit downstream consumers before removing any unused `PreparedData` field.
