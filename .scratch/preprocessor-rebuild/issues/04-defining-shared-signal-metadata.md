# Defining Shared Signal Metadata Contracts

Type: grilling

## Confirmed constraints

- Users declare value types either as one type applying to every signal or as a type-to-signal-list mapping, with exhaustive coverage and no silent inference.
- Users declare process roles as `{role: [signals]}`. A signal may have multiple process roles; omitted signals default to `process_variable`. Process roles are distinct from analytical `VariableRoles`.
- Normalize declared types and process roles for `PreparedData` and `ModelInputSpec`. Keep `PreparationContext` data-only and move it to `core`.
- Pass namespaced `component_info` from component/model configuration through `RegularizationLayout` and `PreparedConstraintData`; it is transport-only in this effort.

## Question

What exact public configuration keys and normalized field names should represent these agreed declarations, and which component owns each field as it moves through preprocessing, modeling, and results?

Audit downstream consumers before removing unused `PreparedData` fields. Define the ownership boundary for `PreparationContext` in `core` and confirm how `component_info` reaches constraint preparation without being interpreted or changing model construction.
