# Defining the Ordered Policy Change Protocol

Type: grilling
Blocked by: 01, 04

## Confirmed constraints

- Apply configured policies in selection order. User overrides win over policy proposals with warnings; contradictions among policy outputs fail before any changes are applied.
- There is no separate diagnostics component: checks and policy decisions belong to the preparation/policy phase. Configured relations are inputs, not policy actions.
- Ship no concrete policies and remove the existing `ProcessGraphPolicy`.
- `component_info` is namespaced configuration passed through to constraint preparation. It is not a policy output or mutation target in this effort, and it does not change model construction.

## Question

What exact base policy interface and result contract should carry the agreed policy decisions through preparation?

Define the input context (current analytical roles, typed process-role metadata, configured relations, and accumulated lag constraints), the changes a policy may propose to roles and lag constraints, and how proposals are validated and applied.
