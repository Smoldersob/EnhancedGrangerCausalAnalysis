# Defining Removal and Restoration Metadata

Type: grilling
Status: resolved
Blocked by: 02, 04

## Confirmed constraints

- Policy-driven removal updates all applicable analytical `VariableRoles`.
- Record a policy-removal reason and additional policy/postprocessing information on `RemovedVariable`; the exact metadata schema is still open.
- Restore removed signals with each metric's configured removed-signal value. Copying results from a duplicate requires an explicit representative.
- Do not synthesize Granger metrics from relations or other signals' results. Preserve the explicit `no_selected_lags` overwrite behavior.

## Question

What exact additional-information mapping should record policy identity and future postprocessing information, and how should restoration consume it?

## Answer

### Metadata schema

`RemovedVariable` keeps `name`, `reason`, `removed_roles` and `retained_variable`. Add the removal reason `policy` and one immutable field `policy_info: Mapping[str, Mapping[str, Any]]`, keyed by policy name. When several policies remove different roles of one signal, one entry is kept with the union of `removed_roles` and one `policy_info` key per policy. The inner mappings are opaque to the core and interpreted only by postprocessing.

### Restoration

Restoration reads only `reason`, `removed_roles` and `retained_variable`; `policy_info` never changes its result and is passed to results unchanged. A removed signal receives the metric's configured removed-signal value. Copying from another signal requires reason `duplicate` and an explicit `retained_variable`; policy removal never copies. The `no_selected_lags` overwrite is preserved, and no Granger metric is synthesized. Restored values do not indicate a causal dependence because the signal was not used in the model.
