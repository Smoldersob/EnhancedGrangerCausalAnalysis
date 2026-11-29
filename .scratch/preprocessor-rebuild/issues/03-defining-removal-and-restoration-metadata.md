# Defining Removal and Restoration Metadata

Type: grilling
Blocked by: 02, 04

## Confirmed constraints

- Policy-driven removal updates all applicable analytical `VariableRoles`.
- Record a policy-removal reason and additional policy/postprocessing information on `RemovedVariable`; the exact metadata schema is still open.
- Restore removed signals with each metric's configured removed-signal value. Copying results from a duplicate requires an explicit representative.
- Do not synthesize Granger metrics from relations or other signals' results. Preserve the explicit `no_selected_lags` overwrite behavior.

## Question

What exact additional-information mapping should record policy identity and future postprocessing information, and how should restoration consume it?

