# 10: Normalizing Explicit Signal Types and Process Roles

**What to build:** Let analysts explicitly describe every signal's value type
and process role, then make that normalized information available throughout
prepared data and model inputs without conflating process meaning with
analytical causes and effects.

**Blocked by:** 09: Unifying the Ordered Preparation Lifecycle.

**Status:** ready-for-agent

- [ ] Accept `signal_types` as either one type for all signals or a
      type-to-signal-list mapping; require exhaustive, non-overlapping
      coverage and never infer types.
- [ ] Accept `process_roles` as role-to-signal-list declarations; allow
      multiple roles per signal and default omitted signals to
      `process_variable`.
- [ ] Validate continuous values as finite, non-boolean numeric values, binary
      values as booleans or exact `0`/`1`, and count values as non-negative
      integers; reject mixed target types.
- [ ] Reject missing non-continuous values and default binary/count target
      scaling to identity.
- [ ] Preserve process roles separately from analytical `VariableRoles`, and
      normalize declared types and roles into `PreparedData` and
      `ModelInputSpec`.
- [ ] Keep `PreparationContext` data-only in `core`, retaining compatibility
      re-exports where needed.
- [ ] Verify declaration validation and normalized values through
      `DataPreparer.fit/transform` and `prepare_data(...)`.
