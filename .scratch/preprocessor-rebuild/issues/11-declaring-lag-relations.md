# 11: Declaring Lag Relations Separately from Weight Constraints

**What to build:** Allow analysts to configure process and algebraic
relationships as inputs to lag selection, separately from model weight
constraints, without treating declarations as inferred facts or policy
decisions.

**Blocked by:** 09: Unifying the Ordered Preparation Lifecycle.

**Status:** ready-for-agent

- [ ] Accept flat `lag_relations` and `weight_constraints` declarations and
      expose corresponding fluent-builder methods.
- [ ] Resolve strict `type`/`params` declarations into typed relations:
      `general`, `no_relation`, `regulator`, and structured algebraic
      relations.
- [ ] Validate required structure at resolution and relation-specific details
      only when a policy uses that relation type; keep signal-existence and
      process-role checks policy-scoped.
- [ ] Keep process relations separate from algebraic relations and from
      weight constraints; never infer relations or unknown algebraic
      coefficients.
- [ ] Store resolved lag relations with prepared data for downstream
      preparation and metadata consumers.
- [ ] Preserve the existing weight-constraint configuration behavior while
      the new key is introduced; do not remove or rename an existing public
      key without an explicitly approved migration path.
- [ ] Reject malformed declarations and unknown relation selectors with
      actionable errors.
