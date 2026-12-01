# 14: Applying Policy Proposals Atomically

**What to build:** Let configured policies propose preparation changes in a
predictable order, and ensure the complete set of proposals is validated
before any roles, lag constraints, or removals are applied.

**Blocked by:**
- 10: Normalizing Explicit Signal Types and Process Roles.
- 11: Declaring Lag Relations Separately from Weight Constraints.

**Status:** ready-for-agent

- [ ] Define a pure policy-proposal contract receiving prepared data,
      analytical roles, process metadata, configured lag relations, and
      current structural lag constraints.
- [ ] Let proposals describe role changes, structural lag changes, and
      removals; use a separate executor to validate and apply proposals.
- [ ] Apply configured policies in order and make accumulated role and lag
      decisions available to subsequent policies.
- [ ] Combine proposals before application; reject contradictions without
      partially mutating preparation state.
- [ ] Give user overrides precedence over policy proposals and emit warnings
      when they override a proposal.
- [ ] Represent structural lag constraints with `base_lags`,
      `required_lags`, and `forbidden_lags`; derive allowed lags and reject
      required/forbidden contradictions.
- [ ] Evolve the shared constraint contract compatibly; do not remove an
      existing public form without an explicitly approved migration path.
- [ ] Remove `ProcessGraphPolicy` and ship no concrete policy
      implementations.
- [ ] Verify behavior using test policies and externally observable prepared
      results.
