# 15: Recording and Restoring Policy-Removed Signals

**What to build:** Preserve why and how a policy removed a signal, update
analytical roles accordingly, and restore output values using established
reason-based behavior without synthesizing Granger metrics.

**Blocked by:** 14: Applying Policy Proposals Atomically.

**Status:** ready-for-agent

- [ ] Record policy removal information through a removal-preparation helper
      on the policy base class, including removed roles, policy identity and
      an explicit retained representative when needed.
- [ ] Union removed roles when multiple policies remove roles from the same
      signal and retain per-policy `policy_info`.
- [ ] Preserve existing restoration behavior: reasons other than
      `duplicate` and `redundancy` use the metric's configured removed-signal
      value.
- [ ] Add reason `redundancy` for policy-driven redundant-signal removal and
      restore it like `duplicate`, requiring an explicit retained
      representative.
- [ ] Preserve existing `duplicate` behavior and the `no_selected_lags`
      overwrite.
- [ ] Never synthesize Granger metrics from relations or another signal's
      result.
- [ ] Verify restoration values and role updates through the resulting
      analysis output.
