# 13: Sharing Signal Metadata with Constraint Preparation

**What to build:** Make the normalized signal descriptions and configured lag
relations available to constraint preparation as one immutable metadata
contract, without allowing policies to interpret it or changing model
construction.

**Blocked by:**
- 10: Normalizing Explicit Signal Types and Process Roles.
- 11: Declaring Lag Relations Separately from Weight Constraints.

**Status:** ready-for-agent

- [ ] Construct immutable `SignalMetadata` from prepared signal descriptions
      and resolved lag relations.
- [ ] Carry this metadata through regularization layout and prepared
      constraint data.
- [ ] Replace opaque `component_info` transport with `SignalMetadata` without
      adding policy interpretation, mutation, or model-construction behavior.
- [ ] Verify the metadata survives the preparation-to-constraint boundary
      with types, roles, and relations intact.
