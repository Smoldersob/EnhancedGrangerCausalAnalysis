# 17: Adding Walk-Forward Preparation Folds

**What to build:** Expose leakage-safe preparation folds that preserve
measurement-segment boundaries and let an optimization workflow fit
preprocessing only on each fold's training scope.

**Blocked by:** 16: Preserving Source Lineage Across Dropped-Row Fragments.

**Status:** ready-for-agent

- [ ] Expose immutable `PreparationFold` values containing a fold identifier,
      fit scope, and validation scope.
- [ ] Retain whole-measurement-segment holdout and add expanding chronological
      folds within each segment.
- [ ] Use fixed `validation_rows` and `step`; derive fold count from available
      data and reject folds below `min_train_rows`.
- [ ] Fit preprocessing within each training fold and evaluate on its later
      validation scope without carrying lag history across segments or
      dropped-row gaps.
- [ ] Preserve original group assignment after row dropping, accept groups
      with no rows in a fold, and warn when row dropping affects folds.
- [ ] Fail only when no usable fold remains; leave optimization orchestration,
      predictive metric evaluation, and aggregation to the optimization
      workflow.
- [ ] Verify fold scopes and leakage behavior through prepared outputs.
