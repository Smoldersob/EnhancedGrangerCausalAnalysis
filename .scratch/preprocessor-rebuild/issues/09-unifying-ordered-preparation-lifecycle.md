# 09: Unifying the Ordered Preparation Lifecycle

**What to build:** Give analysts one consistent preparation workflow whose
stages execute in the agreed order, while preserving the existing public
preparation entry points and current behavior when no new options are used.

**Blocked by:** None (can start immediately).

**Status:** ready-for-agent

- [ ] `DataPreparer.fit/transform` and `prepare_data(...)` use one preparation
      lifecycle rather than a duplicate manually staged executor.
- [ ] Preparation runs in this order: align inputs; impute; perform checks and
      policy decisions; apply decisions; remove remaining constants and exact
      duplicates; stationarize continuous signals; one-hot encode categorical
      predictors; prepare lags.
- [ ] Fitting and transformation proceed stage-by-stage in pipeline order,
      with each transform using its fitted stage state.
- [ ] Existing preparation behavior remains intact when no new declarations
      or fold configuration is supplied.
- [ ] Tests exercise the public preparation flow and verify stage order through
      observable outputs rather than internal call counts.
