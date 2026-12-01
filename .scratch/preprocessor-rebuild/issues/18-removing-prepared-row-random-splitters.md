# 18: Retiring Prepared-Row Random Splitters

**What to build:** Prevent validation from randomly splitting already
prepared rows, while retaining the supported whole-segment and walk-forward
options.

**Blocked by:** 17: Adding Walk-Forward Preparation Folds, plus explicit
approval of the public migration path for removed splitter names.

**Status:** ready-for-agent

- [ ] Remove prepared-row random splitters and their aliases from supported
      configuration and registration.
- [ ] Reject removed splitter names with a clear error that directs users to
      whole-measurement-segment holdout or walk-forward folds.
- [ ] Keep supported source-level whole-segment and walk-forward options
      available through the preparation API.
- [ ] Update user-facing preparation documentation to explain the supported
      leakage-safe alternatives.
- [ ] Do not remove public names until the required migration path has been
      explicitly approved.
