# 12: Encoding Categorical Predictors with Cause-Level Identity

**What to build:** Let analysts use categorical predictors without treating
category labels as numeric measurements, while preserving one original cause
identity for joint source-to-target testing of all encoded channels.

**Blocked by:** 10: Normalizing Explicit Signal Types and Process Roles.

**Status:** ready-for-agent

- [ ] Fit a separate full one-hot encoding for explicitly categorical
      predictors, with no dropped reference category and no user-supplied
      category list.
- [ ] Reject missing categorical values and categories unseen during fitting.
- [ ] Identify each encoded channel as a component of its original source
      signal and preserve stable category/channel identity through transform.
- [ ] Keep one cause slice per original signal so all encoded channels remain
      one jointly tested cause; channel lag selection may remain independent.
- [ ] Stationarize continuous sources before encoding and keep categorical
      channels and other non-continuous inputs out of continuous scaling.
- [ ] Verify encoded feature layout and joint cause identity through the
      public preparation output.
