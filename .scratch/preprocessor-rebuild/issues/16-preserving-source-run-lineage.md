# 16: Preserving Source Lineage Across Dropped-Row Fragments

**What to build:** Keep every usable contiguous run traceable to its original
measurement segment and rows after missing rows are dropped, so preparation
can construct lags, fit scopes, and provenance without bridging gaps.

**Blocked by:** 09: Unifying the Ordered Preparation Lifecycle.

**Status:** ready-for-agent

- [ ] Have complete-row dropping separate data into contiguous runs rather
      than stitching rows across gaps.
- [ ] Record immutable `SourceRun` lineage with source-frame identity,
      original row positions, and index labels.
- [ ] Carry lineage through fitting scopes, lag segments, split membership,
      and result provenance.
- [ ] Never carry lag history across dropped-row gaps or measurement-segment
      boundaries.
- [ ] Allow runs too short for lag history to contribute no rows; record and
      warn about skipped runs, and fail only when no usable rows remain.
- [ ] Verify lineage and lag boundaries with multiple source frames, gaps,
      and short runs.
