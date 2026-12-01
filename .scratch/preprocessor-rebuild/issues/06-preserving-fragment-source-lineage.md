# Preserving Source Lineage for Dropped-Row Fragments

Type: grilling
Status: resolved

## Confirmed constraints

- `DropRowsImputer` splits complete rows into contiguous runs; it must not stitch rows across missing-data gaps.
- Preserve each run's original source-frame identity, row positions, and index labels through fitting and lag preparation. Never carry lag history across a gap.
- Runs too short for lag history may contribute no prepared rows. Error only if no usable rows remain.

## Question

What exact source-correspondence artifact should connect each resulting run to `FitScope`, split membership, and result provenance?

## Answer

Introduce an immutable `SourceRun` (`dataset_index`, row positions, index labels) created by `DropRowsImputer` for each contiguous run of complete rows. `FitScope` is built from `SourceRun` values, and `LagSegmentInfo`, split membership and result provenance refer to them. `FitSegment` row bounds are insufficient because runs after dropping are not rectangular ranges. Lag history never crosses a gap.

Runs too short for lag history yield no rows. Skipped runs are recorded in provenance with a reason and reported as a warning. An error occurs only if no usable rows remain.
