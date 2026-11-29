# Preserving Source Lineage for Dropped-Row Fragments

Type: grilling

## Confirmed constraints

- `DropRowsImputer` splits complete rows into contiguous runs; it must not stitch rows across missing-data gaps.
- Preserve each run's original source-frame identity, row positions, and index labels through fitting and lag preparation. Never carry lag history across a gap.
- Runs too short for lag history may contribute no prepared rows. Error only if no usable rows remain.

## Question

What exact source-correspondence artifact should connect each resulting run to `FitScope`, split membership, and result provenance?

