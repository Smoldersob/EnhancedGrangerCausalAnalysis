# Defining Walk-Forward Preparation Folds

Type: grilling
Blocked by: 06

## Confirmed constraints

- Keep whole-measurement-segment holdout and add expanding chronological folds within each segment. Fit preprocessing separately inside each training fold.
- Remove prepared-row random splitters and aliases. Never carry lag history across measurement segments or dropped-row gaps.
- Optimize predictive validation metrics, not Granger p-values or graph recovery. The configured objective controls aggregation; defaults are equal arithmetic means across targets and walk-forward folds.
- A final fit may use all available data, but it is not independent validation.

## Question

What exact fold/scope artifacts and ownership boundary should preprocessing expose to the optimization workflow?

