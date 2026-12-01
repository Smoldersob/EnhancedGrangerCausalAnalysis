# Defining Walk-Forward Preparation Folds

Type: grilling
Status: resolved
Blocked by: 06

## Confirmed constraints

- Keep whole-measurement-segment holdout and add expanding chronological folds within each segment. Fit preprocessing separately inside each training fold.
- Remove prepared-row random splitters and aliases. Never carry lag history across measurement segments or dropped-row gaps.
- Optimize predictive validation metrics, not Granger p-values or graph recovery. The configured objective controls aggregation; defaults are equal arithmetic means across targets and walk-forward folds.
- A final fit may use all available data, but it is not independent validation.

## Question

What exact fold/scope artifacts and ownership boundary should preprocessing expose to the optimization workflow?

## Answer

### Boundary

Preprocessing exposes only folds and scopes: an immutable `PreparationFold` (`fold_id`, `fit_scope`, `validation_scope`, built from `SourceRun`). The optimization workflow owns the loop, fitting preprocessing inside each training fold, metric evaluation and aggregation (equal arithmetic means across targets and folds by default). Dependencies run only from optimization to preprocessing.

### Fold modes

Two modes: folds per measurement group (whole-segment holdout) and expanding chronological folds within each group. Fold sizes may vary within groups. With complete data this is an ordinary expanding walk-forward split.

### Interaction with row dropping

Original assignment of data to groups is preserved; fold data is adapted to the current state after dropping. Some folds may receive no data from some datasets; this is accepted. A warning is issued whenever row dropping was used. No fold is redefined to compensate for dropped rows.

### Window sizing

Fixed `validation_rows` and `step`; the number of folds follows from the data and `min_train_rows` rejects folds with too little training data. Error only if no fold remains. This sizing was proposed and confirmed with the other decisions rather than discussed separately.
