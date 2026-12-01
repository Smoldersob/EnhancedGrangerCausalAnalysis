# Defining One-Hot Feature Layout

Type: grilling
Status: resolved
Blocked by: 04

## Confirmed constraints

- Categorical predictors use explicit one-hot encoding; categorical and ordinal targets, and ordinal predictors, are deferred.
- Missing categorical values and categories unseen during fitting are errors. Only continuous source signals are stationarized, before one-hot encoding; non-continuous inputs and one-hot indicators are not scaled.
- All channels generated for one categorical signal remain one original cause. Merge their cause-slice information so the source-to-target effect is tested jointly across the channels.

## Question

What exact per-signal encoder configuration and stable component identity/order should represent these channels in the shared feature and lag layout?

## Answer

One-hot encoding is a separate fitted object. It stores a mapping of categorical signals to their known categories and a mapping from known names to column names. After fitting, a column or category not known to the encoder is an error; missing values are also an error.

Encoding is full (no reference level is dropped). There is no user configuration of categories or `drop` for now. Each channel is identified by `FeatureIdentity.component`, while `source` stays the original signal name. `cause_slices` keep one entry per signal name, never per category, so the source-to-target effect is tested jointly across all channels. Lags are selected independently per channel, so one slice may contain a heterogeneous list of (channel, lag) features.
