# Defining One-Hot Feature Layout

Type: grilling
Blocked by: 04

## Confirmed constraints

- Categorical predictors use explicit one-hot encoding; categorical and ordinal targets, and ordinal predictors, are deferred.
- Missing categorical values and categories unseen during fitting are errors. Only continuous source signals are stationarized, before one-hot encoding; non-continuous inputs and one-hot indicators are not scaled.
- All channels generated for one categorical signal remain one original cause. Merge their cause-slice information so the source-to-target effect is tested jointly across the channels.

## Question

What exact per-signal encoder configuration and stable component identity/order should represent these channels in the shared feature and lag layout?

