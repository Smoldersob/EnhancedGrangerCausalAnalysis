# Defining String-Based Algebraic Relation Syntax

Type: grilling
Status: deferred
Blocked by: 01

## Question

Should algebraic relations later support a compact string equation form alongside the structured `lag_relations` declaration? If so, define a small, unambiguous grammar for target expressions, signal names, lag references, fixed or unknown coefficients, and offsets. Keep the structured form as the initial configuration and do not evaluate arbitrary Python expressions.

## Answer

Deferred. Do not design or implement further until the structured `type: algebraic` declaration has been used in practice. Idea to record for later: a compact equation string, for example

```
y = 0.5*x1[1] + ?*x2[2] + 3
```

where `?` means an unknown coefficient, `name[lag]` references a signal at a lag, names with special characters would be quoted, and a dedicated parser (never Python evaluation) would resolve it to the structured form.
