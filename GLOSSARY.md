# Enhanced Granger Causal Analysis

This project analyzes temporal dependencies among process variables using Granger and Granger-like methods. Its results describe predictive evidence, not proof of intervention-level causation.

## Language

**Granger effect**:
Evidence that the past values of one variable add predictive information about another variable, conditional on the other included variables. The selected lags are tested together; this is predictive evidence, not proof that intervening on the first variable changes the second.
_Avoid_: causal effect (unqualified), proven cause

**Lag-selection relation**:
A configured algebraic or process relationship among signals that preparation analyzes as input to lag selection. It is not a restriction on model coefficient weights.

**Algebraic relation**:
A mathematical relationship expressing one signal in terms of other signals; its coefficients may be specified or left unknown.

**Process relation**:
A configured statement about a relationship among process signals, assessed by a policy before it informs lag selection. It is not itself a policy action or a verified Granger effect.

**Weight constraint**:
A configured restriction on model weights between a cause and an effect. It constrains model parameters and is not a tested or verified statement about the process.

**Measurement segment**:
A regular, time-ordered measurement window of the same object. Separate segments may have unobserved time between them, and lag history does not continue across their boundaries.
_Avoid_: independent process run

**Walk-forward validation**:
An evaluation approach that trains on earlier observations and tests predictions on later observations, preserving time order within each **Measurement segment**.
