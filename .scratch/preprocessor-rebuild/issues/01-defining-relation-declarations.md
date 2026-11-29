# Defining Configuration-Backed Relation Declarations

Type: grilling
Status: resolved

## Confirmed constraints

- Process relations are configured statements about signal/process relationships, distinct from parameter relation constraints, which restrict model weights and are not tested or verified.
- Process relations may inform lag selection only after analysis by a policy; they are declarations, not policy actions or verified Granger effects. This rebuild does not infer them automatically.
- Keep the general relation concept separate from policy decisions. The relation-tied `RelationPolicyDecision` is not the target design.
- Separate algebraic relations from a registry-resolved family of non-algebraic process-relation classes.
- The registry selects the relation class; a regulator type name (for example, `P`, `PI`, or `PID`) is a parameter on the regulator-relation object, not the class selector.
- A general process relation has inputs and outputs. A signal may occur on both sides, but this overlap must produce a warning.
- An explicit no-relation declaration names exactly two distinct signals as an unordered pair. Its verification and lag-selection effect remain policy-owned.
- A regulator relation has a free-form regulator type and at least two unique involved signals. Participant roles are not encoded by signal-list position.
- User declarations use a strict `type`/`params` mapping with class selectors `general`, `no_relation`, and `regulator`; `regulator_type` is a free-form parameter.
- The configuration loader reads the document structure; preprocessing checks basic required fields and resolves declarations to typed relation objects. Each relation type has its own validation method, invoked by a policy only for relation types it can use; signal/role checks are policy-scoped. The policy determines how validation and process types affect the lag-selection space.
- Use `lag_relations` for algebraic and process relations that inform lag selection, and rename the existing parameter-only configuration field to `weight_constraints`.
- Keep user YAML/JSON configuration flat: `lag_relations` maps into preparation, while `weight_constraints` maps into modeling. Provide correspondingly named fluent-builder methods.
- Algebraic relations keep a distinct contract and need their own readable configuration/resolution path. The design supports unspecified coefficients.
- An unspecified algebraic coefficient is not inferred by the generic resolver. Only a selected policy may fit or verify coefficients, using the current preparation fit scope.
- For the initial configuration, a structured `type: algebraic` declaration with `target`, `terms` (`signal`, `lag`, and numeric or `unknown` coefficient), and `offset` is acceptable. A string-based equation syntax is a deferred follow-up.
- `ProcessRelation` is the common base for `GeneralProcessRelation`, `NoRelation`, and `RegulatorProcessRelation`; `AlgebraicRelation` remains a separate type.
- A general relation’s `name` is a human-readable declaration identifier; its `inputs` and `outputs` form one grouped relation, not automatically expanded pairs.
- Algebraic relation structure is checked at resolution: target and non-empty terms are required; lags are non-negative integers; offset is finite; term coefficients are finite/nonzero or explicitly unknown; repeated signal/lag terms and contemporaneous target terms are invalid.

## Question

Which process-relation forms should configuration support, how should they be represented and validated, and where should parsing occur? Define the general relation interface without embedding a policy action in it.

## Answer

### Separate lag-selection relations from weight constraints

Use the flat user-facing configuration keys `lag_relations` and `weight_constraints`. Map `lag_relations` to preparation and `weight_constraints` to modeling; expose correspondingly named fluent-builder methods. The existing `relations` configuration field currently represents parameter/weight constraints, not process relationships, so rename it rather than combining the concepts.

Lag-selection relations are configured inputs, not inferred facts or policy actions. They inform lag selection only after a policy analyzes or verifies them. Replace `RelationPolicyDecision` with the distinct relation declarations and the policy's own result contract.

### Relation forms and resolution

Use a strict `{"type": ..., "params": {...}}` declaration for lag relations. Preprocessing resolves declarations to typed objects after the generic configuration loader reads the document. Resolution checks the registered selector and required structural fields. Unknown selectors and malformed declarations fail clearly.

`AlgebraicRelation` remains separate from the non-algebraic `ProcessRelation` family:

- The common `ProcessRelation` base has three built-in registered forms: `GeneralProcessRelation` (`general`), `NoRelation` (`no_relation`), and `RegulatorProcessRelation` (`regulator`). The registry is extensible through `register_process_relation(...)`; a custom relation has no lag-selection effect unless a policy supports it.
- `GeneralProcessRelation` has a unique, human-readable `name`, `inputs`, and `outputs`. The two non-empty lists describe one grouped relation, not automatically expanded pairs. Order is presentation-only. A signal may be on both sides, which is allowed with a warning.
- `NoRelation` declares exactly two distinct signal names as an unordered pair. Whether and how that negative declaration is verified or affects lag selection is policy-defined.
- `RegulatorProcessRelation` has a free-form regulator type string (such as `P`, `PI`, or `PID`) and at least two unique involved signal names. The regulator type is object data, not a registry selector; signal-list position does not encode process role.

Each relation type has its own validation method. A policy invokes validation only for relation forms it supports; signal existence and process-role checks are policy-scoped. The policy determines what a validated relation or process type means and how it changes the lag-selection space.

### Algebraic relation configuration

For the initial version, represent an algebraic relation with a structured `type: algebraic` declaration containing `target`, `terms` (`signal`, `lag`, and `coefficient`), and `offset`. A coefficient is either finite and nonzero or explicitly `unknown`; unknown coefficients are independent, and the offset is a finite numeric value defaulting to zero. Resolution rejects empty terms, negative/non-integer lags, repeated signal/lag pairs, and a contemporaneous reference to the target.

An `unknown` coefficient is not inferred by the generic resolver. Only a selected policy may fit or verify it, using the current preparation fit scope. A string-based equation form is deferred; the follow-up decision is captured in [Defining String-Based Algebraic Relation Syntax](./08-defining-string-based-algebraic-relation-syntax.md).

### Current implementation note

Currently, `ModelingSpec.relations` resolves to `RelationConstraintsSpec` for model-weight restrictions. `AlgebraicRelation` requires fixed numeric coefficients and is not parsed from user configuration; `ProcessRelation` is currently a concrete named association type. The design above is a planned contract, not current behavior.

