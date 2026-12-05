"""Signal relations that can be expressed as algebraic identities (linear combinations of laggedsignals)."""

import numpy as np

from dataclasses import dataclass
from math import isfinite
from numbers import Real

from .verification_states import VerificationState
from ..validation import validate_names

def _finite_scalar(value, label: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a finite real scalar.")
    result = float(value)
    if not isfinite(result):
        raise ValueError(f"{label} must be a finite real scalar.")
    return result


@dataclass(frozen=True)
class AlgebraicTerm:
    """A coefficient of one original signal evaluated at time t - lag."""

    signal: str
    coefficient: float
    lag: int = 0

@dataclass(frozen=True)
class AlgebraicRelation:
    """An affine identity on original signals: target[t] = offset + sum(terms)."""

    target: str
    terms: tuple[AlgebraicTerm, ...]
    offset: float = 0
    verification_result: VerificationState = VerificationState.UNVERIFIED
    
    def __post_init__(self) -> None:
        validate_names((self.target,), "Relation target")
        terms = tuple(self.terms)
        if not terms or not all(isinstance(term, AlgebraicTerm) for term in terms):
            raise ValueError("A relation requires at least one AlgebraicTerm.")
        keys = {(term.signal, term.lag) for term in terms}
        if len(keys) != len(terms):
            raise ValueError("Relation terms must be distinct signal/lag pairs.")
        if (self.target, 0) in keys:
            raise ValueError("A relation cannot reference its contemporaneous target.")
        object.__setattr__(self, "terms", terms)
        object.__setattr__(self, "offset", _finite_scalar(self.offset, "Relation offset"))

    def __repr__(self) -> str: 
        terms_str = " + ".join(f"{term.coefficient}*{term.signal}[t-{term.lag}]" for term in self.terms)
        return f"{self.target}[t] = {self.offset} + {terms_str}"
