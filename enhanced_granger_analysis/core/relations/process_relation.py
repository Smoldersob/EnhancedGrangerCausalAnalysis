"""Template of process signal relation."""

from dataclasses import dataclass
from typing import Literal

from .verification_states import VerificationState
from ..validation import validate_names


@dataclass(frozen=True)
class ProcessRelation:
    """Named process association with an opaque kind and ordered participants.

    No graph, feedback semantics, or Granger restrictions are implied.
    """

    name: str
    kind: str
    signals: tuple[str, ...]
    verification_result: VerificationState = VerificationState.UNVERIFIED
        
    def __post_init__(self) -> None:
        validate_names((self.name,), "Process relation name")
        validate_names((self.kind,), "Process relation kind")
        signals = validate_names(self.signals, "Process relation signals")
        if len(signals) < 2:
            raise ValueError("A process relation requires at least two signals.")
        object.__setattr__(self, "signals", signals)

    def verify_kind(self, expected: Literal["causal", "concurrent"]) -> None:
        if self.kind != expected:
            raise ValueError(f"Process relation {self.name!r} is not {expected}.")