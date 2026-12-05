from dataclasses import dataclass
from typing import Literal, Optional

from ..validation import validate_names

RemovalReason = Literal[
    "constant", 
    "duplicate", 
    "no_selected_lags", 
    "structural_exclusion", 
    "algebraic_redundancy",
    "other"
]


@dataclass(frozen=True)
class RemovedVariable:
    """A signal removed from named analytical roles, not necessarily all roles."""

    name: str
    reason: RemovalReason
    removed_roles: tuple[Literal["effect", "cause", "tested_cause"], ...]
    retained_variable: Optional[str] = None

    def __post_init__(self) -> None:
        validate_names((self.name,), "Removed variable")
        roles = validate_names(self.removed_roles, "Removed roles")
        if not roles or not set(roles) <= {"effect", "cause", "tested_cause"}:
            raise ValueError("removed_roles must contain known analytical roles.")
        if self.reason not in {
            "constant", "duplicate", "no_selected_lags", "structural_exclusion", "algebraic_redundancy",
        }:
            raise ValueError(f"Unknown removal reason: {self.reason!r}.")
        if self.retained_variable is not None:
            validate_names((self.name, self.retained_variable), "Removed variable and representative")
            if self.reason != "duplicate":
                raise ValueError("Only duplicate removal can name a retained equivalent variable.")
        object.__setattr__(self, "removed_roles", roles)