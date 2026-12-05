"""Final matrices and their coordinate contracts, independent of preparation."""

from dataclasses import dataclass
import numpy as np


def identity_target_inverse(values: np.ndarray, /) -> np.ndarray:
    """Explicit inverse for unscaled targets."""
    return values


@dataclass(frozen=True, eq=False)
class PreparedData:
    """Prepared result"""