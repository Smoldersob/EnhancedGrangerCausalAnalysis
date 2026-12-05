import numpy as np

def validate_names(values, label: str) -> tuple[str, ...]:
    if isinstance(values, str):
        raise ValueError(f"{label} must be a sequence of names, not a string.")
    names = tuple(values)
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError(f"{label} must contain non-empty strings.")
    if len(set(names)) != len(names):
        raise ValueError(f"{label} must contain unique names.")
    return names


def binary_mask(value, shape: tuple[int, int]) -> np.ndarray:
    mask = np.asarray(value)
    if mask.shape != shape:
        raise ValueError(f"Mask must have shape {shape}.")
    if mask.dtype.kind not in "biuf":
        raise TypeError("Mask must be boolean or numeric.")
    if not np.all((mask == 0) | (mask == 1)):
        raise ValueError("Mask must contain only 0 and 1.")
    result = np.array(mask, dtype=bool, copy=True)
    result.setflags(write=False)
    return result