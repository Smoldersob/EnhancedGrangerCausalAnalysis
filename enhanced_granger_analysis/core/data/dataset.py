from __future__ import annotations

from typing import Iterable, Optional, Sequence, Union

import numpy as np
import pandas as pd

SplitSel = Union[int, Iterable[int]]
OriginSel = Union[int, str]


def _as_int_labels(values, n_rows: int, name: str) -> np.ndarray:
    """Validate per-row integer labels and return a read-only int64 copy.

    Args:
        values: Array-like of length ``n_rows``; integer dtype, or floats that
            are finite and integer-valued.
        n_rows: Required number of rows.
        name: Name used in error messages.
    """
    arr = np.asarray(values)
    if arr.ndim != 1 or arr.shape[0] != n_rows:
        raise ValueError(
            f"'{name}' must be a 1-D array of length {n_rows}, got shape {arr.shape}."
        )
    if arr.dtype.kind == "f":
        if not np.isfinite(arr).all():
            raise ValueError(f"'{name}' must not contain NaN or infinite values.")
        as_int = arr.astype(np.int64)
        if not np.array_equal(arr, as_int):
            raise TypeError(f"'{name}' must contain integer values, got non-integer floats.")
        arr = as_int
    elif arr.dtype.kind not in "iu":
        raise TypeError(f"'{name}' must have an integer dtype, got {arr.dtype}.")
    out = arr.astype(np.int64, copy=True)
    out.flags.writeable = False
    return out


class BlockedDataset:
    """DataFrame composed of contiguous origins with a write-once split.

    - ``data`` values may be modified in place; the number of rows and columns
      is fixed and verified on every access.
    - Origin ``i`` occupies rows ``[bounds[i], bounds[i + 1])``.
    - The split (one integer class per row) is assigned once via
      ``assign_split``; reassignment requires ``overwrite=True``.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        origin_bounds: Optional[Sequence[int]] = None,
        origin_names: Optional[Sequence[str]] = None,
    ):
        """Wrap a DataFrame and describe its origins.

        Args:
            data: Frame holding variables only (no label columns). It is shared,
                not copied.
            origin_bounds: Strictly increasing row boundaries ``[0, ..., n_rows]``;
                ``None`` means a single origin covering all rows.
            origin_names: Unique names, one per origin; defaults to "0", "1", ...
        """
        if not isinstance(data, pd.DataFrame):
            raise TypeError("'data' must be a pandas DataFrame.")
        n = len(data)
        self._data = data
        self._shape = tuple(data.shape)

        bounds = np.array([0, n] if origin_bounds is None else origin_bounds, dtype=np.int64)
        if bounds.ndim != 1 or bounds.size < 2 or bounds[0] != 0 or bounds[-1] != n:
            raise ValueError(f"'origin_bounds' must start at 0 and end at {n}.")
        if np.any(np.diff(bounds) <= 0):
            raise ValueError("'origin_bounds' must be strictly increasing (no empty origins).")
        bounds.flags.writeable = False
        self._bounds = bounds

        m = bounds.size - 1
        names = tuple(str(i) for i in range(m)) if origin_names is None else tuple(origin_names)
        if len(names) != m or len(set(names)) != m:
            raise ValueError(f"'origin_names' must contain {m} unique names.")
        self._names = names

        self._split: Optional[np.ndarray] = None
        self._pos: Optional[dict] = None

    # ---- constructors -------------------------------------------------
    @classmethod
    def from_datasets(
        cls, datasets: Sequence[pd.DataFrame], names: Optional[Sequence[str]] = None
    ) -> "BlockedDataset":
        """Concatenate datasets into one frame with a continuous RangeIndex.

        Origin ``i`` corresponds to ``datasets[i]`` and occupies the rows
        ``[bounds[i], bounds[i + 1])``. Original index labels are discarded, so
        they cannot collide; the position of a row within its dataset is
        ``row - bounds[i]``.

        Args:
            datasets: Non-empty sequence of non-empty frames with identical column
                sets (column order of the first frame is used).
            names: Optional unique origin names, one per dataset.
        """
        if len(datasets) == 0:
            raise ValueError("At least one dataset is required.")
        cols = list(datasets[0].columns)
        for i, d in enumerate(datasets):
            if len(d.columns) != len(cols) or set(d.columns) != set(cols):
                raise ValueError(f"Dataset {i} has columns different from dataset 0.")
        data = pd.concat([d[cols] for d in datasets], axis=0, ignore_index=True)
        bounds = np.r_[0, np.cumsum([len(d) for d in datasets])]
        return cls(data, bounds, names)  # empty datasets are rejected by the bounds check

    # ---- basic properties ---------------------------------------------
    def _check_shape(self) -> None:
        """Raise if the number of rows/columns of the shared frame has changed."""
        if tuple(self._data.shape) != self._shape:
            raise RuntimeError(
                f"The number of rows/columns of 'data' changed from {self._shape} "
                f"to {tuple(self._data.shape)}; this is not allowed."
            )

    @property
    def data(self) -> pd.DataFrame:
        self._check_shape()
        return self._data

    @property
    def n_rows(self) -> int:
        return self._shape[0]

    @property
    def origin_bounds(self) -> np.ndarray:
        return self._bounds

    @property
    def origin_names(self) -> tuple:
        return self._names

    # ---- origins ------------------------------------------------------
    def _origin_index(self, origin: OriginSel) -> int:
        """Resolve an origin name or integer index to a validated index."""
        if isinstance(origin, str):
            if origin not in self._names:
                raise KeyError(f"Unknown origin: {origin!r}. Available: {list(self._names)}.")
            return self._names.index(origin)
        i = int(origin)
        if not 0 <= i < len(self._names):
            raise KeyError(f"Unknown origin index: {origin!r}.")
        return i

    def origin_slice(self, origin: OriginSel) -> slice:
        """Return the row ``slice`` occupied by one origin.

        Args:
            origin: Origin name or integer index.
        """
        i = self._origin_index(origin)
        return slice(int(self._bounds[i]), int(self._bounds[i + 1]))

    def origin_of(self, rows) -> np.ndarray:
        """Map row positions to origin indices (O(log m) per row).

        Args:
            rows: Integer row position(s) in ``[0, n_rows)``.
        """
        rows = np.asarray(rows)
        if rows.size and (rows.min() < 0 or rows.max() >= self.n_rows):
            raise IndexError("Row position out of range.")
        return np.searchsorted(self._bounds[1:], rows, side="right")

    def origin_labels(self) -> np.ndarray:
        """Materialise per-row origin indices (O(n); use only when needed)."""
        return np.repeat(np.arange(len(self._names)), np.diff(self._bounds))

    def invalidate_leading(
        self,
        n: int,
        origins: Optional[Iterable[OriginSel]] = None,
        columns: Optional[Sequence] = None,
    ) -> "BlockedDataset":
        """Set NaN in the first ``n`` rows of each selected origin, in place.

        Used to invalidate rows lacking the required history (or whose lagged
        values would come from another origin). Modifies the shared frame.

        Args:
            n: Number of leading rows per origin to invalidate (>= 0). Values
                larger than an origin's length invalidate the whole origin.
            origins: Origin names/indices to process; ``None`` means all.
            columns: Column labels to invalidate; ``None`` means all columns.
                All selected columns must have a float dtype.
        """
        self._check_shape()
        if int(n) != n or n < 0:
            raise ValueError("'n' must be a non-negative integer.")
        n = int(n)
        cols = list(self._data.columns) if columns is None else list(columns)
        missing = [c for c in cols if c not in self._data.columns]
        if missing:
            raise KeyError(f"Unknown columns: {missing}.")
        bad = [c for c in cols if self._data[c].dtype.kind != "f"]
        if bad:
            raise TypeError(
                f"Columns {bad} are not float; cast them to float before invalidating."
            )
        sel = range(len(self._names)) if origins is None else [self._origin_index(o) for o in origins]
        col_pos = self._data.columns.get_indexer(cols)
        if (col_pos < 0).any():
            raise KeyError("Ambiguous or duplicated column labels are not supported.")
        for i in sel:
            start = int(self._bounds[i])
            stop = min(start + n, int(self._bounds[i + 1]))
            if stop > start:
                self._data.iloc[start:stop, col_pos] = np.nan
        return self

    # ---- split --------------------------------------------------------
    @property
    def has_split(self) -> bool:
        return self._split is not None

    @property
    def split_class(self) -> np.ndarray:
        self._require_split()
        return self._split

    def _require_split(self) -> None:
        """Raise if no split has been assigned yet."""
        if self._split is None:
            raise RuntimeError("Split is not assigned yet; call 'assign_split' first.")

    def assign_split(self, labels, *, overwrite: bool = False) -> "BlockedDataset":
        """Assign one integer split class per row (write-once).

        Args:
            labels: 1-D integer array of length ``n_rows``; e.g. 0/1/2 for
                train/val/test or fold numbers for k-fold.
            overwrite: Must be True to replace an existing assignment.
        """
        self._check_shape()
        if self._split is not None and not overwrite:
            raise RuntimeError(
                "Split is already assigned; pass overwrite=True to replace it explicitly."
            )
        lab = _as_int_labels(labels, self.n_rows, "split labels")
        order = np.argsort(lab, kind="stable")  # positions stay ascending within a block
        uniq, first = np.unique(lab[order], return_index=True)
        stops = np.r_[first[1:], lab.size]
        pos = {int(u): order[a:b] for u, a, b in zip(uniq, first, stops)}
        for p in pos.values():
            p.flags.writeable = False
        self._split, self._pos = lab, pos
        return self

    def assign_contiguous_split(
        self, k: int, *, per_origin: bool = True, overwrite: bool = False
    ) -> "BlockedDataset":
        """Assign ``k`` contiguous, nearly equal split classes numbered 0..k-1.

        Args:
            k: Number of split classes (>= 1).
            per_origin: If True, split each origin separately (same numbers in
                every origin); otherwise split the whole frame at once.
            overwrite: Passed to ``assign_split``.
        """
        if k < 1:
            raise ValueError("'k' must be >= 1.")
        lab = np.empty(self.n_rows, dtype=np.int64)
        spans = (
            [(int(a), int(b)) for a, b in zip(self._bounds[:-1], self._bounds[1:])]
            if per_origin
            else [(0, self.n_rows)]
        )
        for a, b in spans:
            m = b - a
            if k > m:
                raise ValueError(f"Cannot create {k} non-empty blocks from {m} rows.")
            lab[a:b] = np.arange(m) * k // m
        return self.assign_split(lab, overwrite=overwrite)

    @property
    def blocks(self) -> list:
        self._require_split()
        return sorted(self._pos)

    def _norm(self, blocks: SplitSel) -> list:
        """Normalise a split selection to a validated, non-empty list of ints."""
        if isinstance(blocks, (int, np.integer)) and not isinstance(blocks, bool):
            sel = [int(blocks)]
        else:
            sel = [int(b) for b in blocks]
        if not sel:
            raise ValueError("At least one split class must be selected.")
        missing = [b for b in sel if b not in self._pos]
        if missing:
            raise KeyError(f"Unknown split classes: {missing}. Available: {self.blocks}.")
        return sel

    # ---- selection ----------------------------------------------------
    def indices(self, blocks: SplitSel) -> np.ndarray:
        """Return sorted row positions belonging to the selected split classes.

        Args:
            blocks: One split class or an iterable of them.
        """
        self._check_shape()
        self._require_split()
        sel = self._norm(blocks)
        if len(sel) == 1:
            return self._pos[sel[0]]
        return np.sort(np.concatenate([self._pos[b] for b in sel]))

    def indices_except(self, blocks: SplitSel) -> np.ndarray:
        """Return sorted row positions NOT in the selected split classes.

        Args:
            blocks: One split class or an iterable of them to exclude.
        """
        mask = np.ones(self.n_rows, dtype=bool)
        mask[self.indices(blocks)] = False
        return np.flatnonzero(mask)

    def get(self, blocks: SplitSel, dropna: bool = False) -> pd.DataFrame:
        """Return rows of the selected split classes.

        Args:
            blocks: One split class or an iterable of them.
            dropna: If True, drop rows containing any NaN (positions then no
                longer align with ``indices``).
        """
        out = self._data.iloc[self.indices(blocks)]
        return out.dropna() if dropna else out

    def get_except(self, blocks: SplitSel, dropna: bool = False) -> pd.DataFrame:
        """Return rows outside the selected split classes.

        Args:
            blocks: One split class or an iterable of them to exclude.
            dropna: If True, drop rows containing any NaN.
        """
        out = self._data.iloc[self.indices_except(blocks)]
        return out.dropna() if dropna else out