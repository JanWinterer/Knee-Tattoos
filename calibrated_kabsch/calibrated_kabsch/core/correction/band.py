"""The flexion band of a correction: the flexion range it was fitted on, and the OUT_OF_FLEX_BAND flag.

Rule (user, 2026-12-18; MASTER_PLAN 4.7): the band is the flexion range the correction was fitted on. The
population prior: its training rows' range. A fit on holds alone: the range of the holds used. A prior
fine-tuned on holds: the union of both. A frame whose first-pass flexion lies outside the band (no margin) is
flagged OUT_OF_FLEX_BAND, and the correction there holds the edge value (CorrectionModel.predict clamps to
the band). A NaN flexion is a failed frame: not flagged here, its status says it.

Flexion in deg, as the basis (first-pass flexion is a report quantity of the knee angles).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

OUT_OF_FLEX_BAND = 'OUT_OF_FLEX_BAND'


@dataclass(frozen=True)
class FlexionBand:
    """A union of closed flexion intervals, deg: sorted, disjoint, each (low, high) with low <= high."""

    intervals: tuple[tuple[float, float], ...]

    def __post_init__(self):
        values = np.asarray(self.intervals, dtype=float)
        if values.ndim != 2 or values.shape[1] != 2 or len(values) == 0 or not np.isfinite(values).all():
            raise ValueError(f'band intervals {self.intervals}: expected at least one finite (low, high) pair')
        if np.any(values[:, 0] > values[:, 1]) or np.any(values[1:, 0] <= values[:-1, 1]):
            raise ValueError(f'band intervals {self.intervals} must have low <= high, sorted and disjoint')

    @classmethod
    def of(cls, flexion_deg) -> FlexionBand:
        """The range [min, max] of the finite flexions."""
        x = np.asarray(flexion_deg, dtype=float).ravel()
        x = x[np.isfinite(x)]
        if len(x) == 0:
            raise ValueError('a band needs at least one finite flexion')
        return cls(((float(x.min()), float(x.max())),))

    def union(self, other: FlexionBand | None) -> FlexionBand:
        """Both bands together; overlapping or touching intervals merge."""
        if other is None:
            return self
        merged: list[list[float]] = []
        for low, high in sorted(self.intervals + other.intervals):
            if merged and low <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], high)
            else:
                merged.append([low, high])
        return FlexionBand(tuple((low, high) for low, high in merged))

    def contains(self, flexion_deg) -> np.ndarray:
        """(N,) True where the flexion lies in an interval (edges included); False for NaN."""
        x = np.atleast_1d(np.asarray(flexion_deg, dtype=float))
        inside = np.zeros(x.shape, dtype=bool)
        for low, high in self.intervals:
            inside |= (x >= low) & (x <= high)
        return inside

    def out_of_band(self, flexion_deg) -> np.ndarray:
        """(N,) True where a finite flexion lies outside the band: the OUT_OF_FLEX_BAND frames."""
        x = np.atleast_1d(np.asarray(flexion_deg, dtype=float))
        return np.isfinite(x) & ~self.contains(x)

    def clamp(self, flexion_deg) -> np.ndarray:
        """(N,) the nearest flexion in the band (the edge value outside it); NaN stays NaN."""
        x = np.atleast_1d(np.asarray(flexion_deg, dtype=float))
        candidates = np.stack([np.clip(x, low, high) for low, high in self.intervals])  # (I, N)
        nearest = np.argmin(np.abs(candidates - x), axis=0)
        out = candidates[nearest, np.arange(len(x))]
        out[~np.isfinite(x)] = np.nan
        return out

    def to_dict(self) -> dict:
        return {'kind': 'flexion_band', 'intervals_deg': [list(interval) for interval in self.intervals]}


def flags(out_of_band: np.ndarray) -> list[str]:
    """Per frame, the flags as one string ('' for none): OUT_OF_FLEX_BAND where out_of_band is True."""
    return [OUT_OF_FLEX_BAND if flagged else '' for flagged in np.asarray(out_of_band, dtype=bool)]
