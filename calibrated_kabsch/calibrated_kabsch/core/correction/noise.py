"""Frame-level noise of a correction's angle error (M13b): a variance (deg^2) per K, DOF and knee-angle band of the
first-pass flexion, added to the posterior variance to give the predictive sd, sqrt(posterior + noise).

The posterior sd of row A holds only the between-body curve uncertainty; the noise term holds what a flexion curve
cannot reach (hysteresis, hip, tracking noise). It is estimated on training bodies only (learning/noise.py); this
module only stores and looks it up, so the estimator never sees truth. A flexion outside the bands takes the
nearest band; a non-finite flexion gives NaN.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DOFS = ('flexion_deg', 'varus_deg')
EDGES_DEG = (-5.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0, 105.0)  # the M13 knee-angle bands (evaluation/angle_bands.py)


def band_index(flexion_deg, edges_deg) -> np.ndarray:
    """(N,) index of the band [lo, hi) of each flexion (deg), the last band closed, clamped to the first and last
    band; -1 where the flexion is not finite."""
    x = np.atleast_1d(np.asarray(flexion_deg, dtype=float))
    edges = np.asarray(edges_deg, dtype=float)
    k = np.clip(np.searchsorted(edges, x, side='right') - 1, 0, len(edges) - 2)
    return np.where(np.isfinite(x), k, -1)


@dataclass(frozen=True)
class PredictiveNoise:
    """edges_deg: band edges of the first-pass flexion (deg, increasing, at least 2). var: K -> DOF -> (bands,)
    noise variance (deg^2, finite, >= 0). label: how it was estimated. info: JSON-ready notes (frames per band)."""

    edges_deg: tuple[float, ...]
    var: dict[int, dict[str, np.ndarray]]
    label: str = ''
    info: dict = field(default_factory=dict, compare=False)

    def __post_init__(self):
        edges = np.asarray(self.edges_deg, dtype=float)
        if len(edges) < 2 or not np.all(np.diff(edges) > 0):
            raise ValueError(f'band edges {self.edges_deg} must be at least 2 and increasing')
        for k, per_dof in self.var.items():
            for dof, v in per_dof.items():
                v = np.asarray(v, dtype=float)
                if v.shape != (len(edges) - 1,) or not (np.isfinite(v).all() and (v >= 0).all()):
                    raise ValueError(f'K = {k}, {dof}: noise variance {v} must be {len(edges) - 1} finite values >= 0')

    @property
    def ks(self) -> list[int]:
        return sorted(self.var)

    def variance(self, k: int, dof: str, flexion_deg) -> np.ndarray:
        """(N,) noise variance (deg^2) at these first-pass flexions (deg); NaN where the flexion is not finite."""
        if k not in self.var:
            raise KeyError(f'no noise for K = {k}; estimated for {self.ks}')
        idx = band_index(flexion_deg, self.edges_deg)
        v = np.asarray(self.var[k][dof], dtype=float)
        return np.where(idx >= 0, v[np.maximum(idx, 0)], np.nan)

    def predictive_sd(self, k: int, dof: str, posterior_sd, flexion_deg) -> np.ndarray:
        """(N,) sqrt(posterior_sd^2 + noise variance) (deg)."""
        return np.sqrt(np.square(np.asarray(posterior_sd, dtype=float)) + self.variance(k, dof, flexion_deg))

    def to_dict(self) -> dict:
        return {
            'kind': 'band_noise',
            'edges_deg': [float(e) for e in self.edges_deg],
            'var_deg2': {str(k): {d: [float(x) for x in v] for d, v in per.items()} for k, per in self.var.items()},
            'label': self.label,
            'info': self.info,
        }

    @classmethod
    def from_dict(cls, d: dict) -> PredictiveNoise:
        if d.get('kind') != 'band_noise':
            raise ValueError(f'noise kind {d.get("kind")!r}, this code reads band_noise')
        var = {int(k): {dof: np.asarray(v, dtype=float) for dof, v in per.items()} for k, per in d['var_deg2'].items()}
        return cls(tuple(float(e) for e in d['edges_deg']), var, d.get('label', ''), d.get('info', {}))
