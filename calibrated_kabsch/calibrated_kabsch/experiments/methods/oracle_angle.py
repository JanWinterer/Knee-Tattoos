"""Angle-space oracle floor (CALIB_ORACLE, a reference, never a result): Kabsch's own flexion, varus and IE errors
minus the body's best curve over first-pass flexion.

It is the lowest angle error any function of flexion alone could reach. The pose-space floor (oracle_floor.py) fits bone
twists instead, so its angle error can be higher. Only the three angles are corrected; there are no bone poses.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from calibrated_kabsch.core.correction.band import FlexionBand
from calibrated_kabsch.core.correction.basis import FlexionBasis
from calibrated_kabsch.experiments.methods.base import Estimate, EvalBody, Method, apply, no_fit
from calibrated_kabsch.learning.fit_population import RIDGE, ridge_fit
from calibrated_kabsch.learning.targets import Targets, knee_errors, ok_rows

ANGLES = ('flexion_deg', 'varus_deg', 'ie_deg')
LABEL = (
    'angle-space oracle floor (CALIB_ORACLE, never a result): the body\'s own best flexion curve of its Kabsch '
    'flexion, varus and IE errors on its test motions'
)


def angle_oracle_errors(
    targets: dict[str, Targets], basis: FlexionBasis | None = None, ridge: float = RIDGE
) -> dict[str, dict[str, np.ndarray]]:
    """{motion: {angle: (P,) error after the body's best flexion curve}} (deg). The curve is fitted on the usable
    frames and applied to every frame, clamped to their flexion range. NaN where the first-pass flexion or the Kabsch
    error is NaN."""
    basis = basis or FlexionBasis()
    raw = {m: knee_errors(t.T_FT, t) for m, t in targets.items()}
    keep = {m: ok_rows(t) & np.all([np.isfinite(raw[m][d]) for d in ANGLES], axis=0) for m, t in targets.items()}
    x = np.concatenate([t.flexion_deg[keep[m]] for m, t in targets.items()])
    if len(x) < basis.size:
        raise ValueError(f'{len(x)} usable frames, fewer than the {basis.size} basis functions')
    y = np.column_stack([np.concatenate([raw[m][d][keep[m]] for m in targets]) for d in ANGLES])
    W = ridge_fit(basis(x), y, ridge)  # (3, p)
    band = FlexionBand.of(x)
    out = {}
    for m, t in targets.items():
        fit = np.full((len(t.flexion_deg), len(ANGLES)), np.nan)
        finite = np.isfinite(t.flexion_deg)
        fit[finite] = basis(band.clamp(t.flexion_deg[finite])) @ W.T
        out[m] = {d: raw[m][d] - fit[:, k] for k, d in enumerate(ANGLES)}
    return out


def estimate(state, body: EvalBody) -> list[Estimate]:
    fitted = angle_oracle_errors(body.targets)
    return [
        replace(
            e, errors={**{dof: np.full(len(v), np.nan) for dof, v in e.errors.items()}, **fitted[e.motion]}, bones=None
        )
        for e in apply(None, body, 'oracle_angle', 0)
    ]


METHOD = Method('oracle_angle', LABEL, no_fit, estimate, oracle=True, uses_holds=False)
