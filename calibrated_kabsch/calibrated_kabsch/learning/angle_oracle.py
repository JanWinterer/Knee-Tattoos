"""Angle-space oracle floor (M13, user 2026-12-19; label CALIB_ORACLE, never a result).

Per test body: Kabsch's own knee-angle errors (flexion, varus, IE) on its test motions (the holds shard left
out), each regressed on the first-pass flexion with the prior's spline basis and ridge (fit_population.ridge_fit),
the fitted curve subtracted in-sample. It is the lowest angle error any correction that is a function of flexion
alone could reach. The pose-space oracle (oracle_floor.py) fits the bone twists instead, so it can sit above
holds only in angle error (STORY.md); this one cannot sit above the best flexion curve. Uses truth: learning/.
"""

from __future__ import annotations

import numpy as np

from calibrated_kabsch.core.correction.band import FlexionBand
from calibrated_kabsch.core.correction.basis import FlexionBasis
from calibrated_kabsch.data.dataset import HOLDS_MOTION
from calibrated_kabsch.learning.fit_population import RIDGE, ridge_fit
from calibrated_kabsch.learning.preview import knee_errors, ok_rows
from calibrated_kabsch.learning.targets import Targets

METHOD = 'oracle_angle'
DOFS = ('flexion_deg', 'varus_deg', 'ie_deg')
LABEL = (
    'angle-space oracle floor (CALIB_ORACLE, never a result): the body\'s own best flexion curve of its Kabsch '
    'flexion, varus and IE errors on its test motions'
)


def angle_oracle_errors(
    targets: dict[str, Targets], basis: FlexionBasis | None = None, ridge: float = RIDGE
) -> dict[str, dict[str, np.ndarray]]:
    """{motion: {dof: (P,) error after the body's best flexion curve}} (deg) for the test motions; the curve is
    fitted on the usable frames (preview.ok_rows, finite errors) and applied to every frame, clamped to their
    flexion range. NaN where the first-pass flexion or the Kabsch error is NaN."""
    basis = basis or FlexionBasis()
    motions = {m: t for m, t in targets.items() if m != HOLDS_MOTION}
    raw = {m: knee_errors(t.T_FT, t) for m, t in motions.items()}
    keep = {m: ok_rows(t) & np.all([np.isfinite(raw[m][d]) for d in DOFS], axis=0) for m, t in motions.items()}
    x = np.concatenate([t.flexion_deg[keep[m]] for m, t in motions.items()])
    if len(x) < basis.size:
        raise ValueError(f'{len(x)} usable frames, fewer than the {basis.size} basis functions')
    y = np.column_stack([np.concatenate([raw[m][d][keep[m]] for m in motions]) for d in DOFS])
    W = ridge_fit(basis(x), y, ridge)  # (3, p)
    band = FlexionBand.of(x)
    out = {}
    for m, t in motions.items():
        flex = np.asarray(t.flexion_deg, dtype=float)
        fit = np.full((len(flex), len(DOFS)), np.nan)
        finite = np.isfinite(flex)
        fit[finite] = basis(band.clamp(flex[finite])) @ W.T
        out[m] = {d: np.asarray(raw[m][d], dtype=float) - fit[:, k] for k, d in enumerate(DOFS)}
    return out
