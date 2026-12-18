"""Oracle floor (user, 2026-12-18; label CALIB_ORACLE, never a result): per test body, the best curve over flexion
fitted to that body's own true targets y on its test motions (the holds shard left out), the spline basis of the
prior, no holds limit. Applied in-sample to the same frames, it is the lowest error any flexion-based correction
could reach, so the step 6 table shows how much room is left above it.

Fit: per segment and component fit_population.ridge_fit (RIDGE, as the prior's per-body curves) on the usable
frames (preview.ok_rows), regressed on the first-pass flexion. A zero covariance and noise; band = the flexion
range of those frames, so no frame is flagged. Uses truth: it lives in learning/.
"""

from __future__ import annotations

import numpy as np

from calibrated_kabsch.core.correction.band import FlexionBand
from calibrated_kabsch.core.correction.basis import FlexionBasis
from calibrated_kabsch.core.correction.model import N_COMPONENTS, CorrectionModel
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.data.dataset import HOLDS_MOTION
from calibrated_kabsch.learning.fit_population import RIDGE, ridge_fit
from calibrated_kabsch.learning.preview import ok_rows
from calibrated_kabsch.learning.targets import Targets

CALIB_ORACLE = 'CALIB_ORACLE'
METHOD = 'oracle_floor'
LABEL = f'oracle floor ({CALIB_ORACLE}, never a result): the body\'s own best flexion curve on its test motions'


def oracle_floor(
    targets: dict[str, Targets], basis: FlexionBasis | None = None, ridge: float = RIDGE
) -> CorrectionModel:
    """The oracle floor curve of one body from its targets per motion (the holds motion is left out)."""
    basis = basis or FlexionBasis()
    motions = {m: t for m, t in targets.items() if m != HOLDS_MOTION}
    keep = {m: ok_rows(t) for m, t in motions.items()}
    x = np.concatenate([t.flexion_deg[keep[m]] for m, t in motions.items()])
    if len(x) < basis.size:
        raise ValueError(f'{len(x)} usable frames, fewer than the {basis.size} basis functions')
    phi = basis(x)
    p = N_COMPONENTS * basis.size
    mean, cov, noise = {}, {}, {}
    for seg in SEGMENTS:
        y = np.concatenate([t.y[seg][keep[m]] for m, t in motions.items()])
        mean[seg] = ridge_fit(phi, y, ridge).ravel()  # component-major, as CorrectionModel
        cov[seg], noise[seg] = np.zeros((p, p)), np.zeros((N_COMPONENTS, N_COMPONENTS))
    return CorrectionModel(basis, mean, cov, noise, LABEL, FlexionBand.of(x))
