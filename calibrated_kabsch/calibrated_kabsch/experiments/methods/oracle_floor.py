"""Oracle floor (CALIB_ORACLE, a reference, never a result): the body's own best flexion curve, fitted to its true
targets on the very motions it is tested on. How much room is left above it for any flexion-based correction.

Fit: the ridge regression of the prior's per-body curves (fit_population.ridge_fit) on the usable frames, without
covariance or noise. It minimises the squared bone twist, so compare it on RMSE and p95, not on the median.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from calibrated_kabsch.core.correction.band import FlexionBand
from calibrated_kabsch.core.correction.basis import FlexionBasis
from calibrated_kabsch.core.correction.model import N_COMPONENTS, CorrectionModel
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.experiments.methods.base import Estimate, EvalBody, Method, apply, no_fit
from calibrated_kabsch.learning.fit_population import RIDGE, ridge_fit
from calibrated_kabsch.learning.targets import Targets, ok_rows

CALIB_ORACLE = 'CALIB_ORACLE'
LABEL = f'oracle floor ({CALIB_ORACLE}, never a result): the body\'s own best flexion curve on its test motions'


def oracle_floor(
    targets: dict[str, Targets], basis: FlexionBasis | None = None, ridge: float = RIDGE
) -> CorrectionModel:
    """The best curve of one body from the targets of its tested motions."""
    basis = basis or FlexionBasis()
    keep = {m: ok_rows(t) for m, t in targets.items()}
    x = np.concatenate([t.flexion_deg[keep[m]] for m, t in targets.items()])
    if len(x) < basis.size:
        raise ValueError(f'{len(x)} usable frames, fewer than the {basis.size} basis functions')
    phi = basis(x)
    p = N_COMPONENTS * basis.size
    mean, cov, noise = {}, {}, {}
    for seg in SEGMENTS:
        y = np.concatenate([t.y[seg][keep[m]] for m, t in targets.items()])
        mean[seg] = ridge_fit(phi, y, ridge).ravel()  # component-major, as CorrectionModel
        cov[seg], noise[seg] = np.zeros((p, p)), np.zeros((N_COMPONENTS, N_COMPONENTS))
    return CorrectionModel(basis, mean, cov, noise, LABEL, FlexionBand.of(x))


def estimate(state, body: EvalBody) -> list[Estimate]:
    # its own frames set its band, so no frame counts as outside
    return [replace(e, band=None) for e in apply(oracle_floor(body.targets), body, 'oracle_floor', 0)]


METHOD = Method('oracle_floor', LABEL, no_fit, estimate, oracle=True, uses_holds=False)
