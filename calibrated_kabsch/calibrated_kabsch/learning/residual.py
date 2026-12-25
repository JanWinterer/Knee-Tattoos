"""Population fit of the residual prior (core/correction/residual.py): per K, r = y - L_K on each training body, with
L_K the line through that body's own reference hold and first K extra holds (holds.hold_order),
then fit_population on those rows. A body with fewer extra holds than K uses all it has.
"""

from __future__ import annotations

import numpy as np

from calibrated_kabsch.core.correction.basis import FlexionBasis
from calibrated_kabsch.core.correction.hip import KneeHipBasis
from calibrated_kabsch.core.correction.residual import ResidualPrior, holds_residual
from calibrated_kabsch.learning.fit_population import RIDGE, BodyRows, fit_population
from calibrated_kabsch.learning.holds import HoldObservation, holds_only


def residual_rows(rows: BodyRows, order: list[HoldObservation], k: int) -> BodyRows:
    """The body's rows with y - L_K, L_K through order[: K + 1] (the reference hold first)."""
    line = holds_only(order[: min(k, len(order) - 1) + 1], 'holds only', hip=np.ndim(rows.flexion_deg) == 2)
    return BodyRows(rows.body_id, rows.flexion_deg, holds_residual(line, rows.flexion_deg, rows.y))


def fit_residual_prior(
    bodies: list[str],
    rows: dict[str, BodyRows],
    orders: dict[str, list[HoldObservation]],
    ks,
    basis: FlexionBasis | KneeHipBasis,
    ridge: float = RIDGE,
    label: str = 'residual prior',
) -> ResidualPrior:
    """One residual prior per K on these training bodies (tau = 1, noise scale 1); info: per K the fit summary."""
    models, info = {}, {}
    for k in sorted(set(ks)):
        part = [residual_rows(rows[b], orders[b], k) for b in bodies]
        models[k], info[k] = fit_population(part, basis, ridge, label=f'{label}; K = {k}')
    return ResidualPrior(models, label, info=info)
