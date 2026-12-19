"""Angle-space oracle floor (M13): the residual of a ridge least-squares fit, on a tiny stand-in dataset."""

import numpy as np
import pytest

from calibrated_kabsch.core.correction.basis import FlexionBasis
from calibrated_kabsch.data.dataset import HOLDS_MOTION
from calibrated_kabsch.learning import consistency as con
from calibrated_kabsch.learning.angle_oracle import DOFS, angle_oracle_errors
from calibrated_kabsch.learning.fit_population import RIDGE
from calibrated_kabsch.learning.preview import knee_errors, ok_rows


@pytest.mark.slow
def test_residual_satisfies_the_ridge_normal_equations(tiny_exp):
    """On the fitted frames, phi^T r = ridge * w, i.e. the curve is the ridge least-squares fit; off them (none
    here unless a frame failed) the curve is still applied."""
    d = con.load_fold_data(tiny_exp)
    body = d.bodies[0]
    targets = d.targets[body]
    got = angle_oracle_errors(targets)
    basis = FlexionBasis()
    motions = [m for m in targets if m != HOLDS_MOTION]
    assert list(got) == motions
    for dof in DOFS:
        raw = {m: knee_errors(targets[m].T_FT, targets[m])[dof] for m in motions}
        keep = {m: ok_rows(targets[m]) & np.isfinite(raw[m]) for m in motions}
        phi = np.concatenate([basis(targets[m].flexion_deg[keep[m]]) for m in motions])
        r = np.concatenate([got[m][dof][keep[m]] for m in motions])
        y = np.concatenate([raw[m][keep[m]] for m in motions])
        w = np.linalg.lstsq(phi, y - r, rcond=None)[0]  # the fitted curve's weights
        np.testing.assert_allclose(phi.T @ r, RIDGE * w, atol=1e-8 * max(1.0, np.abs(phi.T @ y).max()))
        assert np.std(r) < np.std(y)  # the knee_bend error depends on flexion: the curve takes some of it
