"""Error split (evaluation/metrics.py)."""

import numpy as np

from calibrated_kabsch.core import knee_angles as jcs
from calibrated_kabsch.evaluation import metrics as evaluate


def _poses(n, rng, scale, flex=0.0):
    """n random T_FT: every DOF ~ N(0, scale) (deg / mm), flexion offset by flex * 0..90 deg."""
    out = []
    for i in range(n):
        dof = {k: rng.normal(0, scale) for k in jcs.DOF}
        dof['flexion_deg'] += flex * 90 * i / max(n - 1, 1)
        out.append(jcs.compose(**dof, side='right'))
    return np.array(out)


def test_split_errors_add_up(rng):
    n = 20
    T_true = _poses(n, rng, 1.0, flex=1)
    T_clean = T_true @ _poses(n, rng, 0.5)
    T_trk = T_clean @ _poses(n, rng, 0.5)
    T_trk[3] = np.nan
    e = evaluate.split_errors(T_clean, T_trk, T_true, 'right')
    for k in jcs.DOF:
        np.testing.assert_allclose(e['estimation'][k] + e['tracking'][k], e['total'][k], atol=1e-9)
    assert np.isnan(e['tracking']['geodesic_deg'][3]) and np.isnan(e['total']['ap_mm'][3])


def test_split_errors_zero_tracking(rng):
    T_true = _poses(10, rng, 1.0, flex=1)
    e = evaluate.split_errors(T_true, T_true, T_true, 'left')
    for src in e:
        assert np.nanmax(np.abs(e[src][list(jcs.DOF) + ['geodesic_deg', 'trans_mm']].to_numpy())) < 1e-6
