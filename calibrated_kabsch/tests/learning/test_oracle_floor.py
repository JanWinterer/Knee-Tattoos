"""Oracle floor (learning/oracle_floor.py): the body's own best flexion curve, holds shard left out."""

from types import SimpleNamespace

import numpy as np
import pytest

from calibrated_kabsch.core.correction.basis import FlexionBasis
from calibrated_kabsch.data.dataset import HOLDS_MOTION
from calibrated_kabsch.learning import oracle_floor as of

SEGS = ('FEMUR', 'TIBIA')


def targets(x, y, status=None):
    """The fields of Targets the fit reads: first-pass flexion, y per segment, status per frame."""
    return SimpleNamespace(flexion_deg=np.asarray(x, dtype=float), y=y, status=status or ['OK'] * len(x))


def test_recovers_a_curve_in_the_basis_and_ignores_the_holds_shard():
    rng = np.random.default_rng(0)
    basis = FlexionBasis()
    W = {s: rng.normal(0, 0.02, (6, basis.size)) for s in SEGS}
    x = np.linspace(0.0, 110.0, 400)
    y = {s: basis(x) @ W[s].T for s in SEGS}
    bad = targets(x, {s: v + 1.0 for s, v in y.items()})  # the holds shard: never used
    model = of.oracle_floor({'exam': targets(x, y), HOLDS_MOTION: bad}, basis, ridge=1e-9)
    for s in SEGS:
        np.testing.assert_allclose(model.predict(s, x)[0], y[s], atol=1e-9)
    assert of.CALIB_ORACLE in model.label and model.band.contains(np.array([0.0, 110.0])).all()
    assert not model.band.out_of_band(x).any()


def test_uses_only_usable_frames_and_refuses_too_few():
    x = np.linspace(0.0, 90.0, 50)
    y = {s: np.zeros((50, 6)) for s in SEGS}
    y['TIBIA'][3] = np.nan
    t = targets(x, y, status=['OK'] * 49 + ['FAILED'])
    model = of.oracle_floor({'exam': t})
    assert np.isfinite(model.mean['TIBIA']).all() and np.allclose(model.mean['TIBIA'], 0.0)
    with pytest.raises(ValueError, match='fewer than'):
        of.oracle_floor({'exam': targets(x[:3], {s: v[:3] for s, v in y.items()})})
