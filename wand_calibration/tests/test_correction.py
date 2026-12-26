import numpy as np
import pytest

from calibrated_kabsch.core.correction.hip import HoldSurface
from calibrated_kabsch.core.correction.piecewise import PiecewiseLinearCorrection
from wand_calibration import correction
from wand_calibration.procedure import ANGLES, Correction, ProcedureError

RNG = np.random.default_rng(3)


def twists(n):
    return {s: RNG.normal(size=(n, 6)) for s in ('FEMUR', 'TIBIA')}


def angles(**given):
    n = len(next(iter(given.values())))
    return {a: np.asarray(given.get(a, np.zeros(n)), dtype=float) for a in ANGLES}


def test_with_the_knee_alone_it_is_the_line_through_the_holds():
    knee, y = [90.0, 0.0, 34.0, 61.0], twists(4)
    new, old = correction.ThroughHolds.from_holds(('knee',), knee, y), PiecewiseLinearCorrection.from_holds(knee, y, '')
    at = np.linspace(-20, 130, 200)
    for s in y:
        np.testing.assert_allclose(new.predict(s, at), old.predict(s, at)[0], atol=1e-10)


@pytest.mark.parametrize('n', [1, 2, 3, 8, 15])
def test_it_goes_through_every_hold_at_any_pose_in_any_order(n):
    names, y = ('knee', 'hip', 'varus', 'rotation'), twists(n)
    x = RNG.uniform(-1, 1, (n, 4)) * [90, 60, 10, 20]
    c = correction.ThroughHolds.from_holds(names, x, y)
    order = RNG.permutation(n)
    again = correction.ThroughHolds.from_holds(names, x[order], {s: v[order] for s, v in y.items()})
    for s in y:
        np.testing.assert_allclose(c.predict(s, x), y[s], atol=1e-9)
        np.testing.assert_allclose(again.predict(s, x), y[s], atol=1e-9)


def test_far_away_it_stays_bounded():
    x, y = RNG.uniform(0, 90, (6, 2)), twists(6)
    far = correction.ThroughHolds.from_holds(('knee', 'hip'), x, y).predict('FEMUR', [[1e4, 1e4]])
    assert np.abs(far).max() < 20 * np.abs(y['FEMUR']).max()


def test_equal_holds_count_with_their_mean():
    y = {'FEMUR': np.arange(18.0).reshape(3, 6)}
    c = correction.ThroughHolds.from_holds(('knee',), [0, 60, 61], y)
    np.testing.assert_allclose(c.predict('FEMUR', 60.5)[0], y['FEMUR'][1:].mean(axis=0), atol=1e-9)


def test_auto_takes_the_hip_only_when_the_holds_move_it_alone():
    y = twists(4)
    sliding = correction.build(Correction(), angles(knee=[0, 30, 60, 90], hip=[0, 15, 30, 45]), y)
    assert sliding.angles == ('knee',)
    free = angles(knee=[0, 90, 0, 90], hip=[0, 0, 90, 90])
    surface = correction.build(Correction(), free, y)
    assert isinstance(surface, correction.SurfaceThroughHolds)
    old = HoldSurface.from_holds(np.column_stack([free['knee'], free['hip']]), y, '')
    np.testing.assert_allclose(surface.predict('TIBIA', [[40, 70]]), old.predict('TIBIA', [[40, 70]])[0], atol=1e-12)
    many = angles(knee=RNG.uniform(0, 90, 8), hip=RNG.uniform(0, 90, 8))
    assert isinstance(correction.build(Correction(), many, twists(8)), correction.ThroughHolds)


def test_the_surface_says_when_the_holds_do_not_support_it():
    with pytest.raises(ProcedureError, match='differ enough'):
        correction.build(Correction(method='surface'), angles(knee=[0, 30, 60], hip=[0, 15, 30]), twists(3))


def test_outside():
    c = correction.build(Correction(), angles(knee=[0, 90]), twists(2))
    assert correction.outside(c, angles(knee=[-10, 1, 45, 91, 99])).tolist() == [True, False, False, False, True]
