"""Population fit of the residual prior (learning/residual.py): per K the residual to the line through each training
body's own holds, then fit_population. Synthetic curves."""

import numpy as np
import pytest

from calibrated_kabsch.core.correction.basis import FlexionBasis
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.learning.fit_population import BodyRows
from calibrated_kabsch.learning.preview import HoldObservation
from calibrated_kabsch.learning.residual import fit_residual_prior, residual_rows

X = np.linspace(0.0, 120.0, 241)
HOLD_DEG = (0.0, 90.0, 30.0, 60.0)  # the reference hold, then the extra holds in order


def shape(x):
    """A shared smooth curve, 0 at the reference hold (rad-sized)."""
    return 0.02 * np.sin(np.radians(x) * 1.5)


def body(i: int, amount: float):
    """Rows y = amount * shape in rx of every segment (other components 0), and its holds on the curve."""
    y = np.zeros((len(X), 6))
    y[:, 0] = amount * shape(X)
    rows = BodyRows(f'b{i}', X.copy(), {seg: y.copy() for seg in SEGMENTS})
    order = []
    for index, deg in enumerate(HOLD_DEG):
        h = np.zeros(6)
        h[0] = amount * shape(deg)
        order.append(HoldObservation(index, [index], deg, deg, {seg: h.copy() for seg in SEGMENTS}))
    return rows, order


def test_residual_rows_are_y_minus_the_line_through_the_first_k_plus_1_holds():
    rows, order = body(0, 1.0)
    r1 = residual_rows(rows, order, 1)  # line through 0 and 90 deg
    line = np.interp(X, [0.0, 90.0], [0.0, shape(90.0)])
    line[X > 90.0] = shape(90.0)  # edge value held
    np.testing.assert_allclose(r1.y['TIBIA'][:, 0], shape(X) - line, atol=1e-15)
    at = np.isin(X, [0.0, 90.0])
    assert np.abs(r1.y['TIBIA'][at]).max() < 1e-15 and np.abs(r1.y['TIBIA'][:, 1:]).max() == 0.0
    r0 = residual_rows(rows, order, 0)  # the reference hold only, at 0: the line is 0
    np.testing.assert_allclose(r0.y['FEMUR'], rows.y['FEMUR'])
    capped = residual_rows(rows, order, 9)  # more K than holds: all of them
    np.testing.assert_allclose(capped.y['FEMUR'], residual_rows(rows, order, 3).y['FEMUR'])


def test_fit_is_one_prior_per_k_whose_mean_is_the_mean_residual():
    amounts = np.linspace(0.6, 1.4, 6)
    data = {f'b{i}': body(i, a) for i, a in enumerate(amounts)}
    rows = {b: d[0] for b, d in data.items()}
    orders = {b: d[1] for b, d in data.items()}
    prior = fit_residual_prior(sorted(rows), rows, orders, (0, 1, 3), FlexionBasis(), label='test')
    assert sorted(prior.models) == [0, 1, 3] and prior.tau == 1.0 and prior.noise_scale == 1.0
    assert set(prior.info) == {0, 1, 3} and prior.info[1]['n_bodies'] == 6
    grid = np.array([10.0, 45.0, 75.0, 105.0])
    for k in (0, 1, 3):
        mean_residual = np.mean([residual_rows(rows[b], orders[b], k).y['FEMUR'] for b in rows], axis=0)[:, 0]
        expected = np.interp(grid, X, mean_residual)
        assert prior.models[k].predict('FEMUR', grid)[0][:, 0] == pytest.approx(expected, abs=1.5e-3)
    # between the holds (0 to 90 deg), more holds give a far smaller residual; beyond them the line holds its edge
    inside = np.array([10.0, 45.0, 75.0])
    size = {k: np.abs(prior.models[k].predict('FEMUR', inside)[0]).max() for k in (0, 3)}
    assert size[3] < 0.2 * size[0]
