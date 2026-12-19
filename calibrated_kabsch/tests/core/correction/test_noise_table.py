"""Frame-level noise table (core/correction/noise.py, M13b): band lookup, predictive sd, round trip, refusals."""

import numpy as np
import pytest

from calibrated_kabsch.core.correction.noise import EDGES_DEG, PredictiveNoise, band_index
from calibrated_kabsch.evaluation import angle_bands


def table() -> PredictiveNoise:
    var = {1: {'flexion_deg': np.array([1.0, 4.0]), 'varus_deg': np.array([0.0, 9.0])}}
    return PredictiveNoise((0.0, 10.0, 20.0), var, 'hand-made', {'n_frames': {'1': [3, 4]}})


def test_edges_are_the_m13_knee_angle_bands():
    assert EDGES_DEG == angle_bands.EDGES_DEG


def test_band_index_clamps_and_marks_non_finite():
    idx = band_index([-30.0, 0.0, 9.9, 10.0, 20.0, 50.0, np.nan], (0.0, 10.0, 20.0))
    assert idx.tolist() == [0, 0, 0, 1, 1, 1, -1]


def test_variance_and_predictive_sd():
    n = table()
    assert n.variance(1, 'flexion_deg', [5.0, 15.0, np.nan])[:2].tolist() == [1.0, 4.0]
    assert np.isnan(n.variance(1, 'flexion_deg', [np.nan])[0])
    assert n.predictive_sd(1, 'varus_deg', [3.0, 4.0], [5.0, 15.0]) == pytest.approx([3.0, 5.0])
    with pytest.raises(KeyError, match='K = 2'):
        n.variance(2, 'flexion_deg', [5.0])


def test_round_trip():
    n = table()
    back = PredictiveNoise.from_dict(n.to_dict())
    assert back.edges_deg == n.edges_deg and back.label == n.label and back.info == n.info
    for dof in ('flexion_deg', 'varus_deg'):
        assert np.array_equal(back.var[1][dof], n.var[1][dof])
    with pytest.raises(ValueError, match='band_noise'):
        PredictiveNoise.from_dict({**n.to_dict(), 'kind': 'x'})


@pytest.mark.parametrize(
    'edges, v',
    [((0.0,), [1.0]), ((0.0, 0.0), [1.0]), ((0.0, 1.0), [-1.0]), ((0.0, 1.0), [np.nan]), ((0.0, 1.0), [1, 2])],
)
def test_bad_tables_are_refused(edges, v):
    with pytest.raises(ValueError):
        PredictiveNoise(edges, {0: {'flexion_deg': np.array(v, dtype=float)}})
