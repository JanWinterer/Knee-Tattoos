"""The flexion band (core/correction/band.py) and the band each fitted model carries (MASTER_PLAN 4.7):
prior: its training range; holds only: the holds' range; prior + holds: the union. Outside, the edge value."""

import dataclasses

import numpy as np
import pytest
from test_posterior import holds, prior

from calibrated_kabsch.core.correction.band import OUT_OF_FLEX_BAND, FlexionBand, flags
from calibrated_kabsch.core.correction.posterior import fine_tune, flat_prior


def test_of_is_the_finite_range():
    assert FlexionBand.of([30.0, np.nan, -2.5, 98.0]).intervals == ((-2.5, 98.0),)
    with pytest.raises(ValueError, match='finite flexion'):
        FlexionBand.of([np.nan])


def test_union_merges_overlaps_and_keeps_gaps():
    a = FlexionBand(((0.0, 50.0),))
    assert a.union(None) == a
    assert a.union(FlexionBand(((40.0, 110.0),))).intervals == ((0.0, 110.0),)
    assert a.union(FlexionBand(((50.0, 60.0),))).intervals == ((0.0, 60.0),)  # touching
    assert a.union(FlexionBand(((70.0, 90.0),))).intervals == ((0.0, 50.0), (70.0, 90.0))


def test_edges_are_inside_no_margin_and_nan_is_not_flagged():
    band = FlexionBand(((10.0, 60.0),))
    x = np.array([9.999, 10.0, 35.0, 60.0, 60.001, np.nan])
    np.testing.assert_array_equal(band.contains(x), [False, True, True, True, False, False])
    np.testing.assert_array_equal(band.out_of_band(x), [True, False, False, False, True, False])
    assert flags(band.out_of_band(x)) == [OUT_OF_FLEX_BAND, '', '', '', OUT_OF_FLEX_BAND, '']


def test_clamp_holds_the_nearest_edge():
    band = FlexionBand(((0.0, 30.0), (60.0, 90.0)))
    x = np.array([-5.0, 12.0, 40.0, 50.0, 75.0, 120.0, np.nan])
    np.testing.assert_array_equal(band.clamp(x), [0.0, 12.0, 30.0, 60.0, 75.0, 90.0, np.nan])


@pytest.mark.parametrize(
    'intervals', [(), ((50.0, 10.0),), ((0.0, 30.0), (20.0, 40.0)), ((40.0, 50.0), (0.0, 10.0)), ((0.0, np.inf),)]
)
def test_refuses_bad_intervals(intervals):
    with pytest.raises(ValueError, match='band intervals'):
        FlexionBand(intervals)


def test_a_model_holds_the_edge_value_outside_its_band():
    model = dataclasses.replace(prior(), band=FlexionBand(((20.0, 80.0),)))
    for seg in model.segments:
        mean, cov = model.predict(seg, [5.0, 20.0, 50.0, 80.0, 110.0])
        edges_mean, edges_cov = model.predict(seg, [20.0, 20.0, 50.0, 80.0, 80.0])
        np.testing.assert_array_equal(mean, edges_mean)
        np.testing.assert_array_equal(cov, edges_cov)
        free = prior().predict(seg, [5.0, 50.0, 110.0])[0]  # without a band: the basis curve itself
        assert not np.allclose(free[[0, 2]], mean[[0, 4]])
        np.testing.assert_array_equal(free[1], mean[2])


def test_the_band_of_each_fit():
    """Prior + holds: the union with the prior's band; holds only (flat prior, no band): the holds' range;
    no holds: the prior's band."""
    trained = dataclasses.replace(prior(), band=FlexionBand(((-3.0, 98.0),)))
    x = [60.0, 30.0, 110.0]
    assert fine_tune(trained, x, holds(x)).band.intervals == ((-3.0, 110.0),)
    assert flat_prior(trained).band is None
    assert fine_tune(flat_prior(trained), x, holds(x)).band.intervals == ((30.0, 110.0),)
    assert fine_tune(flat_prior(trained), [60.0], holds([60.0])).band.intervals == ((60.0, 60.0),)
    assert fine_tune(trained, [], holds([])).band == trained.band
