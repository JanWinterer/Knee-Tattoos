"""M13 metrics on hand-made inputs: coverage, matched-flexion change errors, knee-angle bands, council policy."""

import numpy as np
import pytest

from calibrated_kabsch.evaluation import angle_bands, change, policy, uncertainty


def test_z_of_known_levels():
    assert uncertainty.z_of(0.95) == pytest.approx(1.959964, abs=1e-6)
    assert uncertainty.z_of(0.68) == pytest.approx(0.994458, abs=1e-6)
    with pytest.raises(ValueError):
        uncertainty.z_of(1.0)


def test_coverage_counts_inside_the_band_and_skips_nan():
    e = np.array([0.5, -1.5, 2.5, np.nan, 0.0])
    sd = np.array([1.0, 1.0, 1.0, 1.0, np.nan])
    share, n = uncertainty.coverage(e, sd, 0.95)  # band +-1.96: 0.5 and -1.5 inside, 2.5 outside
    assert (share, n) == (pytest.approx(2 / 3), 3)
    share, n = uncertainty.coverage(e, sd, 0.68)  # band +-0.994: only 0.5
    assert share == pytest.approx(1 / 3)
    assert uncertainty.coverage([1.0], [0.0], 0.95) == (0.0, 1)  # sd 0: a band of width 0
    assert uncertainty.coverage([0.0], [0.0], 0.95) == (1.0, 1)
    assert np.isnan(uncertainty.coverage([np.nan], [1.0], 0.95)[0])


def test_coverage_of_gaussian_errors_is_nominal():
    rng = np.random.default_rng(0)
    sd = rng.uniform(0.5, 2.0, 200_000)
    e = rng.normal(0, sd)
    for level in uncertainty.LEVELS:
        assert uncertainty.coverage(e, sd, level)[0] == pytest.approx(level, abs=0.005)
    assert uncertainty.coverage(e, sd / 2, 0.95)[0] < 0.75  # overconfident bands under-cover


def test_matched_pairs_against_brute_force():
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 30, 60)
    x[[3, 17]] = np.nan
    x[5] = x[6]  # a tie
    i, j = change.matched_pairs(x, 2.0)
    brute = {(a, b) for a in range(60) for b in range(a + 1, 60) if abs(x[a] - x[b]) <= 2.0}
    assert set(zip(i.tolist(), j.tolist(), strict=True)) == brute
    assert len(i) == len(brute)  # no duplicates
    assert (5, 6) in brute


def test_change_errors_by_hand_and_offset_cancels():
    flex = np.array([10.0, 10.5, 40.0, 11.0])
    e = np.array([1.0, 3.0, 9.0, 2.0])
    # pairs within 1 deg: (0,1), (0,3), (1,3): e_j - e_i = 2, 1, -1
    assert sorted(change.change_errors(e, flex, 1.0)) == [-1.0, 1.0, 2.0]
    assert np.all(change.change_errors(e * 0 + 5.0, flex, 1.0) == 0)  # a constant offset cancels
    assert len(change.change_errors(e, flex, 0.1)) == 0
    e_nan = e.copy()
    e_nan[1] = np.nan
    assert sorted(change.change_errors(e_nan, flex, 1.0)) == [1.0]


def test_band_of_edges_and_outside():
    x = np.array([-5.0, 14.99, 15.0, 89.9, 90.0, 105.0, 105.1, -5.1, np.nan])
    got = angle_bands.band_of(x).tolist()
    out = angle_bands.OUTSIDE
    assert got == ['-5..15', '-5..15', '15..30', '75..90', '90..105', '90..105', out, out, out]
    assert angle_bands.band_names() == ['-5..15', '15..30', '30..45', '45..60', '60..75', '75..90', '90..105']


def test_policy_per_dof():
    assert policy.policy_of('flexion_deg') == policy.REPORT
    assert policy.policy_of('varus') == policy.QUALIFY
    assert policy.allowed('ie_deg', 'change') and not policy.allowed('ie_deg', 'absolute')
    assert not policy.allowed('ap_mm', 'absolute') and not policy.allowed('ap_mm', 'change')
    assert policy.change_dofs(['flexion_deg', 'varus_deg', 'ie_deg', 'ml_mm']) == ['varus_deg', 'ie_deg']
    with pytest.raises(KeyError):
        policy.policy_of('hip_deg')
