"""Today's oracle and multi-pose results stay unchanged (regression_cases.py).

Locally the new estimates.csv must equal the recorded one byte for byte. With CI=true (GitHub Actions sets
it) numeric columns pass np.testing.assert_allclose(rtol=1e-9, atol=1e-12), because Linux and macOS math
libraries can differ in the last bits; every other column must still match exactly.

The relative part scales with each value; the absolute floor of 1e-12 only matters for values near zero
(rms_*_mm near 1e-14, off-diagonal rotation entries near 1e-16), which may move by up to 1e-12 in CI.
The byte-exact local run is the real guard; run make regression on the Mac before every milestone commit.
"""

import io
import os

import numpy as np
import pandas as pd
import pytest
import regression_cases

CI_RTOL = 1e-9
CI_ATOL = 1e-12
ON_CI = os.environ.get('CI', '').lower() == 'true'


@pytest.fixture(scope='module')
def cases():
    return {(trial, run): estimates for trial, run, estimates in regression_cases.run_cases()}


@pytest.mark.parametrize('trial_name', regression_cases.EVALUATION_TRIALS)
@pytest.mark.parametrize('run_name', list(regression_cases.RUNS))
def test_estimates_unchanged(cases, trial_name, run_name):
    path = regression_cases.reference_path(trial_name, run_name)
    assert path.exists(), f'no reference {path}; run make regression-record'
    new_text = cases[trial_name, run_name].to_csv(index=False)
    if not ON_CI:
        assert new_text == path.read_text(), f'{trial_name}/{run_name}: estimates.csv differs from the reference'
        return
    expected = pd.read_csv(path)
    actual = pd.read_csv(io.StringIO(new_text))
    assert list(actual.columns) == list(expected.columns)
    numeric = [c for c in expected.columns if pd.api.types.is_float_dtype(expected[c])]
    exact = [c for c in expected.columns if c not in numeric]
    pd.testing.assert_frame_equal(actual[exact], expected[exact], check_exact=True)
    np.testing.assert_allclose(
        actual[numeric].to_numpy(float), expected[numeric].to_numpy(float), rtol=CI_RTOL, atol=CI_ATOL, equal_nan=True
    )
