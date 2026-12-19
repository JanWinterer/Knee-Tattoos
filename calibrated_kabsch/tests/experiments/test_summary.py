"""summary.csv rows (M13) on a hand-made error table."""

import numpy as np
import pandas as pd
import pytest

from calibrated_kabsch.experiments import summary


def errors() -> pd.DataFrame:
    base = {'dataset': 'd', 'train_dataset': 'd', 'family': 'f', 'holds': 1, 'body_id': 'b0', 'motion': 'exam'}
    rows = []
    # true flexion 10, 20, 20.5, 100; first pass 10, 20, 21, 100; errors chosen by hand
    for flex, fp, e_f, e_v, e_ie, sd in [
        (10.0, 10.0, 1.0, 0.5, 0.0, 1.0),
        (20.0, 20.0, -2.0, 1.0, 1.0, 1.0),
        (20.5, 21.0, 2.0, 3.0, -1.0, 1.0),
        (100.0, 100.0, 4.0, -1.0, 2.0, 1.0),
    ]:
        common = {'true_flexion_deg': flex, 'first_pass_flexion_deg': fp, 'flexion_deg': e_f, 'varus_deg': e_v}
        rows.append({**base, **common, 'method': 'row_A', 'ie_deg': e_ie, 'sd_flexion_deg': sd, 'sd_varus_deg': sd})
        rows.append(
            {**base, **common, 'method': 'kabsch', 'ie_deg': e_ie, 'sd_flexion_deg': np.nan, 'sd_varus_deg': np.nan}
        )
    return pd.DataFrame(rows)


def test_band_rows():
    b = summary.band_rows(errors())
    a = b[(b['method'] == 'row_A') & (b['dof'] == 'flexion_deg')].set_index('band')
    assert a.loc['all', 'rmse_abs'] == pytest.approx(np.sqrt((1 + 4 + 4 + 16) / 4))
    assert a.loc['15..30', 'n'] == 2 and a.loc['15..30', 'rmse_abs'] == pytest.approx(2.0)
    assert a.loc['90..105', 'median_abs'] == 4.0
    assert a.loc['30..45', 'n'] == 0 and np.isnan(a.loc['30..45', 'rmse_abs'])
    assert 'outside' not in a.index


def test_change_rows_varus_and_ie_only():
    c = summary.change_rows(errors(), tol_deg=2.0)
    assert set(c['dof']) == {'varus_deg', 'ie_deg'}  # council: flexion is not a change DOF
    v = c[(c['method'] == 'row_A') & (c['dof'] == 'varus_deg')].iloc[0]
    # first-pass pairs within 2 deg: (20, 21) only -> varus 3 - 1 = 2
    assert v['n'] == 1 and v['median_abs'] == 2.0
    ie = c[(c['method'] == 'row_A') & (c['dof'] == 'ie_deg')].iloc[0]
    assert ie['median_abs'] == 2.0  # -1 - 1


def test_coverage_rows_only_with_an_sd():
    v = summary.coverage_rows(errors())
    assert set(v['method']) == {'row_A'}
    f = v[v['dof'] == 'flexion_deg'].iloc[0]
    # |e| 1, 2, 2, 4 against sd 1: none within 0.994, only 1 within 1.960
    assert f['coverage_68'] == 0.0 and f['coverage_95'] == pytest.approx(0.25) and f['n'] == 4
    w = v[v['dof'] == 'varus_deg'].iloc[0]  # |e| 0.5, 1, 3, 1
    assert w['coverage_68'] == pytest.approx(0.25) and w['coverage_95'] == pytest.approx(0.75)


def test_summary_has_the_three_kinds():
    assert set(summary.summary(errors())['kind']) == {'band', 'change', 'coverage'}


def test_coverage_rows_per_sd_kind():
    """M13b: posterior (sd_) and predictive (psd_) coverage are separate rows; a method with only a psd (holds
    only) gets only predictive rows."""
    e = errors()
    e['psd_flexion_deg'] = np.where(e['method'] == 'row_A', 10.0, 0.5)
    e['psd_varus_deg'] = e['psd_flexion_deg']
    v = summary.coverage_rows(e)
    a = v[v['method'] == 'row_A'].set_index(['sd_kind', 'dof'])
    assert a.loc[('posterior', 'flexion_deg'), 'coverage_68'] == 0.0
    assert a.loc[('predictive', 'flexion_deg'), 'coverage_68'] == 1.0
    k = v[v['method'] == 'kabsch']
    assert set(k['sd_kind']) == {'predictive'} and k.set_index('dof').loc['varus_deg', 'coverage_95'] == 0.25
