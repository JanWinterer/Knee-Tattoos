import numpy as np
import pandas as pd
import pytest

from calibrated_kabsch.experiments.features import FEATURE_SETS, feature_set
from calibrated_kabsch.experiments.methods import METHODS
from calibrated_kabsch.experiments.methods.base import ALL_COLUMNS, COLUMNS, Fold, eval_body
from calibrated_kabsch.learning import consistency as con
from calibrated_kabsch.learning.preview import preview_body


def test_registry_has_the_m12_methods_and_the_m13_angle_oracle():
    assert list(METHODS) == ['kabsch', 'holds_only', 'row_A', 'row_B', 'oracle_floor', 'oracle_angle']
    assert [m for m, x in METHODS.items() if x.oracle] == ['oracle_floor', 'oracle_angle']
    assert [m for m, x in METHODS.items() if x.same_family] == ['row_B']


def test_only_knee_angle_is_built():
    assert feature_set('knee_angle').built
    assert set(FEATURE_SETS) == {'knee_angle', 'deformation', 'deformation_motion'}
    for name in ('deformation', 'deformation_motion'):
        with pytest.raises(ValueError, match='not built'):
            feature_set(name)
    with pytest.raises(ValueError, match='unknown'):
        feature_set('hip')


@pytest.mark.slow
def test_every_method_gives_the_m8c_rows_bit_for_bit(tiny_exp):
    """The registry calls the M8c code: kabsch, holds only and rows A and B equal preview_body's rows of the same
    prior, the oracle equals consistency.oracle_rows, every frame and bit."""
    d = con.load_fold_data(tiny_exp)
    ks = (0, 1, 2)
    test = [b for b in d.bodies if d.fold_of[b] == 0]
    train = [b for b in d.bodies if d.fold_of[b] != 0]
    fold = Fold('fold 0', d, train, d, test, con.N_FOLDS, ks, 'knee_angle', 'tiny, fold 0')
    states = {name: m.fit(fold)[0] for name, m in METHODS.items()}
    for body in test:
        b = eval_body(d, body, ks)
        assert b.ks == ks
        got = {name: m.errors(states[name], b) for name, m in METHODS.items()}
        for name, frame in got.items():
            assert list(frame.columns) == ALL_COLUMNS, name
        for name, prior in (('row_A', states['row_A'][0]), ('row_B', states['row_B'][b.family])):
            ref = con.renamed(preview_body(prior, d.trials[body], ks, targets=d.targets[body])['errors'], 'X')
            for method, mine in (('kabsch', 'kabsch'), ('holds_only', 'holds_only'), ('prior_holds', name)):
                want = ref[ref['method'] == method].reset_index(drop=True)
                have = got[mine].reset_index(drop=True)
                for column in ('motion', 'holds', 'frame', 'flags'):
                    assert have[column].tolist() == want[column].tolist(), (name, mine, column)
                for column in ('first_pass_flexion_deg', *con.DOFS):
                    np.testing.assert_array_equal(have[column].to_numpy(), want[column].to_numpy())
        oracle = con.oracle_rows(d.targets[body])
        pd.testing.assert_frame_equal(got['oracle_floor'][COLUMNS], oracle[COLUMNS])
        # M13 columns: an sd for the posterior rows only, the true flexion and IE error everywhere
        for name, frame in got.items():
            has_sd = np.isfinite(frame[['sd_flexion_deg', 'sd_varus_deg']].to_numpy()).any()
            assert has_sd == (name in ('row_A', 'row_B')), name
            assert np.isfinite(frame['true_flexion_deg']).mean() > 0.9 and np.isfinite(frame['ie_deg']).any()
        kabsch, angle = got['kabsch'], got['oracle_angle']
        for column in ('motion', 'frame', 'first_pass_flexion_deg', 'true_flexion_deg'):
            np.testing.assert_array_equal(angle[column].to_numpy(), kabsch[column].to_numpy())
        for dof in ('flexion_deg', 'varus_deg', 'ie_deg'):
            assert con.rmse(angle[dof].to_numpy()) <= con.rmse(kabsch[dof].to_numpy()) + 1e-9, dof


@pytest.mark.slow
def test_a_body_short_of_a_k_leaves_that_k_out(tiny_exp):
    d = con.load_fold_data(tiny_exp)
    body = d.bodies[0]
    extra = len(eval_body(d, body, (0,)).order) - 1
    b = eval_body(d, body, (0, extra, extra + 1))
    assert b.ks == (0, extra)
    assert set(METHODS['holds_only'].errors(None, b)['holds']) == {0, extra}
