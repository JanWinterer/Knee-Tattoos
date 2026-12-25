"""The split by body (learning/folds.py)."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from calibrated_kabsch.learning import folds

MIX_A, MIX_B = 'linear_rigid+press', 'hip_driven+press'


def manifest_rows(n_a: int, n_b: int) -> pd.DataFrame:
    ids = [f'b{i:02d}' for i in range(n_a + n_b)]
    return pd.DataFrame({'body_id': ids, 'family': [MIX_A] * n_a + [MIX_B] * n_b})


def test_fold_split_tests_every_body_once_per_mix():
    """4 folds by body, stratified by mix: every body in exactly one test fold."""
    rows = manifest_rows(8, 16)
    fold = folds.fold_split(rows)
    assert set(fold) == set(rows['body_id']) and set(fold.values()) == {0, 1, 2, 3}
    for mix, n in ((MIX_A, 2), (MIX_B, 4)):  # each fold holds a quarter of each mix
        ids = rows.loc[rows['family'] == mix, 'body_id']
        assert [sum(fold[b] == f for b in ids) for f in range(4)] == [n] * 4
    assert fold == folds.fold_split(rows.iloc[::-1])  # row order does not matter
    assert folds.fold_split(rows, seed=1) != fold
    assert sorted(folds.fold_split(manifest_rows(3, 3)).values()) == [0, 0, 1, 1, 2, 2]  # fewer bodies than folds
    with pytest.raises(ValueError, match='at least 2'):
        folds.fold_split(manifest_rows(1, 3))
    assert folds.skin_family(MIX_A) == 'linear_rigid'


@pytest.mark.slow
def test_loading_some_bodies_leaves_the_split_unchanged(tiny):
    every = folds.load_fold_data(tiny)
    some = folds.load_fold_data(tiny, bodies=every.bodies[:2])
    assert some.bodies == every.bodies[:2] and some.fold_of == every.fold_of
    assert set(some.tuning_bodies(some.bodies)) == set(some.bodies)


@pytest.mark.slow
def test_a_dataset_too_small_to_split_can_still_be_loaded(tiny):
    d = folds.load_fold_data(tiny)
    lonely = replace(d, rows=d.rows[d.rows['body_id'] == d.bodies[0]])  # one body of its mix
    assert lonely.bodies == d.bodies
    with pytest.raises(ValueError, match='at least 2'):
        _ = lonely.fold_of


@pytest.mark.slow
def test_a_second_dataset_adds_the_hip_and_leaves_the_rest_alone(tiny, tiny_hip):
    d = folds.load_fold_data(tiny)
    more = folds.add_hip(d, tiny_hip)
    body = d.bodies[0]
    assert more.targets is d.targets and more.train_rows is d.train_rows and not more.hip and more.with_hip.hip
    assert set(more.with_hip.targets[body]) == {*d.targets[body], 'hip_holds', 'knee_hip'}
    poses = [(h.true_flexion_deg, h.true_hip_deg) for h in more.with_hip.orders[body]]
    np.testing.assert_allclose(poses, [(0, 0), (90, 45), (0, 45), (90, 90), (45, 45)], atol=0.5)
    assert more.with_hip.train_rows[body].flexion_deg.shape[1] == 2
    assert more.with_hip.fold_of == d.fold_of
    other = replace(d, trials=d.trials | {body: d.trials[d.bodies[1]]})
    with pytest.raises(ValueError, match='other calibration holds'):
        folds.add_hip(other, tiny_hip)
