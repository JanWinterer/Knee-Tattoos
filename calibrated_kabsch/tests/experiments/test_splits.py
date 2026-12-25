import pandas as pd
import pytest

from calibrated_kabsch.experiments import splits
from calibrated_kabsch.learning.folds import fold_split


def manifest_rows(prefix='b', families=('linear_rigid', 'hip_driven'), per_family=4, extra='+dropout'):
    """Two shards per body, as a manifest has one row per shard."""
    rows = []
    for f, family in enumerate(families):
        for i in range(per_family):
            for motion in ('exam', 'holds'):
                rows.append({'body_id': f'{prefix}_{f}{i}', 'family': family + extra, 'motion': motion})
    return pd.DataFrame(rows)


def test_body_kfold_is_the_fold_split():
    rows = manifest_rows()
    folds = splits.body_kfold('d', rows, 4, 0)
    fold_of = fold_split(rows, 4, 0)
    assert [a.name for a in folds] == ['fold 0', 'fold 1', 'fold 2', 'fold 3']
    for f, a in enumerate(folds):
        assert a.test_bodies == sorted(b for b, x in fold_of.items() if x == f)
        assert set(a.train_bodies) | set(a.test_bodies) == set(fold_of)
        assert not set(a.train_bodies) & set(a.test_bodies)


def test_leave_family_out_tests_each_skin_family_once():
    folds = splits.leave_family_out('d', manifest_rows())
    assert [a.name for a in folds] == ['family hip_driven left out', 'family linear_rigid left out']
    assert all(b.startswith('b_1') for b in folds[0].test_bodies)
    assert all(b.startswith('b_0') for b in folds[0].train_bodies)


def test_cross_body_model_trains_on_one_and_tests_on_the_other():
    (a,) = splits.cross_body_model('s', manifest_rows('s'), 'k', manifest_rows('k'))
    assert (a.train_dataset, a.test_dataset) == ('s', 'k')
    assert all(b.startswith('s_') for b in a.train_bodies) and all(b.startswith('k_') for b in a.test_bodies)


def test_amplitude_shift_reads_the_same_bodies_from_the_shifted_dataset():
    rows = manifest_rows()
    folds = splits.amplitude_shift('x1', rows, 'x15', manifest_rows(extra='+press'), 4, 0)
    assert [a.test_bodies for a in folds] == [a.test_bodies for a in splits.body_kfold('x1', rows, 4, 0)]
    assert {(a.train_dataset, a.test_dataset) for a in folds} == {('x1', 'x15')}
    with pytest.raises(ValueError, match='different bodies'):
        splits.amplitude_shift('x1', rows, 'y', manifest_rows('c'), 4, 0)
    swapped = manifest_rows(families=('hip_driven', 'linear_rigid'))
    with pytest.raises(ValueError, match='another skin family'):
        splits.amplitude_shift('x1', rows, 'y', swapped, 4, 0)


def test_placement_shift_tests_every_other_dataset_with_the_folds_of_the_first():
    rows = {name: manifest_rows() for name in ('medium', 'high', 'low')}
    folds = splits.placement_shift(['medium', 'high', 'low'], rows, 4, 0)
    kfold = splits.body_kfold('medium', rows['medium'], 4, 0)
    assert [(a.train_dataset, a.test_dataset) for a in folds] == [('medium', t) for t in ('high', 'low') for _ in kfold]
    for a, own in zip(folds, kfold * 2, strict=True):
        assert (a.train_bodies, a.test_bodies) == (own.train_bodies, own.test_bodies)
        assert not set(a.train_bodies) & set(a.test_bodies)
