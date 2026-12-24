"""Stress tests (experiments/stress.py): what each disturbance does to the markers, and a run on the tiny dataset."""

import json

import numpy as np
import pandas as pd
import pytest

from calibrated_kabsch.core.segment_fit import fit_segment_with_info
from calibrated_kabsch.data.dataset import HOLDS_MOTION
from calibrated_kabsch.data.trial import Trial
from calibrated_kabsch.experiments import config as cfg
from calibrated_kabsch.experiments import runner, stress
from calibrated_kabsch.experiments.evaluate import evaluate, kfold
from calibrated_kabsch.experiments.stress import FITS, STRESSES, Condition, Stress, StressConfig, disturbed
from calibrated_kabsch.experiments.stress_tables import frame_errors
from calibrated_kabsch.learning.folds import load_fold_data

SEGMENT_MAP = {m: ('FEMUR' if m < 8 else 'TIBIA', True) for m in range(16)}
N_FRAMES = 200


@pytest.fixture(scope='module')
def trial():
    rng = np.random.default_rng(0)
    markers = {f: {m: rng.normal(size=3) for m in range(16)} for f in range(N_FRAMES)}
    return Trial('t', markers, SEGMENT_MAP, 'right', 30.0, 'random points')


def change(trial, stress, level, motion='exam', body='b1'):
    return disturbed(trial, Condition(stress, level, 'plain'), body, motion, seed=0)


def sightings(trial):
    return {(f, m) for f, points in trial.markers.items() for m in points}


def shift_mm(a, b):
    return np.array([(b.markers[f][m] - a.markers[f][m]) * 1000 for f, m in sorted(sightings(b))])


def test_camera_noise_has_the_asked_sd_and_scales_with_the_level(trial):
    one, four = (shift_mm(trial, change(trial, 'camera_noise', x)) for x in (1.0, 4.0))
    assert one.std() == pytest.approx(1.0, rel=0.03) and abs(one.mean()) < 0.05
    np.testing.assert_allclose(four, 4 * one, atol=1e-9)


def test_missing_tattoos_are_nested_and_leave_every_frame(trial):
    seen = {x: change(trial, 'missing_tattoos', x) for x in (10.0, 25.0, 50.0, 100.0)}
    share = {x: len(sightings(t)) / (N_FRAMES * 16) for x, t in seen.items()}
    assert share[10.0] == pytest.approx(0.9, abs=0.02) and share[50.0] == pytest.approx(0.5, abs=0.03)
    assert sightings(seen[50.0]) < sightings(seen[25.0]) < sightings(seen[10.0]) < sightings(trial)
    assert seen[100.0].frames == trial.frames and not sightings(seen[100.0])


def test_outliers_move_one_or_two_tattoos_per_segment_by_20_mm(trial):
    size = np.linalg.norm(shift_mm(trial, change(trial, 'outliers', 25.0)), axis=1).reshape(N_FRAMES, 16)
    hit = size > 1e-6
    np.testing.assert_allclose(size[hit], 20.0)
    assert hit.any(axis=1).sum() == N_FRAMES // 4
    for segment in (hit[:, :8], hit[:, 8:]):
        assert set(segment.sum(axis=1)) == {0, 1, 2}


def test_outliers_are_the_same_ones_at_every_level(trial):
    few, many = (shift_mm(trial, change(trial, 'outliers', x)) for x in (5.0, 25.0))
    hit = np.linalg.norm(few, axis=1) > 1e-6
    assert 0 < hit.sum() < (np.linalg.norm(many, axis=1) > 1e-6).sum()
    np.testing.assert_array_equal(many[hit], few[hit])


def test_fewer_tattoos_keep_the_first_of_each_segment(trial):
    few = change(trial, 'tattoos_per_segment', 3.0)
    assert all(set(points) == {0, 1, 2, 8, 9, 10} for points in few.markers.values())
    assert sightings(change(trial, 'tattoos_per_segment', 8.0)) == sightings(trial)


@pytest.mark.parametrize('name', STRESSES)
def test_draws_repeat_and_the_holds_stay_where_the_registry_says_so(trial, name):
    level = 4.0
    a, b = change(trial, name, level), change(trial, name, level)
    assert sightings(a) == sightings(b) and np.array_equal(shift_mm(a, b), np.zeros((len(sightings(b)), 3)))
    holds = change(trial, name, level, motion=HOLDS_MOTION)
    assert (holds is trial) == (not STRESSES[name].on_holds)
    assert change(trial, '', 0.0) is trial


def test_bodies_get_different_draws(trial):
    assert sightings(change(trial, 'missing_tattoos', 25.0)) != sightings(
        change(trial, 'missing_tattoos', 25.0, body='b2')
    )


def test_conditions_hold_the_undisturbed_data_once_per_fit():
    stress = StressConfig({'camera_noise': [0, 1], 'tattoos_per_segment': [8, 4, 3]}, ['plain', 'robust'])
    conditions = stress.conditions()
    assert len(conditions) == 2 * 4 and [c.fit for c in conditions if not c.stress] == ['plain', 'robust']
    assert Condition('tattoos_per_segment', 3.0, 'robust') in conditions


def test_a_line_of_tattoos_is_refused_by_the_stricter_check_only():
    """Three tattoos up to 4.5 mm off a line (spread 2.1 mm): the plain fit still answers, the 3 mm check does not."""
    P0 = {0: np.array([0.0, 0, 0]), 1: np.array([0.03, 0.0045, 0]), 2: np.array([0.06, 0, 0])}
    status = {
        name: fit_segment_with_info(P0, P0, min_spread_m=FITS[name].estimator.min_spread_m).status for name in FITS
    }
    assert status['plain'] == 'OK' and status['plain_line_3mm'] == 'COLLINEAR'


STRESS = {'levels': {'missing_tattoos': [0, 60], 'tattoos_per_segment': [4, 3]}, 'fits': ['plain', 'robust']}  # tiny: 4
RAW = {
    'name': 'e_stress',
    'datasets': ['skel_pop32_c00'],
    'split': {'type': 'body_kfold', 'n_folds': 4},
    'ks': [0, 1],
    'methods': ['kabsch', 'holds_only', 'row_A'],
    'stress': STRESS,
}


@pytest.mark.parametrize(
    ('stress', 'match'),
    [
        ({'levels': {'fog': [0, 1]}, 'fits': ['plain']}, 'fog'),
        ({'levels': {'camera_noise': [1, 2]}, 'fits': ['plain']}, 'first the undisturbed level'),
        ({'levels': {'tattoos_per_segment': [8, 4, 4]}, 'fits': ['plain']}, 'each once'),
        ({'levels': {}, 'fits': ['plain']}, 'at least one'),
        ({'levels': {'camera_noise': [0, 1]}, 'fits': ['best']}, 'fits'),
        ({'levels': {'camera_noise': [0, 1]}}, 'stress must be'),
    ],
)
def test_refusals_name_the_key(stress, match):
    with pytest.raises(ValueError, match=match):
        cfg.from_dict({**RAW, 'stress': stress})


def test_stress_needs_one_dataset_with_the_body_split():
    with pytest.raises(ValueError, match='one dataset'):
        cfg.from_dict({**RAW, 'datasets': ['a', 'b']})


def test_the_key_is_in_the_hash_only_when_it_is_given():
    plain = cfg.from_dict({k: v for k, v in RAW.items() if k != 'stress'})
    assert 'stress' not in plain.to_dict() and cfg.from_dict(RAW).to_dict()['stress']['fits'] == STRESS['fits']
    assert cfg.from_dict(RAW).config_hash != plain.config_hash
    assert cfg.from_dict({**RAW, 'stress': None}).config_hash == plain.config_hash


@pytest.fixture(scope='module')
def runs(tiny, tmp_path_factory):
    """(stress run folder, folder of the same config without stress) on the tiny dataset."""
    root = tmp_path_factory.mktemp('stress')
    raw = {**RAW, 'datasets': [str(tiny)]}
    stressed = runner.run(cfg.from_dict(raw), root, command='test', workers=2)
    return stressed, runner.run(cfg.from_dict({**raw, 'name': 'e_plain', 'stress': None}), root, command='test')


def read(folder, name):
    return pd.read_csv(folder / name, float_precision='round_trip')


@pytest.mark.slow
def test_the_undisturbed_level_reproduces_the_normal_run(runs):
    stressed, plain = runs
    errors = read(plain, 'errors.csv')
    table = read(stressed, 'stress.csv')
    for name, level in (('missing_tattoos', 0), ('tattoos_per_segment', 4)):
        rows = table[(table['stress'] == name) & (table['level'] == level) & (table['fit'] == 'plain')]
        for dof in ('flexion_deg', 'varus_deg', 'ie_deg'):
            want = errors.groupby(['method', 'holds'])[dof].apply(lambda e: np.sqrt(np.mean(np.square(e.dropna()))))
            have = rows[rows['dof'] == dof].set_index(['method', 'holds'])['rmse_abs']
            pd.testing.assert_series_equal(have.sort_index(), want.sort_index(), check_names=False, rtol=1e-12)


@pytest.mark.slow
def test_files_labels_and_the_share_without_an_estimate(runs):
    stressed, _ = runs
    assert {p.name for p in stressed.iterdir()} == set(runner.STRESS_FILES)
    record = json.loads((stressed / 'run.json').read_text())
    assert 'TRACKING-ONLY' in record['labels'] and any('not measurements' in x for x in record['labels'])
    table, bodies = read(stressed, 'stress.csv'), read(stressed, 'stress_bodies.csv')
    flexion = table[(table['dof'] == 'flexion_deg') & (table['fit'] == 'plain')]
    share = flexion.groupby(['stress', 'level'])['no_estimate_share'].agg(['min', 'max'])
    assert (share['min'] == share['max']).all()  # no method fills a frame the fit could not estimate
    assert share.loc[('missing_tattoos', 60), 'max'] > 0.3 > share.loc[('missing_tattoos', 0), 'max']
    assert (table['n_estimated'] + (table['no_estimate_share'] * table['n_frames']).round() == table['n_frames']).all()
    assert bodies['body_id'].nunique() == 6 and (table['n_bodies'] == 6).all()
    pooled = bodies.groupby(['stress', 'level', 'fit', 'method', 'holds', 'dof'])['n_estimated'].sum()
    assert pooled.sum() == table['n_estimated'].sum()


@pytest.mark.slow
def test_a_lost_hold_costs_its_k_and_changes_no_other(tiny, monkeypatch):
    """Without a usable 30 deg hold (the second extra one) K = 1 stays as it was, and K = 2 and 3 have no estimate
    instead of moving on to the next hold. Without the reference hold nothing is left: Kabsch is calibrated on it."""
    d = load_fold_data(tiny)
    indices = {d.trials[b][HOLDS_MOTION].name: [h.index for h in d.orders[b]] for b in d.bodies}

    def lose(trial, rank, rng):
        if trial.name not in indices:
            return trial.markers  # a motion
        gone = set(trial.calib_poses[indices[trial.name][int(rank)]])
        return {f: {} if f in gone else trial.markers[f] for f in trial.frames}

    monkeypatch.setitem(stress.STRESSES, 'lose', Stress('Lost hold', 'rank', None, True, lose))
    monkeypatch.setattr(stress, 'check_layout', lambda *a: None)
    ks = (0, 1, 2, 3)
    bodies = stress.stressed_bodies(d, StressConfig({'lose': [-1, 2, 0]}, ['plain']), ks, seed=0, workers=1)
    assert {b.lost_ks for v in bodies.values() for b in v if b.tags['stress'] and b.tags['level'] == 2} == {(2, 3)}
    folds = evaluate(kfold(d, ks)[:1], ('kabsch', 'holds_only', 'row_A'), lambda fold, body_id: bodies[body_id])
    errors = pd.concat([frame_errors(fold) for fold in folds])
    seen = errors.groupby(['stress', 'level', 'method', 'holds'])['flexion_deg'].agg(['count', 'size'])
    assert (seen['size'] == seen['size'].iloc[0]).all()  # every K has every frame, with or without an estimate
    for method in ('holds_only', 'row_A'):
        assert (seen.loc[('lose', 2.0, method), 'count'] > 0).tolist() == [True, True, False, False]
        assert (seen.loc[('lose', 0.0, method), 'count'] == 0).all()
        usual, now = (errors[(errors['stress'] == s) & (errors['level'] == x)] for s, x in (('', 0.0), ('lose', 2.0)))
        one = [e[(e['method'] == method) & (e['holds'] == 1)]['flexion_deg'].to_numpy() for e in (usual, now)]
        np.testing.assert_array_equal(*one)
    assert seen.loc[('lose', 2.0, 'kabsch', 0), 'count'] == seen.loc[('', 0.0, 'kabsch', 0), 'count'] > 0
    assert seen.loc[('lose', 0.0, 'kabsch', 0), 'count'] == 0


@pytest.mark.slow
def test_the_first_level_must_be_the_number_of_tattoos_the_dataset_has(tiny):
    d = load_fold_data(tiny)
    with pytest.raises(ValueError, match="starts at 8, but .* has {'FEMUR': 4, 'TIBIA': 4}"):
        stress.stressed_bodies(d, StressConfig({'tattoos_per_segment': [8, 3]}, ['plain']), (0,), seed=0, workers=1)
