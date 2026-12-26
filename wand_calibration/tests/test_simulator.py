"""The virtual leg: on the stand-in body everywhere, on SKEL bodies where the licensed models and datasets are."""

import numpy as np
import pytest

from calibrated_kabsch import paths
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.data.dataset import read_manifest, read_shard, trial_from_shard
from calibrated_kabsch.sim.motion_presets import calibration_hold_frames, calibration_holds
from wand_calibration.procedure import Pose, ProcedureError, procedure_from_dict
from wand_calibration.run import run
from wand_calibration.sources import record, simulator

DATASET = paths.DATASETS / 'skel_pop32_fitted_c00'
needs_skel = pytest.mark.skipif(
    not (paths.REPO / 'models' / 'skel').is_dir() or not DATASET.is_dir(), reason='needs the SKEL models and a dataset'
)


def test_the_path_through_the_usual_holds_is_the_one_of_the_datasets():
    knees = (0, 15, 30, 60, 90, 110)
    table, frames = simulator.path_table([Pose(knee=k) for k in knees], 1.0, 1.5)
    usual = calibration_holds(flexions_deg=knees)
    np.testing.assert_allclose(table.to_numpy(float), usual.to_numpy(float), atol=1e-12)
    assert frames == calibration_hold_frames(flexions_deg=knees)


def test_a_first_hold_away_from_rest_is_reached_from_rest():
    table, frames = simulator.path_table([Pose(knee=20, varus=1), Pose(knee=70)], 1.0, 1.5)
    assert not table.iloc[0, 1:].any()
    assert (table.loc[frames[0], 'flexion_deg'] == 20).all() and (table.loc[frames[1], 'flexion_deg'] == 70).all()


@pytest.mark.parametrize('skin', simulator.SKINS)
@pytest.mark.parametrize('tattoos', simulator.PLACEMENTS)
def test_the_label_says_nothing_about_holds_and_motion_of_the_dataset(skin, tattoos):
    config = simulator.dataset_config(simulator.settings_of({'skin': skin, 'tattoos': tattoos}))
    label = simulator.label_of(config)
    assert 'calibration holds' not in label and 'screw_home' not in label
    assert label.startswith('synthetic') and 'ASSUMED artefact amplitudes' in label
    assert ('stress test only' in label) == (tattoos != 'medium') and ('measured legs' in label) == (skin == 'fitted')


def test_mistakes_say_what_to_change(standin):
    for source, message in (
        ({'body': 'standin_999'}, 'expected standin_000 to'),
        ({'skin': 'blue'}, 'expected one of fitted, original'),
        ({'colour': 1}, "unknown setting 'colour'"),
    ):
        with pytest.raises(ProcedureError, match=message):
            record(standin(source=source))
    with pytest.raises(ProcedureError, match='expected one of'):
        record(standin(tracking={'motion': 'dance'}))


HOLDS = {
    'one': [0],
    'three': [0, 30, 90],
    'any order, every value': [
        10,
        {'knee': 90, 'hip': 0, 'varus': 3},
        {'knee': 40, 'rotation': 8, 'lateral_mm': 2},
        {'knee': 70, 'hip': 60, 'anterior_mm': 4, 'distraction_mm': 1},
        {'knee': 0, 'hip': 50, 'hip_side': 4},
        {'knee': 20, 'hip_rotation': -5},
        {'knee': 100, 'varus': -4},
        {'knee': 55, 'rotation': -9, 'hip': 10},
    ],
}


@pytest.mark.parametrize('holds', HOLDS.values(), ids=HOLDS)
@pytest.mark.parametrize('n', [3, 4, 10])
def test_an_exact_wand_finds_the_bone_at_every_hold(standin, holds, n):
    """With any number of points, at any pose, at any angle of the wand."""
    result = run(standin(holds=holds, points={'femur': n, 'tibia': n}, wand={'tilt_deg': 40, 'turn_deg': 10 * n}))
    assert len(result.holds) == len(holds)
    for hold in result.holds:
        assert max(hold.truth_mm.values()) < 1e-6 and max(hold.truth_deg.values()) < 1e-5


def test_the_bones_are_held_where_asked(standin):
    asked = {'knee': 70, 'hip': 20, 'varus': 3, 'rotation': -6, 'lateral_mm': 2, 'anterior_mm': 4, 'distraction_mm': 1}
    result = run(standin(holds=[0, asked]))
    for angle, value in asked.items():
        assert result.holds[1].measured[angle] == pytest.approx(value, abs=1e-3 if angle != 'hip' else 1.0), angle


def test_wand_settings_change_only_what_they_say(standin):
    plain = record(standin())
    more = record(standin(points={'femur': 6}))
    for a, b in zip(plain.holds, more.holds, strict=True):
        for name, xyz in a.points('TIBIA').items():
            np.testing.assert_array_equal(xyz, b.points('TIBIA')[name])
    again = record(standin(wand={'miss_mm': 1}))
    np.testing.assert_array_equal(
        record(standin(wand={'miss_mm': 1})).holds[1].touches[0].xyz, again.holds[1].touches[0].xyz
    )
    off = [np.linalg.norm(a.xyz - b.xyz) for a, b in zip(plain.holds[1].touches, again.holds[1].touches, strict=True)]
    assert min(off) > 0 and max(off) < 0.006


def misses(procedure) -> np.ndarray:
    contacts = [c for hold in record(procedure).picture.contacts for c in hold]
    return np.array([c.measured - c.tip for c in contacts])


def test_every_leg_is_missed_in_its_own_way(standin):
    """Otherwise an average over bodies holds a single draw of the hand. One leg keeps its misses when other settings change."""
    first = misses(standin(wand={'miss_mm': 1}))
    np.testing.assert_allclose(misses(standin(wand={'miss_mm': 1, 'tilt_deg': 40})), first, atol=1e-12)
    for other in (
        standin(source={'body': 'standin_001'}, wand={'miss_mm': 1}),
        standin(wand={'miss_mm': 1, 'seed': 1}),
    ):
        assert np.linalg.norm(misses(other) - first, axis=1).min() > 1e-5


def test_errors_of_the_wand_reach_the_bones(standin):
    missed = run(standin(wand={'miss_mm': 1}))
    assert all(0.05 < h.truth_mm['TIBIA'] < 5 for h in missed.holds[1:])
    # a wrong tip length alone: the bone is off by the same at every hold, unless the angle of the wand changes
    steady = {'tip_mm': 5, 'hand_deg': 0, 'tilt_deg': 30}
    base, swaying = run(standin(wand=steady)), run(standin(wand={**steady, 'hand_deg': 20}))
    apart = lambda r: abs(r.holds[2].truth_mm['TIBIA'] - r.holds[0].truth_mm['TIBIA'])  # noqa: E731
    assert base.holds[0].truth_mm['TIBIA'] > 1 and apart(base) < 1e-3 < 0.05 < apart(swaying)


def test_the_picture_fits_the_recording(standin):
    recording = record(standin())
    picture = recording.picture
    n = len(picture.skin)
    assert n == len(picture.tattoos) == len(picture.poses['FEMUR']) == picture.first_tracked + len(recording.tracking)
    assert [len(c) for c in picture.contacts] == [len(h.touches) for h in recording.holds]
    assert picture.hold_frames[-1][-1] == picture.first_tracked - 1
    for s in SEGMENTS:
        world = picture.T_world_tracker @ recording.truth.holds[s][1]
        np.testing.assert_allclose(world, picture.poses[s][picture.hold_frames[1][0]], atol=1e-9)


@needs_skel
@pytest.mark.slow
def test_the_leg_is_the_one_of_the_dataset():
    """The holds and the motion of a dataset, asked for as a procedure, give the tattoos of its shards."""
    holds = [{'knee': k} for k in (0, 15, 30, 60, 90, 110)]
    p = procedure_from_dict({'holds': holds, 'source': {'body': 'skel_005'}})
    recording = record(p)
    rows = read_manifest(DATASET).shards
    rows = rows[rows['body_id'] == 'skel_005'].set_index('motion')['file']
    saved = {m: trial_from_shard(read_shard(DATASET / 'shards' / rows[m])) for m in ('calibration_holds', 'random')}
    frames = [f for group in saved['calibration_holds'].calib_poses for f in group]
    for new, old in (
        (
            [seen for h in recording.holds for seen in h.tattoos],
            [saved['calibration_holds'].markers[f] for f in frames],
        ),
        (recording.tracking, [saved['random'].markers[f] for f in saved['random'].frames]),
    ):
        assert len(new) == len(old)
        for a, b in zip(new, old, strict=True):
            assert a.keys() == b.keys()
            for i in a:
                np.testing.assert_allclose(a[i], b[i], atol=1e-9)
