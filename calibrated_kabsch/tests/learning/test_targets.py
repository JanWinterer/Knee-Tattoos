"""Training targets (learning/targets.py): zero on a rigid trial, the inverse skin offset on a trial with a known
rigid skin slide, and targets on a dataset shard calibrated on its body's holds shard.

Synthetic: the demo scenario (sim/scenario.py, rigid skin) and a tiny stand-in dataset (ASSUMED amplitudes).
Oracle calibration, so TRACKING-ONLY.
"""

import dataclasses

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from calibrated_kabsch.core.correction.se3 import se3_exp, se3_log
from calibrated_kabsch.core.rigid_transforms import apply_T, inv_T, make_T
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.data import dataset
from calibrated_kabsch.data.dataset import HOLDS_MOTION, SHARDS_DIR
from calibrated_kabsch.learning.targets import trial_targets
from calibrated_kabsch.sim import generate as gen
from calibrated_kabsch.sim import scenario
from calibrated_kabsch.sim.dataset_config import config_from_dict


@pytest.fixture(scope='module')
def rigid():
    """The demo scene at 10 fps with the skin glued to the bones (no drift)."""
    return scenario.to_trial(scenario.simulate(fps=10.0, drift=False), fps=10.0)


def test_targets_are_zero_on_a_rigid_trial(rigid):
    targets = trial_targets(rigid, points='true')
    assert set(targets.status) == {'OK'} and len(targets.frames) == len(rigid.frames)
    for seg in SEGMENTS:
        assert np.abs(targets.y[seg]).max() < 1e-9, seg


CALIB_END = 9  # the scene's calibration hold: frames 0 to 9 at 10 fps


def skin_offset(frame: int, seg: str) -> np.ndarray:
    """A made-up rigid slide of a segment's skin in its bone frame, none during the calibration hold."""
    s = max(frame - CALIB_END, 0) / 50.0
    sign = 1.0 if seg == 'FEMUR' else -1.0
    return make_T(
        Rotation.from_rotvec(sign * s * np.radians([2.0, -1.0, 3.0])).as_matrix(),
        sign * s * np.array([0.004, -0.002, 0.006]),
    )


def test_targets_undo_a_rigid_skin_slide(rigid):
    """Skin moved by D_t in the bone frame: Kabsch gives K = B D_t (calibrated on the hold, where D = I), so the
    target is se3_log(inv(D_t)) and K @ se3_exp(y) is the true bone frame."""
    assert rigid.calib_frames == list(range(CALIB_END + 1))
    truth = rigid.truth
    bones = {'FEMUR': truth.B_F, 'TIBIA': truth.B_T}
    ids = {seg: [m for m, (s, _) in rigid.segment_map.items() if s == seg] for seg in SEGMENTS}
    points = {}
    for frame in rigid.frames:
        points[frame] = {}
        for seg in SEGMENTS:
            slide = bones[seg][frame] @ skin_offset(frame, seg) @ inv_T(bones[seg][frame])  # camera frame
            for m in ids[seg]:
                points[frame][m] = apply_T(slide, truth.points[frame][m])
    slid = dataclasses.replace(rigid, truth=dataclasses.replace(truth, points=points))
    targets = trial_targets(slid, points='true')
    for seg in SEGMENTS:
        expected = se3_log(np.stack([inv_T(skin_offset(f, seg)) for f in rigid.frames]))
        np.testing.assert_allclose(targets.y[seg], expected, atol=1e-9)
        np.testing.assert_allclose(targets.K[seg] @ se3_exp(targets.y[seg]), targets.B_true[seg], atol=1e-9)
    assert np.abs(targets.y['FEMUR'][-1, :3]).max() > np.radians(1.0)  # the slide is not small


TINY = {
    'name': 'tiny_targets',
    'label': 'synthetic: stand-in bodies (not SKEL); ASSUMED artefact amplitudes, not measured',
    'generator': 'standin',
    'n_bodies': 1,
    'motions': ['knee_bend'],
    'mixes': [['nonuniform', 'depth_noise_d456', 'dropout']],
    'n_tattoos_per_segment': 4,
    'split': {'test_fraction': 0.0, 'seed': 0},
}


@pytest.fixture(scope='module')
def shards(tmp_path_factory):
    """(knee_bend trial, holds trial) of one stand-in body."""
    folder = gen.generate(config_from_dict(TINY), tmp_path_factory.mktemp('targets') / 'tiny', workers=1)
    rows = dataset.read_manifest(folder).shards
    trials = {
        row.motion: dataset.trial_from_shard(dataset.read_shard(folder / SHARDS_DIR / row.file))
        for row in rows.itertuples()
    }
    return trials['knee_bend'], trials[HOLDS_MOTION]


def test_targets_on_a_shard_calibrated_on_its_holds_shard(shards):
    motion, holds = shards
    true = trial_targets(motion, calibration_trial=holds, points='true')
    tracked = trial_targets(motion, calibration_trial=holds, points='tracked')
    assert set(true.status) == {'OK'}
    for seg in SEGMENTS:
        # frame 0 is the rest pose of the reference hold: skin families are exactly 0 there
        assert np.abs(true.y[seg][0]).max() < 1e-9
        np.testing.assert_allclose(true.K[seg] @ se3_exp(true.y[seg]), true.B_true[seg], atol=1e-9)
        assert np.abs(true.y[seg][-1, :3]).max() > np.radians(0.05)  # the nonuniform slide at 90 deg flexion
    ok = np.array([s == 'OK' for s in tracked.status])
    assert ok.sum() >= 0.8 * len(ok)  # dropout may take a segment below 3 tattoos
    for seg in SEGMENTS:
        assert np.isnan(tracked.y[seg][~ok]).all() and np.isfinite(tracked.y[seg][ok]).all()
        noise_m = np.abs(tracked.y[seg][ok, 3:] - true.y[seg][ok, 3:])
        assert 0 < np.median(noise_m) < 0.01  # camera noise moves the targets, by millimetres
    np.testing.assert_allclose(true.flexion_deg[-1], 90.0, atol=5.0)


def test_targets_refuse_wrong_inputs(rigid, shards):
    with pytest.raises(ValueError, match='points'):
        trial_targets(rigid, points='clean')
    with pytest.raises(ValueError, match='truth'):
        trial_targets(dataclasses.replace(rigid, truth=None))
    motion, holds = shards
    with pytest.raises(ValueError, match='knee'):
        trial_targets(motion, calibration_trial=dataclasses.replace(holds, side='left'))
