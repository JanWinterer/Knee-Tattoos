"""Multi-pose viewer data (report/multi_pose_viewer.py) on a stand-in leg with the calibration holds and the
default STA field: the page's numbers agree with the runs, and the file is written."""

import base64
import dataclasses

import numpy as np
import pytest

from calibrated_kabsch import pipeline
from calibrated_kabsch.core.calibration.multi_pose import MultiPoseConfig
from calibrated_kabsch.core.rigid_transforms import inv_T
from calibrated_kabsch.data import io
from calibrated_kabsch.data.skel import dense_trial
from calibrated_kabsch.paths import REPO
from calibrated_kabsch.report.multi_pose_viewer import EvaluationTrial, build_payload, write_viewer
from calibrated_kabsch.sim import sta_field
from calibrated_kabsch.sim.motion_presets import calibration_hold_frames, calibration_holds
from calibrated_kabsch.sim.skel6dof import augment_to_6dof, save_npz
from calibrated_kabsch.sim.standin import make_standin_npz

VARIANTS = {
    'reference(pose 0)': MultiPoseConfig(mode='reference'),
    'nearest(flexion)': MultiPoseConfig(mode='nearest'),
    'interp(flexion)': MultiPoseConfig(mode='interp'),
}


def decode(text: str, shape: tuple) -> np.ndarray:
    return np.frombuffer(base64.b64decode(text), dtype=np.float32).reshape(shape)


@pytest.fixture(scope='module')
def built(tmp_path_factory):
    folder = tmp_path_factory.mktemp('mp_viewer')
    table = calibration_holds()
    export = make_standin_npz('right', folder / 'export.npz', motion=table)
    data = augment_to_6dof(io.load_npz(export), table, 'right')
    data = sta_field.apply_sta(data, table, sta_field.load_config(REPO / 'configs' / 'sta_default.json'), 'right')
    data.update(motion_name='calibration_holds')
    npz_path = save_npz(data, folder / 'skel6dof_calibration_holds_standin_right_seed0.npz')
    groups = calibration_hold_frames()
    trial = dataclasses.replace(dense_trial(npz_path, n_per_segment=6), calib_poses=groups, calib_frames=groups[0])
    results = {
        name: pipeline.run(trial, pipeline.RunConfig(calibration='multi_pose_oracle', multi_pose=config))
        for name, config in VARIANTS.items()
    }
    evaluation = EvaluationTrial('holds', 'Holds', 'circular', io.load_npz(npz_path), trial, results, [])
    payload = build_payload([evaluation], VARIANTS, list(VARIANTS), 'label', ['note'])
    return payload, trial, results, groups, folder


def test_pose_weights_follow_the_modes(built):
    payload, trial, _, groups, _ = built
    runs, n, k = payload['trials'][0]['runs'], len(trial.frames), len(groups)
    reference = decode(runs['reference(pose 0)']['weights'], (n, k))
    np.testing.assert_array_equal(reference, np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)))
    for name in VARIANTS:
        np.testing.assert_allclose(decode(runs[name]['weights'], (n, k)).sum(axis=1), 1.0, atol=1e-6)
    nearest = decode(runs['nearest(flexion)']['weights'], (n, k))
    assert set(np.unique(nearest)) == {0.0, 1.0}


def test_reference_expects_the_cluster_where_the_true_bone_carries_it(built):
    """For the single pose, X = B_true @ inv(B0_used) is the true bone motion since the reference pose."""
    payload, trial, results, _, _ = built
    n = len(trial.frames)
    X = decode(payload['trials'][0]['runs']['reference(pose 0)']['X_F'], (n, 3, 4))
    B0_reference = results['reference(pose 0)'].calib.poses.reference_frames['FEMUR'][0]
    G = trial.truth.B_F @ inv_T(B0_reference)
    np.testing.assert_allclose(X, G[:, :3, :], atol=1e-5)


def test_interp_leaves_no_slide_in_the_holds_it_was_calibrated_on(built):
    payload, _, _, groups, _ = built
    runs = payload['trials'][0]['runs']
    hold_frames = [frames[len(frames) // 2] for frames in groups]
    for seg in ('FEMUR', 'TIBIA'):
        interp = np.array([runs['interp(flexion)']['slide_left_mm'][seg][t] for t in hold_frames])
        assert np.all(interp < 1e-3)
        single = np.array([runs['reference(pose 0)']['slide_left_mm'][seg][t] for t in hold_frames[1:]])
        assert np.all(single > interp[1:])


def test_summary_matches_the_run_errors(built):
    payload, _, results, _, _ = built
    for name, result in results.items():
        summary = payload['trials'][0]['runs'][name]['summary']['ap_mm']
        assert summary['max'] == pytest.approx(float(result.errors['total']['ap_mm'].abs().max()))


def test_page_is_written(built):
    payload, _, _, _, folder = built
    path = write_viewer(payload, folder / 'page.html')
    text = path.read_text()
    assert 'window.MP_DATA={' in text and '/*__INLINE_DATA__*/' not in text and '/*__CSS__*/' not in text
