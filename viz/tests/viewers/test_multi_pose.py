"""Multi-pose viewer (knee_viz/viewers/multi_pose.py) on the stand-in calibration holds with the default STA
field (golden_inputs.multi_pose_inputs): the page's numbers agree with the runs, and the page is written.
Synthetic stand-in, ASSUMED STA amplitudes, TRACKING-ONLY."""

import base64

import golden_inputs as gi
import golden_payloads as gp
import numpy as np
import pandas as pd
import pytest

from calibrated_kabsch.core.rigid_transforms import inv_T
from knee_viz.viewers.multi_pose import first_pass_flexion_deg, write_viewer


def decode(text: str, shape: tuple) -> np.ndarray:
    return np.frombuffer(base64.b64decode(text), dtype=np.float32).reshape(shape)


@pytest.fixture(scope='module')
def built(multi_pose_inputs):
    return gp.multi_pose_payload(multi_pose_inputs), multi_pose_inputs


def test_pose_weights_follow_the_modes(built):
    payload, inputs = built
    runs, n, k = payload['trials'][0]['runs'], len(inputs.holds.frames), len(inputs.hold_frames)
    reference = decode(runs['reference(pose 0)']['weights'], (n, k))
    np.testing.assert_array_equal(reference, np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)))
    for name in gi.MULTI_POSE_VARIANTS:
        np.testing.assert_allclose(decode(runs[name]['weights'], (n, k)).sum(axis=1), 1.0, atol=1e-6)
    nearest = decode(runs['nearest(flexion)']['weights'], (n, k))
    assert set(np.unique(nearest)) == {0.0, 1.0}


def test_reference_expects_the_cluster_where_the_true_bone_carries_it(built):
    """For the single pose, X = B_true @ inv(B0_used) is the true bone motion since the reference pose."""
    payload, inputs = built
    holds = inputs.trials[0]
    n = len(holds.trial.frames)
    X = decode(payload['trials'][0]['runs']['reference(pose 0)']['X_F'], (n, 3, 4))
    B0_reference = holds.results['reference(pose 0)'].calib.poses.reference_frames['FEMUR'][0]
    G = holds.trial.truth.B_F @ inv_T(B0_reference)
    np.testing.assert_allclose(X, G[:, :3, :], atol=1e-5)


def test_interp_leaves_no_slide_in_the_holds_it_was_calibrated_on(built):
    payload, inputs = built
    runs = payload['trials'][0]['runs']
    hold_frames = [frames[len(frames) // 2] for frames in inputs.hold_frames]
    for seg in ('FEMUR', 'TIBIA'):
        interp = np.array([runs['interp(flexion)']['slide_left_mm'][seg][t] for t in hold_frames])
        assert np.all(interp < 1e-3)
        single = np.array([runs['reference(pose 0)']['slide_left_mm'][seg][t] for t in hold_frames[1:]])
        assert np.all(single > interp[1:])


def test_summary_matches_the_run_errors(built):
    payload, inputs = built
    for trial_payload, evaluation in zip(payload['trials'], inputs.trials, strict=True):
        for name, result in evaluation.results.items():
            summary = trial_payload['runs'][name]['summary']['ap_mm']
            assert summary['max'] == pytest.approx(float(result.errors['total']['ap_mm'].abs().max()))


def test_variants_and_modes_come_from_the_run_folders(built):
    payload, _ = built
    assert [v['key'] for v in payload['variants']] == list(gi.MULTI_POSE_VARIANTS)
    assert [v['mode'] for v in payload['variants']] == [c.mode for c in gi.MULTI_POSE_VARIANTS.values()]
    assert [run['mode_used'] for run in payload['trials'][1]['runs'].values()] == [
        'reference',
        'avg',
        'nearest',
        'interp',
    ]


def test_page_is_written_and_works_offline(built, tmp_path):
    payload, _ = built
    text = write_viewer(payload, tmp_path / 'page.html').read_text()
    assert 'window.MP_DATA={' in text and '/*__INLINE_DATA__*/' not in text
    assert 'cdn.jsdelivr' not in text and '<script src=' not in text and 'fonts.googleapis' not in text


def test_first_pass_flexion_is_nan_when_no_frame_had_one():
    """results_table leaves the column out when no frame is OK; the page then shows no first pass."""
    estimates = pd.DataFrame({'status': ['TOO_FEW', 'TOO_FEW']})
    assert np.isnan(first_pass_flexion_deg(estimates)).all() and len(first_pass_flexion_deg(estimates)) == 2
    with_column = pd.DataFrame({'flexion_first_pass_deg': [1.5, np.nan]})
    np.testing.assert_array_equal(first_pass_flexion_deg(with_column), [1.5, np.nan])
