"""Per-tattoo diagnostics (evaluation/diagnostics.py) on rigid synthetic trials (sim/synth.py), where the
tattoos move exactly with their bones: no skin motion, so every part of the decomposition is known."""

import dataclasses

import numpy as np
import pytest

from calibrated_kabsch import pipeline
from calibrated_kabsch.core.calibration.multi_pose import MultiPoseConfig
from calibrated_kabsch.core.estimate import EstimatorConfig
from calibrated_kabsch.core.robust.presets import PRESETS
from calibrated_kabsch.core.robust.steps.distance_pregate import median_distance_changes_mm
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.data import run_folder
from calibrated_kabsch.evaluation import diagnostics as dg
from calibrated_kabsch.evaluation.diagnostics import key
from calibrated_kabsch.sim.synth import rigid_trial

TRUTH_KEYS = {'GP0', 'skin_motion_mm', 'rot_err_deg', 'trans_err_mm'}


@pytest.fixture(scope='module')
def trial():
    return rigid_trial(n_frames=10, n_per_segment=6)


@pytest.fixture(scope='module')
def rigid(trial):
    result = pipeline.run(trial)
    return result, dg.compute(trial, result.calib, result.results)


def test_rows_columns_and_markers(trial, rigid):
    _, d = rigid
    ids = sorted(trial.segment_map)
    np.testing.assert_array_equal(d['frame'], trial.frames)
    np.testing.assert_array_equal(d['ids'], ids)
    assert list(d['segment']) == [trial.segment_map[m][0] for m in ids]
    np.testing.assert_array_equal(d['Q'][3, 2], trial.markers[trial.frames[3]][ids[2]])
    assert d['Q'].shape == (len(trial.frames), len(ids), 3) and d['P0'].shape == (len(ids), 3)


def test_rigid_tattoos_leave_nothing_to_explain(rigid):
    _, d = rigid
    for name in ('skin_motion_mm', 'residual_mm'):
        assert np.nanmax(d[name]) < 1e-6, name
    for seg in SEGMENTS:
        for name in ('skin_motion_rms_mm', 'absorbed_rms_mm', 'residual_rms_mm'):
            assert np.nanmax(d[key(name, seg)]) < 1e-6, (name, seg)
    assert np.nanmax(d['rot_err_deg']) < 1e-6 and np.nanmax(d['trans_err_mm']) < 1e-6
    assert np.all(d['weight'] == 1.0) and np.all(d['reason'] == dg.KEPT)
    assert np.all(np.isnan(d[key('scale_mm', 'FEMUR')]))  # plain fit: no reweighting loop


def test_single_pose_calibration_expects_the_cluster_where_the_bone_carries_it(trial, rigid):
    """One calibration pose: B0_used = B0 and X = G, so X P0 = G P0."""
    result, d = rigid
    for seg in SEGMENTS:
        np.testing.assert_allclose(
            d[key('B0_used', seg)], np.broadcast_to(result.calib.B0[seg], (len(trial.frames), 4, 4)), atol=1e-12
        )
    X_P0 = dg.per_tattoo({seg: d[key('X', seg)] for seg in SEGMENTS}, d['P0'], list(d['segment']))
    np.testing.assert_allclose(X_P0, d['GP0'], atol=1e-12)


def test_a_moved_tattoo_is_dropped_by_the_gates_and_shows_in_its_residual(trial):
    frame, marker_id = trial.frames[5], sorted(trial.segment_map)[1]
    markers = {f: dict(points) for f, points in trial.markers.items()}
    markers[frame][marker_id] = markers[frame][marker_id] + np.array([0.03, 0.0, 0.0])
    moved = dataclasses.replace(trial, markers=markers)
    result = pipeline.run(moved, pipeline.RunConfig(estimator=EstimatorConfig(robust=PRESETS['gates_only'])))
    d = dg.compute(moved, result.calib, result.results)
    p, k = 5, 1
    assert d['weight'][p, k] == 0.0 and d['reason'][p, k] in (dg.PREGATE, dg.RESIDUAL_GATE)
    assert d['residual_mm'][p, k] > 25.0 and d['pregate_change_mm'][p, k] > 10.0
    assert d[key('residual_rms_mm', 'FEMUR')][p] < 1e-6  # the kept tattoos still fit exactly
    counts = dg.detection_counts({(frame, marker_id)}, list(d['frame']), list(d['ids']), d['weight'])
    assert counts['corrupted'] == counts['dropped'] == 1 and counts['false_drops'] == 0


def test_an_unseen_tattoo_is_nan_and_not_seen(trial):
    frame, marker_id = trial.frames[4], sorted(trial.segment_map)[-1]
    markers = {
        f: {m: x for m, x in points.items() if (f, m) != (frame, marker_id)} for f, points in trial.markers.items()
    }
    lost = dataclasses.replace(trial, markers=markers)
    result = pipeline.run(lost)
    d = dg.compute(lost, result.calib, result.results)
    assert np.isnan(d['Q'][4, -1]).all() and np.isnan(d['residual_mm'][4, -1]) and np.isnan(d['skin_motion_mm'][4, -1])
    assert d['reason'][4, -1] == dg.NOT_SEEN and np.isnan(d['weight'][4, -1])


def test_a_failed_fit_gives_nan_not_zero(trial):
    """Two femur tattoos left at frame 3: the femur fit fails, so its residual and absorbed rms are missing,
    and its tattoos are not 'kept': they have no weight and their own reason."""
    frame, femur_ids = trial.frames[3], sorted(m for m, (seg, _) in trial.segment_map.items() if seg == 'FEMUR')
    markers = {
        f: {m: x for m, x in points.items() if f != frame or m not in femur_ids[2:]}
        for f, points in trial.markers.items()
    }
    few = dataclasses.replace(trial, markers=markers)
    result = pipeline.run(few)
    d = dg.compute(few, result.calib, result.results)
    assert result.results[3].status != 'OK'
    assert np.isnan(d[key('residual_rms_mm', 'FEMUR')][3]) and np.isnan(d[key('absorbed_rms_mm', 'FEMUR')][3])
    assert d[key('skin_motion_rms_mm', 'FEMUR')][3] < 1e-6  # truth and P0 exist: this one is known
    assert d[key('residual_rms_mm', 'FEMUR')][4] < 1e-6
    femur = np.array(list(d['segment'])) == 'FEMUR'
    seen_femur = femur & np.isfinite(d['Q'][3]).all(axis=1)
    assert seen_femur.sum() == 2
    assert np.all(d['reason'][3, seen_femur] == dg.FIT_FAILED) and np.isnan(d['weight'][3, seen_femur]).all()
    assert np.all(d['reason'][3, ~femur] == dg.KEPT) and np.all(d['weight'][3, ~femur] == 1.0)  # tibia fit fine
    counts = dg.detection_counts({(frame, femur_ids[0])}, list(d['frame']), list(d['ids']), d['weight'])
    assert counts['corrupted'] == 0 and counts['full_weight'] == 0  # the failed fit considered nothing


def test_a_seen_tattoo_without_p0_is_not_calibrated(trial):
    """A tattoo missed in the calibration frame has no P0: the estimator never uses it."""
    marker_id = sorted(trial.segment_map)[0]
    calib_frame = trial.calib_frames[0]
    markers = {
        f: {m: x for m, x in points.items() if (f, m) != (calib_frame, marker_id)}
        for f, points in trial.markers.items()
    }
    missed = dataclasses.replace(trial, markers=markers)
    result = pipeline.run(missed)
    d = dg.compute(missed, result.calib, result.results)
    assert np.isnan(d['P0'][0]).all() and np.isfinite(d['Q'][5, 0]).all()
    assert np.all(d['reason'][1:, 0] == dg.NOT_CALIBRATED) and np.isnan(d['weight'][1:, 0]).all()
    assert dg.REASONS[dg.NOT_CALIBRATED].startswith('seen, not calibrated')
    assert np.nanmax(d[key('residual_rms_mm', 'FEMUR')]) < 1e-6
    counts = dg.detection_counts({(trial.frames[5], marker_id)}, list(d['frame']), list(d['ids']), d['weight'])
    assert counts['corrupted'] == 0  # not a tattoo the fit could use


def test_without_truth_only_the_fit_diagnostics(trial):
    no_truth = dataclasses.replace(trial, truth=None)
    result = pipeline.run(no_truth, calibration_trial=trial)
    d = dg.compute(no_truth, result.calib, result.results)
    assert not TRUTH_KEYS & set(d) and not any(name.startswith(('X_', 'absorbed')) for name in d)
    assert {'Q', 'P0', 'M_femur', 'residual_mm', 'weight', 'reason'} <= set(d)


def test_multi_pose_reference_frame_weights_and_spread(trial):
    poses = [[0], [3], [6], [9]]
    holds = dataclasses.replace(trial, calib_poses=poses, calib_frames=poses[0])
    config = pipeline.RunConfig(calibration='multi_pose_oracle', multi_pose=MultiPoseConfig(mode='interp'))
    result = pipeline.run(holds, config)
    d = dg.compute(holds, result.calib, result.results)
    np.testing.assert_allclose(np.nansum(d['pose_weights'], axis=1), 1.0, atol=1e-9)
    B_ref = dg.reference_frames(result.calib)
    for seg in SEGMENTS:
        np.testing.assert_array_equal(B_ref[seg], result.calib.poses.reference_frames[seg][0])
        assert d[key('pose_spread_rotation_deg', seg)].shape == (4,)
        assert np.nanmax(d[key('absorbed_rms_mm', seg)]) < 1e-6  # rigid: the pose-dependent B0 leaves no slide


def test_rms_and_pose_errors_on_small_inputs():
    vectors = np.array([[[0.003, 0.0, 0.0], [0.0, 0.004, 0.0]], [[0.001, 0.0, 0.0], [0.0, 0.0, 0.0]]])
    rms = dg.rms_over_tattoos(vectors, np.array([[True, True], [False, False]]))
    assert rms[0] == pytest.approx(np.sqrt((9 + 16) / 2)) and np.isnan(rms[1])
    vectors[0, 1] = np.nan  # a NaN vector counts as no tattoo, not as zero
    rms = dg.rms_over_tattoos(vectors, np.array([[True, True], [True, False]]))
    assert rms[0] == pytest.approx(3.0) and rms[1] == pytest.approx(1.0)
    assert np.isnan(dg.rms_over_tattoos(np.full((1, 2, 3), np.nan), np.ones((1, 2), bool))[0])
    T = np.stack([np.eye(4), np.full((4, 4), np.nan)])
    rotation, translation = dg.knee_pose_errors(np.stack([np.eye(4)] * 2), T)
    assert rotation[0] == 0.0 and translation[0] == 0.0 and np.isnan(rotation[1]) and np.isnan(translation[1])
    assert dg.detection_counts(set(), [0], [1], np.ones((1, 1))) is None


def test_pipeline_writes_them_and_they_come_back_exactly(trial, rigid, tmp_path):
    result, d = rigid
    pipeline.write(result, tmp_path)
    back = run_folder.read_diagnostics(tmp_path)
    assert set(back) == set(d)
    for name, array in d.items():
        np.testing.assert_array_equal(back[name], array, err_msg=name)


def test_a_folder_without_diagnostics_says_so(tmp_path):
    with pytest.raises(FileNotFoundError, match='run the trial again'):
        run_folder.read_diagnostics(tmp_path)


def test_pregate_changes_equal_the_core_measure_frame_by_frame():
    """All frames with the same seen tattoos are done at once; the numbers equal core
    median_distance_changes_mm per frame bit for bit, NaN where unseen, uncalibrated or alone."""
    rng = np.random.default_rng(1)
    segments = ['FEMUR'] * 5 + ['TIBIA'] * 4
    P0 = rng.normal(size=(9, 3)) * 0.05
    P0[2] = np.nan  # not calibrated
    Q = np.nan_to_num(P0)[None] + rng.normal(size=(40, 9, 3)) * 0.002
    seen = rng.random((40, 9)) > 0.3
    seen[0, 5:] = [True, False, False, False]  # one tibia tattoo alone: no measure
    Q[~seen] = np.nan
    expected = np.full(seen.shape, np.nan)
    for p in range(40):
        for columns in (np.arange(5), np.arange(5, 9)):
            visible = columns[seen[p, columns]]
            if len(visible) >= 2:
                expected[p, visible] = median_distance_changes_mm(P0[visible], Q[p, visible])
    np.testing.assert_array_equal(dg.pregate_changes_mm(P0, Q, segments, seen), expected)
    assert np.isnan(dg.pregate_changes_mm(P0, Q, segments, seen)[0, 5])
