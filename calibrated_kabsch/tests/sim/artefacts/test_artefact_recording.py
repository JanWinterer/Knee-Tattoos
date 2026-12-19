"""The recording families (sim/artefacts/): dropout and depth_noise_d456 on markers, frame_error_d0 and
hold_touch_noise on hold bone frames. Deterministic per shard seed, own streams, truth untouched."""

import copy

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from calibrated_kabsch.core.rigid_transforms import apply_T, inv_T, make_T
from calibrated_kabsch.data.dataset import points_dict
from calibrated_kabsch.sim.artefacts import depth_noise_d456, dropout, frame_error_d0, hold_touch_noise
from calibrated_kabsch.sim.artefacts.base import MarkerContext, family_rng, markers_to_array
from calibrated_kabsch.sim.tattoo_layout import look_at_cv


def grid_markers(n_frames=40, n_markers=16, depth_m=0.65, seed=0):
    """Markers in the camera frame at depth depth_m, sliding sideways 0.5 mm per frame (depth unchanged)."""
    rng = np.random.default_rng(seed)
    base = np.column_stack(
        [rng.uniform(-0.1, 0.1, n_markers), rng.uniform(-0.1, 0.1, n_markers), np.full(n_markers, depth_m)]
    )
    step = np.array([0.0005, 0.0, 0.0])
    return {f: {m: base[m] + step * f for m in range(n_markers)} for f in range(n_frames)}


def as_array(markers):
    return markers_to_array(markers)[2]


def test_markers_array_round_trip():
    markers = grid_markers(3, 4)
    del markers[1][2]
    frames, ids, array = markers_to_array(markers)
    assert frames == [0, 1, 2] and ids == [0, 1, 2, 3] and np.isnan(array[1, 2]).all()
    back = points_dict(frames, ids, array)
    assert set(back[1]) == {0, 1, 3}
    np.testing.assert_array_equal(back[2][3], markers[2][3])


# --- dropout ---------------------------------------------------------------------------------------------


def run_dropout(markers, params=None, seed=0, context=None):
    params, context = params or dropout.Params(), context or MarkerContext()
    return dropout.apply(markers, params, family_rng('dropout', 'markers', seed), context)


def test_dropout_removes_and_never_moves():
    markers = grid_markers()
    before = copy.deepcopy(markers)
    out = run_dropout(markers, dropout.Params(rate=0.2))
    assert set(out) == set(markers)
    kept = [(f, m) for f in out for m in out[f]]
    assert 0 < len(kept) < sum(len(p) for p in markers.values())
    for f, m in kept:
        np.testing.assert_array_equal(out[f][m], markers[f][m])
    for f in markers:  # the input is not changed
        assert markers[f].keys() == before[f].keys()


def test_dropout_rate_and_burst_length():
    params = dropout.Params(rate=0.05, mean_burst_frames=4.0)
    missing = dropout.missing_mask(params, np.random.default_rng(1), 20000, 20)
    assert missing.mean() == pytest.approx(0.05, abs=0.005)
    lengths = []
    for column in missing.T:
        edges = np.diff(np.concatenate([[0], column.astype(int), [0]]))
        lengths += list(np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1))
    assert np.mean(lengths) == pytest.approx(4.0, rel=0.1)


def test_dropout_refuses_a_rate_its_bursts_cannot_reach():
    """rate / (1 - rate) must not exceed the mean burst length, or p(seen -> missing) would exceed 1."""
    dropout.Params(rate=0.8, mean_burst_frames=4.0)  # 0.8 / 0.2 = 4: the edge, allowed
    with pytest.raises(ValueError, match='bursts of at least 9.00 frames'):
        dropout.Params(rate=0.9, mean_burst_frames=5.0)
    missing = dropout.missing_mask(dropout.Params(rate=0.8, mean_burst_frames=4.0), np.random.default_rng(2), 20000, 10)
    assert missing.mean() == pytest.approx(0.8, abs=0.01)


def test_dropout_keeps_the_keep_frames_and_is_deterministic():
    markers = grid_markers()
    params = dropout.Params(rate=0.5)
    out = run_dropout(markers, params, context=MarkerContext(keep_frames=(0, 5)))
    assert out[0].keys() == markers[0].keys() and out[5].keys() == markers[5].keys()
    again = run_dropout(markers, params, context=MarkerContext(keep_frames=(0, 5)))
    assert all(out[f].keys() == again[f].keys() for f in markers)
    other = run_dropout(markers, params, seed=1, context=MarkerContext(keep_frames=(0, 5)))
    assert any(out[f].keys() != other[f].keys() for f in markers)


def test_dropout_draws_do_not_depend_on_what_is_already_missing():
    markers = grid_markers()
    gappy = copy.deepcopy(markers)
    for f in range(0, 40, 3):
        del gappy[f][f % 16]
    full, partial = run_dropout(markers, dropout.Params(rate=0.3)), run_dropout(gappy, dropout.Params(rate=0.3))
    for f in markers:
        assert partial[f].keys() == full[f].keys() - ({f % 16} if f % 3 == 0 else set())


# --- depth_noise_d456 --------------------------------------------------------------------------------------


def run_depth(markers, params=None, seed=0, context=None):
    params, context = params or depth_noise_d456.Params(), context or MarkerContext()
    return depth_noise_d456.apply(markers, params, family_rng('depth_noise_d456', 'markers', seed), context)


def test_depth_noise_is_along_the_ray_and_leaves_the_input():
    markers = grid_markers()
    before = as_array(copy.deepcopy(markers))
    noisy = as_array(run_depth(markers))
    np.testing.assert_array_equal(as_array(markers), before)
    error = noisy - before
    ray = before / np.linalg.norm(before, axis=-1, keepdims=True)
    assert np.abs(np.cross(error, ray)).max() < 1e-12
    assert np.abs(error).max() > 1e-4


@pytest.mark.parametrize('depth_m, expected_mm', [(0.65, 1.0), (1.3, 4.0), (0.325, 0.25)])
def test_depth_noise_grows_with_depth_squared(depth_m, expected_mm):
    markers = grid_markers(n_frames=400, n_markers=25, depth_m=depth_m)
    error = as_array(run_depth(markers)) - as_array(markers)
    along = np.linalg.norm(error, axis=-1) * 1e3
    assert np.sqrt(np.mean(along**2)) == pytest.approx(expected_mm, rel=0.06)


def test_depth_noise_in_world_coordinates_follows_the_camera_ray():
    camera = np.array([0.6, 0.2, 0.1])
    T_world_cam = look_at_cv(camera, np.zeros(3), np.array([0.0, 1.0, 0.0]))
    in_camera = grid_markers(5, 6)
    in_world = {f: {m: apply_T(T_world_cam, p) for m, p in pts.items()} for f, pts in in_camera.items()}
    noisy = as_array(run_depth(in_world, context=MarkerContext(T_markers_cam=T_world_cam)))
    true = as_array(in_world)
    ray = (true - camera) / np.linalg.norm(true - camera, axis=-1, keepdims=True)
    assert np.abs(np.cross(noisy - true, ray)).max() < 1e-12
    same_draws = as_array(run_depth(in_camera))  # the same draws in the camera frame
    np.testing.assert_allclose(
        np.linalg.norm(noisy - true, axis=-1), np.linalg.norm(same_draws - as_array(in_camera), axis=-1), atol=1e-12
    )


def test_depth_noise_deterministic_and_independent_of_missing_markers():
    markers = grid_markers()
    gappy = copy.deepcopy(markers)
    del gappy[4][7]
    full, partial = run_depth(markers), run_depth(gappy)
    assert 7 not in partial[4]
    np.testing.assert_array_equal(as_array(partial)[5], as_array(full)[5])
    np.testing.assert_array_equal(as_array(run_depth(markers)), as_array(full))
    assert not np.allclose(as_array(run_depth(markers, seed=1)), as_array(full))


# --- holds families ----------------------------------------------------------------------------------------


def hold_frames(n_holds=4, seed=0):
    """{segment: (K, 4, 4)} random bone frames."""
    rng = np.random.default_rng(seed)
    return {
        segment: np.stack(
            [make_T(Rotation.random(random_state=rng).as_matrix(), rng.uniform(-0.5, 0.5, 3)) for _ in range(n_holds)]
        )
        for segment in ('FEMUR', 'TIBIA')
    }


def run_hold(family, params, frames, seed=0):
    return family.apply(frames, params, family_rng(family.FAMILY.name, 'holds', seed))


@pytest.mark.parametrize('family', [frame_error_d0, hold_touch_noise], ids=lambda f: f.FAMILY.name)
def test_holds_families_deterministic_and_truth_untouched(family):
    frames = hold_frames()
    before = {s: a.copy() for s, a in frames.items()}
    out = run_hold(family, family.Params(), frames)
    for segment in frames:
        np.testing.assert_array_equal(frames[segment], before[segment])
        assert out[segment].shape == frames[segment].shape and not np.allclose(out[segment], frames[segment])
        np.testing.assert_array_equal(run_hold(family, family.Params(), frames)[segment], out[segment])
        assert not np.allclose(run_hold(family, family.Params(), frames, seed=1)[segment], out[segment])


def test_frame_error_is_one_rotation_per_segment_for_every_hold():
    frames = hold_frames()
    out = run_hold(frame_error_d0, frame_error_d0.Params(rotation_sd_deg=2.0), frames)
    for segment in frames:
        errors = inv_T(frames[segment]) @ out[segment]
        np.testing.assert_allclose(errors, np.broadcast_to(errors[0], errors.shape), atol=1e-12)
        np.testing.assert_allclose(errors[:, :3, 3], 0.0, atol=1e-12)  # the frame origin stays


def test_frame_error_size():
    sizes = [
        Rotation.from_matrix(
            frame_error_d0.errors(frame_error_d0.Params(rotation_sd_deg=2.0), family_rng('frame_error_d0', 'holds', s))[
                'FEMUR'
            ][:3, :3]
        ).as_rotvec()
        for s in range(400)
    ]
    assert np.degrees(np.std(sizes, axis=0)) == pytest.approx([2.0, 2.0, 2.0], rel=0.12)


def test_touch_noise_zero_gives_the_true_frames_and_nan_stays_nan():
    frames = hold_frames()
    exact = run_hold(hold_touch_noise, hold_touch_noise.Params(touch_noise_mm=0.0), frames)
    for segment in frames:
        np.testing.assert_allclose(exact[segment], frames[segment], atol=1e-12)
    frames['TIBIA'][2] = np.nan
    noisy = run_hold(hold_touch_noise, hold_touch_noise.Params(), frames)
    assert np.isnan(noisy['TIBIA'][2]).all() and np.isfinite(noisy['TIBIA'][[0, 1, 3]]).all()


def test_touch_noise_size_follows_the_touch_noise():
    def origin_error_mm(noise_mm):
        frames = hold_frames(n_holds=200)
        out = run_hold(hold_touch_noise, hold_touch_noise.Params(touch_noise_mm=noise_mm), frames)
        return np.mean(np.linalg.norm(out['FEMUR'][:, :3, 3] - frames['FEMUR'][:, :3, 3], axis=1)) * 1e3

    small, large = origin_error_mm(0.3), origin_error_mm(1.0)
    assert large / small == pytest.approx(1.0 / 0.3, rel=0.15)
    assert small < 0.5  # four touches of 0.3 mm: the fitted origin is off by less than one touch


def test_each_hold_gets_its_own_touches():
    frames = hold_frames()
    out = run_hold(hold_touch_noise, hold_touch_noise.Params(), frames)
    errors = inv_T(frames['FEMUR']) @ out['FEMUR']
    assert not np.allclose(errors[0], errors[1])
