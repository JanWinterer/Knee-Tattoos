"""One dataset shard (sim/shards.py) on a stand-in body: tattoo sites, camera frame, truth, holds, seeds.

Labels: synthetic stand-in body, ASSUMED artefact amplitudes.
"""

import json

import numpy as np
import pytest

from calibrated_kabsch.core.rigid_transforms import inv_T
from calibrated_kabsch.data import dataset
from calibrated_kabsch.data.dataset import HOLDS_MOTION, ShardInfo
from calibrated_kabsch.data.skel import bone_indices
from calibrated_kabsch.sim.anthropometrics import patch_masks
from calibrated_kabsch.sim.artefacts.registry import make_artefact, params_from_dict
from calibrated_kabsch.sim.motion_presets import calibration_hold_frames, make_preset
from calibrated_kabsch.sim.population import population_body
from calibrated_kabsch.sim.shards import PATCH, body_layout, body_npz, make_shard, shard_trial, tattoo_vertices
from calibrated_kabsch.sim.tattoo_layout import layout_camera

SIDE = 'right'
N = 6  # tattoos per segment
LABEL = 'synthetic: stand-in body; ASSUMED artefact amplitudes'


@pytest.fixture(scope='module')
def body():
    return population_body('standin', 0, 0)


@pytest.fixture(scope='module')
def moved(body):
    """motion -> (6-DOF npz without skin artefact, table) for the holds and the knee bend."""
    out = {}
    for motion in (HOLDS_MOTION, 'knee_bend'):
        npz, _, table = body_npz(body, make_preset(motion), SIDE)
        out[motion] = (npz, table)
    return out


@pytest.fixture(scope='module')
def layout(moved):
    return body_layout(moved[HOLDS_MOTION][0], N)


def info(body, motion, families, shard_seed):
    artefacts = [make_artefact(name, params_from_dict(name, {}), body.seed, shard_seed) for name in families]
    return ShardInfo(body=body, motion=motion, artefacts=artefacts, seed=shard_seed, label=LABEL)


def shard_of(body, moved, layout, motion, families, shard_seed=1):
    npz, table = moved[motion]
    shard = make_shard(npz, table, layout, info(body, motion, families, shard_seed))
    return shard, dataset.trial_from_shard(shard)


NOISY = ['nonuniform', 'depth_noise_d456', 'dropout']  # nonuniform: the cheapest skin family
CASES = {  # name -> (motion, families, shard seed)
    'plain': ('knee_bend', [], 1),
    'slid': ('knee_bend', ['linear_rigid', 'nonuniform'], 1),
    'noisy': ('knee_bend', NOISY, 1),
    'noisy_seed2': ('knee_bend', NOISY, 2),
    'holds': (HOLDS_MOTION, NOISY, 1),
}


@pytest.fixture(scope='module')
def shards(body, moved, layout):
    """name -> (shard, trial) of CASES."""
    return {name: shard_of(body, moved, layout, *case) for name, case in CASES.items()}


def test_tattoo_sites_are_spread_over_the_patch_region(moved):
    npz = moved[HOLDS_MOTION][0]
    sites = tattoo_vertices(npz, N)
    masks = patch_masks(npz)
    for segment, vertices in sites.items():
        assert len(set(vertices.tolist())) == N and masks[PATCH[segment]][vertices].all()
    assert {k: v.tolist() for k, v in tattoo_vertices(npz, N).items()} == {k: v.tolist() for k, v in sites.items()}
    with pytest.raises(ValueError, match='patch vertices'):
        tattoo_vertices(npz, 10_000)


def test_every_motion_of_a_body_has_the_same_rest_pose_and_layout(moved, layout):
    """The tattoos and the camera come from frame 0, the rest pose of every motion."""
    holds, bend = moved[HOLDS_MOTION][0], moved['knee_bend'][0]
    assert np.array_equal(holds['skin_verts_no_sta'][0], bend['skin_verts_no_sta'][0])
    other = body_layout(bend, N)
    assert other.vertices == layout.vertices and np.array_equal(other.T_world_cam, layout.T_world_cam)
    assert layout.segments == ('FEMUR',) * N + ('TIBIA',) * N
    assert np.array_equal(layout.T_world_cam, layout_camera(holds['joints'][0, bone_indices(SIDE)[1]], SIDE))


def test_markers_are_the_skin_vertices_in_the_camera_frame(shards, moved, layout):
    """Without recording families the markers are the true centres: skin vertices with the skin families."""
    shard, trial = shards['slid']
    npz, table = moved['knee_bend']
    T_cam_world = inv_T(layout.T_world_cam)
    for frame in (0, 20, 45):
        assert trial.markers[frame].keys() == trial.truth.points[frame].keys() == set(range(2 * N))
        for k in range(2 * N):
            assert np.array_equal(trial.markers[frame][k], trial.truth.points[frame][k])
    skin_frame0 = npz['skin_verts_no_sta'][0, list(layout.vertices)] @ T_cam_world[:3, :3].T + T_cam_world[:3, 3]
    assert np.allclose([trial.markers[0][k] for k in range(2 * N)], skin_frame0, atol=1e-12, rtol=0)  # 0 at rest
    moved_mm = 1e3 * np.linalg.norm(trial.markers[45][0] - trial.markers[0][0])
    assert moved_mm > 1.0  # the thigh slides with flexion (and the leg moves)
    assert trial.extras['tattoo_vertices'] == list(layout.vertices)
    assert np.array_equal(np.reshape(trial.extras['T_world_cam'], (4, 4)), layout.T_world_cam)
    assert np.array_equal(dataset.motion_table_of(shard).to_numpy(), table.to_numpy(dtype=float))
    assert trial.segment_map == {k: ('FEMUR' if k < N else 'TIBIA', True) for k in range(2 * N)}


def test_skin_families_leave_the_truth_alone(shards, moved):
    (_, plain), (_, slid) = shards['plain'], shards['slid']
    for key in ('T_FT', 'B_F', 'B_T', 'knee_deg'):
        assert np.array_equal(getattr(plain.truth, key), getattr(slid.truth, key)), key
    assert np.allclose(plain.truth.T_FT, inv_T(plain.truth.B_F) @ plain.truth.B_T, atol=1e-12)
    assert np.array_equal(plain.truth.knee_deg, moved['knee_bend'][1]['flexion_deg'].to_numpy())
    assert not np.array_equal(plain.markers[45][0], slid.markers[45][0])


def test_holds_shard_has_its_holds_and_keeps_the_reference_hold(shards):
    (_, holds), (_, bend) = shards['holds'], shards['noisy']
    assert holds.calib_poses == calibration_hold_frames()
    assert holds.calib_frames == calibration_hold_frames()[0]
    assert all(len(holds.markers[frame]) == 2 * N for frame in holds.calib_frames)
    assert bend.calib_poses is None and bend.calib_frames == [0] and len(bend.markers[0]) == 2 * N
    assert LABEL in bend.notes and 'synthetic' in bend.label('oracle')


def test_recording_noise_follows_the_shard_seed_and_tissue_the_body_seed(body, moved, layout, shards):
    """Tissue seed rule in shards: skin records keep the body seed, recording records the shard seed. Two
    shard seeds give the same skin and other noise; the truth points (skin only) stay equal."""
    (one, _), (two, _) = shards['noisy'], shards['noisy_seed2']
    seeds = [[(r['family'], r['seed']) for r in json.loads(s['artefacts'])] for s in (one, two)]
    assert seeds == [
        [('nonuniform', body.seed), ('depth_noise_d456', 1), ('dropout', 1)],
        [('nonuniform', body.seed), ('depth_noise_d456', 2), ('dropout', 2)],
    ]
    assert np.array_equal(one['true_points'], two['true_points'])
    seen = np.isfinite(one['markers']) & np.isfinite(two['markers'])
    assert not np.array_equal(one['markers'][seen], two['markers'][seen])
    again, _ = shard_of(body, moved, layout, *CASES['noisy'])
    assert again.keys() == one.keys()
    assert all(np.array_equal(again[k], one[k]) if not isinstance(one[k], str) else again[k] == one[k] for k in one)


def test_shard_trial_needs_the_skin_families_applied_first(body, moved, layout, shards):
    """shard_trial takes skin_verts as given: without apply_skin the markers are the plain skin."""
    npz, _ = moved['knee_bend']
    trial = shard_trial(npz, layout, info(body, 'knee_bend', ['linear_rigid'], 1))
    _, plain = shards['plain']
    assert all(np.array_equal(trial.markers[45][k], plain.markers[45][k]) for k in range(2 * N))
