"""The bone stays under the skin (sim/skin_cover.py): distances and sides on a tube, the lift, the limits of a slide, and a
small stand-in dataset with and without the repair."""

import numpy as np
import pytest

from calibrated_kabsch.data import dataset
from calibrated_kabsch.data.skel import bone_indices
from calibrated_kabsch.sim import body_view, skin_cover
from calibrated_kabsch.sim import generate as gen
from calibrated_kabsch.sim.anthropometrics import point_triangle_distances
from calibrated_kabsch.sim.dataset_config import config_from_dict
from calibrated_kabsch.sim.skin_cover import BodyCover, LegSkin, SkinCover, SkinCoverError
from calibrated_kabsch.sim.tattoo_layout import outward_vertex_normals

RADIUS, HALF = 0.05, 0.20
TINY = {
    'name': 'tiny_cover',
    'label': 'synthetic: stand-in bodies (not SKEL); ASSUMED artefact amplitudes, not measured',
    'generator': 'standin',
    'n_bodies': 1,
    'motions': ['knee_bend'],
    'hold_flexions_deg': [0, 60],
    'mixes': [['linear_rigid', 'nonuniform']],
    'n_tattoos_per_segment': 4,
    'split': {'test_fraction': 0},
}
# the stand-in has 18 mm over the bone at rest and 12 mm at 90 deg, so these settings lift it a little
COVER = {'rest_mm': 20, 'min_mm': 10, 'thigh_slide_mm': 6, 'shank_slide_mm': 4, 'spread_mm': 30}


def tube(n_round: int = 48, n_long: int = 41, inward: bool = False):
    """(verts, faces) of a tube along y with both ends open."""
    angle = np.linspace(0, 2 * np.pi, n_round, endpoint=False)
    y = np.linspace(-HALF, HALF, n_long)
    verts = np.array([[RADIUS * np.cos(a), h, RADIUS * np.sin(a)] for h in y for a in angle])
    faces = []
    for i in range(n_long - 1):
        for j in range(n_round):
            a, b = i * n_round + j, i * n_round + (j + 1) % n_round
            faces += [[a, a + n_round, b], [b, a + n_round, b + n_round]]
    faces = np.array(faces)
    return verts, faces[:, ::-1] if inward else faces


def test_closest_point_agrees_with_the_distance_to_the_triangle():
    rng = np.random.default_rng(0)
    points, corners = rng.normal(size=(40, 3)), rng.normal(size=(25, 3, 3))
    found = skin_cover.closest_on_triangles(points, np.broadcast_to(corners, (40, 25, 3, 3)))
    distance = np.linalg.norm(found - points[:, None], axis=-1)
    expected = point_triangle_distances(points, corners[:, 0], corners[:, 1], corners[:, 2])
    np.testing.assert_allclose(distance, expected, atol=1e-12)


@pytest.mark.parametrize('inward', [False, True])
def test_tissue_is_positive_inside_and_negative_outside(inward):
    verts, faces = tube(inward=inward)
    skin = LegSkin(faces, verts)
    assert len(skin.ends) == 2
    points = np.array([[0.03, 0.01, 0.0], [0.0, -0.05, 0.045], [0.06, 0.0, 0.0], [0.0, 0.1, -0.08]])
    tissue, at = skin.cover(verts, points)
    np.testing.assert_allclose(tissue, [0.02, 0.005, -0.01, -0.03], atol=2e-4)  # the tube is a 48-sided prism
    np.testing.assert_allclose(np.linalg.norm(at - points, axis=1), np.abs(tissue), atol=1e-12)


def test_a_point_in_a_fold_of_the_skin_is_inside():
    """Two overlapping closed surfaces, as the skin behind a deeply bent knee: the winding number is 2 there."""
    verts, faces = tube()
    twice = np.vstack([verts, verts + [0.04, 0.0, 0.0]])
    skin = LegSkin(np.vstack([faces, faces + len(verts)]), twice)
    assert len(skin.ends) == 4
    assert skin.cover(twice, np.array([[0.045, 0.0, 0.0]]))[0][0] > 0


def test_lift_gives_the_thickness_and_stays_local():
    verts, faces = tube()
    skin = LegSkin(faces, verts)
    bone = np.array([[0.052, y, 0.0] for y in np.linspace(-0.02, 0.02, 9)])  # 2 mm outside
    move = skin.lift(verts, bone, thickness=0.005, spread=0.03, rounds=40)
    assert skin.cover(verts + move, bone)[0].min() >= 0.005 - 2 * skin_cover.TOLERANCE_M
    assert np.linalg.norm(move, axis=1).max() < 0.015
    assert np.linalg.norm(move[np.abs(verts[:, 1]) > 0.17], axis=1).max() < 1e-4
    assert not skin.lift(verts, np.zeros((1, 3)), 0.005, 0.03, 40).any()  # enough tissue: nothing moves


@pytest.fixture(scope='module')
def holds():
    """The first four frames of the holds motion of a stand-in body: (config, 6-DOF npz)."""
    config = config_from_dict({**TINY, skin_cover.SKIN_COVER: COVER})
    body = gen.population_body(config.generator, config.population_seed, 0, config.betas_std)
    npz = next(iter(gen.moved_body(config, body, '')))[1]
    frames = ('skin_verts', 'skin_verts_no_sta', 'bone_verts', 'bone_transforms', 'joints')
    return config, {key: a[:4] if key in frames else a for key, a in npz.items()}


def test_bone_beyond_an_open_end_of_the_skin_is_not_judged(holds):
    """The stand-in's skin is a thigh tube, a shank tube and a ball at the knee, each judged over its own height."""
    npz = holds[1]
    skin = LegSkin(npz['skin_faces'], npz['skin_verts'][0])
    assert len(skin.ends) == 4 and len(np.unique(skin.piece_of)) == 3
    height, label = npz['bone_verts'][0][:, 1], np.asarray(npz['bone_label'])
    points = skin_cover.judged_bone_points(npz, skin)
    ends = sorted(npz['skin_verts_no_sta'][0][end, 1].mean() for end in skin.ends)  # ankle, knee twice, hip
    assert set(label[points]) == set(bone_indices('right'))
    inside = (height > ends[0] + skin_cover.END_MARGIN_M) & (height < ends[-1] - skin_cover.END_MARGIN_M)
    np.testing.assert_array_equal(points, np.flatnonzero(inside))


def test_only_the_skin_moves_and_the_rest_pose_has_the_thickness(holds):
    config, npz = holds
    cover = BodyCover(config.skin_cover, npz)
    repaired = cover.at_rest(npz)
    changed = {k for k in npz if repaired[k] is not npz[k]}
    assert changed == {'skin_verts', 'skin_verts_no_sta'}
    np.testing.assert_allclose(repaired['skin_verts'][0], npz['skin_verts_no_sta'][0] + cover.rest_lift, atol=1e-12)
    assert cover.rest_lift.any()
    assert skin_cover.tissue_over_bone(repaired)[:, 0].min() >= COVER['rest_mm'] / 1000 - 2 * skin_cover.TOLERANCE_M


def test_a_slide_follows_the_surface_and_is_limited(holds):
    config, npz = holds
    cover = BodyCover(config.skin_cover, npz)
    skin = np.asarray(npz['skin_verts_no_sta'], dtype=float)
    slide = np.random.default_rng(1).normal(scale=0.02, size=skin.shape)
    slide[0] = 0.0
    moved = cover.along_surface(npz, slide)
    normals = outward_vertex_normals(skin, npz['skin_faces'])
    assert np.abs(np.sum(moved * normals, axis=-1)).max() < 1e-12
    assert np.linalg.norm(moved, axis=-1).max() <= COVER['thigh_slide_mm'] / 1000 + 1e-12
    assert not moved[0].any()
    small = cover.along_surface(npz, 1e-6 * moved)  # far below the limit: unchanged
    np.testing.assert_allclose(small, 1e-6 * moved, rtol=1e-6, atol=1e-15)


def test_last_push_acts_only_where_too_little_is_left(holds):
    config, npz = holds
    cover = BodyCover(config.skin_cover, npz)
    repaired = cover.at_rest(npz)
    slide = np.zeros_like(repaired['skin_verts'])
    slide[2] = [0.02, 0.0, 0.0]  # the skin 20 mm sideways in one frame: 3 mm left over the bone
    before = {**repaired, 'skin_verts': repaired['skin_verts'] + slide}
    assert skin_cover.tissue_over_bone(before)[:, 2].min() < 0.004
    pushed = cover.last_push(repaired, slide)
    assert {p for p in range(len(slide)) if not np.array_equal(pushed[p], slide[p])} == {2}
    after = {**repaired, 'skin_verts': repaired['skin_verts'] + pushed}
    assert skin_cover.tissue_over_bone(after)[:, 2].min() > 0.0095


def test_every_bone_point_keeps_the_minimum_after_the_last_push(holds):
    """Every point, not a sample of them: a thin spot is often only one bone point wide."""
    config, npz = holds
    cover = BodyCover(config.skin_cover, npz)
    repaired = cover.at_rest(npz)
    slide = np.zeros_like(repaired['skin_verts'])
    slide[1:4] = np.array([[-0.02, 0.0, 0.0], [0.0, 0.0, -0.025], [0.0, 0.0, 0.02]])[:, None]
    after = {**repaired, 'skin_verts': repaired['skin_verts'] + cover.last_push(repaired, slide)}
    assert skin_cover.tissue_over_bone(after).min() > (COVER['min_mm'] - 0.1) / 1000


def test_bone_left_outside_stops_the_generation(holds, monkeypatch):
    config, npz = holds
    cover = BodyCover(config.skin_cover, npz)
    repaired = cover.at_rest(npz)
    push = np.zeros_like(repaired['skin_verts'])
    push[2] = [0.2, 0.0, 0.0]  # the whole skin beside the leg in one frame
    monkeypatch.setattr(skin_cover, 'FRAME_ROUNDS', 0)
    with pytest.raises(SkinCoverError, match='frame 2: a bone point'):
        cover.last_push(repaired, push)


def test_settings_are_checked_and_absent_ones_leave_the_records_alone():
    plain, repaired = config_from_dict(TINY), config_from_dict({**TINY, skin_cover.SKIN_COVER: COVER})
    assert skin_cover.SKIN_COVER not in plain.to_dict()
    assert repaired.to_dict()[skin_cover.SKIN_COVER] == COVER and repaired.config_hash != plain.config_hash
    assert skin_cover.SKIN_COVER_LABEL in repaired.shard_label(repaired.mixes[0])
    assert skin_cover.SKIN_COVER_LABEL not in plain.shard_label(plain.mixes[0])
    with pytest.raises(ValueError, match='min_mm'):
        SkinCover(rest_mm=2, min_mm=3)
    with pytest.raises(ValueError, match='slide limits'):
        SkinCover(shank_slide_mm=0)
    with pytest.raises(ValueError, match='skin_source'):
        config_from_dict({**TINY, skin_cover.SKIN_COVER: COVER, 'skin_source': 'bone_fixed'})


@pytest.mark.slow
def test_repaired_dataset_keeps_the_truth_and_the_tattoo_spots(tmp_path):
    shards = {}
    for name, extra in (('plain', {}), ('repaired', {skin_cover.SKIN_COVER: COVER})):
        config = config_from_dict({**TINY, 'name': name, **extra})
        folder = gen.generate(config, tmp_path / name, workers=1)
        shards[name] = body_view.motion_shard(folder, dataset.read_manifest(folder).shards, 'standin_000', 'knee_bend')
        assert (
            len(list(body_view.body_views(config, folder, 'standin_000'))) == 1
        )  # it checks the mesh against the shard
    plain, repaired = shards['plain'], shards['repaired']
    trials = [dataset.trial_from_shard(s) for s in (plain, repaired)]
    assert trials[0].extras['tattoo_vertices'] == trials[1].extras['tattoo_vertices']
    np.testing.assert_array_equal(plain['B_F'], repaired['B_F'])
    np.testing.assert_array_equal(plain['B_T'], repaired['B_T'])
    assert not np.allclose(plain['true_points'], repaired['true_points'])
