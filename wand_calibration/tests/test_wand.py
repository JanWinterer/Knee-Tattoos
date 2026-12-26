import numpy as np
import pytest

from calibrated_kabsch.core.rigid_transforms import make_T
from wand_calibration import landmarks, points
from wand_calibration.procedure import ProcedureError, Wand
from wand_calibration.wand import Reach, tilted, touch


def box(low, high):
    """(verts, faces) of a box, faces outward."""
    corners = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return corners, np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])


FEMUR = points.Bone.from_mesh('FEMUR', *box((-0.04, -0.02, -0.02), (0.04, 0.03, 0.4)), 'right')
TIBIA = points.Bone.from_mesh('TIBIA', *box((-0.03, -0.03, -0.4), (0.03, 0.02, -0.025)), 'right')
BONES = {'FEMUR': FEMUR, 'TIBIA': TIBIA}
STILL = {'FEMUR': np.eye(4), 'TIBIA': np.eye(4)}
FRONT = points.BonePoint(
    'front', np.array([0.01, 0.03, 0.03]), np.array([0.0, 1.0, 0.0])
)  # on the flat front of the femur


def test_normals_point_outward():
    assert np.all(np.einsum('ij,ij->i', FEMUR.normals, FEMUR.verts - FEMUR.verts.mean(axis=0)) > 0)
    turned = points.Bone.from_mesh('FEMUR', FEMUR.verts, FEMUR.faces[:, ::-1], 'right')
    np.testing.assert_allclose(turned.normals, FEMUR.normals)


def test_points_by_number_name_and_place():
    assert [p.name for p in points.choose(FEMUR)] == landmarks.names('FEMUR')[: landmarks.N_DEFAULT]
    assert len(points.choose(FEMUR, 3)) == 3
    many = points.choose(points.Bone.from_mesh('FEMUR', *grid(FEMUR), 'right'), 6)
    assert [p.name for p in many[-2:]] == ['surface point 1', 'surface point 2']
    fine = points.Bone.from_mesh('TIBIA', *grid(TIBIA), 'right')
    own = points.choose(fine, ['tibial tubercle', "Gerdy's tubercle", {'name': 'mine', 'at_mm': [0, 25, -70]}, 1])
    np.testing.assert_allclose(own[2].xyz, [0, 0.02, -0.07], atol=1e-12)  # moved onto the front face
    assert own[2].normal[1] > 0.5 and own[3].name == 'surface point 1'
    with pytest.raises(ProcedureError, match='known: medial epicondyle'):
        points.choose(FEMUR, ['a', 'b', 'c'])
    with pytest.raises(ProcedureError, match='its own name'):
        points.choose(FEMUR, ['medial epicondyle'] * 3)
    with pytest.raises(ProcedureError, match='too coarse for 30 further points'):
        points.choose(FEMUR, 34)
    with pytest.raises(ProcedureError, match='2 points, expected 3 to 40'):
        points.choose(FEMUR, ['medial epicondyle', 1])


@pytest.mark.parametrize('bone, z', [(FEMUR, 200), (FEMUR, 390), (TIBIA, -200), (TIBIA, -390)])
def test_nothing_outside_the_opened_knee(bone, z):
    """The hip end of the femur and the ankle end of the tibia stay covered."""
    with pytest.raises(ProcedureError, match='from the knee centre .* An opened knee shows'):
        points.choose(bone, [{'name': 'far', 'at_mm': [0, 30, z]}, *landmarks.names(bone.name)[:3]])
    low, high = points.EXPOSED_M[bone.name]
    fine = points.Bone.from_mesh(bone.name, *grid(bone), 'right')
    assert all(low <= p.xyz[2] <= high for p in points.choose(fine, 40))


def grid(bone: points.Bone, n: int = 60):
    """The front of a box bone as a fine sheet, closed at the back by the box itself."""
    low, high = bone.verts.min(axis=0), bone.verts.max(axis=0)
    x, z = np.meshgrid(np.linspace(low[0], high[0], 12), np.linspace(low[2], high[2], n), indexing='ij')
    sheet = np.stack([x, np.full_like(x, high[1]), z], axis=-1).reshape(-1, 3)
    i = np.arange(11 * (n - 1)).reshape(11, n - 1) + np.arange(11)[:, None]
    quads = np.stack([i, i + 1, i + n + 1, i + n], axis=-1).reshape(-1, 4)
    faces = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    return np.concatenate([bone.verts, sheet]), np.concatenate([bone.faces, faces + len(bone.verts)])


def test_tilt_is_the_angle_to_the_surface():
    normal = np.array([0.6, 0.8, 0.0])
    for turn in (0, 90, 200):
        way = tilted(normal, 35, turn)
        assert np.degrees(np.arccos(way @ normal)) == pytest.approx(35)
    assert tilted(normal, 35, 0)[2] > 0  # 0: up the bone


def test_the_default_direction_is_clear_of_bone():
    T = make_T(translation=[0, 0.08, 0.02])  # the tibia in front of the femur's knee end, with a gap
    reach = Reach(BONES, {'FEMUR': np.eye(4), 'TIBIA': T})
    point = points.BonePoint('front', np.array([0.0, 0.03, -0.01]), np.array([0.0, 1.0, 0.0]))
    assert reach.blocked(point.xyz, point.normal)
    way = reach.free_direction('FEMUR', point)
    assert way is not None and not reach.blocked(point.xyz, way)


def test_the_rod_needs_room_not_only_the_needle():
    wall = points.Bone.from_mesh('TIBIA', *box((-0.05, 0.05, -0.05), (0.008, 0.3, 0.05)), 'right')
    reach = Reach({'FEMUR': FEMUR, 'TIBIA': wall}, STILL)
    ahead = np.array([0.0, 1.0, 0.0])
    assert not reach.blocked(np.array([0.012, 0.03, 0.0]), ahead)  # 4 mm beside the wall
    assert reach.blocked(np.array([0.0095, 0.03, 0.0]), ahead)  # the needle passes, the 6 mm rod does not


def test_out_of_reach():
    """Joint surfaces open with the bend of the knee; nothing goes in from behind."""
    apart = {'FEMUR': np.eye(4), 'TIBIA': make_T(translation=[0, 0, -0.4])}
    under = points.BonePoint('condyle', np.array([0.0, 0.028, -0.02]), np.array([0.0, 0.0, -1.0]), joint=True)
    assert Reach(BONES, apart, knee_deg=20).free_direction('FEMUR', under) is None
    assert Reach(BONES, apart, knee_deg=90).free_direction('FEMUR', under) is not None
    behind = points.BonePoint('back', np.array([0.0, -0.02, 0.03]), np.array([0.0, -1.0, 0.0]))
    assert Reach(BONES, apart).free_direction('FEMUR', behind) is None
    assert touch(Wand(), 'FEMUR', behind, Reach(BONES, apart), np.random.default_rng(0)) is None


@pytest.mark.parametrize('wand', [Wand(), Wand(tilt_deg=60, turn_deg=120), Wand(hand_deg=30, seed=4)])
def test_an_exact_wand_reports_the_point_at_any_angle(wand):
    c = touch(wand, 'FEMUR', FRONT, Reach(BONES, STILL), np.random.default_rng(0))
    np.testing.assert_array_equal(c.measured, FRONT.xyz)
    assert np.linalg.norm(c.direction) == pytest.approx(1)


def test_errors_do_what_they_say():
    reach = Reach(BONES, STILL)
    c = touch(Wand(tip_mm=3), 'FEMUR', FRONT, reach, np.random.default_rng(0))
    np.testing.assert_allclose(c.measured - c.tip, 0.003 * c.direction, atol=1e-15)
    off = np.array(
        [touch(Wand(miss_mm=2), 'FEMUR', FRONT, reach, np.random.default_rng(i)).measured for i in range(300)]
    )
    off = 1000 * (off - FRONT.xyz)
    np.testing.assert_allclose(off[:, 1], 0, atol=1e-9)  # the tip still rests on the bone
    assert np.std(off[:, [0, 2]], axis=0) == pytest.approx([2, 2], rel=0.15)


def test_one_point_can_have_its_own_angle():
    wand = Wand(tilt_deg=10, hand_deg=0, per_point={'femur/lateral epicondyle': {'tilt_deg': 50}})
    assert wand.angles_of('FEMUR', 'lateral epicondyle') == (50, 0)
    assert wand.angles_of('FEMUR', 'medial epicondyle') == (10, 0)
