import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from calibrated_kabsch.core.rigid_transforms import apply_T, inv_T, make_T, rot_error_deg
from wand_calibration.frames import KNEE_AXES, check_sides, fit_bone, knee_axes, onto_surface, scans_from_touches
from wand_calibration.procedure import Checks, ProcedureError
from wand_calibration.recording import HoldRecord, Scan, Touch
from wand_calibration.surface import nearest

# a right leg standing straight, metres: X to the subject's right, Y anterior, Z up
FEMUR = dict(zip(KNEE_AXES, [(-0.04, 0, 0), (0.04, 0, 0), (0, 0.03, 0.005), (0, 0.03, 0.065)], strict=True))
TIBIA = {
    'tibial tubercle': (0, 0.02, -0.07),
    'medial metaphysis': (-0.02, 0, -0.06),
    'lateral plateau edge': (0.04, 0, -0.03),
}
MOVE = make_T(Rotation.from_rotvec([0.7, -0.2, 0.3]).as_matrix(), [0.1, 0.2, -0.3])


def hold(points: dict, T=None, name='hold', swap=(), bone='FEMUR') -> HoldRecord:
    names = {**{n: n for n in points}, **dict([swap, swap[::-1]] if swap else [])}
    T = np.eye(4) if T is None else T
    return HoldRecord(name, [Touch(bone, names[n], apply_T(T, np.array(p, dtype=float))) for n, p in points.items()])


def scan_of(points: dict, surface=None) -> Scan:
    return Scan({n: np.array(p, dtype=float) for n, p in points.items()}, surface)


def egg(n: int = 24) -> np.ndarray:
    """(F, 3, 3) a closed surface without symmetry, about as large as the knee end of a femur."""
    a, b = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, 2 * n), indexing='ij')
    r = 1 + 0.15 * np.cos(3 * b) * np.sin(a) + 0.2 * np.cos(a)
    p = np.stack([0.04 * r * np.sin(a) * np.cos(b), 0.03 * r * np.sin(a) * np.sin(b), 0.035 * r * np.cos(a)], axis=-1)
    q = np.stack([p[:-1, :-1], p[1:, :-1], p[1:, 1:], p[:-1, 1:]], axis=2).reshape(-1, 4, 3)
    tri = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    return tri[np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) > 1e-9]


def test_the_scan_lands_on_the_touches_in_any_order():
    now = hold(FEMUR, MOVE)
    now.touches.reverse()
    fit = fit_bone('FEMUR', scan_of(FEMUR), now, Checks())
    np.testing.assert_allclose(fit.T, MOVE, atol=1e-12)
    assert fit.rms_mm < 1e-9 and len(fit.points) == 4


def test_exact_touches_stay_exact_on_a_surface():
    surface = egg()
    marks = {f'p{i}': c for i, c in enumerate(surface.mean(axis=1)[::97])}
    np.testing.assert_allclose(
        fit_bone('FEMUR', scan_of(marks, surface), hold(marks, MOVE), Checks()).T, MOVE, atol=1e-12
    )


@pytest.mark.slow
@pytest.mark.parametrize('n', [5, 12, 30])
def test_the_surface_makes_up_for_a_hand_that_slips(n):
    """Touches that slip along the bone: with the surface the bone is found better, and much better with more points."""
    surface, rng = egg(), np.random.default_rng(n)
    places = surface.mean(axis=1)[rng.permutation(len(surface))[:n]]
    marks, errors = {f'p{i}': c for i, c in enumerate(places)}, {'marks': [], 'surface': []}
    for _ in range(40):
        slipped, _ = nearest(places + rng.normal(0, 0.002, places.shape), surface)
        now = HoldRecord('hold', [Touch('FEMUR', m, apply_T(MOVE, q)) for m, q in zip(marks, slipped, strict=True)])
        for name, scan in (('marks', scan_of(marks)), ('surface', scan_of(marks, surface))):
            errors[name].append(rot_error_deg(fit_bone('FEMUR', scan, now, Checks()).T[:3, :3], MOVE[:3, :3]))
    marks_only, both = (np.sqrt(np.mean(np.square(errors[k]))) for k in ('marks', 'surface'))
    assert both < marks_only * (0.95 if n == 5 else 0.6)


def test_the_result_is_a_least_squares_optimum():
    surface, rng = egg(), np.random.default_rng(0)
    places = surface.mean(axis=1)[::150]
    touched, _ = nearest(places + rng.normal(0, 0.002, places.shape), surface)
    T = onto_surface(np.eye(4), places, touched, surface)
    np.testing.assert_allclose(onto_surface(T, places, touched, surface), T, atol=1e-9)


def test_points_that_are_only_at_some_holds():
    """Each hold is laid onto the scan by itself, so it can use other points than the first one."""
    scan = scan_of({**FEMUR, 'femoral knee centre': (0, 0.01, -0.02)})
    now = hold({n: scan.points[n] for n in ('femoral knee centre', *KNEE_AXES[1:])}, MOVE)
    fit = fit_bone('FEMUR', scan, now, Checks())
    assert 'medial epicondyle' not in fit.points and 'femoral knee centre' in fit.points
    np.testing.assert_allclose(fit.T, MOVE, atol=1e-12)


def test_a_point_touched_twice_counts_with_its_mean():
    twice = hold(FEMUR)
    twice.touches += [Touch('FEMUR', 'anterior cortex', np.array([0.002, 0.03, 0.065]))]
    np.testing.assert_allclose(twice.points('FEMUR')['anterior cortex'], [0.001, 0.03, 0.065])


def test_a_measured_bone_pose_can_replace_the_points():
    now = HoldRecord('b', bones={'FEMUR': MOVE})
    np.testing.assert_array_equal(fit_bone('FEMUR', None, now, Checks()).T, MOVE)


def test_bad_touches_are_refused():
    scan = scan_of(FEMUR)
    with pytest.raises(ProcedureError, match='Two may be swapped'):
        fit_bone('FEMUR', scan, hold(FEMUR, MOVE, swap=('trochlear groove', 'medial epicondyle')), Checks())
    with pytest.raises(ProcedureError, match='at least 3 are needed'):
        fit_bone('FEMUR', scan, hold(dict(list(FEMUR.items())[:2]), MOVE), Checks())
    with pytest.raises(ProcedureError, match='not marked: kneecap'):
        fit_bone('FEMUR', scan, hold({'kneecap': (0, 0.05, 0)}, MOVE), Checks())
    with pytest.raises(ProcedureError, match='no scan of this bone'):
        fit_bone('FEMUR', None, hold(FEMUR), Checks())
    line = {n: (0.01 * i, 0.02 * i, 0) for i, n in enumerate(('a', 'b', 'c', 'd'))}
    with pytest.raises(ProcedureError, match='lie on one line'):
        fit_bone('FEMUR', scan_of(line), hold(line, MOVE), Checks())


def test_axes_from_the_knee_alone():
    points = {n: np.array(p, dtype=float) for n, p in FEMUR.items()}
    np.testing.assert_allclose(knee_axes(points, 'right'), np.eye(4), atol=1e-12)
    np.testing.assert_allclose(knee_axes({n: apply_T(MOVE, p) for n, p in points.items()}, 'right'), MOVE, atol=1e-12)
    mirrored = {n: p * [-1, 1, 1] for n, p in points.items()}
    np.testing.assert_allclose(knee_axes(mirrored, 'left'), np.eye(4), atol=1e-12)
    del points['trochlear groove']
    with pytest.raises(ProcedureError, match='needs trochlear groove on the femur'):
        knee_axes(points, 'right')


def test_without_a_scan_the_first_touches_stand_for_the_bones():
    first = hold(FEMUR, MOVE)
    first.touches += hold(TIBIA, MOVE, bone='TIBIA').touches
    scans = scans_from_touches(first, 'right')
    for bone, points in (('FEMUR', FEMUR), ('TIBIA', TIBIA)):
        np.testing.assert_allclose(fit_bone(bone, scans[bone], first, Checks()).T, MOVE, atol=1e-12)  # both read 0 here
        for name, p in points.items():
            np.testing.assert_allclose(scans[bone].points[name], p, atol=1e-12)


def test_inner_and_outer_side_swapped_on_one_bone():
    turned = MOVE @ make_T(Rotation.from_euler('z', 180, degrees=True).as_matrix())
    check_sides({'FEMUR': MOVE, 'TIBIA': MOVE})
    with pytest.raises(ProcedureError, match='swapped'):
        check_sides({'FEMUR': MOVE, 'TIBIA': turned})
    assert np.allclose(inv_T(MOVE) @ MOVE, np.eye(4))
