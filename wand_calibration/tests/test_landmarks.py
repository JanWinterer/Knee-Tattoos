"""The anatomical landmarks: in the right place on the bones of many bodies, near the joint, and reachable as said."""

import pytest

from calibrated_kabsch import paths
from calibrated_kabsch.core.segments import SEGMENTS
from wand_calibration import landmarks, points
from wand_calibration.procedure import procedure_from_dict
from wand_calibration.sources import record

needs_skel = pytest.mark.skipif(not (paths.REPO / 'models' / 'skel').is_dir(), reason='needs the SKEL models')
CASES = [(s, x) for s in SEGMENTS for x in landmarks.LANDMARKS[s]]


def picture_of(body: str, holds):
    everything = {s.lower(): landmarks.names(s) for s in SEGMENTS}
    p = procedure_from_dict(
        {'source': {'body': body}, 'holds': holds, 'points': everything, 'tracking': {'poses': [{}]}}
    )
    return record(p)


def mm(bone, name):
    return 1000 * points.landmark(bone, name).xyz


def test_every_landmark_says_what_it_is_for():
    for s in SEGMENTS:
        names = landmarks.names(s)
        assert len(set(names)) == len(names) >= 7
        assert not any(x.joint for x in landmarks.LANDMARKS[s][: landmarks.N_DEFAULT])  # open at every knee angle
    for _, x in CASES:
        assert x.use.endswith('.') and len(x.use) < 125
        assert not {'hip centre', 'ankle'} & {x.name}


def test_a_coarse_mesh_has_every_landmark_at_a_place_of_its_own():
    bones = picture_of('standin_000', [0]).picture.bones
    for s in SEGMENTS:
        usual = [points.landmark(bones[s], n).xyz for n in landmarks.names(s)[: landmarks.N_DEFAULT]]
        assert len({tuple(p) for p in usual}) == landmarks.N_DEFAULT
        far = [n for n in landmarks.names(s) if abs(points.landmark(bones[s], n).xyz[2]) > 0.09]
        assert not far, 'a landmark away from the knee'


@needs_skel
@pytest.mark.slow
@pytest.mark.parametrize('body', ['skel_000', 'skel_003', 'skel_012', 'skel_031'])
def test_where_the_landmarks_lie(body):
    """What an anatomy book says about each, on a right leg: X to the outer side, Y to the front, Z up."""
    recording = picture_of(body, [0, {'knee': 60}, {'knee': 90}])
    femur, tibia = (recording.picture.bones[s] for s in SEGMENTS)
    f, t = ({n: mm(b, n) for n in landmarks.names(s)} for s, b in (('FEMUR', femur), ('TIBIA', tibia)))
    for bone, places in ((femur, f), (tibia, t)):  # the knee end only
        low, high = points.EXPOSED_M[bone.name]
        assert all(1000 * low <= p[2] <= 1000 * high and abs(p[2]) < 90 for p in places.values())
    assert f['medial epicondyle'][0] < -30 and f['lateral epicondyle'][0] > 30
    assert abs(f['medial epicondyle'][2] - f['lateral epicondyle'][2]) < 12
    assert abs(f['trochlear groove'][0]) < 8 and f['trochlear groove'][1] > 20
    assert abs(f['femoral knee centre'][0]) < 8 and f['femoral knee centre'][2] < -12
    assert f['femoral knee centre'][1] < f['trochlear groove'][1] - 8  # the notch is behind the groove
    assert f['medial distal condyle'][2] < f['femoral knee centre'][2]  # the condyles reach lower than the notch
    assert 45 < f['anterior cortex'][2] < 75
    assert t["Gerdy's tubercle"][0] > 15 and t["Gerdy's tubercle"][2] > t['tibial tubercle'][2] + 15
    assert abs(t['tibial tubercle'][0]) < 15 and t['tibial tubercle'][1] == max(p[1] for p in t.values())
    assert t['medial plateau edge'][0] < -25 and t['lateral plateau edge'][0] > 25
    assert abs(t['medial plateau edge'][2] - t['lateral plateau edge'][2]) < 20
    assert 20 < t['tibial knee centre'][2] - t['medial metaphysis'][2] < 50 and t['medial metaphysis'][0] < -8
    assert abs(t['tibial knee centre'][0]) < 8 and t['medial plateau'][0] < -12
    for s, bone in ((x, recording.picture.bones[x]) for x in SEGMENTS):
        for x in landmarks.LANDMARKS[s]:
            assert bone.in_joint(points.landmark(bone, x.name).normal) == x.joint, x.name
    # reached: all of them with the knee bent, the ones on the joint surfaces only then
    straight, _, bent = (set(h.points('FEMUR')) | set(h.points('TIBIA')) for h in recording.holds)
    assert bent == {x.name for _, x in CASES}
    assert straight == {x.name for _, x in CASES if not x.joint}
