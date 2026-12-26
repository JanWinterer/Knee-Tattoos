"""What the page gets, and the page itself."""

import base64
import json
import re
from dataclasses import replace

import numpy as np
import pytest

from calibrated_kabsch.core.segments import SEGMENTS
from wand_calibration import landmarks, pages
from wand_calibration.payload import landmark_list, payload_of
from wand_calibration.procedure import load
from wand_calibration.run import DOF, run
from wand_calibration.sources import files


def decoded(a: dict, kind: str = '<f4') -> np.ndarray:
    return np.frombuffer(base64.b64decode(a['data']), dtype=kind).reshape(a['shape'])


@pytest.fixture(scope='module')
def result():
    from conftest import standin_procedure

    return run(standin_procedure(holds=[0, 40, 85], wand={'miss_mm': 1}))


@pytest.fixture(scope='module')
def payload(result):
    return payload_of(result)


def test_is_plain_json_with_its_labels(payload):
    assert json.loads(json.dumps(payload)) == payload
    assert payload['labels'][:2] == ['SYNTHETIC', 'skin movement ASSUMED']
    assert 'ASSUMED' in payload['label'] and 'six calibration holds' not in payload['label']


def test_picture_and_values_belong_together(result, payload):
    scene, tracking = payload['scene'], payload['tracking']
    poses, dots = decoded(scene['poses']), decoded(scene['tattoos'])
    P, first = poses.shape[1], scene['firstTracked']
    assert poses.shape == (2, P, 12) and dots.shape == (P, len(scene['segments']), 3)
    assert decoded(scene['skin']).shape[0] == P == first + len(tracking['times'])
    assert decoded(scene['skinFaces'], '<u4').max() < decoded(scene['skin']).shape[1]
    # with a truth the calibrated bones are drawn where the true ones are, up to the error shown
    calibrated = decoded(tracking['poses']['calibrated'])
    assert calibrated.shape == (2, P - first, 12)
    place = [3, 7, 11]  # of a 3x4 pose written row by row
    assert np.nanmax(np.abs((calibrated - poses[:, first:])[..., place])) < 0.01
    for m in ('tattoos', 'calibrated'):
        for d in DOF:
            error = np.array(tracking['errors'][m][d], dtype=float)
            assert np.sqrt(np.nanmean(error**2)) == pytest.approx(payload['rmse'][m][d], abs=2e-4)


def test_points_and_touches_sit_on_the_drawn_bone(payload):
    """at_mm is the place of a point in the frame its bone is drawn in, and the page is told where each could be reached."""
    poses = decoded(payload['scene']['poses'])
    at = {(p['bone'], p['point']): np.array(p['at_mm']) / 1000 for p in payload['points']}
    assert len(at) == len(payload['points']) == 8
    for k, touches in enumerate(payload['touches']):
        frame = payload['scene']['holdFrames'][k][0]
        for t in touches:
            M = poses[SEGMENTS.index(t['bone']), frame].reshape(3, 4)
            np.testing.assert_allclose(M[:, :3] @ at[t['bone'], t['point']] + M[:, 3], t['tip'], atol=1e-4)
            assert np.linalg.norm(t['direction']) == pytest.approx(1, abs=1e-5)
        assert {(t['bone'], t['point']) for t in touches} == {
            (p['bone'], p['point']) for p in payload['points'] if k in p['holds']
        }


def test_points_out_of_reach_are_named_for_the_page():
    from conftest import standin_procedure

    more = ['medial epicondyle', 'lateral epicondyle', 'trochlear groove', 'femoral knee centre']
    points = payload_of(run(standin_procedure(points={'femur': more})))['points']
    holds = {p['point']: p['holds'] for p in points if p['bone'] == 'FEMUR'}
    assert holds['medial epicondyle'] == [0, 1, 2] and holds['femoral knee centre'] == [2]  # knee 0, 30 and 90


def test_the_page_offers_the_landmarks():
    listed = landmark_list()
    assert listed.keys() == {'femur', 'tibia'}
    for bone, marks in listed.items():
        assert [m['name'] for m in marks if m['usual']] == landmarks.names(bone.upper())[: landmarks.N_DEFAULT]
        assert all(m['use'] and isinstance(m['joint'], bool) for m in marks)


def test_correction_curve_goes_through_the_holds(payload):
    c = payload['correction']
    assert c['angles'] == ['knee'] and len(c['holds']) == 3
    for hold in c['holds']:
        for s in SEGMENTS:
            assert np.interp(hold['x'], c['grid'], c['lines'][0][s]['mm']) == pytest.approx(hold[s]['mm'], abs=0.3)


def test_a_leg_from_files_shows_its_scan_or_sticks(result, tmp_path):
    scanned = load(files.write(result.procedure, result.recording, tmp_path))
    bare = replace(scanned, source={k: v for k, v in scanned.source.items() if k != 'scan_surface'})
    drawn = lambda p, s: decoded(payload_of(run(p))['scene']['bones'][s]['verts']).shape[0]  # noqa: E731
    assert drawn(scanned, 'FEMUR') > drawn(bare, 'FEMUR') > 10
    from_files = payload_of(run(scanned))
    assert from_files['scene']['skin'] is None and not from_files['simulated']
    assert from_files['labels'] == [result.recording.label]
    for s in SEGMENTS:
        bone = from_files['scene']['bones'][s]
        assert decoded(bone['faces'], '<u4').max() < decoded(bone['verts']).shape[0]
    for ours, theirs in zip(from_files['holds'], payload_of(result)['holds'], strict=True):
        assert ours['name'] == theirs['name']
        assert ours['error_deg'] == pytest.approx(theirs['error_deg'], abs=0.01)


def test_the_page_is_one_file_without_a_network(payload, tmp_path):
    text = pages.write(tmp_path / 'run.html', {**payload, 'name': '</script><b>'}).read_text()
    assert not re.search(r'<script src=|<link rel="stylesheet"|(src|href)="https?:', text)
    assert pages.DATA_MARK not in text and '</script><b>' not in text
    assert len(text) < 10_000_000


def test_the_shell_names_the_results_page():
    assert 'window.RESULTS="/results/demo_skel.html"' in pages.shell('/results/demo_skel.html')
    assert 'window.RESULTS=null' in pages.shell(None)
