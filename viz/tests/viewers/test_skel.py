"""Skel viewer (knee_viz/viewers/skel.py) and knee_viz report on a rendered trial, here a stand-in knee bend with
the Blender render and the tracking faked (golden_inputs.fake_rendered_folder). Synthetic, TRACKING-ONLY."""

import json

import golden_payloads as gp

from knee_viz.report import write_report
from knee_viz.viewers import skel


def test_viewer_and_web_folder_are_written(skel_inputs, tmp_path):
    run_dir = skel_inputs.run_dir
    page = skel.write_viewer(run_dir)
    assert page == run_dir / 'viewer.html'
    text = page.read_text()
    assert 'window.DATA={' in text and '<script src=' not in text
    web = run_dir / 'web'
    assert json.loads((web / 'data.json').read_text()) == gp.skel_payload(skel_inputs)
    index = (web / 'index.html').read_text()
    assert 'window.DATA={' not in index and '<script src="vendor/three/three.min.js"></script>' in index
    assert "fetch('data.json')" in (web / 'shared' / 'leg.js').read_text()
    assert (web / 'vendor' / 'three' / 'three.min.js').stat().st_size > 500_000


def test_tracked_points_are_none_where_not_seen(skel_inputs):
    payload = gp.skel_payload(skel_inputs)
    markers = skel_inputs.trial.markers
    for p, row in enumerate(payload['tracked']):
        for marker_id, point in zip(payload['tattoos']['ids'], row, strict=True):
            assert (point is None) == (marker_id not in markers.get(p, {}))
    assert any(point is None for row in payload['tracked'] for point in row)


def test_report_of_a_rendered_run_writes_the_figures_and_the_viewer(skel_inputs):
    run_dir = skel_inputs.run_dir
    written = write_report(run_dir)
    names = [path.name for path in written]
    assert names == ['dof.png', 'errors.png', 'detection.png', 'frames.png', 'viewer.html']
    assert all(path.exists() for path in written) and (run_dir / 'detections.csv').exists()


def test_report_of_a_layout_run_writes_the_viewer_without_camera_images(layout_inputs):
    """A layout trial (scene.npz, no render): figures and the viewer, no detection figures."""
    written = write_report(layout_inputs.run_dir)
    assert [path.name for path in written] == ['dof.png', 'errors.png', 'viewer.html']
    assert not (layout_inputs.run_dir / 'detections.csv').exists()


def test_layout_payload_has_no_images_and_no_tracking_error(layout_inputs):
    payload = skel.build_payload(layout_inputs.run_dir)
    trial = layout_inputs.trial
    n, k = len(trial.truth.knee_deg), len(payload['tattoos']['ids'])
    assert payload['images'] is None
    assert payload['fps'] == trial.fps == 10.0  # the motion's rate, not the render spec's 15 fps
    stats = payload['stats']
    assert stats['marker_err_mm'] < 1e-5  # true centres; saved with 9 decimals (m)
    assert stats['detected'] == stats['slots'] == n * k
    assert stats['max_deg'] == 90.0
    assert 'No Blender render' in payload['lede']
    scene_line, chain, skin = payload['footer']
    assert 'motion "knee_bend"' in scene_line
    assert chain.startswith('Chain: SKEL npz → tattoo sites') and 'tracking error is 0' in chain
    assert 'all six DOF' in skin and 'make_trial.py skel6dof' in skin


def test_caption_names_the_body_when_the_npz_has_a_body_id(layout_inputs, monkeypatch):
    """A named population body (export with --body-id) is named in the lede and footer; without body_id
    (the average body, the stand-in goldens) nothing changes."""
    plain = skel.build_payload(layout_inputs.run_dir)
    assert ' body ' not in plain['lede']
    load = skel.io.load_npz
    monkeypatch.setattr(skel.io, 'load_npz', lambda path: {**load(path), 'body_id': 'skel_007'})
    named = skel.build_payload(layout_inputs.run_dir)
    assert 'stand-in mesh (not SKEL) body skel_007 leg' in named['lede']
    assert 'body skel_007' in named['footer'][0]
