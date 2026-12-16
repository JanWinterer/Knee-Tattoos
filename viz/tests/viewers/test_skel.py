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
    assert 'window.KT_DATA={' in text and '<script src=' not in text
    web = run_dir / 'web'
    assert json.loads((web / 'data.json').read_text()) == gp.skel_payload(skel_inputs)
    index = (web / 'index.html').read_text()
    assert "fetch('data.json')" in index and '<script src="vendor/three/three.min.js"></script>' in index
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
