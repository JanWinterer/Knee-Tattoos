"""Demo viewer (knee_viz/viewers/demo.py): the run folder's numbers on the simulated scene, and the real-camera
summary of a rigid-scene run. Synthetic scene, toy skin drift."""

import golden_payloads as gp
import pandas as pd

from calibrated_kabsch.core import knee_angles
from knee_viz.viewers import demo


def test_estimated_bones_are_none_where_the_frame_failed(demo_inputs):
    payload = gp.demo_payload(demo_inputs)
    status = demo_inputs.result.estimates['status'].tolist()
    assert [b is None for b in payload['BF_est']] == [s != 'OK' for s in status]
    assert payload['seg'] == [demo_inputs.trial.segment_map[i][0] for i in payload['ids']]


def test_viewer_files(demo_inputs, tmp_path):
    payload = gp.demo_payload(demo_inputs)
    page = demo.write_viewer(payload, tmp_path)
    assert 'window.KT_DATA={' in page.read_text()
    assert (tmp_path / 'web' / 'data.json').exists() and (
        tmp_path / 'web' / 'vendor' / 'three' / 'OrbitControls.js'
    ).exists()


def test_load_real_reads_the_rigid_scene_summary(tmp_path):
    assert demo.load_real(tmp_path) is None
    rows = {dof: {('total', 'median'): 0.1, ('total', 'p95'): 0.3} for dof in knee_angles.DOF}
    pd.DataFrame.from_dict(rows, orient='index').to_csv(tmp_path / 'summary.csv')
    pd.DataFrame({'status': ['OK', 'OK', 'TOO_FEW']}).to_csv(tmp_path / 'estimates.csv', index=False)
    pd.DataFrame({'id_a': [1, 1], 'id_b': [2, 3], 'sd_mm': [0.2, 0.4]}).to_csv(
        tmp_path / 'pair_distances.csv', index=False
    )
    real = demo.load_real(tmp_path)
    assert real['frames'] == 3 and real['frames_ok'] == 2 and real['markers'] == 3
    assert real['dof']['ap_mm'] == {'median': 0.1, 'p95': 0.3}
