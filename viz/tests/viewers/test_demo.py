"""Demo viewer (knee_viz/viewers/demo.py): the run folder's numbers on the simulated scene, and the real-camera
summary of a rigid-scene run. Synthetic scene, toy skin drift. Also the scene from a stand-in layout trial
(scene_from_layout, run_demo.py --layout): synthetic, ASSUMED STA, TRACKING-ONLY."""

import importlib.util

import golden_payloads as gp
import numpy as np
import pandas as pd

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.rigid_transforms import apply_T, inv_T
from calibrated_kabsch.data import io
from calibrated_kabsch.paths import REPO
from calibrated_kabsch.sim.motion_presets import EXAM_PHASES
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


R_W_ANAT0 = np.column_stack([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])  # as sim/scenario.py
HIP_W = np.array([0.0, -0.09, 0.10])


def layout_scene(layout_inputs) -> demo.DemoScene:
    n = len(layout_inputs.trial.truth.knee_deg)
    page = {'room': False, 'lede': 'layout lede', 'footer': ['layout footer']}
    return demo.scene_from_layout(
        layout_inputs.folder, R_W_ANAT0, HIP_W, 10, np.zeros(n, int), [('m', 0, n / 10)], page
    )


def test_scene_from_layout_moves_the_model_rigidly_into_the_room(layout_inputs):
    scene = layout_scene(layout_inputs)
    trial = layout_inputs.trial
    joints = io.load_npz(layout_inputs.npz_path)['joints'][0]
    assert np.isclose(scene.femur_len, np.linalg.norm(joints[1] - joints[2]))  # right hip to knee
    np.testing.assert_allclose(scene.B_F[0][:3, :3], R_W_ANAT0, atol=1e-12)
    np.testing.assert_allclose(scene.B_F[0][:3, 3], HIP_W - scene.femur_len * R_W_ANAT0[:, 2], atol=1e-12)
    # the knee pose is unchanged, and the camera-frame markers land on the room-frame tattoo positions
    np.testing.assert_allclose(inv_T(scene.B_F) @ scene.B_T, trial.truth.T_FT, atol=1e-9)
    np.testing.assert_allclose(scene.dof['flexion_deg'], trial.truth.knee_deg, atol=1e-6)
    camera = np.array([[trial.markers[p][i] for i in scene.ids] for p in range(len(scene.t))])
    np.testing.assert_allclose(apply_T(scene.T_W_C, camera), scene.positions, atol=1e-8)
    assert set(scene.radius) == {'FEMUR', 'TIBIA'} and all(0.02 < r < 0.2 for r in scene.radius.values())
    np.testing.assert_allclose(np.linalg.norm(scene.normals, axis=-1), 1.0, atol=1e-9)


def test_layout_payload_brings_its_rate_and_text(layout_inputs):
    payload = demo.build_payload(layout_inputs.run_dir, layout_scene(layout_inputs), None)
    assert payload['fps'] == 10 and payload['t'][1] == 0.1
    assert payload['room'] is False and payload['lede'] == 'layout lede' and payload['footer'] == ['layout footer']
    assert payload['radius'] == layout_scene(layout_inputs).radius


def test_simulated_scene_payload_keeps_its_defaults(demo_inputs):
    payload = gp.demo_payload(demo_inputs)
    assert payload['fps'] == 30 and payload['radius'] == demo.SIM_RADIUS
    assert not {'room', 'lede', 'footer'} & set(payload)


def test_run_demo_phases_follow_the_exam_preset():
    spec = importlib.util.spec_from_file_location('run_demo', REPO / 'calibrated_kabsch' / 'scripts' / 'run_demo.py')
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    phase, spans = script.motion_phases('exam_fixed_hip', 160, 10)
    assert [name for name, _, _ in spans] == [p[0] for p in EXAM_PHASES]
    assert phase[0] == 0 and phase[-1] == len(EXAM_PHASES) - 1 and spans[-1][2] == 16.0
    phase, spans = script.motion_phases('exam', 100, 10)  # frame count of another rate: one phase
    assert spans == [('exam', 0.0, 10.0)] and not phase.any()
