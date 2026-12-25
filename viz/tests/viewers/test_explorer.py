"""The data of the explorer page (knee_viz/viewers/explorer.py), from hand-made saved files with known errors."""

import base64
import json
import shutil
import zlib

import explorer_files as ef
import numpy as np
import pytest

from calibrated_kabsch import paths
from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.rigid_transforms import inv_T, make_T
from knee_viz import cli
from knee_viz.viewers import explorer


@pytest.fixture(scope='module')
def inputs(tmp_path_factory):
    return ef.write_inputs(tmp_path_factory.mktemp('explorer'))


@pytest.fixture(scope='module')
def payload(inputs):
    return explorer.explorer_payload(inputs)


def unpack(pack: dict, name: str) -> np.ndarray:
    """What static/explorer/unpack.js does."""
    raw = np.frombuffer(zlib.decompress(base64.b64decode(pack['data'])), dtype=np.uint8).astype(np.int64)
    offset, shape, step, middle = pack['index'][name]
    n = int(np.prod(shape))
    q = np.cumsum((raw[offset : offset + n] + 256 * raw[offset + n : offset + 2 * n]).reshape(shape), axis=-1) & 0xFFFF
    if not step:
        return q
    q = np.where(q >= 0x8000, q - 0x10000, q)
    return np.where(q == -0x8000, np.nan, middle + q * step)


def test_every_estimate_has_its_known_errors(payload):
    for body, (n_tattoos, extra) in ef.BODIES.items():
        data = payload['bodies'][body]
        assert data['runs'] == [('kabsch', 0), *((m, k) for k in range(extra + 1) for m in ('holds_only', 'row_A'))]
        assert len(data['segments']) == n_tattoos and data['frames'] == ef.FRAMES
        for motion in ef.FRAMES:
            truth, error = unpack(data['pack'], f'{motion}/truth'), unpack(data['pack'], f'{motion}/error')
            np.testing.assert_allclose(truth[0], ef.flexion(motion), atol=1e-3)
            np.testing.assert_allclose(truth[1], ef.VARUS_DEG, atol=1e-3)
            ok = [data['statuses'][s] == 'OK' for s in unpack(data['pack'], f'{motion}/status')]
            assert np.sum(~np.array(ok)) == ((body, motion) == ('b0', 'exam'))
            assert np.isnan(error[:, :, ~np.array(ok)]).all()
            for run, e in zip(data['runs'], error[:, :, ok], strict=True):
                np.testing.assert_allclose(e[0], ef.FLEXION_ERROR[explorer.saved_name(*run)], atol=2e-3)
                np.testing.assert_allclose(e[1], ef.VARUS_ERROR, atol=2e-3)
                np.testing.assert_allclose(e[2:6], 0, atol=2e-3)  # rotation and translations of the knee are exact
                np.testing.assert_allclose(e[6:].T, [[1000 * ef.FEMUR_SHIFT_M, 0, 0]] * sum(ok), atol=2e-3)


def test_poses_and_tattoos_are_in_the_skel_world(payload):
    data = payload['bodies']['b1']
    saved = ef.motion_arrays('b1', 'exam')
    R, t = unpack(data['pack'], 'exam/true_R'), unpack(data['pack'], 'exam/true_t')
    for s, seg in enumerate(('FEMUR', 'TIBIA')):
        world = ef.T_WORLD_CAM @ saved[f'exam__true__{seg}']
        np.testing.assert_allclose(R[s].T.reshape(-1, 3, 3), world[:, :3, :3], atol=4e-5)
        np.testing.assert_allclose(t[s].T, world[:, :3, 3], atol=3e-5)  # the toy leg spans 3 m, so the step grows
    markers = unpack(data['pack'], 'exam/markers')
    expected = saved['exam__markers'] @ ef.T_WORLD_CAM[:3, :3].T + ef.T_WORLD_CAM[:3, 3]
    np.testing.assert_allclose(np.moveaxis(markers, -1, 0), expected, atol=1e-4)
    assert np.isnan(markers[0, :, 1]).all() and np.isfinite(markers[1]).all()


def test_the_error_table_pools_frames_not_bodies(payload):
    table = payload['results']['vs_k']
    rows = {tuple(r[:4]): r[4:] for r in table['rows']}
    rmse, n = rows['all', 'row_A', 1, 'flexion_deg']
    assert rmse == pytest.approx(1.0, abs=1e-4) and n == 17  # 2 x (5 + 4) frames, one without an estimate
    assert rows['all', 'row_A', 2, 'flexion_deg'] == [pytest.approx(0.5, abs=1e-4), 8]  # only b0 has two extra holds
    assert rows['b1', 'kabsch', 0, 'jc_mm'] == [pytest.approx(3.0, abs=1e-4), 9]
    assert ('b1', 'row_A', 2, 'flexion_deg') not in rows


def test_labels_policies_and_every_result_are_there(payload):
    assert payload['labels'][:3] == ['SYNTHETIC', 'ASSUMED amplitudes', 'TRACKING-ONLY']
    policy = {d['id']: d['policy'] for d in payload['dofs']}
    assert policy['flexion_deg'] == 'REPORT' and policy['varus_deg'] == 'QUALIFY' and policy['ie_deg'] == 'CHANGE_ONLY'
    assert {policy[k] for k in ('ml_mm', 'ap_mm', 'pd_mm', 'jc_mm')} == {'WITHHOLD'}
    assert set(payload['results']) == {
        'vs_k',
        'floor',
        'bands',
        'coverage',
        'stress',
        'sta_off',
        'layout',
        'cover',
        'tissue',
    }
    assert all(payload['results'].values())
    assert payload['results']['stress']['source'] == 'stress (cccccccccccc)'
    json.dumps(payload, allow_nan=False)  # a NaN would not be JSON


def test_tissue_over_the_bone_per_frame_and_per_body(payload, inputs, tmp_path):
    np.testing.assert_allclose(
        unpack(payload['bodies']['b1']['pack'], 'exam/tissue'), ef.TISSUE_MM + np.arange(5), atol=1e-3
    )
    table = payload['results']['tissue']
    assert table['columns'] == ['body', 'motion', 'bone', 'thinnest_mm', 'frames_outside', 'n']
    assert ['b1', 'random', 'TIBIA', 4.5, 0, 4] in table['rows'] and len(table['rows']) == 2 * 2 * 2
    outside = explorer.tissue_rows('b', 'exam', np.array([[3.0, 2.0], [-1.5, 1.0]]))[1]
    assert (outside['bone'], outside['thinnest_mm'], outside['frames_outside']) == ('TIBIA', -1.5, 1)
    old = shutil.copytree(inputs.files, tmp_path / 'old_files')
    for path in (old / 'mesh').glob('*.npz'):
        np.savez(path, **{k: a for k, a in np.load(path).items() if k != 'tissue_mm'})
    page = explorer.explorer_payload(explorer.ExplorerInputs(old))
    assert page['results']['tissue'] is None and np.isnan(unpack(page['bodies']['b0']['pack'], 'exam/tissue')).all()


def test_a_run_without_other_results_still_has_its_error_table(inputs):
    lean = explorer.explorer_payload(explorer.ExplorerInputs(inputs.files))
    assert (
        lean['results'].pop('vs_k')
        and lean['results'].pop('tissue')
        and not any(lean['results'].values())
        and lean['story'] is None
    )


def test_refuses_files_that_do_not_belong_together(inputs, tmp_path):
    other = ef.runner_folder(tmp_path, 'other', datasets=('toy_strict_c05',))
    with pytest.raises(ValueError, match='a run on toy_strict_c05'):
        explorer.explorer_payload(explorer.ExplorerInputs(inputs.files, stress=other))
    with pytest.raises(ValueError, match='missing'):
        explorer.explorer_payload(explorer.ExplorerInputs(tmp_path / 'nothing'))
    other_mesh = shutil.copytree(inputs.files, tmp_path / 'other_mesh')
    (other_mesh / 'mesh' / 'b1__random.json').write_text(json.dumps({'config_hash': 'f' * 40}))
    with pytest.raises(ValueError, match='b1: mesh config hash ffffffffffff'):
        explorer.explorer_payload(explorer.ExplorerInputs(other_mesh))
    for key, change, message in (
        ('exam__prior_A_1__flexion_err_deg', lambda a: a + 0.01, 'differs from the saved one'),
        ('exam__frames', lambda a: a + 1, 'different frames'),
        ('exam__status', None, 'older viewer files'),
    ):
        folder = shutil.copytree(inputs.files, tmp_path / key)
        arrays = dict(np.load(folder / 'predictions' / 'b0.npz'))
        arrays |= {key: change(arrays[key])} if change else {}
        np.savez(folder / 'predictions' / 'b0.npz', **{k: a for k, a in arrays.items() if change or k != key})
        with pytest.raises(ValueError, match=message):
            explorer.explorer_payload(explorer.ExplorerInputs(folder))


def test_six_dof_errors_and_joint_centre_error_on_hand_made_poses():
    """A known tibia shift gives that DOF error only; a known femur shift moves the joint centre by it, in the true
    femur's axes; NaN frames stay NaN."""
    F = ef.motion_arrays('b1', 'exam')['exam__true__FEMUR'][:3]
    T = F @ ef.knees(np.array([5.0, 40.0, 80.0]), 2.0)
    shift = make_T(np.eye(3), [0.002, 0.0, 0.0])  # 2 mm along the femur's X axis, the first knee axis: lateral shift
    est = {'FEMUR': F, 'TIBIA': F @ shift @ inv_T(F) @ T}
    est['TIBIA'][2] = np.nan
    e = dict(zip(knee_angles.DOF, explorer.dof_errors({'FEMUR': F, 'TIBIA': T}, est, 'right'), strict=True))
    for dof, values in e.items():
        np.testing.assert_allclose(values[:2], 2.0 if dof == 'ml_mm' else 0.0, atol=1e-9)
        assert np.isnan(values[2])
    moved = F @ make_T(np.eye(3), [0.001, -0.003, 0.004])
    moved[1] = np.nan
    jc = explorer.joint_centre_error(F, moved)
    np.testing.assert_allclose(jc[:, [0, 2]].T, [[1.0, -3.0, 4.0]] * 2, atol=1e-9)
    assert np.isnan(jc[:, 1]).all()


def test_command_takes_runner_folders_by_name(inputs, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(paths, 'EXPERIMENTS', inputs.e0.parents[1])
    out = tmp_path / 'page.html'
    argv = ['explorer', '--files', str(inputs.files), '--e0', 'e0', '--coverage', str(inputs.coverage)]
    cli.main([*argv, '--stress', 'stress', '--sta-off', 'none', '--story', str(inputs.story), '--out', str(out)])
    text = out.read_text()
    assert f'Wrote {out.resolve()}' in capsys.readouterr().out
    assert 'window.DATA={' in text and '<script src=' not in text and '<link' not in text  # one offline file
    assert '"stress":{"source"' in text and '"sta_off":null' in text
    with pytest.raises(SystemExit, match='no runner output'):
        cli.main([*argv, '--stress', 'not_there', '--out', str(out)])
