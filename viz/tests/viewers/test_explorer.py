"""The data of the explorer page (knee_viz/viewers/explorer.py), from hand-made saved files with known errors."""

import argparse
import base64
import dataclasses
import json
import shutil
import zlib

import explorer_files as ef
import numpy as np
import pytest

from calibrated_kabsch import paths
from calibrated_kabsch.core.correction.hip import hip_flexion
from calibrated_kabsch.core.rigid_transforms import apply_T, inv_T
from knee_viz import cli
from knee_viz.commands import explorer as command
from knee_viz.viewers import estimates, explorer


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
        assert data['frames'] == ef.FRAMES
        assert all(len(t['segments']) == len(t['P0_mm']) == n_tattoos for t in data['tattoos'].values())
        for motion in ef.FRAMES:
            truth, error = unpack(data['pack'], f'{motion}/truth'), unpack(data['pack'], f'{motion}/error')
            np.testing.assert_allclose(truth[0], ef.flexion(motion), atol=1e-3)
            np.testing.assert_allclose(truth[1], ef.VARUS_DEG, atol=1e-3)
            ok = [data['statuses'][s] == 'OK' for s in unpack(data['pack'], f'{motion}/status')]
            assert np.sum(~np.array(ok)) == ((body, motion) == ('b0', 'exam'))
            assert np.isnan(error[:, :, ~np.array(ok)]).all()
            for run, e in zip(data['runs'], error[:, :, ok], strict=True):
                np.testing.assert_allclose(e[0], ef.FLEXION_ERROR[estimates.saved_name(*run)], atol=2e-3)
                np.testing.assert_allclose(e[1], ef.VARUS_ERROR, atol=2e-3)
                np.testing.assert_allclose(e[2:6], 0, atol=2e-3)  # rotation and translations of the knee are exact
                np.testing.assert_allclose(e[6:].T, [[1000 * ef.FEMUR_SHIFT_M, 0, 0]] * sum(ok), atol=2e-3)


def test_poses_are_in_the_skel_world_and_tattoos_in_their_bone(payload):
    data = payload['bodies']['b1']
    saved = ef.motion_arrays('b1', 'exam')
    R, t = unpack(data['pack'], 'exam/true_R'), unpack(data['pack'], 'exam/true_t')
    for s, seg in enumerate(('FEMUR', 'TIBIA')):
        world = ef.T_WORLD_CAM @ saved[f'exam__true__{seg}']
        np.testing.assert_allclose(R[s].T.reshape(-1, 3, 3), world[:, :3, :3], atol=6e-5)
        np.testing.assert_allclose(t[s].T, world[:, :3, 3], atol=3e-5)  # the toy leg spans 3 m, so the step grows
    P0 = {place: np.array(t['P0_mm'])[:, :, None] / 1000 for place, t in data['tattoos'].items()}
    tattoos = P0['medium'] + unpack(data['pack'], 'tattoos/medium/exam')  # (N, 3, P)
    for n, seg in enumerate(data['tattoos']['medium']['segments']):
        expected = [
            apply_T(inv_T(T), x) for T, x in zip(saved[f'exam__true__{seg}'], saved['exam__markers'][:, n], strict=True)
        ]
        np.testing.assert_allclose(tattoos[n].T, expected, atol=1e-5)
    assert np.isnan(tattoos[-1, :, 1]).all() and np.isfinite(tattoos[0]).all()
    np.testing.assert_allclose(unpack(data['pack'], 'tattoos/elsewhere/exam')[0], 0, atol=1e-5)  # fixed to the bone
    np.testing.assert_allclose(P0['elsewhere'][:, :, 0], ef.sites(8), atol=1e-6)
    np.testing.assert_allclose(unpack(data['pack'], 'calibration_holds/truth')[0], [0, 0, 90, 90], atol=1e-3)
    assert data['hold_frames'] == [['calibration_holds', [0, 1]], ['calibration_holds', [2, 3]]]


def test_the_error_table_pools_frames_not_bodies(payload):
    table = payload['results']['vs_k']
    rows = {tuple(r[:4]): r[4:] for r in table['rows']}
    rmse, n = rows['all', 'row_A', 1, 'flexion_deg']
    assert rmse == pytest.approx(1.0, abs=1e-4) and n == 17  # 2 x (5 + 4) frames, one without an estimate
    assert rows['all', 'row_A', 2, 'flexion_deg'] == [pytest.approx(0.5, abs=1e-4), 8]  # only b0 has two extra holds
    assert rows['b1', 'kabsch', 0, 'jc_mm'] == [pytest.approx(3.0, abs=1e-4), 9]
    assert ('b1', 'row_A', 2, 'flexion_deg') not in rows
    missing = {body: data['tattoos']['medium']['missing'] for body, data in payload['bodies'].items()}
    assert missing['b0'] == pytest.approx([1 / 9] * 7, abs=1e-4) and missing['b1'] == [0] * 5  # share of the frames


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
        'placements',
        'hip',
    }
    assert [name for name, table in payload['results'].items() if not table] == ['hip']  # no second dataset
    assert [m['id'] for m in payload['methods']] == ['kabsch', 'holds_only', 'row_A'] and payload['main'] == 'row_A'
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


def test_placements_carry_their_place_their_priors_and_their_results(payload):
    medium, elsewhere = payload['placements']
    assert (medium['id'], medium['saved'], medium['stress_only']) == ('medium', True, False)
    assert (elsewhere['id'], elsewhere['saved'], elsewhere['stress_only']) == ('elsewhere', False, True)
    assert elsewhere['about'] == (
        'thigh 200 to 300 mm above the knee, shin 25 to 50 % of the way from the knee to the ankle'
    )
    numbers = np.frombuffer(base64.b64decode(medium['priors']['data']), '<f4')
    lower = 42 * 43 // 2  # of the covariance
    entry, size = medium['priors']['folds']['0'], 2 * (42 + lower + 36)
    assert [entry[k]['start'] for k in '012'] == [0, size, 2 * size] and len(numbers) == 3 * size
    assert numbers[size + 42] == pytest.approx(1e-9) and numbers[size + 42 + lower] == pytest.approx(1e-6)
    assert payload['fit']['min_markers'] == 3 and payload['fit']['holds'] == 'calibration_holds'
    table = payload['results']['placements']
    rows = {tuple(r[:5]): r[5] for r in table['rows']}
    assert rows['medium', 'own', 'row_A', 1, 'flexion_deg'] == pytest.approx(1.0, abs=1e-4)
    assert rows['elsewhere', 'own', 'row_A', 1, 'jc_mm'] == pytest.approx(0.0, abs=1e-6)
    exam_random_screw_home = np.sqrt((7.0**2 + 7.0**2 + 70.0**2) / 3)
    assert rows['elsewhere', 'standard', 'row_A', 1, 'varus_deg'] == pytest.approx(exam_random_screw_home, rel=1e-4)
    assert ('elsewhere', 'standard', 'kabsch', 0, 'flexion_deg') not in rows  # Kabsch has no prior


def test_files_with_the_hip_add_a_motion_two_methods_and_their_table(tmp_path, payload):
    inputs = ef.write_inputs(tmp_path, hip=True)
    page = explorer.explorer_payload(inputs)
    assert [m['id'] for m in page['methods']][3:] == ['holds_hip', 'prior_hip'] and page['main'] == 'row_A'
    data = page['bodies']['b1']
    assert data['extra'] == ['knee_hip'] and data['frames'] == ef.ALL_FRAMES
    assert data['runs'][-2:] == [('holds_hip', 1), ('prior_hip', 1)]
    assert data['hip_holds'] == [[0, 0], [90, 45]]
    assert data['hip_hold_frames'] == [['calibration_holds', [0, 1]], ['hip_holds', [2, 3]]]
    R = unpack(data['pack'], 'thigh/knee_hip').T.reshape(-1, 3, 3)
    np.testing.assert_allclose(hip_flexion(np.pad(R, ((0, 0), (0, 1), (0, 1))), np.eye(4)), ef.HIP_DEG, atol=0.01)
    rows = {tuple(r[:5]): r[5:] for r in page['results']['hip']['rows']}
    assert rows['medium', 'knee_hip', 'prior_hip', 1, 'flexion_deg'] == [pytest.approx(0.25, abs=1e-4), 6]
    assert rows['elsewhere', 'exam', 'holds_hip', 1, 'flexion_deg'][0] == pytest.approx(0, abs=1e-6)
    entry = page['placements'][0]['priors']['folds']['0']
    assert entry['hip_1']['start'] - entry['hip_0']['start'] == 2 * (84 + 84 * 85 // 2 + 36)
    old = {tuple(r) for r in payload['results']['vs_k']['rows']}
    assert old < {
        tuple(r) for r in page['results']['vs_k']['rows']
    }  # the motion with the hip is not in the usual table
    assert page['results']['tissue'] == payload['results']['tissue']
    lean = ef.write_viewer_files(tmp_path / 'lean', ef.ELSEWHERE)
    with pytest.raises(ValueError, match='not the same bodies.*hip motions'):
        explorer.explorer_payload(explorer.ExplorerInputs(inputs.files, placements={'A': inputs.files, 'B': lean}))


def test_refuses_a_placement_of_other_bodies(inputs, tmp_path):
    main, other = inputs.placements['Medium'], shutil.copytree(inputs.placements['Elsewhere'], tmp_path / 'other')
    with pytest.raises(ValueError, match='none of them is'):
        explorer.explorer_payload(explorer.ExplorerInputs(inputs.files, placements={'Elsewhere': other}))
    index = other / 'predictions' / 'predictions.json'
    saved = json.loads(index.read_text())
    index.write_text(json.dumps(saved | {'config': saved['config'] | {'motion_seed': 1}}))
    with pytest.raises(ValueError, match='not the same bodies.*motion_seed'):
        explorer.explorer_payload(explorer.ExplorerInputs(main, placements={'Medium': main, 'Elsewhere': other}))
    index.write_text(json.dumps(saved))
    arrays = dict(np.load(other / 'predictions' / 'b0.npz'))
    arrays['random__true__TIBIA'] = arrays['random__true__TIBIA'][::-1]
    np.savez(other / 'predictions' / 'b0.npz', **arrays)
    with pytest.raises(ValueError, match='b0 moves differently in random'):
        explorer.explorer_payload(explorer.ExplorerInputs(main, placements={'Medium': main, 'Elsewhere': other}))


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


def test_command_offers_the_placements_on_the_page_of_the_main_dataset_only():
    main = paths.VIEWER / paths.MAIN_DATASET.name
    named = command.placement_files(None, main)
    assert list(named) == ['Near knee', 'Medium', 'High', 'Very high', 'Spread']
    assert named['Medium'] == main
    assert command.placement_files(None, paths.VIEWER / 'standin_demo') == {} == command.placement_files([], main)


def test_command_takes_other_placements(inputs, tmp_path):
    out = tmp_path / 'page.html'
    none = [x for name in command.RESULTS for x in (f'--{name}', 'none')]
    argv = ['explorer', '--files', str(inputs.files), *none, '--story', 'none', '--out', str(out), '--placements']
    cli.main([*argv, *(f'{name}={folder}' for name, folder in inputs.placements.items())])
    assert '"name":"Elsewhere"' in out.read_text()
    with pytest.raises(SystemExit, match="'Low' is not NAME=DATASET"):
        cli.main([*argv, 'Low'])


def test_two_skin_models_give_two_pages_that_know_each_other(tmp_path):
    pages = ef.skin_pages(tmp_path, hip=True)
    payloads = [explorer.explorer_payload(p.inputs) for p in pages]
    rows = explorer.skin_table(pages, payloads)
    assert set(rows['skin']) == {'original', 'fitted'} and set(rows['placement']) == {'medium', 'elsewhere'}
    flexion = rows.query('dof == "flexion_deg" and placement == "medium" and method == "kabsch"')
    assert set(flexion['motions']) == {'usual', 'extra'}
    assert flexion.query('skin == "original"')['rmse'].to_numpy() == pytest.approx(8.0)
    assert flexion.query('skin == "fitted"')['rmse'].to_numpy() == pytest.approx(0.0, abs=1e-6)

    written = explorer.write_skin_models(pages)
    assert [p.name for p in written] == ['page.html', 'page_fitted.html']
    for page, name in zip(written, ('original', 'fitted'), strict=True):
        text = page.read_text()
        assert f'"skins":{{"current":"{name}"' in text
        assert '"page":"page.html"' in text and '"page":"page_fitted.html"' in text


def test_a_page_of_one_skin_model_has_no_comparison(payload):
    assert 'skins' not in payload and 'skins' not in payload['results']


def test_refuses_skin_models_on_other_legs(tmp_path):
    original, fitted = ef.skin_pages(tmp_path)
    with pytest.raises(ValueError, match='different names in one folder'):
        explorer.write_skin_models([original, dataclasses.replace(fitted, out=original.out)])
    only = dataclasses.replace(fitted.inputs, placements={'Medium': fitted.inputs.files})
    with pytest.raises(ValueError, match='placements'):
        explorer.write_skin_models([original, dataclasses.replace(fitted, inputs=only)])
    path = fitted.inputs.placements['Elsewhere'] / 'predictions' / 'predictions.json'
    index = json.loads(path.read_text())
    index['config']['placement'] = ef.placement_rules([100, 200])  # tattoos somewhere else: not the skin alone
    path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match='not the legs of .*, placement differ'):
        explorer.write_skin_models([original, fitted])


def options(*argv: str):
    parser = argparse.ArgumentParser()
    command.add_arguments(parser)
    return parser.parse_args(argv)


def test_command_builds_the_page_of_every_skin_model(tmp_path, monkeypatch, capsys):
    pages = {p.id: p for p in ef.skin_pages(tmp_path)}
    models = {
        id: command.SkinModel(
            name=p.name,
            about=p.about,
            dataset=f'{id}/files',
            results={'e0': 'e0', 'coverage': 'coverage', 'stress': 'stress', 'sta-off': 'sta_off', 'shift': 'shift'},
            placements={'Medium': f'{id}/files', 'Elsewhere': f'{id}/elsewhere'},
            story=p.inputs.story,
        )
        for id, p in pages.items()
    }
    monkeypatch.setattr(command, 'SKIN_MODELS', models)
    monkeypatch.setattr(paths, 'VIEWER', tmp_path)
    monkeypatch.setattr(paths, 'EXPERIMENTS', tmp_path / 'original' / 'experiments')
    out = tmp_path / 'demo.html'
    command.run(options('--skin-models', '--out', str(out)))
    said = capsys.readouterr().out
    assert f'Wrote {out.resolve()}' in said and f'Wrote {(tmp_path / "demo_fitted.html").resolve()}' in said
    with pytest.raises(ValueError, match='--skin-models takes the saved results of each skin model, not --stress'):
        command.run(options('--skin-models', '--stress', 'none'))


def test_the_page_of_a_skin_model_takes_its_own_results():
    assert [m.dataset for m in command.SKIN_MODELS.values()] == [paths.MAIN_DATASET.name, 'skel_pop32_fitted_c00']
    original, fitted = command.SKIN_MODELS.values()
    assert list(original.placements) == list(fitted.placements)
    assert original.results.keys() == fitted.results.keys() == command.RESULTS.keys()
    assert not set(original.placements.values()) & set(fitted.placements.values())
    assert not set(original.results.values()) & set(fitted.results.values())
    assert command.model_of('skel_pop32_fitted_c00') is fitted and command.model_of('standin_demo') is original
    for model in command.SKIN_MODELS.values():
        for dataset in model.placements.values():
            assert (paths.REPO / 'configs' / 'datasets' / f'{dataset}.json').is_file()
        for name in model.results.values():
            assert (paths.REPO / 'configs' / 'experiments' / f'{name}.json').is_file()
