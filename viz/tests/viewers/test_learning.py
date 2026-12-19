"""Smoke test of the learning viewer (knee_viz/viewers/learning.py, M8c step 7): the files of
python -m calibrated_kabsch learning on a tiny stand-in dataset, then the page built from them alone. No golden.

Synthetic: stand-in bodies (ASSUMED amplitudes), oracle calibration and simulator holds: TRACKING-ONLY.
"""

import json

import numpy as np
import pytest

from calibrated_kabsch import cli as ck_cli
from calibrated_kabsch import paths
from calibrated_kabsch.core.correction.se3 import se3_log
from calibrated_kabsch.core.rigid_transforms import inv_T
from calibrated_kabsch.sim import generate as gen
from calibrated_kabsch.sim.dataset_config import config_from_dict
from knee_viz import cli
from knee_viz.viewers import learning

TINY = {
    'name': 'tiny_viewer',
    'label': 'synthetic: stand-in bodies (not SKEL); ASSUMED artefact amplitudes, not measured',
    'generator': 'standin',
    'n_bodies': 6,
    'motions': ['knee_bend'],
    'mixes': [['linear_rigid'], ['hip_driven']],
    'n_tattoos_per_segment': 4,
    'population_consistency': 0.9,
}
FOUR = ('truth', 'kabsch', 'holds_only', 'prior_A')


@pytest.fixture(scope='module')
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp('learning_viewer')
    folder = gen.generate(config_from_dict(TINY), root / 'tiny_viewer', workers=1)
    configs = root / 'configs'
    configs.mkdir()
    (configs / 'tiny_viewer.json').write_text(json.dumps(TINY))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(paths, 'DATASET_CONFIGS', configs)
        ck_cli.main(['learning', '--dataset', str(folder), '--out', str(root / 'files'), '--motion', 'knee_bend'])
    return folder, root / 'files', root / 'page.html'


@pytest.mark.slow
def test_page_builds_with_all_four_methods_and_the_labels(built, capsys):
    folder, files, page = built
    cli.main(['learning', '--dataset', str(folder), '--files', str(files), '--out', str(page), '--saved'])
    printed = capsys.readouterr().out
    index = json.loads((files / 'predictions' / 'predictions.json').read_text())
    for which in ('median', 'worst'):
        assert f'{which} body: {index[which]["body_id"]}, rank {index[which]["rank"]} of 6' in printed
    assert f'Wrote {page.resolve()}' in printed and f'open "{page.resolve()}"' in printed
    text = page.read_text()
    assert 'window.LEARN=' in text and '<script src="vendor/' not in text  # one offline file, libraries inlined
    payload = learning.learning_payload(files)
    for word in ('SYNTHETIC', 'ASSUMED', 'TRACKING-ONLY', 'not for clinical use'):
        assert word in payload['banner']
    assert payload['population_consistency'] == 0.9 and '(tiny_viewer)' in payload['label']
    assert 'ASSUMED population consistency ${D.population_consistency}' in text
    assert set(payload['methods']) == set(FOUR[1:]) and payload['holds'] == [0, 1, 2, 3]
    for body in payload['bodies'].values():
        assert set(body['truth']) == {'FEMUR', 'TIBIA'}
        for k in payload['holds']:
            for name in ('kabsch', f'holds_only_{k}', f'prior_A_{k}'):
                assert set(body['poses'][name]) == {'x1', 'x10'} and len(body['errors'][name]['flexion']) == body['n']
        assert body['skin']['nv'] > 0 and body['markers']['n'] == 8 and body['mesh_check_max_abs_m'] <= 1e-6
    assert payload['rank_holds'] == 2 and 'bodies ranked at K = ${D.rank_holds}' in text and 'at K = 2' in printed
    with pytest.raises(SystemExit, match='ranked at K = 2'):
        cli.main(
            [
                'learning',
                '--dataset',
                str(folder),
                '--files',
                str(files),
                '--out',
                str(page),
                '--saved',
                '--rank-k',
                '1',
            ]
        )
    for key in ('--truth', '--kabsch', '--holds', '--prior', 'Error magnifier', 'K extra holds', 'Worst body'):
        assert key in text


def test_magnifier_scales_the_deviation_from_truth():
    rng = np.random.default_rng(0)
    from calibrated_kabsch.core.correction.se3 import se3_exp

    true = se3_exp(rng.normal(0, 0.3, (5, 6)))
    est = true @ se3_exp(rng.normal(0, 0.01, (5, 6)))
    est[2] = np.nan
    big = learning.magnified(true, est, 10)
    ok = [0, 1, 3, 4]
    np.testing.assert_allclose(se3_log(inv_T(true[ok]) @ big[ok]), 10 * se3_log(inv_T(true[ok]) @ est[ok]), atol=1e-9)
    assert np.isnan(big[2]).all() and learning.magnified(true, est, 1) is est


@pytest.mark.slow
def test_refuses_files_of_another_config(built, tmp_path):
    _, files, _ = built
    import shutil

    copy = tmp_path / 'files'
    shutil.copytree(files, copy)
    mesh_json = next((copy / 'mesh').glob('*.json'))
    record = json.loads(mesh_json.read_text())
    mesh_json.write_text(json.dumps({**record, 'config_hash': 'f' * 40}))
    with pytest.raises(ValueError, match='config hash'):
        learning.learning_payload(copy)
    with pytest.raises(ValueError, match='run python -m calibrated_kabsch learning first'):
        learning.learning_payload(tmp_path / 'nothing')
