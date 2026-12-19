"""Fit, save and load of the correction (learning/fit_model.py, learning/__main__.py, M10): a fold's model is the
M8c row A prior, and after save and load it gives the same predictions on that fold's test bodies, bit for bit.

Synthetic: stand-in bodies (ASSUMED amplitudes), oracle calibration and simulator holds: TRACKING-ONLY.
"""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import ROW_A_KS

from calibrated_kabsch.core.correction import store
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.learning import __main__ as cli
from calibrated_kabsch.learning.consistency import load_fold_data
from calibrated_kabsch.learning.fit_model import fit_model, residual_gate, resolve_dataset
from calibrated_kabsch.learning.preview import prior_plus_holds


@pytest.mark.slow
def test_saved_fold_model_reproduces_row_a_predictions(row_a_tiny, tmp_path):
    folder, predictions = row_a_tiny
    d = load_fold_data(folder)
    fold = 1
    fitted = fit_model(folder, fold=fold, ks=ROW_A_KS)
    loaded = store.load(store.save(fitted, tmp_path / 'model'), expected_config_hash=fitted.config_hash)
    assert fitted.fit['test_bodies'] == [b for b in d.bodies if d.fold_of[b] == fold]
    assert loaded.fit['datasets'] == [{'name': 'tiny_row_a', 'config_hash': d.manifest.config_hash}]
    assert loaded.ks == list(ROW_A_KS) and loaded.families == ('hip_driven', 'linear_rigid')
    assert 'TRACKING-ONLY' in loaded.labels and 'ASSUMED population consistency 0.5 (tiny_row_a)' in loaded.label
    assert loaded.fit['population_consistency'] == 0.5 and loaded.fit['high_residual_percentile'] == 99.0
    for seg in SEGMENTS:  # the HIGH_RESIDUAL gate: 99th percentile of the train bodies' Kabsch rms, every motion
        rms = np.concatenate([t.rms_mm[seg] for b in fitted.fit['train_bodies'] for t in d.targets[b].values()])
        assert loaded.residual_gate_mm[seg] == np.percentile(rms[np.isfinite(rms)], 99.0) > 0
    for body in fitted.fit['test_bodies']:
        arrays = np.load(predictions / f'{body}.npz')
        record = json.loads((predictions / f'{body}.json').read_text())
        assert record['tau_per_k'] == {str(k): [list(v) for v in loaded.prior.per_k[k]] for k in ROW_A_KS}
        t, order = d.targets[body]['knee_bend'], d.data[body].order
        for k in ROW_A_KS:
            B = prior_plus_holds(loaded.prior, order[: k + 1], label='x').correct(t.K, t.flexion_deg)
            for seg in SEGMENTS:
                assert np.array_equal(B[seg], arrays[f'knee_bend__prior_A_{k}__{seg}'], equal_nan=True)


@pytest.mark.slow
def test_cli_writes_the_model(row_a_tiny, tmp_path, capsys):
    folder, _ = row_a_tiny
    cli.main(['fit', '--dataset', str(folder), '--out', str(tmp_path / 'm'), '--holds', '0', '1'])
    out = capsys.readouterr().out
    loaded = store.load(tmp_path / 'm')
    assert loaded.fit['fold'] is None and loaded.fit['test_bodies'] == [] and len(loaded.fit['train_bodies']) == 6
    assert loaded.ks == [0, 1, 3]  # the asked K and the preview's curve K (3), the ones row A tunes
    assert f'config_hash {loaded.config_hash}' in out and 'TRACKING-ONLY' in out


def test_residual_gate_takes_the_percentile_of_the_fitted_frames():
    def body(femur, tibia):
        return {'m': SimpleNamespace(rms_mm={'FEMUR': np.array(femur), 'TIBIA': np.array(tibia)})}

    bodies = [body([1.0, np.nan, 3.0], [0.5, 0.5]), body([2.0], [np.nan, 1.5])]
    gate = residual_gate(bodies, percentile=50.0)
    assert gate == {'FEMUR': 2.0, 'TIBIA': 0.5}  # NaN (failed fits) left out


def test_unknown_dataset_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match='no dataset'):
        resolve_dataset(tmp_path / 'nothing')
    with pytest.raises(SystemExit, match='no dataset'):
        cli.main(['fit', '--dataset', str(tmp_path / 'nothing')])
