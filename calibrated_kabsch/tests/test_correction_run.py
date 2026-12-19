"""The estimate command (correction_run.py, cli.py) on a tiny stand-in model; synthetic, TRACKING-ONLY, CALIB_ORACLE."""

import json

import numpy as np
import pandas as pd
import pytest

from calibrated_kabsch import cli, correction_run
from calibrated_kabsch.core.correction import store
from calibrated_kabsch.data import dataset
from calibrated_kabsch.data.dataset import HOLDS_MOTION, SHARDS_DIR
from calibrated_kabsch.learning.fit_model import fit_model


def shard_of(folder, body, motion):
    rows = dataset.read_manifest(folder).shards
    row = rows[(rows['body_id'] == body) & (rows['motion'] == motion)]
    return folder / SHARDS_DIR / row['file'].iloc[0]


@pytest.mark.slow
def test_cli_writes_the_files_and_the_summary(row_a_tiny, tmp_path, capsys):
    folder, _ = row_a_tiny
    model = store.save(fit_model(folder, fold=1, ks=(0, 1, 2)), tmp_path / 'model')
    body = store.load(model).fit['test_bodies'][0]  # a body the fold model never saw
    trial, holds = shard_of(folder, body, 'knee_bend'), shard_of(folder, body, HOLDS_MOTION)
    out = tmp_path / 'out'
    cli.main(['estimate', '--trial', str(trial), '--model', str(model), '--holds', str(holds), '--out', str(out)])
    printed = capsys.readouterr().out.splitlines()
    assert printed[0] == f'Wrote {out.resolve()}'
    assert printed[1].startswith('K = 2; median |error| flexion ') and 'CALIB_ORACLE 100.0 %' in printed[1]
    names = ['bones.npz', 'calibration.json', 'errors.csv', 'estimate.json', 'estimates.csv']
    assert sorted(p.name for p in out.iterdir()) == names
    record = json.loads((out / 'estimate.json').read_text())
    assert record['k'] == 2 and len(record['holds_used']) == 3 and record['body_id'] == body
    assert record['flags_not_computed'] == ['OUT_OF_HIP_BAND', 'DEFORM_OOD', 'STAGE_DRIFT']
    assert 'CALIB_ORACLE' in record['labels'] and 'TRACKING-ONLY' in record['labels']
    df, errors = pd.read_csv(out / 'estimates.csv'), pd.read_csv(out / 'errors.csv')
    ok = df['status'] == 'OK'
    median = float(np.median(np.abs(errors.loc[ok, 'flexion_deg'])))
    assert record['summary']['median_abs_error']['flexion_deg'] == pytest.approx(median, abs=1e-12)
    with np.load(out / 'bones.npz') as bones:
        assert bones['B_TIBIA'].shape == (len(df), 4, 4) and np.isfinite(bones['B_TIBIA'][ok.to_numpy()]).all()
    cli.main(['estimate', '--trial', str(trial), '--model', str(model), '--holds', str(holds), '--out', str(out)])
    assert 'K = 2' in capsys.readouterr().out
    other = next(b for b in store.load(model).fit['train_bodies'] if b != body)
    with pytest.raises(SystemExit, match='one body, one camera'):
        cli.main(['estimate', '--trial', str(trial), '--model', str(model), '--holds', str(shard_of(folder, other, HOLDS_MOTION)), '--out', str(out)])  # fmt: skip
    with pytest.raises(SystemExit, match='9 extra holds asked for'):
        cli.main(['estimate', '--trial', str(trial), '--model', str(model), '--holds', str(holds), '--out', str(out), '--k', '9'])  # fmt: skip


def test_flag_shares_and_summary_line():
    shares = correction_run.flag_shares(['CALIB_ORACLE', 'SUBSET_CHANGE;CALIB_ORACLE', 'OUT_OF_FLEX_BAND;CALIB_ORACLE'])
    assert shares == pytest.approx(
        {'OUT_OF_FLEX_BAND': 1 / 3, 'SUBSET_CHANGE': 1 / 3, 'HIGH_RESIDUAL': 0.0, 'CALIB_ORACLE': 1.0}
    )
    record = {'k': 1, 'summary': {'n_frames': 4, 'n_ok': 3, 'flag_share_of_ok_frames': shares}}
    line = correction_run.summary_line(record)
    assert line.startswith('K = 1; flags (share of 3 OK frames of 4): OUT_OF_FLEX_BAND 33.3 %')
    assert 'median' not in line  # no truth, no error
