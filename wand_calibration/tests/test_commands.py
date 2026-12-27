"""The command line, and the example procedures in setups/."""

import json

import numpy as np
import pandas as pd
import pytest

from wand_calibration import server
from wand_calibration.__main__ import main
from wand_calibration.run import run

STANDIN = ['--set', 'source.body=standin_000', '--set', 'tracking.poses=[{}, {"knee": 50}]']


def test_run_writes_values_and_settings(tmp_path, capsys):
    main(['run', *STANDIN, '--set', 'holds=[0, 45, 90]', '--out', str(tmp_path)])
    text = capsys.readouterr().out
    assert 'SYNTHETIC' in text and 'knee 45°' in text and 'rms error, calibrated' in text
    table = pd.read_csv(tmp_path / 'estimates.csv')
    assert {'time_s', 'tattoos_flexion_deg', 'calibrated_flexion_deg', 'truth_flexion_deg', 'status'} <= set(table)
    record = json.loads((tmp_path / 'result.json').read_text())
    assert [h['knee'] for h in record['procedure']['holds']] == [0, 45, 90] and record['labels'][0] == 'SYNTHETIC'


@pytest.mark.slow
def test_sweep_gives_the_same_table_with_and_without_workers(tmp_path, capsys):
    tables = []
    for workers in ('1', '2'):
        out = tmp_path / f'{workers}.csv'
        main(['sweep', *STANDIN, '--vary', 'wand.miss_mm', '--values', '0', '2',
              '--bodies', 'standin_000', 'standin_001', '--workers', workers, '--out', str(out)])  # fmt: skip
        tables.append(pd.read_csv(out))
    pd.testing.assert_frame_equal(*tables)
    assert list(tables[0]['body']) == ['standin_000'] * 2 + ['standin_001'] * 2
    assert 'root mean square over all runs of a value' in capsys.readouterr().out


def test_export_can_be_run_again(tmp_path, capsys):
    main(['export', *STANDIN, '--out', str(tmp_path), '--format', 'json'])
    main(['run', str(tmp_path / 'procedure.json')])
    assert 'rms error, calibrated' in capsys.readouterr().out


def test_page(tmp_path):
    main(['page', *STANDIN, '--out', str(tmp_path / 'run.html')])
    assert 'window.DATA=' in (tmp_path / 'run.html').read_text()


def test_a_mistake_ends_with_one_clear_line():
    with pytest.raises(SystemExit, match="unknown setting 'mis_mm'"):
        main(['run', '--set', 'wand.mis_mm=1'])
    with pytest.raises(SystemExit, match='no setting'):
        main(['run', '--set', 'holds.9.knee=1'])


@pytest.mark.parametrize('name', sorted(server.setups()))
def test_every_example_runs(name):
    """On the stand-in body, so without the licensed models."""
    settings = server.setups()[name]
    assert settings['name'] and settings['note']
    if settings.get('source', {}).get('kind') != 'files':
        settings['source'] = {'body': 'standin_000'}
    result = run(server.procedure_of(settings))
    assert len(result.holds) == len(settings.get('holds', result.holds))
    errors = result.rmse()
    assert all(np.isfinite(list(e.values())).all() for e in errors.values())
    if name == 'hip_holds':  # holds that cover the tracked motion
        assert errors['calibrated']['ie_deg'] < 0.6 * errors['tattoos']['ie_deg']
