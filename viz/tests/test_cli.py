"""python -m knee_viz report: finds the run folder by path or as <trial>/<run>, and draws into it."""

import json
import subprocess
import sys

import pytest

from calibrated_kabsch import paths, pipeline
from calibrated_kabsch.sim import scenario
from knee_viz import cli


@pytest.fixture
def runs(tmp_path, monkeypatch):
    """A scenario run (synthetic) in a temporary output/calibrated_kabsch/runs/."""
    monkeypatch.setattr(paths, 'RUNS', tmp_path / 'runs')
    trial = scenario.to_trial(scenario.simulate(n_per_segment=8))
    pipeline.write(pipeline.run(trial), paths.run_dir(trial.name, 'oracle'))
    return paths.RUNS, trial.name


def test_report_by_trial_and_run_name(runs, capsys):
    root, trial_name = runs
    cli.main(['report', f'{trial_name}/oracle'])
    folder = root / trial_name / 'oracle'
    assert (folder / 'dof.png').exists() and (folder / 'errors.png').exists()
    assert f'Wrote {folder / "dof.png"}' in capsys.readouterr().out


def test_report_by_path(runs):
    root, trial_name = runs
    cli.main(['report', str(root / trial_name / 'oracle')])
    assert (root / trial_name / 'oracle' / 'errors.png').exists()


def test_report_refuses_a_folder_without_run_json(tmp_path):
    with pytest.raises(SystemExit, match='no run at'):
        cli.main(['report', str(tmp_path)])


def test_module_entry_point():
    done = subprocess.run([sys.executable, '-m', 'knee_viz', 'report', '--help'], capture_output=True, text=True)
    assert done.returncode == 0 and 'run folder' in done.stdout


def test_report_explains_an_older_run_folder(runs):
    root, trial_name = runs
    run_json = root / trial_name / 'oracle' / 'run.json'
    meta = json.loads(run_json.read_text())
    del meta['trial_source'], meta['format_version']  # as the first version wrote it
    run_json.write_text(json.dumps(meta))
    with pytest.raises(SystemExit, match='run the trial again'):
        cli.main(['report', f'{trial_name}/oracle'])


def test_report_explains_a_newer_run_folder(runs):
    root, trial_name = runs
    run_json = root / trial_name / 'oracle' / 'run.json'
    meta = json.loads(run_json.read_text())
    run_json.write_text(json.dumps(meta | {'format_version': 99}))
    with pytest.raises(SystemExit, match='update calibrated_kabsch'):
        cli.main(['report', f'{trial_name}/oracle'])
