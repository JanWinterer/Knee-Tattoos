"""Smoke test of the dashboard (knee_viz/dashboard.py, M14 step 6): hand-made saved files (learning predictions
and three runner folders), the page built from them, every panel and label present. No golden.

Synthetic toy numbers only.
"""

import json
import re

import numpy as np
import pandas as pd
import pytest

from calibrated_kabsch import paths
from knee_viz import cli, dashboard
from knee_viz.plots import compare

DATASET = 'toy_strict'
BANDS = ['all', *compare.BANDS]


def write_learning(root):
    """Two bodies, one motion, K 0 and 1; estimates are truth shifted by a known amount."""
    folder = root / 'learning' / 'predictions'
    folder.mkdir(parents=True)
    index = {'dataset': DATASET, 'config_hash': 'h' * 40, 'holds': [0, 1], 'bodies': ['b0', 'b1']}
    (folder / 'predictions.json').write_text(json.dumps(index))
    eye = np.repeat(np.eye(4)[None], 5, axis=0)
    tibia = eye.copy()
    tibia[:, 2, 3] = -0.4
    for body in index['bodies']:
        meta = {'config_hash': 'h' * 40, 'fold': 0, 'side': 'right', 'motions': ['exam']}
        (folder / f'{body}.json').write_text(json.dumps(meta))
        arrays = {'exam__true__FEMUR': eye, 'exam__true__TIBIA': tibia}
        for name, shift in (
            ('kabsch', 0.004),
            ('holds_only_0', 0.004),
            ('prior_A_0', 0.002),
            ('holds_only_1', 0.001),
            ('prior_A_1', 0.001),
        ):
            femur = eye.copy()
            femur[:, 0, 3] = shift  # femur moved along x: joint centre error = shift
            arrays[f'exam__{name}__FEMUR'] = femur
            arrays[f'exam__{name}__TIBIA'] = tibia.copy()
        np.savez(folder / f'{body}.npz', **arrays)
    return root / 'learning'


def write_runner(root, name, datasets, coverage=False):
    folder = root / 'experiments' / name / ('c' * 40)
    folder.mkdir(parents=True)
    record = {'config': {'name': name, 'split': {'type': 'body_kfold'}}, 'config_hash': 'c' * 40}
    (folder / 'run.json').write_text(json.dumps(record))
    rows, errors = [], []
    for dataset in datasets:
        for family in ('fam_a', 'fam_b'):
            for method, ks in (('kabsch', [0]), ('holds_only', [0, 1]), ('row_A', [0, 1]), ('oracle_angle', [0])):
                for k in ks:
                    for dof in ('flexion_deg', 'varus_deg'):
                        for band in BANDS:
                            rows.append(
                                dict(
                                    dataset=dataset,
                                    family=family,
                                    method=method,
                                    holds=k,
                                    kind='band',
                                    dof=dof,
                                    band=band,
                                    rmse_abs=2.0 - k,
                                    n=10,
                                )
                            )
                        if coverage and method in ('holds_only', 'row_A'):
                            rows.append(
                                dict(
                                    dataset=dataset,
                                    family=family,
                                    method=method,
                                    holds=k,
                                    kind='coverage',
                                    dof=dof,
                                    band='all',
                                    n=10,
                                    sd_kind='predictive',
                                    coverage_68=0.7,
                                    coverage_95=0.95,
                                )
                            )
                    for motion in ('exam', 'random', 'screw_home_supine'):
                        errors.append(dict(dataset=dataset, motion=motion, method=method, holds=k, flexion_deg=1.0 + k))
    pd.DataFrame(rows).to_csv(folder / 'summary.csv', index=False)
    pd.DataFrame(errors).to_csv(folder / 'errors.csv', index=False)
    return folder


@pytest.fixture(scope='module')
def inputs(tmp_path_factory):
    root = tmp_path_factory.mktemp('dashboard')
    story = root / 'STORY.md'
    story.write_text(
        '# Story\n\n## The limit\n\nThe **shared** slide.\n\n## Findings so far\n\n1. **One hold** helps.\n2. Two.\n\n## Next\n'
    )
    return dashboard.DashboardInputs(
        learning=write_learning(root),
        e0=write_runner(root, 'e0', ['skel_pop32_c00', 'skel_pop32_strict_c00', DATASET]),
        coverage=write_runner(root, 'cov', [DATASET], coverage=True),
        sta_off=write_runner(root, 'sta', [DATASET, 'toy_strict_sta_off']),
        story=story,
        dataset=DATASET,
    )


@pytest.fixture
def toy_viewer(monkeypatch):
    """The viewer's own payload has its tests; here any payload the template takes will do."""
    monkeypatch.setattr(dashboard.learning, 'learning_payload', lambda folder: {'toy': str(folder)})


def test_dashboard_builds_with_every_panel_and_label(inputs, toy_viewer, tmp_path):
    out = dashboard.write_dashboard(inputs, tmp_path / 'dash.html')
    text = out.read_text()
    for panel in dashboard.PANELS:
        assert f'<section id="{panel}">' in text
    assert len(re.findall(r'src="data:image/png;base64,', text)) == 5
    for label in dashboard.LABELS:
        assert f'<span>{label}</span>' in text
    assert '<strong>One hold</strong> helps.' in text and '<li>Two.</li>' in text
    assert 'The <strong>shared</strong> slide.' in text
    assert 'srcdoc="' in text and 'vendor/' not in text  # viewer inlined, nothing fetched


def test_six_dof_table_reads_all_dofs_and_the_joint_centre(inputs):
    index, table = compare.six_dof_table(inputs.learning)
    assert set(table['dof']) == {*compare.SIX, compare.JC}
    jc = table[table['dof'] == compare.JC].set_index(['method', 'holds'])['rmse']
    assert jc[('kabsch', 0)] == pytest.approx(4.0) and jc[('row_A', 0)] == pytest.approx(2.0)
    assert jc[('holds_only', 1)] == pytest.approx(1.0)
    assert (table['n'] == 10).all()  # 2 bodies x 5 frames


def test_pooled_rmse_and_coverage_are_exact():
    rows = pd.DataFrame(
        {'g': ['a', 'a'], 'n': [1, 3], 'rmse_abs': [1.0, 3.0], 'coverage_68': [1.0, 0.0], 'coverage_95': [1.0, 1.0]}
    )
    p = compare.pooled(rows, ['g']).iloc[0]
    assert p['rmse'] == pytest.approx(np.sqrt((1 * 1 + 3 * 9) / 4))
    assert p['coverage_68'] == pytest.approx(0.25) and p['coverage_95'] == pytest.approx(1.0)


def test_refuses_a_split_that_is_not_by_body(inputs, tmp_path):
    record = json.loads((inputs.e0 / 'run.json').read_text())
    record['config']['split']['type'] = 'random_frames'
    (tmp_path / 'run.json').write_text(json.dumps(record))
    with pytest.raises(ValueError, match='body_kfold'):
        compare.run_record(tmp_path)


def test_cli_takes_the_newest_runner_folder_by_name(inputs, toy_viewer, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(paths, 'EXPERIMENTS', inputs.e0.parents[1])
    out = tmp_path / 'page.html'
    argv = ['dashboard', '--dataset', DATASET, '--learning', str(inputs.learning), '--e0', 'e0', '--coverage', 'cov']
    cli.main([*argv, '--sta-off', 'sta', '--story', str(inputs.story), '--out', str(out)])
    assert out.exists() and f'Wrote {out.resolve()}' in capsys.readouterr().out


def test_a_run_without_old_strict_pairs_coverage_or_sta_off_still_builds(inputs, toy_viewer, tmp_path):
    """The stand-in demo: one dataset, no coverage or STA-off run; those panels say so."""
    e0 = write_runner(tmp_path, 'demo', [DATASET])
    lean = dashboard.DashboardInputs(inputs.learning, e0, None, None, inputs.story, dataset=DATASET, note='stand-in')
    text = dashboard.dashboard_html(lean)
    for panel in dashboard.PANELS:
        assert f'<section id="{panel}">' in text
    assert '<div class="note">stand-in</div>' in text


def test_without_story_the_summary_says_not_shown(inputs, toy_viewer, tmp_path):
    """The stand-in demo shows no STORY.md numbers: they are SKEL results this run does not reproduce."""
    e0 = write_runner(tmp_path, 'demo', [DATASET])
    lean = dashboard.DashboardInputs(inputs.learning, e0, None, None, None, dataset=DATASET, note='stand-in')
    text = dashboard.dashboard_html(lean)
    assert '<section id="summary"><h2>Summary</h2><p class="note">Not shown: the findings of STORY.md' in text
    assert '<ol>' not in text
