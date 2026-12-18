"""python -m knee_viz preview: correction.png and flexion_error.png of the learning slice (plots/preview.py),
drawn from saved numbers that python -m calibrated_kabsch preview computes in its own process.

Hand-made numbers for the drawing tests; the end-to-end test generates a tiny synthetic dataset.
"""

import json

import numpy as np
import pandas as pd
import pytest

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.paths import PREVIEW_JSON
from knee_viz import cli
from knee_viz.plots import preview
from knee_viz.plots.preview import CORRECTION_PNG, FLEXION_ERROR_PNG, read_preview, write_preview_figures

LABEL = (
    'synthetic: stand-in bodies (not SKEL); ASSUMED artefact amplitudes, not measured; oracle reference-hold '
    'calibration and simulator holds (true bone poses): TRACKING-ONLY; learning slice M8b'
)
COLUMNS = ['rx_rad', 'ry_rad', 'rz_rad', 'tx_m', 'ty_m', 'tz_m']
FILES = ['curves.csv', 'targets.csv', 'holds.csv', 'errors.csv', 'summary.csv']
METHODS = ['kabsch', 'prior_0', 'holds_only_0', 'prior_1', 'holds_only_1', 'prior_3', 'holds_only_3']


def twists(n: int, scale: float = 0.01) -> np.ndarray:
    return scale * np.sin(np.linspace(0.0, 3.0, n))[:, None] * np.array([1, -1, 0.5, 0.3, -0.3, 0.1])


def fake_preview(folder, body='standin_004'):
    """A body folder as python -m calibrated_kabsch preview writes it, with made-up numbers."""
    out = folder / body
    out.mkdir(parents=True)
    grid = np.arange(0.0, 121.0, 1.0)
    holds = [(0, 0.0), (3, 90.0), (1, 30.0), (2, 60.0)]  # the reference hold, then 90, 30, 60 deg
    curves, targets, hold_rows = [], [], []
    for seg in ('FEMUR', 'TIBIA'):
        for curve in ('prior_mean', 'prior_sd', 'prior_3_mean', 'prior_3_sd', 'holds_only_3_mean'):
            frame = pd.DataFrame(twists(len(grid)), columns=COLUMNS).assign(segment=seg, curve=curve, flexion_deg=grid)
            curves.append(frame)
        flexion = np.linspace(0.0, 90.0, 40)
        targets.append(
            pd.DataFrame(twists(40), columns=COLUMNS).assign(
                segment=seg, motion='exam', frame=range(40), flexion_deg=flexion
            )
        )
        hold_rows.append(
            pd.DataFrame(twists(4), columns=COLUMNS).assign(
                segment=seg, hold=[h for h, _ in holds], rank=[0, 1, 2, 3], flexion_deg=[f for _, f in holds]
            )
        )
    errors, summary = [], []
    for motion in ('exam', 'random'):
        for method in METHODS:
            frame = pd.DataFrame({'motion': motion, 'method': method, 'holds': 0, 'frame': range(30)})
            frame['time_s'] = frame['frame'] / 10.0
            frame['status'] = 'OK'
            frame['true_flexion_deg'] = np.linspace(0, 90, 30)
            for dof in knee_angles.DOF:
                frame[dof] = np.sin(frame['time_s'])
            errors.append(frame)
            summary += [
                {'motion': motion, 'method': method, 'holds': 0, 'dof': dof, 'median_abs': 0.5, 'p95_abs': 1.0}
                for dof in knee_angles.DOF
            ]
    tables = {
        'curves': pd.concat(curves),
        'targets': pd.concat(targets),
        'holds': pd.concat(hold_rows),
        'errors': pd.concat(errors),
        'summary': pd.DataFrame(summary),
    }
    for name, table in tables.items():
        table.to_csv(out / f'{name}.csv', index=False)
    meta = {
        'label': LABEL,
        'dataset': 'standin_pop64',
        'body_id': body,
        'family': 'linear_rigid+nonuniform',
        'fit': {'n_bodies': 48, 'flexion_range_deg': [0.0, 95.0]},
        'holds': [{'index': h, 'frames': [0, 9], 'flexion_deg': f} for h, f in holds],
        'holds_k': [0, 1, 3],
        'holds_k_asked': [0, 1, 3, 5],
        'extra_hold_order_deg': [90.0, 30.0, 60.0, 110.0, 15.0],
        'curve_holds': 3,
        'methods': METHODS,
        'files': FILES,
    }
    (out / PREVIEW_JSON).write_text(json.dumps(meta))
    return out


def test_writes_both_pngs(tmp_path):
    out = fake_preview(tmp_path)
    written = write_preview_figures(out)
    assert written == [out / CORRECTION_PNG, out / FLEXION_ERROR_PNG]
    assert all(path.stat().st_size > 10_000 for path in written)


def test_every_figure_carries_the_labels_and_the_holds_note(tmp_path, monkeypatch):
    texts = []
    monkeypatch.setattr(preview.plt, 'close', lambda fig: texts.append(' '.join(t.get_text() for t in fig.texts)))
    write_preview_figures(fake_preview(tmp_path))
    assert len(texts) == 2
    for text in texts:
        text = text.replace('\n', ' ')
        for word in (
            'synthetic',
            'ASSUMED',
            'TRACKING-ONLY',
            'K asked [0, 1, 3, 5]',
            '3 extra holds, so K = [0, 1, 3]',
        ):
            assert word in text
        assert 'K = 3: the reference + 3 holds at first-pass flexion 0, 90, 30, 60 deg' in text
    assert 'OUT_OF_FLEX_BAND for the prior + reference + 3 holds (band 0 to 95 deg' in texts[0].replace('\n', ' ')
    assert 'flagged OUT_OF_FLEX_BAND' in texts[1].replace('\n', ' ')


def test_folders_from_before_step_6_are_refused(tmp_path):
    """M8c step 6 changed what K means (extra holds besides the reference hold): older folders are not drawn."""
    out = fake_preview(tmp_path)
    meta = json.loads((out / PREVIEW_JSON).read_text())
    del meta['extra_hold_order_deg']
    (out / PREVIEW_JSON).write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='before M8c step 6'):
        write_preview_figures(out)


def test_the_band_comes_from_preview_json(tmp_path, monkeypatch):
    out = fake_preview(tmp_path)
    meta = json.loads((out / PREVIEW_JSON).read_text())
    meta['bands'] = {'prior_3': {'kind': 'flexion_band', 'intervals_deg': [[-2.0, 110.0]]}}
    (out / PREVIEW_JSON).write_text(json.dumps(meta))
    texts = []
    monkeypatch.setattr(preview.plt, 'close', lambda fig: texts.append(' '.join(t.get_text() for t in fig.texts)))
    write_preview_figures(out)
    assert 'band -2 to 110 deg' in texts[0].replace('\n', ' ')


def test_outside_and_flagged_spans():
    assert preview.outside([[10.0, 50.0]], 0.0, 120.0) == [(0.0, 10.0), (50.0, 120.0)]
    assert preview.outside([[0.0, 30.0], [60.0, 90.0]], 0.0, 120.0) == [(30.0, 60.0), (90.0, 120.0)]
    assert preview.outside([[-5.0, 130.0]], 0.0, 120.0) == []
    part = pd.DataFrame(
        {
            'time_s': np.arange(6) / 10.0,
            'flags': ['OUT_OF_FLEX_BAND', 'OUT_OF_FLEX_BAND', np.nan, '', 'OUT_OF_FLEX_BAND', ''],
        }
    )
    spans = preview.flagged_spans(part)
    assert len(spans) == 2
    np.testing.assert_allclose(spans, [(-0.05, 0.15), (0.35, 0.45)])
    assert preview.flagged_spans(part.drop(columns='flags')) == []


def test_missing_numbers_are_explained(tmp_path):
    with pytest.raises(ValueError, match='python -m calibrated_kabsch preview'):
        read_preview(tmp_path)


def test_cli_draws_saved_numbers(tmp_path, capsys):
    fake_preview(tmp_path)
    cli.main(['preview', '--body', 'standin_004', '--out', str(tmp_path), '--saved'])  # dataset: the default
    assert f'Wrote {tmp_path / "standin_004" / FLEXION_ERROR_PNG}' in capsys.readouterr().out


@pytest.mark.slow
def test_cli_computes_in_its_own_process_and_draws(tmp_path, capsys):
    """Generate a tiny dataset, then python -m knee_viz preview computes the numbers and draws them."""
    from calibrated_kabsch.data import dataset
    from calibrated_kabsch.sim import generate as gen
    from calibrated_kabsch.sim.dataset_config import config_from_dict

    config = {
        'name': 'tiny_viz_preview',
        'label': 'synthetic: stand-in bodies (not SKEL); ASSUMED artefact amplitudes, not measured',
        'generator': 'standin',
        'n_bodies': 3,
        'motions': ['knee_bend'],
        'mixes': [['linear_rigid']],
        'n_tattoos_per_segment': 4,
        'split': {'test_fraction': 0.34, 'seed': 0},
    }
    folder = gen.generate(config_from_dict(config), tmp_path / 'tiny', workers=1)
    rows = dataset.read_manifest(folder).shards
    body = rows.loc[rows['split_tags'].str.contains('body:test'), 'body_id'].iloc[0]
    cli.main(['preview', str(folder), '--body', body, '--out', str(tmp_path / 'out')])
    assert (tmp_path / 'out' / body / CORRECTION_PNG).exists()
    assert f'Wrote {tmp_path / "out" / body / FLEXION_ERROR_PNG}' in capsys.readouterr().out
