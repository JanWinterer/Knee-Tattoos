"""python -m knee_viz artefacts: one PNG per artefact family from saved figure data, labelled synthetic
and ASSUMED (plots/artefacts.py), computed by python -m calibrated_kabsch artefacts in its own process."""

import json

import numpy as np
import pandas as pd
import pytest

from calibrated_kabsch import paths
from knee_viz import cli
from knee_viz.plots.artefacts import (
    ARTEFACTS_JSON,
    CURVES_CSV,
    family_label,
    read_artefact_data,
    write_artefact_figures,
)

CONFIGS = paths.REPO / 'configs' / 'artefacts'
LABEL = 'synthetic: stand-in bodies (not SKEL), right leg; ASSUMED artefact amplitudes, not measured'


def fake_data(folder, tissue_link=False):
    """Hand-made figure data: one skin family on two panels, one holds family with points."""
    rows = []
    for body in ('standin_000', 'standin_001', 'standin_002'):
        for segment in ('FEMUR', 'TIBIA'):
            for x in np.linspace(0, 90, 10):
                rows.append(
                    ['hysteresis', body, segment, 'flexion', 'line', 'flexion_deg', x, 'patch_displacement_mm', x / 10]
                )
                rows.append(
                    ['hysteresis', body, segment, 'time', 'line', 'time_s', x / 10, 'patch_displacement_mm', 1.0]
                )
            for x in (0, 30, 60, 90):
                rows.append(
                    [
                        'frame_error_d0',
                        body,
                        segment,
                        'hold_rotation',
                        'points',
                        'hold_flexion_deg',
                        x,
                        'rotation_error_deg',
                        2.0,
                    ]
                )
    pd.DataFrame(rows, columns=['family', 'body_id', 'segment', 'panel', 'style', 'x_name', 'x', 'y_name', 'y']).to_csv(
        folder / CURVES_CSV, index=False
    )
    label = 'ASSUMED amplitudes, not measured' + ('; ASSUMED tissue link' if tissue_link else '')
    families = {
        'hysteresis': {'kind': 'skin', 'params': {'rotation_deg': 1.0, 'tissue_link': tissue_link}, 'label': label},
        'frame_error_d0': {
            'kind': 'holds',
            'params': {'rotation_sd_deg': 2.0},
            'label': 'ASSUMED amplitudes, not measured',
        },
    }
    (folder / ARTEFACTS_JSON).write_text(json.dumps({'label': LABEL, 'families': families}))
    return folder


def test_one_png_per_family(tmp_path):
    written = write_artefact_figures(fake_data(tmp_path))
    assert [p.name for p in written] == ['hysteresis.png', 'frame_error_d0.png']
    assert all(p.stat().st_size > 10_000 for p in written)


def test_labels_say_synthetic_assumed_and_tissue_link(tmp_path):
    curves, meta = read_artefact_data(fake_data(tmp_path, tissue_link=True))
    assert 'synthetic' in meta['label'] and 'ASSUMED' in meta['label']
    text = family_label(meta, 'hysteresis')
    assert 'ASSUMED tissue link' in text and 'tissue_link True' in text
    assert 'ASSUMED tissue link' not in family_label(meta, 'frame_error_d0')


def test_missing_data_is_explained(tmp_path):
    with pytest.raises(ValueError, match='python -m calibrated_kabsch artefacts'):
        read_artefact_data(tmp_path)


def test_cli_draws_saved_data_with_curves(tmp_path, capsys):
    cli.main(['artefacts', '--curves', str(fake_data(tmp_path))])
    assert f'Wrote {tmp_path / "hysteresis.png"}' in capsys.readouterr().out


def test_cli_refuses_configs_together_with_curves(tmp_path):
    with pytest.raises(SystemExit, match='not both'):
        cli.main(['artefacts', str(CONFIGS / 'press.json'), '--curves', str(tmp_path)])


def test_file_names_match_the_writer():
    """knee_viz keeps its own copy of the file names (it may not import sim); the test may."""
    from calibrated_kabsch.sim.artefacts import curves

    assert (CURVES_CSV, ARTEFACTS_JSON) == (curves.CURVES_CSV, curves.ARTEFACTS_JSON)


def test_cli_needs_a_config_or_curves():
    with pytest.raises(SystemExit, match='family config'):
        cli.main(['artefacts'])


def test_cli_computes_in_its_own_process_and_draws(tmp_path, capsys):
    cli.main(['artefacts', str(CONFIGS / 'hip_driven.json'), '--out', str(tmp_path), '--bodies', '1'])
    assert (tmp_path / CURVES_CSV).exists() and (tmp_path / 'hip_driven.png').exists()
    assert f'Wrote {tmp_path / "hip_driven.png"}' in capsys.readouterr().out
