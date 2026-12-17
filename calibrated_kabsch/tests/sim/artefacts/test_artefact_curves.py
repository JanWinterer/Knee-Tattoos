"""Figure data of the artefact families (sim/artefacts/curves.py) and `python -m calibrated_kabsch artefacts`."""

import json

import numpy as np
import pandas as pd
import pytest

from calibrated_kabsch import cli, paths
from calibrated_kabsch.sim.artefacts.curves import (
    CURVE_COLUMNS,
    FIGURE_LABEL,
    HIP_MAX_DEG,
    KNEE_MAX_DEG,
    figure_motion,
    write_curves,
)
from calibrated_kabsch.sim.motion_presets import CALIBRATION_HOLD_FLEXIONS_DEG

CONFIGS = paths.REPO / 'configs' / 'artefacts'
SOME = ['hip_driven', 'hysteresis', 'press', 'dropout', 'depth_noise_d456', 'frame_error_d0']


def test_figure_motion_moves_knee_then_hip():
    table, phases = figure_motion()
    knee, hip, press = (table[c].to_numpy() for c in ('flexion_deg', 'hip_flex_deg', 'hand_press'))
    assert knee[0] == hip[0] == press[0] == 0
    assert knee.max() == pytest.approx(KNEE_MAX_DEG) and np.all(hip[phases == 'knee'] == 0)
    assert hip.max() == pytest.approx(HIP_MAX_DEG) and np.all(knee[phases == 'hip'] == 0)
    assert np.all(press[phases == 'pause'] == 1) and np.all(press[phases != 'pause'] == 0)


@pytest.fixture(scope='module')
def curves(tmp_path_factory):
    out = tmp_path_factory.mktemp('artefacts')
    written = write_curves([CONFIGS / f'{name}.json' for name in SOME], out, n_bodies=1, seed=0)
    assert [p.name for p in written] == ['curves.csv', 'artefacts.json']
    return pd.read_csv(written[0]), json.loads(written[1].read_text())


def test_curves_have_every_family_panel_and_label(curves):
    data, meta = curves
    assert list(data.columns) == CURVE_COLUMNS
    assert set(data['family']) == set(SOME) == set(meta['families'])
    assert meta['label'] == FIGURE_LABEL and 'synthetic' in FIGURE_LABEL and 'ASSUMED' in FIGURE_LABEL
    assert all('ASSUMED' in f['label'] for f in meta['families'].values())
    assert [b['body_id'] for b in meta['bodies']] == ['standin_000']
    panels = data.groupby('family')['panel'].unique().map(set).to_dict()
    assert panels['hip_driven'] == {'flexion', 'hip'}
    assert panels['hysteresis'] == {'flexion', 'time'}
    assert panels['press'] == {'flexion', 'time'}
    assert panels['dropout'] == {'time'}
    assert panels['depth_noise_d456'] == {'flexion', 'depth'}
    assert panels['frame_error_d0'] == {'hold_rotation', 'hold_translation'}
    assert set(data['segment']) == {'FEMUR', 'TIBIA'}


def test_curve_values(curves):
    data, _ = curves

    def y(family, panel):
        return data[(data['family'] == family) & (data['panel'] == panel)]

    assert np.all(y('hip_driven', 'flexion')['y'] == 0.0)  # the hip is still while the knee bends
    assert y('hip_driven', 'hip')['y'].max() > 0.5  # mm
    hysteresis = y('hysteresis', 'flexion')
    assert hysteresis.groupby('segment')['y'].first().eq(0.0).all()  # zero at pose 0
    holds = y('frame_error_d0', 'hold_rotation')
    assert sorted(set(holds['x'])) == list(CALIBRATION_HOLD_FLEXIONS_DEG)
    assert np.all(y('frame_error_d0', 'hold_translation')['y'] < 1e-9)  # a rotation about the frame origin
    assert y('depth_noise_d456', 'depth')['y'].between(0.0, 5.0).all()


def test_cli_artefacts_writes_the_figure_data(tmp_path, capsys):
    cli.main(['artefacts', str(CONFIGS / 'nonuniform.json'), '--out', str(tmp_path), '--bodies', '1'])
    assert (tmp_path / 'curves.csv').exists() and (tmp_path / 'artefacts.json').exists()
    assert f'Wrote {tmp_path / "curves.csv"}' in capsys.readouterr().out


def test_cli_artefacts_refuses_a_bad_config(tmp_path):
    bad = tmp_path / 'bad.json'
    bad.write_text(json.dumps({'family': 'nonuniform', 'label': 'measured', 'params': {}, 'notes': {}}))
    with pytest.raises(SystemExit, match='ASSUMED'):
        cli.main(['artefacts', str(bad), '--out', str(tmp_path)])
