"""Motion table loader (sim/motion_table.py) and presets (sim/motion_presets.py)."""

import itertools
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from calibrated_kabsch.data import io
from calibrated_kabsch.sim import motion_presets, standin
from calibrated_kabsch.sim.motion_table import (
    FILE_COLUMNS,
    MOTION_COLUMNS,
    motion_table_array,
    read_motion_csv,
    validate_motion_table,
    write_motion_csv,
)

SCREW_HOME_CSV = Path(__file__).parent / 'data' / 'screw_home.csv'  # recorded before screw_home_supine was added
ON_CI = os.environ.get('CI', '').lower() == 'true'


def small_table() -> pd.DataFrame:
    """Three frames: the zero reference row, then some motion in every column."""
    table = motion_presets.empty_table(3)
    table.loc[1:, 'flexion_deg'] = [10.0, 20.0]
    table.loc[1:, 'varus_deg'] = [1.0, -1.0]
    table.loc[1:, 'hip_flex_deg'] = [5.0, 10.0]
    table.loc[2, 'hand_press'] = 1.0
    return table


def test_valid_table_keeps_values_and_column_order():
    clean = validate_motion_table(small_table())
    assert list(clean.columns) == list(FILE_COLUMNS)
    assert clean['flexion_deg'].tolist() == [0.0, 10.0, 20.0]


def test_hand_press_is_optional_and_defaults_to_zero():
    table = small_table().drop(columns='hand_press')
    assert validate_motion_table(table)['hand_press'].tolist() == [0.0, 0.0, 0.0]


@pytest.mark.parametrize(
    'break_table, message',
    [
        (lambda t: t.drop(columns='ap_mm'), 'missing the columns'),
        (lambda t: t.assign(ml_mm=[0.0, np.nan, 1.0]), 'non-finite'),
        (lambda t: t.assign(frame=[0, 2, 2]), 'increase strictly'),
        (lambda t: t.assign(hand_press=[0.0, 0.5, 1.0]), 'hand_press must be 0 or 1'),
        (lambda t: t.assign(ie_deg=[3.0, 0.0, 0.0]), 'Row 0 is the reference pose'),
        (lambda t: t.assign(hand_press=[1.0, 0.0, 0.0]), 'Row 0 is the reference pose'),
    ],
)
def test_invalid_tables_are_rejected_with_a_clear_message(break_table, message):
    with pytest.raises(ValueError, match=message):
        validate_motion_table(break_table(small_table()))


def test_csv_round_trip(tmp_path):
    table = motion_presets.random_motion(seed=4)
    path = write_motion_csv(table, tmp_path / 'motion.csv')
    assert np.allclose(read_motion_csv(path).to_numpy(dtype=float), table.to_numpy(dtype=float), rtol=0, atol=1e-8)


def test_npz_array_keeps_every_motion_column():
    table = motion_presets.exam()
    motion_array = motion_table_array(table)
    assert motion_array.shape == (len(table), 10)
    assert np.array_equal(motion_array, table[list(MOTION_COLUMNS)].to_numpy(dtype=float))


@pytest.mark.parametrize('name', sorted(motion_presets.PRESETS))
def test_every_preset_is_a_valid_table(name):
    table = motion_presets.make_preset(name, seed=1)
    assert validate_motion_table(table).equals(table)
    assert len(table) > 1


def test_knee_bend_preset_is_todays_export():
    table = motion_presets.knee_bend()
    assert len(table) == standin.N_POSES == 46
    assert np.array_equal(table['flexion_deg'].to_numpy(), np.linspace(0.0, standin.MAX_DEG, standin.N_POSES))
    others = table[[c for c in MOTION_COLUMNS if c != 'flexion_deg']].to_numpy()
    assert not others.any()


def test_knee_bend_preset_matches_the_skel_export(skel_npz_path):
    """Same flexion as the SKEL export on disk, which stores knee_deg as float32."""
    npz = io.load_npz(skel_npz_path)
    flexion_deg = motion_presets.knee_bend()['flexion_deg'].to_numpy()
    assert np.array_equal(flexion_deg.astype(np.float32), npz['knee_deg'])


def test_exam_presses_during_every_stress_test_only():
    table = motion_presets.exam()
    stressed = (table[['varus_deg', 'ie_deg', 'ap_mm']].abs().to_numpy() > 0).any(axis=1)
    pressed = table['hand_press'].to_numpy() == 1.0
    assert not (stressed & ~pressed).any()  # every stressed frame is pressed
    for column, amplitude in motion_presets.EXAM_STRESS_AMPLITUDE.items():
        peak = table[column].abs().max()
        assert 0.0 < peak <= amplitude  # the half-sine envelope keeps the peak at or below the amplitude


def test_exam_heel_slide_can_be_switched_off():
    heel_slide, fixed_hip = motion_presets.exam(), motion_presets.exam(hip_per_knee=0.0)
    assert np.allclose(heel_slide['hip_flex_deg'], 0.5 * heel_slide['flexion_deg'])
    assert not fixed_hip['hip_flex_deg'].any()
    assert fixed_hip.drop(columns='hip_flex_deg').equals(heel_slide.drop(columns='hip_flex_deg'))


def test_screw_home_rotation_follows_the_first_20_degrees():
    table = motion_presets.screw_home()
    flexion_deg, ie_deg = table['flexion_deg'].to_numpy(), table['ie_deg'].to_numpy()
    beyond_range = flexion_deg >= motion_presets.SCREW_HOME_RANGE_DEG
    assert np.allclose(ie_deg[beyond_range], motion_presets.SCREW_HOME_DEG)
    assert (ie_deg[~beyond_range] < motion_presets.SCREW_HOME_DEG).all()


def test_screw_home_is_unchanged():
    """Byte for byte locally; with CI=true within the last bits, because Linux and macOS math libraries differ
    (the rule of tests/regression/test_regression.py)."""
    table = motion_presets.screw_home()
    recorded = pd.read_csv(SCREW_HOME_CSV, float_precision='round_trip')
    assert list(table.columns) == list(recorded.columns)
    if ON_CI:
        np.testing.assert_allclose(table.to_numpy(float), recorded.to_numpy(float), rtol=1e-9, atol=1e-12)
    else:
        assert table.to_numpy().tobytes() == recorded.to_numpy().tobytes()


def test_screw_home_supine_keeps_the_knee_path_and_flexes_the_hip():
    supine, plain = motion_presets.screw_home_supine(), motion_presets.screw_home()
    assert supine.drop(columns='hip_flex_deg').equals(plain.drop(columns='hip_flex_deg'))
    assert np.allclose(supine['hip_flex_deg'], motion_presets.EXAM_HIP_PER_KNEE * plain['flexion_deg'])
    assert supine['hip_flex_deg'].max() == 0.5 * plain['flexion_deg'].max()
    assert motion_presets.make_preset('screw_home_supine').equals(supine)


def test_random_preset_is_seeded_and_within_limits():
    first, again, other = (motion_presets.random_motion(seed=s) for s in (7, 7, 8))
    assert first.equals(again) and not first.equals(other)
    for column, limit in motion_presets.RANDOM_LIMITS.items():
        assert np.isclose(first[column].abs().max(), limit)  # each curve is scaled to its limit
    assert (first['flexion_deg'] >= 0).all()


def test_load_motion_takes_a_preset_or_a_csv(tmp_path):
    table, name = motion_presets.load_motion('screw_home')
    assert name == 'screw_home'
    path = write_motion_csv(table, tmp_path / 'my_motion.csv')
    from_csv, csv_name = motion_presets.load_motion(str(path))
    assert csv_name == 'my_motion' and len(from_csv) == len(table)
    with pytest.raises(ValueError, match='neither a motion preset'):
        motion_presets.load_motion('no_such_thing')


def test_calibration_holds_stay_still_at_each_flexion():
    table = motion_presets.calibration_holds()
    groups = motion_presets.calibration_hold_frames()
    assert len(groups) == len(motion_presets.CALIBRATION_HOLD_FLEXIONS_DEG)
    assert groups[0][0] == 0 and groups[-1][-1] == len(table) - 1  # starts and ends in a hold
    for frames, flexion in zip(groups, motion_presets.CALIBRATION_HOLD_FLEXIONS_DEG, strict=True):
        assert len(frames) == round(motion_presets.CALIBRATION_HOLD_S * 10)
        assert np.allclose(table.loc[frames, 'flexion_deg'], flexion)
        assert np.allclose(table.loc[frames, 'hip_flex_deg'], 0.5 * flexion)  # heel slide as in exam
    between = sorted(set(range(len(table))) - {f for frames in groups for f in frames})
    assert len(between) == 3 * round(motion_presets.CALIBRATION_MOVE_S * 10)
    others = [c for c in table.columns if c not in ('frame', 'flexion_deg', 'hip_flex_deg')]
    assert not table[others].to_numpy().any()  # no stress, no hand press


def test_calibration_holds_frame_zero_is_the_exam_rest_pose():
    holds, exam = motion_presets.calibration_holds(), motion_presets.exam()
    assert holds.iloc[0].equals(exam.iloc[0])


def test_calibration_holds_settings_can_change():
    flexions = (0.0, 45.0)
    table = motion_presets.calibration_holds(fps=20.0, hip_per_knee=0.0, flexions_deg=flexions, hold_s=0.5, move_s=1.0)
    groups = motion_presets.calibration_hold_frames(fps=20.0, flexions_deg=flexions, hold_s=0.5, move_s=1.0)
    assert [len(frames) for frames in groups] == [10, 10] and len(table) == 40
    assert np.allclose(table.loc[groups[1], 'flexion_deg'], 45.0) and not table['hip_flex_deg'].any()
    with pytest.raises(ValueError, match='at least one flexion'):
        motion_presets.calibration_hold_phases(flexions_deg=())
    with pytest.raises(ValueError, match='above 0 s'):
        motion_presets.calibration_hold_phases(hold_s=0.0)
    with pytest.raises(ValueError, match='must be at 0 deg'):
        motion_presets.calibration_hold_phases(flexions_deg=(10.0, 45.0))


def test_phase_frames_cover_the_preset_frames():
    exam_ranges = motion_presets.phase_frames(motion_presets.EXAM_PHASES, 10.0)
    assert [name for name, _, _ in exam_ranges] == [phase[0] for phase in motion_presets.EXAM_PHASES]
    assert exam_ranges[0][1] == 0 and exam_ranges[-1][2] == len(motion_presets.exam())
    assert all(previous[2] == current[1] for previous, current in itertools.pairwise(exam_ranges))
    holds = motion_presets.phase_frames(motion_presets.calibration_hold_phases(), 10.0)
    assert [list(range(a, b)) for name, a, b in holds if name.startswith('hold')] == (
        motion_presets.calibration_hold_frames()
    )


def test_hip_presets_hold_still_and_keep_the_heel_on_the_table():
    holds, path = motion_presets.hip_holds(), motion_presets.knee_hip()
    frames = motion_presets.preset_hold_frames('hip_holds')
    for pose, still in zip(motion_presets.HIP_HOLD_POSES_DEG, frames, strict=True):
        angles = holds.loc[still, ['flexion_deg', 'hip_flex_deg']]
        np.testing.assert_allclose(angles, [pose] * len(still))
    assert len(path) == 120 and path['hip_flex_deg'].max() == pytest.approx(85)
    for table in (holds, path):
        assert (table['hip_flex_deg'] >= table['flexion_deg'] / 2 - 1e-9).all()
        others = table.drop(columns=['frame', 'flexion_deg', 'hip_flex_deg'])
        assert (others == holds.iloc[0][others.columns]).all().all()  # nothing else moves
    speed = np.abs(np.diff(path[['flexion_deg', 'hip_flex_deg']], axis=0)).max() * motion_presets.PRESET_FPS
    assert speed < 50  # deg/s
    with pytest.raises(ValueError, match='rest pose'):
        motion_presets.pose_path(((10, 0), (20, 0)), 1.0, 1.0, 10.0)
