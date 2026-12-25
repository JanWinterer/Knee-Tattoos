"""Ready-made motion tables for the 6-DOF generator (see sim/motion_table.py for the columns).

    knee_bend   today's SKEL export: 46 frames, flexion 0 to 90 deg, everything else 0
    exam        a knee examination modelled on the phases of sim/scenario.py: flexion sweep, rotation stress
                and drawer at 90 deg, varus/valgus stress and drawer at 20 deg, with the hand pressing
                during every stress test and the hip flexing by half the knee flexion (heel slide)
    screw_home  flexion 0 -> 90 -> 0 with internal rotation coupled to the first 20 deg of flexion, so the
                tibia rotates externally in the last 20 deg of extension
    screw_home_supine  the knee path of screw_home with the hip flexing by half the knee flexion, as in exam:
                supine knee replacement keeps the foot on the table, so the hip flexes with the knee
               ; the strict-placement datasets use it in place of screw_home
    random      smooth random curves for all nine angles and shifts, within amplitude limits, from a seed
    calibration_holds  still holds at 0, 30, 60 and 90 deg flexion joined by smooth moves, hip flexing by half
                the knee flexion as in exam: the calibration poses of a multi-pose calibration
                (core/calibration/multi_pose/); calibration_hold_frames gives each hold's frames
    hip_holds   still holds at HIP_HOLD_POSES_DEG, where the hip does not follow the knee: the extra holds of a
                correction that knows the hip angle
    knee_hip    a slow path through KNEE_HIP_PATH_DEG, knee and hip on their own, none of its corners a hold

In the last two the hip is never below half the knee flexion: lower, the heel would have to go through the table.

ASSUMED: every amplitude in this file (stress sizes, the screw-home rotation, the random limits) is a
choice made for testing the estimator, not a measured value. The exam stress sizes for rotation and
varus/valgus are taken from sim/scenario.py STRESS_AMPLITUDE, which is itself a plausible guess.
PRESET_NOTE says so and goes into the metadata of every output.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from calibrated_kabsch.sim.motion_table import (
    FILE_COLUMNS,
    HIP_COLUMNS,
    KNEE_COLUMNS,
    PRESS_COLUMN,
    read_motion_csv,
    validate_motion_table,
)
from calibrated_kabsch.sim.scenario import STRESS_AMPLITUDE

PRESET_NOTE = 'motion preset amplitudes are ASSUMED for testing, not measured'

# Same as scripts/knee_bend_export.py and sim/standin.py: 46 poses, 0, 2, 4, ..., 90 deg.
KNEE_BEND_FRAMES = 46
KNEE_BEND_MAX_DEG = 90.0

# ASSUMED drawer amplitude for the exam preset (mm); the rotation and varus amplitudes come from scenario.py.
EXAM_DRAWER_MM = 5.0
EXAM_STRESS_AMPLITUDE = {
    'ie_deg': STRESS_AMPLITUDE['ie'],
    'varus_deg': STRESS_AMPLITUDE['varus'],
    'ap_mm': EXAM_DRAWER_MM,
}
EXAM_PHASES = [  # (name, duration in s, flexion at start in deg, flexion at end in deg, stressed column)
    ('reference hold', 1.0, 0.0, 0.0, None),
    ('flexion sweep 0 -> 90', 3.0, 0.0, 90.0, None),
    ('rotation stress at 90', 2.0, 90.0, 90.0, 'ie_deg'),
    ('drawer at 90', 2.0, 90.0, 90.0, 'ap_mm'),
    ('extend 90 -> 20', 2.5, 90.0, 20.0, None),
    ('varus/valgus stress at 20', 2.0, 20.0, 20.0, 'varus_deg'),
    ('drawer at 20', 2.0, 20.0, 20.0, 'ap_mm'),
    ('extend 20 -> 0', 1.0, 20.0, 0.0, None),
    ('hold', 0.5, 0.0, 0.0, None),
]
EXAM_HIP_PER_KNEE = 0.5  # heel slide: the hip flexes by half the knee flexion, as in scenario.leg_poses

# Calibration holds (plan choice C2 of docs/MULTI_POSE_CALIBRATION.md): ASSUMED test settings.
CALIBRATION_HOLD_FLEXIONS_DEG = (0.0, 30.0, 60.0, 90.0)
CALIBRATION_HOLD_S = 1.0  # duration of each still hold
CALIBRATION_MOVE_S = 1.5  # duration of each move between holds

# Knee and hip flexion (deg) moved on their own: ASSUMED test settings, hip >= half the knee flexion (heel on the table).
HIP_HOLD_POSES_DEG = ((0.0, 0.0), (0.0, 45.0), (45.0, 45.0), (90.0, 90.0))
KNEE_HIP_PATH_DEG = ((0.0, 0.0), (0.0, 60.0), (60.0, 85.0), (90.0, 60.0), (40.0, 25.0), (10.0, 60.0), (0.0, 0.0))
KNEE_HIP_MOVE_S = 2.0  # slow, so that the skin slide that grows with speed stays small

# ASSUMED screw-home size: internal rotation reached after the first 20 deg of flexion.
SCREW_HOME_DEG = 5.0
SCREW_HOME_RANGE_DEG = 20.0

# ASSUMED limits of the random preset: the largest absolute value of each column.
RANDOM_LIMITS = {
    'flexion_deg': 90.0,
    'varus_deg': 5.0,
    'ie_deg': 10.0,
    'ml_mm': 3.0,
    'ap_mm': 5.0,
    'pd_mm': 2.0,
    'hip_flex_deg': 30.0,
    'hip_add_deg': 5.0,
    'hip_rot_deg': 5.0,
}
RANDOM_WAVES = 3  # sine waves summed per column
RANDOM_CYCLES = (0.5, 2.0)  # ASSUMED range of each wave's frequency, in cycles over the whole sequence


def cosine_ease(start: float, end: float, progress: np.ndarray) -> np.ndarray:
    """Smooth move from start to end with zero speed at both ends.

    Args:
        start, end: values at progress 0 and 1.
        progress: (n,) numbers in [0, 1].

    Returns:
        (n,) values between start and end.
    """
    progress = np.clip(progress, 0.0, 1.0)
    return start + (end - start) * 0.5 * (1.0 - np.cos(np.pi * progress))


def stress_wave(amplitude: float, progress: np.ndarray) -> np.ndarray:
    """Two back-and-forth cycles that start and end at 0, as in sim/scenario.py.

    Args:
        amplitude: peak value (deg or mm).
        progress: (n,) numbers in [0, 1].

    Returns:
        (n,) values; a sine of two cycles under a half-sine envelope.
    """
    return amplitude * np.sin(2.0 * np.pi * 2.0 * progress) * np.sin(np.pi * progress)


def empty_table(n_frames: int) -> pd.DataFrame:
    """A table of n_frames rows with every column 0 and frames 0 .. n_frames-1.

    Args:
        n_frames: number of rows.

    Returns:
        DataFrame with the FILE_COLUMNS.
    """
    table = pd.DataFrame(0.0, index=range(n_frames), columns=list(FILE_COLUMNS))
    table['frame'] = np.arange(n_frames)
    return table


def knee_bend() -> pd.DataFrame:
    """Today's SKEL knee bend: 46 frames, flexion 0 to 90 deg in 2 deg steps, everything else 0.

    Returns:
        The validated motion table (46 rows).
    """
    table = empty_table(KNEE_BEND_FRAMES)
    table['flexion_deg'] = np.linspace(0.0, KNEE_BEND_MAX_DEG, KNEE_BEND_FRAMES)
    return validate_motion_table(table)


def exam(fps: float = 10.0, hip_per_knee: float = EXAM_HIP_PER_KNEE) -> pd.DataFrame:
    """A knee examination through EXAM_PHASES. Amplitudes are ASSUMED (module docstring).

    Args:
        fps: frames per second; the whole exam lasts 16 s.
        hip_per_knee: hip flexion per degree of knee flexion; 0.5 is a heel slide, 0 keeps the hip still
            (sim/tattoo_layout.py's fixed camera cannot see the thigh tattoos through a heel slide).

    Returns:
        The validated motion table.
    """
    flexion_parts, press_parts = [], []
    stress_parts = {column: [] for column in EXAM_STRESS_AMPLITUDE}
    for _name, duration_s, flexion_start, flexion_end, stressed_column in EXAM_PHASES:
        n_phase_frames = int(round(duration_s * fps))
        progress = np.arange(n_phase_frames) / (duration_s * fps)  # 0 at the first frame of the phase
        flexion_parts.append(cosine_ease(flexion_start, flexion_end, progress))
        press_parts.append(np.full(n_phase_frames, 1.0 if stressed_column else 0.0))
        for column, amplitude in EXAM_STRESS_AMPLITUDE.items():
            phase_amplitude = amplitude if column == stressed_column else 0.0
            stress_parts[column].append(stress_wave(phase_amplitude, progress))

    flexion_deg = np.concatenate(flexion_parts)
    table = empty_table(len(flexion_deg))
    table['flexion_deg'] = flexion_deg
    table['hip_flex_deg'] = hip_per_knee * flexion_deg
    table[PRESS_COLUMN] = np.concatenate(press_parts)
    for column, parts in stress_parts.items():
        table[column] = np.concatenate(parts)
    return validate_motion_table(table)


def calibration_hold_phases(
    flexions_deg=CALIBRATION_HOLD_FLEXIONS_DEG, hold_s: float = CALIBRATION_HOLD_S, move_s: float = CALIBRATION_MOVE_S
) -> list[tuple]:
    """Phases of the calibration holds: hold, move, hold, ..., hold.

    Args:
        flexions_deg: flexion of each hold, deg, in the order they are visited; the first must be 0.
        hold_s, move_s: durations of each hold and each move, s.

    Returns:
        List of (name, duration in s, flexion at start in deg, flexion at end in deg, hold index or None).
    """
    flexions_deg = [float(value) for value in flexions_deg]
    if not flexions_deg:
        raise ValueError('calibration holds need at least one flexion')
    if flexions_deg[0] != 0.0:
        raise ValueError(
            f'the first calibration hold must be at 0 deg (row 0 is the reference pose of every '
            f'motion table), got {flexions_deg[0]:g} deg'
        )
    if hold_s <= 0 or move_s <= 0:
        raise ValueError(f'hold and move durations must be above 0 s, got {hold_s} and {move_s}')
    phases = []
    for index, flexion in enumerate(flexions_deg):
        if index > 0:
            previous = flexions_deg[index - 1]
            phases.append((f'move {previous:g} -> {flexion:g}', move_s, previous, flexion, None))
        phases.append((f'hold at {flexion:g}', hold_s, flexion, flexion, index))
    return phases


def _phase_frame_counts(phases: list[tuple], fps: float) -> list[int]:
    return [int(round(duration_s * fps)) for _name, duration_s, *_rest in phases]


def phase_frames(phases: list[tuple], fps: float) -> list[tuple[str, int, int]]:
    """(name, first frame, end frame) of each phase, end exclusive, with the frame counts the presets use.

    Args:
        phases: EXAM_PHASES or calibration_hold_phases(...): tuples that start with (name, duration in s).
        fps: frames per second of the motion.
    """
    out, start = [], 0
    for (name, *_rest), n_phase_frames in zip(phases, _phase_frame_counts(phases, fps), strict=True):
        out.append((name, start, start + n_phase_frames))
        start += n_phase_frames
    return out


def calibration_holds(
    fps: float = 10.0,
    hip_per_knee: float = EXAM_HIP_PER_KNEE,
    flexions_deg=CALIBRATION_HOLD_FLEXIONS_DEG,
    hold_s: float = CALIBRATION_HOLD_S,
    move_s: float = CALIBRATION_MOVE_S,
) -> pd.DataFrame:
    """Still holds at each flexion of flexions_deg, joined by smooth moves; no stress, no hand press.

    Frame 0 is the extended rest pose when flexions_deg starts at 0, as in every other preset, so a trial
    made from this motion shares its world coordinates and tattoo sites with the exam.

    Args:
        fps: frames per second.
        hip_per_knee: hip flexion per degree of knee flexion; 0.5 as in exam (heel slide), 0 keeps the hip still.
        flexions_deg, hold_s, move_s: see calibration_hold_phases.

    Returns:
        The validated motion table. calibration_hold_frames(...) with the same arguments gives the frames of
        each hold.
    """
    phases = calibration_hold_phases(flexions_deg, hold_s, move_s)
    flexion_parts = []
    for (_name, duration_s, flexion_start, flexion_end, _hold), n_phase_frames in zip(
        phases, _phase_frame_counts(phases, fps), strict=True
    ):
        progress = np.arange(n_phase_frames) / (duration_s * fps)  # 0 at the first frame of the phase
        flexion_parts.append(cosine_ease(flexion_start, flexion_end, progress))
    flexion_deg = np.concatenate(flexion_parts)
    table = empty_table(len(flexion_deg))
    table['flexion_deg'] = flexion_deg
    table['hip_flex_deg'] = hip_per_knee * flexion_deg
    return validate_motion_table(table)


def calibration_hold_frames(
    fps: float = 10.0,
    flexions_deg=CALIBRATION_HOLD_FLEXIONS_DEG,
    hold_s: float = CALIBRATION_HOLD_S,
    move_s: float = CALIBRATION_MOVE_S,
) -> list[list[int]]:
    """Frames of each hold of calibration_holds(fps, ..., flexions_deg, hold_s, move_s), in hold order:
    the Trial.calib_poses of a trial made from that motion."""
    phases = calibration_hold_phases(flexions_deg, hold_s, move_s)
    return [
        list(range(start, end))
        for (_name, start, end), (*_rest, hold) in zip(phase_frames(phases, fps), phases, strict=True)
        if hold is not None
    ]


def screw_home(n_frames: int = 61, max_flexion_deg: float = 90.0) -> pd.DataFrame:
    """Flexion 0 -> max -> 0 with an ASSUMED screw-home rotation.

    Relative to the locked, fully extended reference pose, the tibia rotates internally by SCREW_HOME_DEG
    over the first SCREW_HOME_RANGE_DEG of flexion and stays there; on the way back it rotates externally
    in the last SCREW_HOME_RANGE_DEG of extension.

    Args:
        n_frames: number of frames (the turning point is in the middle).
        max_flexion_deg: flexion at the turning point.

    Returns:
        The validated motion table.
    """
    progress = np.linspace(0.0, 1.0, n_frames)
    # up and back down: progress 0 -> 0.5 -> 1 gives flexion 0 -> max -> 0
    flexion_deg = max_flexion_deg * 0.5 * (1.0 - np.cos(2.0 * np.pi * progress))
    unlocking = np.minimum(flexion_deg, SCREW_HOME_RANGE_DEG) / SCREW_HOME_RANGE_DEG  # 0 extended, 1 unlocked
    table = empty_table(n_frames)
    table['flexion_deg'] = flexion_deg
    table['ie_deg'] = cosine_ease(0.0, SCREW_HOME_DEG, unlocking)
    return validate_motion_table(table)


def screw_home_supine(
    n_frames: int = 61, max_flexion_deg: float = 90.0, hip_per_knee: float = EXAM_HIP_PER_KNEE
) -> pd.DataFrame:
    """screw_home with the hip flexing with the knee (foot on the table, as in exam).

    Args:
        n_frames, max_flexion_deg: as in screw_home.
        hip_per_knee: hip flexion per degree of knee flexion; 0.5 as in exam.

    Returns:
        The validated motion table: every knee column equal to screw_home's, hip_flex_deg coupled.
    """
    table = screw_home(n_frames, max_flexion_deg)
    table['hip_flex_deg'] = hip_per_knee * table['flexion_deg']
    return validate_motion_table(table)


def smooth_random_curve(rng: np.random.Generator, n_frames: int) -> np.ndarray:
    """A smooth random curve that is 0 at the first frame and has a largest absolute value of 1.

    Sum of RANDOM_WAVES sine waves with random weights, frequencies and phases; each wave has its value at
    the first frame subtracted so the curve starts at 0.

    Args:
        rng: random generator (seeded by the caller).
        n_frames: number of samples.

    Returns:
        (n_frames,) curve; all zeros if n_frames is 1.
    """
    progress = np.linspace(0.0, 1.0, n_frames)
    curve = np.zeros(n_frames)
    for _wave in range(RANDOM_WAVES):
        weight = rng.normal()
        cycles = rng.uniform(*RANDOM_CYCLES)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        curve += weight * (np.sin(2.0 * np.pi * cycles * progress + phase) - np.sin(phase))
    largest = np.abs(curve).max()
    return curve / largest if largest > 0 else curve


def pose_path(poses_deg, hold_s: float, move_s: float, fps: float) -> tuple[pd.DataFrame, list[list[int]]]:
    """Smooth moves from pose to pose, a still hold of hold_s at each, nothing but knee and hip flexion.

    Args:
        poses_deg: (knee flexion, hip flexion) of each pose, deg; the first must be (0, 0), the rest pose.
        hold_s, move_s: durations of each hold (0: none) and each move, s.
        fps: frames per second.

    Returns:
        The validated motion table and the frames of each hold.
    """
    if tuple(poses_deg[0]) != (0.0, 0.0):
        raise ValueError(f'the first pose must be the rest pose (0, 0), got {poses_deg[0]}')
    n_hold, n_move = int(round(hold_s * fps)), int(round(move_s * fps))
    parts, holds, start = [], [], 0
    for index, pose in enumerate(poses_deg):
        if index > 0:
            progress = np.arange(n_move) / n_move
            parts.append(
                np.column_stack([cosine_ease(a, b, progress) for a, b in zip(poses_deg[index - 1], pose, strict=True)])
            )
            start += n_move
        parts.append(np.tile(np.asarray(pose, dtype=float), (n_hold, 1)))
        holds.append(list(range(start, start + n_hold)))
        start += n_hold
    table = empty_table(start)
    table[['flexion_deg', 'hip_flex_deg']] = np.concatenate(parts)
    return validate_motion_table(table), holds


def hip_holds(fps: float = 10.0) -> pd.DataFrame:
    """Still holds at HIP_HOLD_POSES_DEG, timed as the calibration holds."""
    return pose_path(HIP_HOLD_POSES_DEG, CALIBRATION_HOLD_S, CALIBRATION_MOVE_S, fps)[0]


def knee_hip(fps: float = 10.0) -> pd.DataFrame:
    """The path through KNEE_HIP_PATH_DEG without a stop."""
    return pose_path(KNEE_HIP_PATH_DEG, 0.0, KNEE_HIP_MOVE_S, fps)[0]


def random_motion(seed: int = 0, n_frames: int = 60, limits: dict | None = None) -> pd.DataFrame:
    """Smooth random motion of all nine angles and shifts, within ASSUMED limits.

    Flexion uses the square of a random curve, so it is never negative. hand_press stays 0.

    Args:
        seed: random seed; the same seed gives the same table.
        n_frames: number of frames.
        limits: largest absolute value per column; defaults to RANDOM_LIMITS. Missing columns stay 0.

    Returns:
        The validated motion table.
    """
    limits = RANDOM_LIMITS if limits is None else limits
    rng = np.random.default_rng(seed)
    table = empty_table(n_frames)
    for column in KNEE_COLUMNS + HIP_COLUMNS:  # fixed order, so the seed always means the same curves
        curve = smooth_random_curve(rng, n_frames)
        if column == 'flexion_deg':
            curve = curve**2  # 0 at the first frame, never negative, largest value 1
        table[column] = limits.get(column, 0.0) * curve
    return validate_motion_table(table)


PRESETS = {
    'knee_bend': knee_bend,
    'exam': exam,
    'screw_home': screw_home,
    'screw_home_supine': screw_home_supine,
    'random': random_motion,
    'calibration_holds': calibration_holds,
    'hip_holds': hip_holds,
    'knee_hip': knee_hip,
}


PRESET_FPS = 10.0  # frame rate of make_preset's exam and calibration_holds
PRESET_PHASES = {'exam': EXAM_PHASES, 'calibration_holds': calibration_hold_phases()}  # presets with phases


def preset_phase_frames(name: str, fps: float = PRESET_FPS) -> list[tuple[str, int, int]] | None:
    """(name, first frame, end frame) of each phase of preset name at fps; None for a preset without phases."""
    return phase_frames(PRESET_PHASES[name], fps) if name in PRESET_PHASES else None


def preset_hold_frames(name: str) -> list[list[int]] | None:
    """Frames of each hold of make_preset(name), its Trial.calib_poses; None for a preset without holds."""
    if name == 'hip_holds':
        return pose_path(HIP_HOLD_POSES_DEG, CALIBRATION_HOLD_S, CALIBRATION_MOVE_S, PRESET_FPS)[1]
    return calibration_hold_frames(PRESET_FPS) if name == 'calibration_holds' else None


def make_preset(name: str, seed: int = 0) -> pd.DataFrame:
    """The motion table of a named preset.

    Args:
        name: one of PRESETS.
        seed: used by 'random' only.

    Returns:
        The validated motion table.
    """
    if name not in PRESETS:
        raise ValueError(f'Unknown motion preset {name!r}. Choose one of {sorted(PRESETS)} or give a CSV file.')
    if name == 'random':
        return random_motion(seed=seed)
    return PRESETS[name]()


def load_motion(preset_or_csv: str, seed: int = 0) -> tuple[pd.DataFrame, str]:
    """A motion table from a preset name or a CSV file, plus a short name for file names.

    Args:
        preset_or_csv: a name in PRESETS, or the path of a motion CSV.
        seed: used by the 'random' preset only.

    Returns:
        (table, motion_name). motion_name is the preset name, or the CSV file name without '.csv'.
    """
    if preset_or_csv in PRESETS:
        return make_preset(preset_or_csv, seed), preset_or_csv
    csv_path = Path(preset_or_csv)
    if not csv_path.exists():
        raise ValueError(f'{preset_or_csv!r} is neither a motion preset ({sorted(PRESETS)}) nor an existing CSV file.')
    return read_motion_csv(csv_path), csv_path.stem
