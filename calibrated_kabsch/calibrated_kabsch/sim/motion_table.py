"""The motion table that drives the 6-DOF generator: one row per frame.

Columns (CSV and DataFrame):
    frame                          strictly increasing frame number
    flexion_deg, varus_deg, ie_deg the knee rotations, clinical signs (see core/knee_angles.py)
    ml_mm, ap_mm, pd_mm            the knee translations, clinical signs
    hip_flex_deg, hip_add_deg,     the hip angles that SKEL (or the stand-in) applies; they move the femur
    hip_rot_deg                    and do not enter the knee truth
    hand_press                     0 or 1; optional, 0 if the column is missing

Row 0 is the reference pose. data/skel.true_bone_frames defines both bone frames at pose 0, so the knee pose
at row 0 is zero by definition. The loader therefore requires the six knee values and hand_press to be 0 in
row 0, instead of silently ignoring a non-zero value there.

In an npz the table is stored without the frame column as motion_table (P, 10) plus motion_columns (10,).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from calibrated_kabsch.core.knee_angles import DOF

KNEE_COLUMNS = DOF  # ('flexion_deg', 'varus_deg', 'ie_deg', 'ml_mm', 'ap_mm', 'pd_mm')
HIP_COLUMNS = ('hip_flex_deg', 'hip_add_deg', 'hip_rot_deg')
PRESS_COLUMN = 'hand_press'
MOTION_COLUMNS = KNEE_COLUMNS + HIP_COLUMNS + (PRESS_COLUMN,)  # the 10 columns saved in an npz
FILE_COLUMNS = ('frame',) + MOTION_COLUMNS
REQUIRED_COLUMNS = ('frame',) + KNEE_COLUMNS + HIP_COLUMNS

# SKEL pose parameter that each table column drives; {s} is 'r' or 'l'. Readers look these names up in
# pose_param_names and never assume a column index.
SKEL_POSE_PARAMS = {
    'flexion_deg': 'knee_angle_{s}',
    'hip_flex_deg': 'hip_flexion_{s}',
    'hip_add_deg': 'hip_adduction_{s}',
    'hip_rot_deg': 'hip_rotation_{s}',
}


def skel_pose_param(column: str, side: str) -> str:
    """The SKEL pose parameter name that a motion table column drives on one leg.

    Args:
        column: 'flexion_deg' or one of HIP_COLUMNS.
        side: 'right' or 'left'.

    Returns:
        For example 'hip_flexion_r'.
    """
    return SKEL_POSE_PARAMS[column].format(s=side[0])


def validate_motion_table(table: pd.DataFrame) -> pd.DataFrame:
    """Check a motion table and return a clean copy with all columns in the standard order.

    Args:
        table: DataFrame with at least the REQUIRED_COLUMNS; hand_press is optional.

    Returns:
        A new DataFrame with the FILE_COLUMNS: frame as int, the rest as float, hand_press 0.0 or 1.0.

    Raises:
        ValueError, with a sentence saying what to fix, if a column is missing, a value is not finite,
        the frames do not increase, hand_press is not 0 or 1, or row 0 is not the reference pose.
    """
    missing = [name for name in REQUIRED_COLUMNS if name not in table.columns]
    if missing:
        raise ValueError(
            f'The motion table is missing the columns {missing}. '
            f'Every table needs {list(REQUIRED_COLUMNS)} (hand_press is optional).'
        )
    if len(table) == 0:
        raise ValueError('The motion table has no rows. Give at least the reference row (frame 0).')

    clean = table.copy()
    if PRESS_COLUMN not in clean.columns:
        clean[PRESS_COLUMN] = 0.0
    clean = clean[list(FILE_COLUMNS)]

    values = clean.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        bad_columns = [name for name in FILE_COLUMNS if not np.isfinite(clean[name].to_numpy(dtype=float)).all()]
        raise ValueError(
            f'The motion table has missing or non-finite values in {bad_columns}. Fill every cell with a number.'
        )

    frame_steps = np.diff(clean['frame'].to_numpy(dtype=float))
    if (frame_steps <= 0).any():
        raise ValueError(
            'The frame column must increase strictly from row to row. Sort the table and remove duplicate frames.'
        )

    press_values = clean[PRESS_COLUMN].to_numpy(dtype=float)
    if not np.isin(press_values, (0.0, 1.0)).all():
        raise ValueError('hand_press must be 0 or 1 in every row.')

    reference_row = clean.iloc[0]
    nonzero_at_reference = [name for name in KNEE_COLUMNS + (PRESS_COLUMN,) if reference_row[name] != 0.0]
    if nonzero_at_reference:
        raise ValueError(
            f'Row 0 is the reference pose, but {nonzero_at_reference} are not 0 there. The truth '
            'defines the knee pose at row 0 as zero, so start the motion from a zero row.'
        )

    clean = clean.astype(float)
    clean['frame'] = clean['frame'].astype(int)
    return clean.reset_index(drop=True)


def read_motion_csv(path: str | Path) -> pd.DataFrame:
    """Read and validate a motion table CSV.

    Args:
        path: CSV file with the columns described in the module docstring.

    Returns:
        The validated DataFrame (see validate_motion_table).
    """
    return validate_motion_table(pd.read_csv(path))


def write_motion_csv(table: pd.DataFrame, path: str | Path) -> Path:
    """Validate a motion table and write it as CSV.

    Args:
        table: the motion table.
        path: output CSV file; its folder is created if needed.

    Returns:
        The path written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    validate_motion_table(table).to_csv(path, index=False, float_format='%.10g')
    return path


def motion_table_array(table: pd.DataFrame) -> np.ndarray:
    """The table without the frame column, as the (P, 10) float array stored in an npz.

    Args:
        table: the motion table.

    Returns:
        (P, 10) float64 array, columns in the order of MOTION_COLUMNS.
    """
    return validate_motion_table(table)[list(MOTION_COLUMNS)].to_numpy(dtype=float)


def motion_table_from_array(motion_array: np.ndarray, column_names) -> pd.DataFrame:
    """Rebuild a motion table from the motion_table and motion_columns keys of an npz.

    Args:
        motion_array: (P, 10) array as written by motion_table_array.
        column_names: (10,) names of its columns.

    Returns:
        The validated DataFrame; frames are numbered 0 .. P-1.
    """
    table = pd.DataFrame(np.asarray(motion_array, dtype=float), columns=[str(name) for name in column_names])
    table.insert(0, 'frame', np.arange(len(table)))
    return validate_motion_table(table)
