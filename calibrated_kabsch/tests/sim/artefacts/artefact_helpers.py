"""Helpers of the artefact family tests: stand-in legs moved by a motion table (no SKEL needed)."""

import numpy as np
import pandas as pd

from calibrated_kabsch.sim.artefacts.base import SkinMotion
from calibrated_kabsch.sim.motion_presets import empty_table
from calibrated_kabsch.sim.skel6dof import augment_to_6dof
from calibrated_kabsch.sim.standin import standin_arrays

RIGID_BEYOND_M = 0.2  # stand-in skin further than this from the knee is rigid with one bone (test setting)


def standin_motion(table: pd.DataFrame, rigid_skin: bool = False, fps: float = 10.0) -> SkinMotion:
    """A right stand-in leg moved by the table, as a SkinMotion."""
    arrays = standin_arrays(
        'right', motion=table, rigid_beyond_m=RIGID_BEYOND_M if rigid_skin else None, dtype=np.float64
    )
    return SkinMotion(augment_to_6dof(arrays, table, 'right'), table, 'right', fps)


def flexion_table(flexion_deg, hip_flex_deg=None) -> pd.DataFrame:
    """A motion table with the given flexion (and hip flexion) per frame; row 0 must be the rest pose."""
    table = empty_table(len(flexion_deg))
    table['flexion_deg'] = np.asarray(flexion_deg, dtype=float)
    if hip_flex_deg is not None:
        table['hip_flex_deg'] = np.asarray(hip_flex_deg, dtype=float)
    return table
