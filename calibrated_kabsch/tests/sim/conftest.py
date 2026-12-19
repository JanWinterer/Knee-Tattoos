"""Fixtures for the 6-DOF generator tests: stand-in exports posed with a motion table (no SKEL needed)."""

import numpy as np
import pytest

from calibrated_kabsch.data import io
from calibrated_kabsch.sim.standin import make_standin_npz

# Distance from the knee beyond which the stand-in skin is exactly rigid with one bone (test setting only).
RIGID_BEYOND_M = 0.2


@pytest.fixture
def standin_export(tmp_path):
    """Factory: standin_export(table, side, rigid_skin=False, dtype=np.float64) -> loaded npz dict.

    rigid_skin=True makes the skin further than RIGID_BEYOND_M from the knee exactly rigid with one bone.
    """
    counter = iter(range(1_000_000))

    def make(table, side='right', rigid_skin=False, dtype=np.float64) -> dict:
        rigid_beyond_m = RIGID_BEYOND_M if rigid_skin else None
        path = tmp_path / f'standin_{next(counter)}.npz'
        return io.load_npz(make_standin_npz(side, path, motion=table, rigid_beyond_m=rigid_beyond_m, dtype=dtype))

    return make
