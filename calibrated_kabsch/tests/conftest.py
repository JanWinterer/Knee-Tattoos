"""Shared fixtures. Run the tests from the repo root: .venv/bin/python -m pytest calibrated_kabsch/tests

skel_npz_path skips the test when no SKEL export exists in output/.
"""

import numpy as np
import pytest

from calibrated_kabsch.paths import REPO


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def skel_npz_path():
    candidates = sorted(REPO.glob('output/knee_bend/*.npz')) + sorted(REPO.glob('output/pelvis/pelvis_leg_anim_*.npz'))
    if not candidates:
        pytest.skip('no SKEL export in output/ (run run_knee_bend.py with the licensed SKEL models)')
    return candidates[0]
