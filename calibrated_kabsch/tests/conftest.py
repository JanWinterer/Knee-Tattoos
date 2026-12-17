"""Shared fixtures. Run the tests from the repo root: .venv/bin/python -m pytest calibrated_kabsch/tests

skel_npz_path skips the test when no SKEL export exists in output/. It prefers SKEL's average body
(knee_bend_anim_<gender>_<side>.npz) over the population bodies of M5 (knee_bend_anim_<body>_<gender>_<side>.npz).
"""

import re

import numpy as np
import pytest

from calibrated_kabsch.paths import REPO

AVERAGE_BODY_EXPORT = re.compile(r'knee_bend_anim_(male|female)_(right|left)')


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def skel_npz_path():
    exports = sorted(
        REPO.glob('output/knee_bend/*.npz'), key=lambda p: (not AVERAGE_BODY_EXPORT.fullmatch(p.stem), p.name)
    )
    candidates = exports + sorted(REPO.glob('output/pelvis/pelvis_leg_anim_*.npz'))
    if not candidates:
        pytest.skip('no SKEL export in output/ (run run_knee_bend.py with the licensed SKEL models)')
    return candidates[0]
