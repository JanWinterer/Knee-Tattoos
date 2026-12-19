"""Shared fixtures. Run the tests from the repo root: .venv/bin/python -m pytest viz/tests"""

import numpy as np
import pytest


@pytest.fixture
def rng():
    return np.random.default_rng(0)
