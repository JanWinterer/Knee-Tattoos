"""Fixtures for the artefact family tests (helpers in artefact_helpers.py)."""

import pytest
from artefact_helpers import standin_motion

from calibrated_kabsch.sim import motion_presets


@pytest.fixture(scope='module')
def exam_motion():
    """The exam preset (flexion, hip, stress tests, hand press) at 2 fps (32 frames) on the rigid-skin stand-in."""
    return standin_motion(motion_presets.exam(fps=2.0), rigid_skin=True, fps=2.0)


@pytest.fixture(scope='module')
def holds_motion():
    """The calibration_holds preset (10 fps) on the stand-in."""
    return standin_motion(motion_presets.calibration_holds())
