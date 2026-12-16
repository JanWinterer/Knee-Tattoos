"""Calibration: tattoo positions P0 and bone frames B0, per segment.

Each method returns a Calibration (base.py):
    oracle.py     one pose, B0 from ground truth (simulation only)
    multi_pose/   several poses; B0 depends on the current knee pose (MultiPoseCalibration). Import it from
                  calibrated_kabsch.core.calibration.multi_pose.
"""

from calibrated_kabsch.core.calibration.base import FRAME_SOURCES, Calibration, load, median_snapshot, save
from calibrated_kabsch.core.calibration.oracle import calibrate_oracle

__all__ = ['FRAME_SOURCES', 'Calibration', 'calibrate_oracle', 'load', 'median_snapshot', 'save']
