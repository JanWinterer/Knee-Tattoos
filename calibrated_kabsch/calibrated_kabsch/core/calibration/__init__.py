"""Calibration: tattoo positions P0 and bone frames B0 at one reference pose, per segment.

Each method returns a Calibration (base.py). Only the oracle method (oracle.py) exists so far.
"""
from calibrated_kabsch.core.calibration.base import FRAME_SOURCES, Calibration, load, median_snapshot, save
from calibrated_kabsch.core.calibration.oracle import calibrate_oracle

__all__ = ['FRAME_SOURCES', 'Calibration', 'calibrate_oracle', 'load', 'median_snapshot', 'save']
