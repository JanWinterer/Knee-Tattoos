"""Which bone reference frame B0 to use for the current knee pose, from the calibration poses. One file per
mode.

    reference.py     B0 of one chosen pose (the single-pose calibration 'A', inside the same machinery)
    average.py       average of all B0_k ('B-avg'); the same for every frame
    nearest.py       B0_k of the closest pose, by a distance (../distances/)
    weighted.py      weighted average of all B0_k, weights from a distance and a kernel (../kernels/)
    interpolated.py  B0 interpolated over flexion between the two neighbouring poses ('B-interp')

Interface:  name: str
            reference_frame(segment, knee_pose (4, 4), poses: CalibrationPoses) -> (4, 4) B0
Optional:   pose_weights(knee_pose (4, 4), poses) -> (K,) how much each calibration pose counts (sum 1), for
            reports; every mode here has it, a mode without it still works in the estimator.

knee_pose is the estimator's first-pass knee pose (made with the average B0). A mode that cannot give a
frame for this table (for example 'reference' on a table without its pose) returns a NaN matrix.
"""

from calibrated_kabsch.core.calibration.multi_pose.modes.average import AverageMode
from calibrated_kabsch.core.calibration.multi_pose.modes.interpolated import InterpolatedMode
from calibrated_kabsch.core.calibration.multi_pose.modes.nearest import NearestMode
from calibrated_kabsch.core.calibration.multi_pose.modes.reference import ReferenceMode
from calibrated_kabsch.core.calibration.multi_pose.modes.weighted import WeightedMode

__all__ = ['AverageMode', 'InterpolatedMode', 'NearestMode', 'ReferenceMode', 'WeightedMode']
