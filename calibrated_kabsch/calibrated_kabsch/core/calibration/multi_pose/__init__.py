"""Multi-pose calibration: bone reference frames B0 from several calibration poses, chosen per frame.

At each calibration pose k the tattoo cluster's motion M_k and the bone frame B_k give B0_k = inv(M_k) @ B_k.
Without skin artefact all B0_k are equal; their spread is the part of the skin artefact that moves all of a
segment's tattoos together, which no residual-based method can see (docs/ROBUST_FIT.md). A mode decides
which B0 to use for the current knee pose.

    calibrate.py      calibrate_multi_pose(snapshots, bone_frames, ...) -> MultiPoseCalibration
    calibration.py    MultiPoseCalibration: reference(seg, knee_pose), with_config, with_mode, describe
    poses.py          CalibrationPoses: the table of M_k, B0_k, knee poses and flexions every mode reads
    config.py         MultiPoseConfig and the registries (the only place names become objects)
    leave_one_out.py  how well each mode predicts a calibration pose it has not seen
    modes/            reference, avg, nearest, weighted, interp
    distances/        flexion, rotation_geodesic, point_displacement, weighted_dof
    kernels/          gaussian, inverse_distance
    selectors/        fixed, lowest_loo_error, design_rule (for mode 'auto')

See docs/MULTI_POSE_CALIBRATION.md.
"""

from calibrated_kabsch.core.calibration.multi_pose.calibrate import calibrate_multi_pose
from calibrated_kabsch.core.calibration.multi_pose.calibration import MultiPoseCalibration, load_multi_pose
from calibrated_kabsch.core.calibration.multi_pose.config import (
    AUTO,
    DISTANCES,
    KERNELS,
    MODES,
    SELECTORS,
    BuildContext,
    MultiPoseConfig,
)
from calibrated_kabsch.core.calibration.multi_pose.leave_one_out import LeaveOneOutScore, leave_one_out_scores
from calibrated_kabsch.core.calibration.multi_pose.poses import CalibrationPoses, build_poses

__all__ = [
    'AUTO',
    'DISTANCES',
    'KERNELS',
    'MODES',
    'SELECTORS',
    'BuildContext',
    'CalibrationPoses',
    'LeaveOneOutScore',
    'MultiPoseCalibration',
    'MultiPoseConfig',
    'build_poses',
    'calibrate_multi_pose',
    'leave_one_out_scores',
    'load_multi_pose',
]
