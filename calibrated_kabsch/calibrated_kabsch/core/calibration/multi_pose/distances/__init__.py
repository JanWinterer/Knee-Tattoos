"""How close the current knee pose is to each calibration pose. One file per distance.

    flexion.py             |flexion now - flexion of pose k|, deg
    rotation_geodesic.py   angle of the rotation between the two knee poses, deg (flexion, varus, IE together)
    point_displacement.py  rms distance by which points fixed to the tibia differ between the poses, mm
    weighted_dof.py        sqrt(sum(((value now - value of pose k) / scale)^2)) over chosen clinical values

Interface:  name: str
            units: str
            between(knee_pose (4, 4), calibration_knee_poses (K, 4, 4)) -> (K,) distances, >= 0

A knee pose is T_FT, the tibia frame in femur coordinates. The kernels (../kernels/) take the distances in
these units, so a kernel bandwidth is in the units of the distance it is used with.
"""

from calibrated_kabsch.core.calibration.multi_pose.distances.flexion import FlexionDistance
from calibrated_kabsch.core.calibration.multi_pose.distances.point_displacement import PointDisplacementDistance
from calibrated_kabsch.core.calibration.multi_pose.distances.rotation_geodesic import RotationGeodesicDistance
from calibrated_kabsch.core.calibration.multi_pose.distances.weighted_dof import WeightedDofDistance

__all__ = ['FlexionDistance', 'PointDisplacementDistance', 'RotationGeodesicDistance', 'WeightedDofDistance']
