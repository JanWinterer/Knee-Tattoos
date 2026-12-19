"""4x4 rigid transforms (rotation plus translation) and the Kabsch fit.

A transform is the matrix
    [ rotation  translation ]
    [ 0  0  0   1           ]
and maps a point p to rotation @ p + translation. T_A_B maps points from frame B into frame A, so
T_A_B @ T_B_C = T_A_C. Units are metres and radians.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def make_T(rotation: np.ndarray | None = None, translation: np.ndarray | None = None) -> np.ndarray:
    """4x4 transform from a 3x3 rotation and a translation in metres. Leave one out for none."""
    transform = np.eye(4)
    if rotation is not None:
        transform[:3, :3] = np.asarray(rotation, dtype=float)
    if translation is not None:
        transform[:3, 3] = np.asarray(translation, dtype=float).reshape(3)
    return transform


def inv_T(transform: np.ndarray) -> np.ndarray:
    """Inverse of a rigid transform, for one (4,4) or a stack (...,4,4).

    A rotation's inverse is its transpose, and the translation has to be undone in the rotated frame,
    so the inverse is (rotation.T, -rotation.T @ translation).
    """
    transform = np.asarray(transform, dtype=float)
    rotation = transform[..., :3, :3]
    translation = transform[..., :3, 3]
    rotation_inverse = np.swapaxes(rotation, -1, -2)
    inverse = np.zeros_like(transform)
    inverse[..., :3, :3] = rotation_inverse
    # -rotation_inverse @ translation, for every transform in the stack
    inverse[..., :3, 3] = -np.einsum('...ij,...j->...i', rotation_inverse, translation)
    inverse[..., 3, 3] = 1.0
    return inverse


def apply_T(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a 4x4 transform to points (N,3) or one point (3,): rotation @ point + translation.

    Points are rows here, so 'rotation @ point' for every row is 'points @ rotation.T'.
    """
    points = np.asarray(points, dtype=float)
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    return points @ rotation.T + translation


def kabsch(source_points: np.ndarray, target_points: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Rigid transform (no scaling) that best maps the source points onto the target points in the
    least-squares sense: target ~= rotation @ source + translation.

    Row i of both arrays is the same physical point. Needs at least 3 points that do not lie on a line;
    the caller checks this. Optional weights give some points more influence.

    1. Subtract each set's centroid, which leaves only the rotation to find.
    2. The cross-covariance matrix says how the source directions line up with the target directions.
    3. Its singular value decomposition gives the best rotation.
    4. If that would mirror the points (determinant -1), flip the weakest axis so it is a real rotation.
    5. The translation moves the rotated source centroid onto the target centroid.
    """
    source_points = np.asarray(source_points, dtype=float)
    target_points = np.asarray(target_points, dtype=float)
    weights = np.ones(len(source_points)) if weights is None else np.asarray(weights, dtype=float)
    weights = weights / weights.sum()  # weights now sum to 1

    source_centroid = weights @ source_points
    target_centroid = weights @ target_points
    source_centred = source_points - source_centroid
    target_centred = target_points - target_centroid

    # 3x3 matrix: sum over points of weight * source_i * target_i^T
    cross_covariance = source_centred.T @ (target_centred * weights[:, None])
    # cross_covariance = left_vectors @ diag(singular values) @ right_vectors_transposed
    left_vectors, _, right_vectors_transposed = np.linalg.svd(cross_covariance)

    # -1 if the plain solution would be a mirror image instead of a rotation
    mirror = np.sign(np.linalg.det(right_vectors_transposed.T @ left_vectors.T))
    reflection_fix = np.diag([1.0, 1.0, mirror if mirror != 0 else 1.0])
    # the best rotation: V @ reflection_fix @ U^T, with U, V the left and right singular vectors
    rotation = right_vectors_transposed.T @ reflection_fix @ left_vectors.T

    translation = target_centroid - rotation @ source_centroid
    return make_T(rotation, translation)


def rot_error_deg(rotation_estimated: np.ndarray, rotation_true: np.ndarray) -> float:
    """Angle in degrees (0 to 180) of the rotation that takes the estimate to the truth."""
    difference = np.asarray(rotation_estimated, dtype=float).T @ np.asarray(rotation_true, dtype=float)
    return float(np.degrees(Rotation.from_matrix(difference).magnitude()))


def mean_pose(transforms: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Average of several poses: scipy's rotation mean and the weighted mean translation."""
    transforms = np.asarray(transforms, dtype=float)
    weights = np.ones(len(transforms)) if weights is None else np.asarray(weights, dtype=float)
    rotation = Rotation.from_matrix(transforms[:, :3, :3]).mean(weights=weights).as_matrix()
    translation = (weights / weights.sum()) @ transforms[:, :3, 3]
    return make_T(rotation, translation)


def interpolate_pose(start: np.ndarray, end: np.ndarray, fraction: float) -> np.ndarray:
    """Pose a fraction of the way from start to end: the rotation turns along the shortest path at constant
    speed (spherical linear interpolation, Slerp), the translation moves on a straight line.

    Args:
        start, end: (4, 4) rigid transforms, metres.
        fraction: 0 gives start, 1 gives end; values outside [0, 1] are not allowed (no extrapolation).

    Returns:
        (4, 4) rigid transform.
    """
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f'interpolate_pose needs a fraction between 0 and 1, got {fraction}.')
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    # the rotation that takes start's orientation to end's, applied only partly: start * (relative)^fraction
    relative = Rotation.from_matrix(start[:3, :3].T @ end[:3, :3])
    rotation = start[:3, :3] @ Rotation.from_rotvec(fraction * relative.as_rotvec()).as_matrix()
    translation = (1.0 - fraction) * start[:3, 3] + fraction * end[:3, 3]
    return make_T(rotation, translation)
