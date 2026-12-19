"""robust_fit: the rigid fit of one segment, with the steps RobustConfig.steps() includes.

    1. before-fit steps (steps/distance_pregate.py): drop tattoos once, from the shape of the cluster
    2. plain Kabsch on the tattoos left
    3. only if there are reweighting steps, repeat until the pose stops changing (iteratively reweighted
       least squares):
         a. residual of each tattoo: distance from where the latest fit puts it to where it was seen (mm)
         b. robust scale of those residuals (scale.py), and scaled residual = residual / scale
         c. weight = product of every reweighting step's weight (steps/residual_gate.py, huber.py, tukey.py)
         d. weighted Kabsch

If fewer than min_markers tattoos keep a non-zero weight, or the kept ones lie almost on a line, the fit
fails with status TOO_FEW_AFTER_GATE or COLLINEAR_AFTER_GATE and a NaN pose. It never falls back to the
plain fit silently.

What none of the steps can see: a rigid motion of the whole tattoo cluster over the bone. It changes no
distance (step 1) and leaves no residual (step 3), so it goes into the pose as error. On SKEL test data
this part is of the same size as the residual; see docs/ROBUST_FIT.md.

Units: points in metres (as everywhere in core), residuals and scales in mm.
"""

from __future__ import annotations

import numpy as np

from calibrated_kabsch.core.rigid_transforms import apply_T, kabsch, rot_error_deg
from calibrated_kabsch.core.robust.config import RobustConfig, RobustSteps
from calibrated_kabsch.core.robust.info import RobustFitInfo
from calibrated_kabsch.core.robust.scale import robust_scale_mm

# same defaults as core/segment_fit.py (not imported from there, because segment_fit imports this module)
DEFAULT_MIN_MARKERS = 3
DEFAULT_MIN_SPREAD_M = 1e-3


def residual_norms_mm(transform: np.ndarray, source_points: np.ndarray, target_points: np.ndarray) -> np.ndarray:
    """Distance of each tattoo from where the rigid motion puts it.

    Args:
        transform: (4, 4) rigid motion, metres.
        source_points: (n, 3) calibration positions, metres.
        target_points: (n, 3) positions now, metres. Row i of both is the same tattoo.

    Returns:
        (n,) residual distances, mm.
    """
    return np.linalg.norm(apply_T(transform, source_points) - target_points, axis=1) * 1000.0


def kept_points_status(points: np.ndarray, min_markers: int, min_spread_m: float) -> str:
    """Whether the kept tattoos can still give a rigid fit.

    Args:
        points: (k, 3) calibration positions of the kept tattoos, metres.
        min_markers: fewest tattoos allowed.
        min_spread_m: smallest allowed rms spread along the second principal direction, metres
            (the same test as segment_fit's COLLINEAR check).

    Returns:
        'OK', 'TOO_FEW_AFTER_GATE' or 'COLLINEAR_AFTER_GATE'.
    """
    n_kept = len(points)
    if n_kept < min_markers:
        return 'TOO_FEW_AFTER_GATE'
    # rms spread along the 3 principal directions; the second largest near zero means the points lie on a line
    spread_m = np.linalg.svd(points - points.mean(axis=0), compute_uv=False) / np.sqrt(n_kept)
    if spread_m[1] < min_spread_m:
        return 'COLLINEAR_AFTER_GATE'
    return 'OK'


def pose_change(
    previous_transform: np.ndarray, transform: np.ndarray, source_points: np.ndarray
) -> tuple[float, float]:
    """How much the pose changed between two iterations.

    The translation change is measured at the centroid of the segment's tattoos, not at the coordinate
    origin: the origin is often the camera, far away, where a tiny rotation change looks like a large
    translation change.

    Args:
        previous_transform, transform: (4, 4) rigid motions, metres.
        source_points: (n, 3) calibration positions of the segment's tattoos, metres.

    Returns:
        (rotation change in deg, translation change at the tattoo centroid in mm).
    """
    rotation_change_deg = rot_error_deg(previous_transform[:3, :3], transform[:3, :3])
    centroid = source_points.mean(axis=0)
    translation_change_mm = (
        float(np.linalg.norm(apply_T(transform, centroid) - apply_T(previous_transform, centroid))) * 1000.0
    )
    return rotation_change_deg, translation_change_mm


def run_before_fit_steps(
    steps: RobustSteps,
    source_points: np.ndarray,
    target_points: np.ndarray,
    marker_ids: np.ndarray,
    info: RobustFitInfo,
) -> np.ndarray:
    """Step 1. (n,) bool, True for tattoos every before-fit step keeps; records what each step dropped."""
    kept = np.ones(len(marker_ids), dtype=bool)
    for step in steps.before_fit:
        kept_by_step = step.keep(source_points, target_points)
        _record_dropped(info, step.name, marker_ids, ~kept_by_step)
        kept &= kept_by_step
    return kept


def reweighting_weights(
    steps: RobustSteps,
    scaled_residuals: np.ndarray,
    kept_before_fit: np.ndarray,
    marker_ids: np.ndarray,
    info: RobustFitInfo,
) -> np.ndarray:
    """Step 3c. (n,) weights in [0, 1]: the product of every reweighting step's weights, 0 for tattoos a
    before-fit step dropped. Records what each step dropped in this iteration."""
    weights = kept_before_fit.astype(float)
    for step in steps.reweighting:
        weights_of_step = step.weights(scaled_residuals)
        _record_dropped(info, step.name, marker_ids, kept_before_fit & (weights_of_step == 0.0))
        weights = weights * weights_of_step
    return weights


def robust_fit(
    source_points: np.ndarray,
    target_points: np.ndarray,
    marker_ids,
    config: RobustConfig,
    min_markers: int = DEFAULT_MIN_MARKERS,
    min_spread_m: float = DEFAULT_MIN_SPREAD_M,
) -> tuple[np.ndarray, RobustFitInfo]:
    """Rigid motion of one segment, with the steps config includes.

    Args:
        source_points: (n, 3) calibration positions P0 of the segment's tattoos, metres.
        target_points: (n, 3) the same tattoos now, metres. Row i of both is the same tattoo.
        marker_ids: (n,) ids of the tattoos, in the same row order. The rows are sorted by id first, so the
            order in which the tattoos are given does not change the result.
        config: which steps run and their settings.
        min_markers: fewest tattoos that must keep a non-zero weight.
        min_spread_m: smallest allowed spread of the kept tattoos, metres (see kept_points_status).

    Returns:
        transform: (4, 4) motion with target ~= transform applied to source, metres; NaN if the fit failed.
        info: what the fit did (RobustFitInfo).
    """
    marker_ids = np.asarray(marker_ids)
    source_points = np.asarray(source_points, dtype=float)
    target_points = np.asarray(target_points, dtype=float)
    if not (source_points.shape == target_points.shape == (len(marker_ids), 3)):
        raise ValueError(
            f'robust_fit needs source and target points of shape (n, 3) and n marker ids; got '
            f'{source_points.shape}, {target_points.shape} and {len(marker_ids)} ids.'
        )
    # sort the rows by marker id, so the order the tattoos come in cannot change any sum in the fit
    order = np.argsort(marker_ids, kind='stable')
    marker_ids, source_points, target_points = marker_ids[order], source_points[order], target_points[order]
    steps = config.steps()
    info = RobustFitInfo(parts_run=steps.names)

    # step 1: before-fit steps
    kept_before_fit = run_before_fit_steps(steps, source_points, target_points, marker_ids, info)
    weights = kept_before_fit.astype(float)
    status = kept_points_status(source_points[kept_before_fit], min_markers, min_spread_m)
    if status != 'OK':
        return _failed(status, marker_ids, weights, info)

    # step 2: plain Kabsch on the tattoos left
    transform = kabsch(source_points[kept_before_fit], target_points[kept_before_fit])

    # step 3: reweighting loop
    if steps.reweighting:
        dropped_before_fit = dict(info.dropped_by)
        info.converged = False  # set to True below only if the pose change falls below the tolerances
        for iteration in range(1, config.max_iterations + 1):
            info.iterations = iteration
            info.dropped_by = dict(dropped_before_fit)  # the reweighting steps' drops are those of the last iteration
            # a, b: residuals under the latest fit and their robust scale. The scale uses every tattoo the
            # before-fit steps kept, including ones a gate dropped last time, so a tattoo dropped by a poor
            # early fit can come back once the fit improves.
            residuals_mm = residual_norms_mm(transform, source_points, target_points)
            info.scale_mm = robust_scale_mm(residuals_mm[kept_before_fit], config.scale_floor_mm)
            # c: weights
            weights = reweighting_weights(steps, residuals_mm / info.scale_mm, kept_before_fit, marker_ids, info)
            used = weights > 0.0
            status = kept_points_status(source_points[used], min_markers, min_spread_m)
            if status != 'OK':
                return _failed(status, marker_ids, weights, info)
            # d: weighted Kabsch on the tattoos with a non-zero weight
            previous_transform = transform
            transform = kabsch(source_points[used], target_points[used], weights[used])
            rotation_change_deg, translation_change_mm = pose_change(previous_transform, transform, source_points)
            if (
                rotation_change_deg < config.convergence_rotation_deg
                and translation_change_mm < config.convergence_translation_mm
            ):
                info.converged = True
                break

    used = weights > 0.0
    info.weights = {int(marker_id): float(weight) for marker_id, weight in zip(marker_ids, weights, strict=True)}
    info.rejected_ids = _ids_where(marker_ids, ~used)
    kept_residuals_mm = residual_norms_mm(transform, source_points[used], target_points[used])
    info.rms_kept_mm = float(np.sqrt(np.mean(kept_residuals_mm**2)))
    return transform, info


def _ids_where(marker_ids: np.ndarray, mask: np.ndarray) -> tuple[int, ...]:
    """The marker ids (as plain ints) where mask is True."""
    return tuple(int(marker_id) for marker_id in marker_ids[mask])


def _record_dropped(info: RobustFitInfo, step_name: str, marker_ids: np.ndarray, dropped: np.ndarray) -> None:
    """Store the ids a step dropped under its name (nothing when it dropped none)."""
    if dropped.any():
        info.dropped_by[step_name] = _ids_where(marker_ids, dropped)


def _failed(
    status: str, marker_ids: np.ndarray, weights: np.ndarray, info: RobustFitInfo
) -> tuple[np.ndarray, RobustFitInfo]:
    """NaN pose and the info for a fit that kept too few (or collinear) tattoos."""
    info.status = status
    info.converged = False
    info.weights = {int(marker_id): float(weight) for marker_id, weight in zip(marker_ids, weights, strict=True)}
    info.rejected_ids = _ids_where(marker_ids, weights == 0.0)
    return np.full((4, 4), np.nan), info
