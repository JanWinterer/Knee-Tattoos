"""depth_noise_d456: depth camera noise along the camera ray, growing with the square of the depth.

A stereo depth camera (Intel RealSense D456) measures depth from disparity, so its depth error grows with
depth squared and points along the viewing ray. Each tattoo centre p moves along the unit ray from the
camera centre through p by a normal error of standard deviation sigma_mm_at_reference * (z / reference_depth_m)^2,
z the depth along the optical axis. The anchor, 1 mm at 0.65 m, is about one pixel there: the layout
camera (sim/tattoo_layout.py, 1280 px, 87 deg wide, fx about 674 px) sees 0.65 / 674 m = 0.96 mm per pixel.
The camera pose comes from MarkerContext.T_markers_cam (identity for markers in the camera frame; for
world-frame markers, tattoo_layout.layout_camera), or per marker from MarkerContext.T_markers_cam_of in a
two-camera layout (M13b: each tattoo's noise along its own camera's ray, the same draws).
One draw per (frame, tattoo) of the input, missing or not.
ASSUMED: the anchor and the depth-squared law are not measured on a D456.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from calibrated_kabsch.core.rigid_transforms import apply_T, inv_T
from calibrated_kabsch.data.dataset import points_dict
from calibrated_kabsch.sim.artefacts.base import MarkerContext, MarkerFamily, Markers, check_range, markers_to_array


@dataclass(frozen=True)
class Params:
    """sigma_mm_at_reference: standard deviation along the ray at reference_depth_m."""

    sigma_mm_at_reference: float = 1.0
    reference_depth_m: float = 0.65

    def __post_init__(self):
        check_range('sigma_mm_at_reference', self.sigma_mm_at_reference, 0.0)
        check_range('reference_depth_m', self.reference_depth_m, 0.01)


def ray_sigma_m(params: Params, depth_m: np.ndarray) -> np.ndarray:
    """Standard deviation along the ray, metres, at the given depths (metres)."""
    return params.sigma_mm_at_reference / 1000.0 * (np.asarray(depth_m) / params.reference_depth_m) ** 2


def apply(markers: Markers, params: Params, rng: np.random.Generator, context: MarkerContext) -> Markers:
    """New markers dict with the ray noise added; the input is not changed."""
    frames, ids, array = markers_to_array(markers)
    draws = rng.standard_normal(array.shape[:2])  # (F, N): one per (frame, tattoo)
    if context.T_markers_cam_of is not None:
        out = np.empty_like(array)
        for j, marker in enumerate(ids):
            T = context.T_markers_cam_of.get(marker, context.T_markers_cam)
            out[:, j] = ray_noise(array[:, j], draws[:, j], T, params)
        return points_dict(frames, ids, out)
    in_camera = apply_T(inv_T(context.T_markers_cam), array)
    depth = in_camera[..., 2]
    ray = in_camera / np.linalg.norm(in_camera, axis=-1, keepdims=True)
    noisy = in_camera + (draws * ray_sigma_m(params, depth))[..., None] * ray
    return points_dict(frames, ids, apply_T(context.T_markers_cam, noisy))


def ray_noise(points: np.ndarray, draws: np.ndarray, T_markers_cam: np.ndarray, params: Params) -> np.ndarray:
    """(F, 3) points of one marker moved along the rays of the camera at T_markers_cam by (F,) unit draws."""
    in_camera = apply_T(inv_T(T_markers_cam), points)
    ray = in_camera / np.linalg.norm(in_camera, axis=-1, keepdims=True)
    noisy = in_camera + (draws * ray_sigma_m(params, in_camera[..., 2]))[..., None] * ray
    return apply_T(T_markers_cam, noisy)


FAMILY = MarkerFamily('depth_noise_d456', Params, apply, amplitudes=('sigma_mm_at_reference',))
