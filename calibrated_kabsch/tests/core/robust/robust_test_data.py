"""Shared test data for the robust fit: a tattoo cluster at calibration and the same cluster moved.

The cluster lies on a cylinder like sim/synth.py's thigh markers. Noise and outlier sizes are test
settings; where a test uses camera noise it takes the numbers of sim/scenario.NOISE.
"""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from calibrated_kabsch.core.calibration import Calibration
from calibrated_kabsch.core.rigid_transforms import apply_T, make_T
from calibrated_kabsch.sim import synth
from calibrated_kabsch.sim.scenario import NOISE

# per-axis camera noise measured on a real recording (sim/scenario.NOISE), mm: lateral, lateral, depth
CAMERA_NOISE_MM = np.array([NOISE['sigma_xy_mm'], NOISE['sigma_xy_mm'], NOISE['sigma_z_mm']])


def make_cluster(n_markers: int = 8, seed: int = 3) -> np.ndarray:
    """(n, 3) tattoo positions in metres on the synthetic thigh cylinder."""
    femur_points, _ = synth.make_clouds(n_markers, seed=seed)
    return femur_points


def some_motion(seed: int = 1) -> np.ndarray:
    """A rigid motion (4, 4) with a sizeable rotation and translation."""
    rotation = Rotation.from_rotvec(np.array([0.4, -0.3, 0.6]) * (1 + seed / 10)).as_matrix()
    return make_T(rotation, [0.12, -0.05, 0.3])


def moved_cluster(
    calibration_points: np.ndarray,
    motion: np.ndarray,
    noise_mm: float | np.ndarray = 0.0,
    seed: int = 0,
    displaced: dict[int, np.ndarray] | None = None,
) -> np.ndarray:
    """The cluster carried by the motion, plus Gaussian noise (standard deviation in mm: one number for all
    axes, or (3,) per axis, e.g. CAMERA_NOISE_MM) and optional displacements {row: (3,) metres} of single
    tattoos."""
    rng = np.random.default_rng(seed)
    points = (
        apply_T(motion, calibration_points) + rng.normal(size=calibration_points.shape) * np.asarray(noise_mm) / 1000.0
    )
    for row, offset_m in (displaced or {}).items():
        points[row] = points[row] + offset_m
    return points


OFF_BASELINE = Path(__file__).resolve().parent / 'data' / 'off_baseline.npz'


def load_off_baseline():
    """The noisy stand-in trial stored by data/make_off_baseline.py, and the output the estimator gave on it
    before the robust fit existed.

    Returns:
        markers {frame: {id: (3,)}}, segment_map, calibration, expected {column: (frames,) values} including
        'status'.
    """
    stored = np.load(OFF_BASELINE)
    marker_ids = [int(marker_id) for marker_id in stored['marker_ids']]
    segments = [str(segment) for segment in stored['segments']]
    segment_map = {marker_id: (segment, True) for marker_id, segment in zip(marker_ids, segments, strict=True)}
    markers = {
        int(frame): {marker_id: stored['points'][k, j] for j, marker_id in enumerate(marker_ids)}
        for k, frame in enumerate(stored['frames'])
    }
    P0 = {
        segment: {marker_id: stored['P0_points'][j] for j, marker_id in enumerate(marker_ids) if segments[j] == segment}
        for segment in ('FEMUR', 'TIBIA')
    }
    calib = Calibration(
        P0=P0,
        B0={'FEMUR': stored['B0_femur'], 'TIBIA': stored['B0_tibia']},
        frame_source='oracle',
        side=str(stored['side']),
        calib_frame=0,
    )
    expected = {str(column): stored['values'][:, j] for j, column in enumerate(stored['columns'])}
    expected['status'] = stored['status']
    return markers, segment_map, calib, expected
