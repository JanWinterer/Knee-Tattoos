"""Rigid synthetic data with known 6-DOF knee motion, to test the axes SKEL never moves.

Femur and tibia are cylinders with markers fixed on their front surface, away from the knee. There is no
skin motion. Femur marker ids start at 100, tibia ids at 200.
"""

from __future__ import annotations

import numpy as np

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.data.trial import Trial, Truth

FEMUR_ID0 = 100
TIBIA_ID0 = 200
FEMUR_Z = (0.10, 0.30)
TIBIA_Z = (-0.30, -0.05)
RADIUS = {'FEMUR': 0.07, 'TIBIA': 0.055}
SECTOR_DEG = 200.0


def cylinder_points(n: int, z_range: tuple[float, float], radius: float, rng: np.random.Generator) -> np.ndarray:
    """n points on a cylinder around Z, spread over z_range and a sector centred on +Y (anterior)."""
    z = rng.uniform(*z_range, size=n)
    half = np.radians(SECTOR_DEG) / 2
    phi = np.pi / 2 + rng.uniform(-half, half, size=n)  # angle from +X; +Y (anterior) is pi/2
    return np.c_[radius * np.cos(phi), radius * np.sin(phi), z]


def make_clouds(n_per_segment: int = 8, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Marker positions in the femur and tibia anatomical frames (metres)."""
    rng = np.random.default_rng(seed)
    return (
        cylinder_points(n_per_segment, FEMUR_Z, RADIUS['FEMUR'], rng),
        cylinder_points(n_per_segment, TIBIA_Z, RADIUS['TIBIA'], rng),
    )


def single_axis_motion(dof: str, amplitude: float, n_frames: int, side: str = 'right') -> np.ndarray:
    """T_FT sequence with one clinical DOF going linearly from 0 to amplitude, all others 0."""
    if dof not in knee_angles.DOF:
        raise ValueError(f'dof must be one of {knee_angles.DOF}')
    return np.stack([knee_angles.compose(**{dof: v}, side=side) for v in np.linspace(0.0, amplitude, n_frames)])


def segment_map_for(n_femur: int, n_tibia: int) -> dict[int, tuple[str, bool]]:
    """Segment map for the synthetic id scheme (all markers admissible)."""
    m = {FEMUR_ID0 + i: ('FEMUR', True) for i in range(n_femur)}
    m.update({TIBIA_ID0 + i: ('TIBIA', True) for i in range(n_tibia)})
    return m


def observe(
    T_C_F: np.ndarray, T_FT: np.ndarray, clouds: tuple[np.ndarray, np.ndarray], noise_mm: float = 0.0, seed: int = 0
):
    """Marker positions in the camera frame for given femur poses and knee motion.

    T_C_F: (n,4,4) femur anatomical frame in camera coordinates (or one (4,4) for all frames).
    Returns markers {frame: {id: (3,)}}, segment_map, truth {'B_F', 'B_T', 'T_FT'}.
    """
    T_FT = np.asarray(T_FT, dtype=float)
    n = len(T_FT)
    T_C_F = np.broadcast_to(np.asarray(T_C_F, dtype=float), (n, 4, 4))
    B_T = T_C_F @ T_FT  # tibia frame in the camera: femur pose, then the knee motion
    P_F, P_T = clouds
    rng = np.random.default_rng(seed)
    markers = {}
    for f in range(n):
        # markers from bone coordinates into the camera frame: rotation @ p + translation
        X_F = P_F @ T_C_F[f, :3, :3].T + T_C_F[f, :3, 3]
        X_T = P_T @ B_T[f, :3, :3].T + B_T[f, :3, 3]
        X = np.vstack([X_F, X_T])
        if noise_mm > 0:
            X = X + rng.normal(scale=noise_mm / 1000.0, size=X.shape)
        ids = [FEMUR_ID0 + i for i in range(len(P_F))] + [TIBIA_ID0 + i for i in range(len(P_T))]
        markers[f] = dict(zip(ids, X, strict=True))
    truth = {'B_F': np.array(T_C_F), 'B_T': B_T, 'T_FT': T_FT}
    return markers, segment_map_for(len(P_F), len(P_T)), truth


AMPLITUDE = {'flexion_deg': 110.0, 'varus_deg': 10.0, 'ie_deg': 25.0, 'ml_mm': 8.0, 'ap_mm': 12.0, 'pd_mm': 6.0}
T_C_F_DEFAULT = np.array([[1, 0, 0, 0.05], [0, 0, -1, 0.10], [0, 1, 0, 0.80], [0, 0, 0, 1.0]])  # femur 0.8 m ahead


def rigid_trial(
    dof: str = 'all', noise_mm: float = 0.0, n_frames: int = 60, n_per_segment: int = 12, fps: float = 30.0
) -> Trial:
    """Rigid synthetic trial: one DOF moving (or all six, one after another), optional Gaussian noise."""
    dofs = knee_angles.DOF if dof == 'all' else (dof,)
    T_FT = np.concatenate([single_axis_motion(d, AMPLITUDE[d], n_frames) for d in dofs])
    markers, smap, truth = observe(T_C_F_DEFAULT, T_FT, make_clouds(n_per_segment, seed=0), noise_mm=noise_mm)
    return Trial(
        name=f'synth_{dof}_noise{noise_mm:g}mm',
        markers=markers,
        segment_map=smap,
        side='right',
        fps=fps,
        source=f'synthetic rigid cylinders, {dof} DOF',
        notes=[f'{noise_mm:g} mm marker noise'],
        truth=Truth(T_FT=truth['T_FT'], B_F=truth['B_F'], B_T=truth['B_T']),
        extras={'kind': 'synth', 'dof': dof, 'noise_mm': noise_mm, 'n_frames': n_frames},
    )
