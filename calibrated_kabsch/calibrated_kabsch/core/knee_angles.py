"""Converts the tibia-in-femur transform T_FT into the six clinical knee values, and back.

The axes follow Grood and Suntay (1983):
    e1  femur X (medio-lateral)           flexion
    e2  perpendicular to e1 and e3        varus/valgus
    e3  tibia Z (long axis)               internal/external rotation
For the rotation this is the intrinsic X-Y-Z Euler sequence, so scipy does the work. The three axes are
not orthogonal, so the translation d is split by solving d = q1 e1 + q2 e2 + q3 e3.

Both legs use X right, Y anterior, Z proximal. With s = +1 for a right knee and -1 for a left knee, the
signs are chosen so that positive means the same thing on both legs:
    flexion_deg = -a    varus_deg = s * b    ie_deg = s * c (internal rotation positive)
    ml_mm = s * q1 (lateral shift)    ap_mm = q2 (anterior drawer)    pd_mm = -q3 (distraction)
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

DOF = ('flexion_deg', 'varus_deg', 'ie_deg', 'ml_mm', 'ap_mm', 'pd_mm')


def side_sign(side: str) -> float:
    """+1 for a right knee, -1 for a left knee."""
    if side not in ('right', 'left'):
        raise ValueError(f"side must be 'right' or 'left', got {side!r}")
    return 1.0 if side == 'right' else -1.0


def _jcs_axes(R: np.ndarray) -> np.ndarray:
    """The axes e1, e2, e3 as matrix columns, in femur coordinates, for each rotation."""
    e3 = R[..., :, 2]  # third column of R: the tibia's Z axis, in femur coordinates
    e1 = np.broadcast_to(np.array([1.0, 0.0, 0.0]), e3.shape)  # the femur's own X axis
    e2 = np.cross(e3, e1)  # floating axis, perpendicular to e1 and e3
    e2 = e2 / np.linalg.norm(e2, axis=-1, keepdims=True)
    return np.stack([e1, e2, e3], axis=-1)


def decompose(T_FT: np.ndarray, side: str) -> dict:
    """The six clinical values for one T_FT or a stack of them. NaN input gives NaN output."""
    T = np.asarray(T_FT, dtype=float)
    single = T.ndim == 2
    T = T.reshape(-1, 4, 4)  # a single (4,4) becomes a stack of one
    s = side_sign(side)
    out = {k: np.full(len(T), np.nan) for k in DOF}
    ok = np.isfinite(T).all(axis=(1, 2))  # frames with a pose; failed frames stay NaN
    if ok.any():
        R = T[ok, :3, :3]  # rotation of the tibia relative to the femur
        d = T[ok, :3, 3]  # vector from femur origin to tibia origin, femur coordinates (m)
        # a about e1 (flexion), b about e2 (varus), c about e3 (rotation), radians
        a, b, c = Rotation.from_matrix(R).as_euler('XYZ').T
        # the axes are not orthogonal, so solve [e1 e2 e3] @ q = d instead of projecting
        q = np.linalg.solve(_jcs_axes(R), d[..., None])[..., 0]
        # clinical signs (module docstring); s mirrors left knees; * 1000 converts m to mm
        out['flexion_deg'][ok] = -np.degrees(a)
        out['varus_deg'][ok] = s * np.degrees(b)
        out['ie_deg'][ok] = s * np.degrees(c)
        out['ml_mm'][ok] = s * q[:, 0] * 1000.0
        out['ap_mm'][ok] = q[:, 1] * 1000.0
        out['pd_mm'][ok] = -q[:, 2] * 1000.0
    if single:
        return {k: float(v[0]) for k, v in out.items()}
    return out


def compose(
    flexion_deg: float = 0.0,
    varus_deg: float = 0.0,
    ie_deg: float = 0.0,
    ml_mm: float = 0.0,
    ap_mm: float = 0.0,
    pd_mm: float = 0.0,
    side: str = 'right',
) -> np.ndarray:
    """T_FT from the six clinical values. The exact inverse of decompose."""
    s = side_sign(side)
    angles = np.radians([-flexion_deg, s * varus_deg, s * ie_deg])  # undo the clinical signs: a, b, c
    R = Rotation.from_euler('XYZ', angles).as_matrix()
    q = np.array([s * ml_mm, ap_mm, -pd_mm]) / 1000.0  # components along e1, e2, e3, in metres
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = _jcs_axes(R) @ q  # d = q1 * e1 + q2 * e2 + q3 * e3
    return T
