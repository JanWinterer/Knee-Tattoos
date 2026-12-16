"""Encoding numbers for the viewer pages, and the SKEL bone meshes they share.

Arrays go to the page as base64 typed arrays (b64) or as nested lists rounded to a few digits with NaN as
null (rounded). Transforms are sent as their top three rows, 12 numbers. Coordinates are SKEL world (metres,
y up), which three.js also uses.
"""

from __future__ import annotations

import base64

import numpy as np
import pandas as pd

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.rigid_transforms import apply_T, inv_T
from calibrated_kabsch.data.skel import bone_indices

BONE_NAMES = {
    1: 'femur',
    2: 'tibia + fibula',
    3: 'talus',
    4: 'calcaneus',
    5: 'toes',
    6: 'femur',
    7: 'tibia + fibula',
    8: 'talus',
    9: 'calcaneus',
    10: 'toes',
}


def b64(array: np.ndarray, dtype) -> str:
    """Raw bytes of the array as base64, for the page to read as a typed array."""
    return base64.b64encode(np.ascontiguousarray(array, dtype=dtype).tobytes()).decode()


def rounded(values, digits: int):
    """Nested lists rounded to digits, NaN as None (JSON null)."""
    values = np.round(np.asarray(values, dtype=float), digits)
    if values.ndim == 0:
        return None if not np.isfinite(values) else float(values)
    return [rounded(v, digits) for v in values]


def mat12(T: np.ndarray) -> list | None:
    """Top three rows of a (4, 4) transform rounded to 6 digits; None if any entry is not finite."""
    return None if not np.all(np.isfinite(T)) else [round(float(v), 6) for v in T[:3, :].ravel()]


def mat12_list(transforms: np.ndarray) -> list:
    """(P, 4, 4) -> list of 12 numbers per frame (top three rows), rounded, NaN entries as None."""
    return [rounded(T[:3, :].ravel(), 6) for T in transforms]


def dof_summary(errors: pd.DataFrame, statistics: tuple[str, ...] = ('median', 'p95', 'max')) -> dict:
    """|error| statistics of each DOF: median, 95th percentile and maximum, as plain floats."""
    out = {}
    for dof in knee_angles.DOF:
        absolute = errors[dof].abs()
        values = {'median': absolute.median(), 'p95': absolute.quantile(0.95), 'max': absolute.max()}
        out[dof] = {name: float(values[name]) for name in statistics}
    return out


def local_points(W: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Points P (N, 3) in world -> the frame W (4, 4)."""
    return apply_T(inv_T(W), P)


def bone_world_frames(npz: dict, truth_frames: dict, side: str) -> dict:
    """label -> (P, 4, 4) world transform for every bone used by the bone or skin mesh.

    Femur and tibia: the true anatomical frames (truth_frames 'B_F', 'B_T'). Other bones: SKEL's
    bone_transforms.
    """
    fi, ti = bone_indices(side)
    BT = np.asarray(npz['bone_transforms'], dtype=float)
    labels = set(np.unique(npz['bone_label']).tolist()) | set(np.unique(npz['skin_label']).tolist())
    return {int(b): truth_frames['B_F'] if b == fi else truth_frames['B_T'] if b == ti else BT[:, b] for b in labels}


def bones_payload(npz: dict, W: dict, side: str) -> list:
    """One entry per bone: its vertices in its own frame at pose 0, its faces, and its frame per pose."""
    fi, ti = bone_indices(side)
    V = np.asarray(npz['bone_verts'], dtype=float)
    F = np.asarray(npz['bone_faces'])
    L = np.asarray(npz['bone_label'])
    out = []
    for b in sorted(int(x) for x in np.unique(L)):
        idx = np.flatnonzero(b == L)
        remap = np.full(len(L), -1)
        remap[idx] = np.arange(len(idx))  # renumber this bone's vertices from 0
        f = remap[F[np.all(L[F] == b, axis=1)]]  # faces whose three vertices all belong to this bone
        out.append(
            {
                'label': b,
                'name': BONE_NAMES.get(b, str(b)),
                'seg': 'FEMUR' if b == fi else 'TIBIA' if b == ti else None,
                'pos': b64(local_points(W[b][0], V[0, idx]), np.float32),
                'faces': b64(f, np.uint32),
                'frames': [mat12(T) for T in W[b]],
            }
        )
    return out
