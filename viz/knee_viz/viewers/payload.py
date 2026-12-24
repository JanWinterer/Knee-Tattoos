"""Encoding numbers for the viewer pages, and the SKEL bone meshes they share.

Arrays go to the page as base64 typed arrays (b64) or as nested lists rounded to a few digits with NaN as
null (rounded). Transforms are sent as their top three rows, 12 numbers. Coordinates are SKEL world (metres,
y up), which three.js also uses.
"""

from __future__ import annotations

import base64
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.rigid_transforms import apply_T, inv_T
from calibrated_kabsch.data import run_folder
from calibrated_kabsch.data import trial as trial_io
from calibrated_kabsch.data.skel import bone_indices
from calibrated_kabsch.data.trial import Trial, Truth
from calibrated_kabsch.evaluation import metrics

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
    out = values.astype(object)  # Python floats
    out[~np.isfinite(values)] = None
    return out.tolist()


def mat12(T: np.ndarray) -> list | None:
    """Top three rows of a (4, 4) transform rounded to 6 digits; None if any entry is not finite."""
    return None if not np.all(np.isfinite(T)) else [round(float(v), 6) for v in T[:3, :].ravel()]


def mat12_list(transforms: np.ndarray) -> list:
    """(P, 4, 4) -> list of 12 numbers per frame (top three rows), rounded, NaN entries as None."""
    return rounded(np.asarray(transforms)[:, :3, :].reshape(len(transforms), 12), 6)


def flat12(transforms: np.ndarray) -> str:
    """(P, 4, 4) -> base64 float32 of the top three rows, 12 numbers per frame."""
    return b64(transforms[:, :3, :].reshape(len(transforms), 12), np.float32)


class Pack:
    """Many arrays in one small compressed block, for a page with a lot of data (static/explorer/unpack.js reads it).

    Numbers are stored as whole steps from a middle value in 16 bits, NaN as the lowest value. The last axis is time:
    along it only the differences are kept, low bytes and high bytes apart, which deflate compresses well.
    """

    NAN = -32768

    def __init__(self) -> None:
        self.index: dict[str, list] = {}
        self.parts: list[bytes] = []
        self.size = 0

    def add(self, name: str, values: np.ndarray, step: float) -> None:
        """Values to the nearest step; the step grows if the range needs more than 16 bits."""
        values = np.asarray(values, dtype=float)
        ok = np.isfinite(values)
        low, high = (values[ok].min(), values[ok].max()) if ok.any() else (0.0, 0.0)
        middle, step = (low + high) / 2, max(step, (high - low) / 65000)
        q = np.full(values.shape, self.NAN, dtype=np.int64)
        q[ok] = np.round((values[ok] - middle) / step)
        self._append(name, np.diff(q, axis=-1, prepend=0), values.shape, float(step), float(middle))

    def add_ints(self, name: str, values: np.ndarray) -> None:
        """Whole numbers from 0 to 65535, exactly."""
        values = np.asarray(values)
        if values.size and (values.min() < 0 or values.max() > 65535):
            raise ValueError(f'{name}: values outside 0 to 65535')
        self._append(name, np.diff(values.astype(np.int64), axis=-1, prepend=0), values.shape, 0, 0)

    def _append(self, name: str, differences: np.ndarray, shape: tuple, step: float, middle: float) -> None:
        raw = (differences & 0xFFFF).astype('<u2').tobytes()  # differences wrap around, and so does their sum
        self.index[name] = [self.size, list(shape), step, middle]
        self.parts.append(raw[0::2] + raw[1::2])
        self.size += len(raw)

    def encoded(self) -> dict:
        """{'index': name -> [offset, shape, step, middle], 'data': base64 of the deflated bytes}."""
        return {'index': self.index, 'data': base64.b64encode(zlib.compress(b''.join(self.parts), 9)).decode()}


def read_json(path: Path) -> dict:
    if not path.exists():
        raise ValueError(f'{path}: missing')
    return json.loads(path.read_text())


def dof_summary(errors: pd.DataFrame, statistics: tuple[str, ...] = ('median', 'p95', 'max')) -> dict:
    """|error| statistics of each DOF (metrics.summary: median, p95, max), as plain floats."""
    table = metrics.summary(errors[list(knee_angles.DOF)])
    return {dof: {name: float(table.loc[dof, name]) for name in statistics} for dof in knee_angles.DOF}


def trial_and_diagnostics(run_dir: Path) -> tuple[Trial, dict]:
    """The trial a run folder ran on (the trial folder named in run.json) and the run's diagnostics."""
    return trial_io.load(run_folder.read(run_dir).meta['trial_folder']), run_folder.read_diagnostics(run_dir)


def knee_reference(npz: dict, side: str) -> np.ndarray:
    """(3,) the tibia joint at pose 0, SKEL world metres: where the pages centre the knee."""
    _, tibia_index = bone_indices(side)
    return np.asarray(npz['joints'], dtype=float)[0, tibia_index]


def truth_payload(truth: Truth, side: str) -> dict:
    """The true knee DOF per frame and the true femur, tibia and knee transforms."""
    return {
        'dof': {k: rounded(v, 3) for k, v in knee_angles.decompose(truth.T_FT, side).items()},
        'B_F': mat12_list(truth.B_F),
        'B_T': mat12_list(truth.B_T),
        'T_FT': mat12_list(truth.T_FT),
    }


def tattoos_payload(diag: dict, knee0: np.ndarray) -> dict:
    """Tattoo ids, segments and height above the knee (mm; SKEL world y is up, leg straight at calibration)."""
    return {
        'ids': [int(m) for m in diag['ids']],
        'seg': [str(s) for s in diag['segment']],
        'height_mm': rounded((diag['P0'] - knee0)[:, 1] * 1000.0, 0),
    }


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
