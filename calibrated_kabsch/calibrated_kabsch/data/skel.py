"""SKEL knee-bend exports: true bone frames, and a trial made from skin vertices.

SKEL world has y up, x towards the subject's left and z forward. The anatomical axes are X right,
Y anterior, Z proximal, so X = -x, Y = z, Z = y. Femur and tibia are bones 1 and 2 (right leg) or 6 and 7
(left leg) in bone_transforms.

At pose 0 (standing, knee straight) both true frames have the anatomical axes and sit at the knee joint
centre. In later poses each moves with its SKEL bone. tests/data/test_skel.py checks that the flexion they
give matches knee_deg in the npz.

dense_trial uses skin vertices outside a band around the knee as perfect markers. Their error comes from
SKEL's skinning moving the skin over the bones, which is not real soft-tissue motion.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from calibrated_kabsch.core.rigid_transforms import inv_T, make_T
from calibrated_kabsch.data import io
from calibrated_kabsch.data.trial import Trial, Truth

SKEL_TO_ANAT = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
FEMUR_ID0, TIBIA_ID0 = 100, 200
SKEL_NOTE = 'skin drift = SKEL skinning, not real soft tissue'
STANDIN_NOTE = 'skin drift = stand-in blend skinning, not real soft tissue'
# Label of every file made by sim/skel6dof.py (saved in the file as 'label', and added to trial notes).
SKEL6DOF_LABEL = 'synthetic; assumed STA model; SKEL pose correctives not updated for non-flexion DOF'


def bone_indices(side: str) -> tuple[int, int]:
    """(femur, tibia) indices into bone_transforms / joints."""
    return {'right': (1, 2), 'left': (6, 7)}[side]


def true_bone_frames(npz: dict, side: str) -> tuple[np.ndarray, np.ndarray]:
    """Femur and tibia anatomical frames per pose, as T_world_bone (P,4,4)."""
    fi, ti = bone_indices(side)
    bone_T = np.asarray(npz['bone_transforms'], dtype=float)
    knee0 = np.asarray(npz['joints'], dtype=float)[0, ti]
    B0 = make_T(SKEL_TO_ANAT.T, knee0)  # columns = anatomical axes in SKEL world
    out = []
    for idx in (fi, ti):
        carry = bone_T[:, idx] @ inv_T(bone_T[0, idx])  # the bone's motion since pose 0, for every pose
        out.append(carry @ B0)  # move the pose-0 anatomical frame along with the bone
    return out[0], out[1]


def true_T_FT(npz: dict, side: str) -> np.ndarray:
    """True tibia-in-femur pose per frame."""
    B_F, B_T = true_bone_frames(npz, side)
    return inv_T(B_F) @ B_T


def is_skel6dof(npz_path: str | Path) -> bool:
    """True for files of the 6-DOF generator: skel6dof_<motion>_<gender>_<side>_seed<k>.npz."""
    return Path(npz_path).stem.startswith('skel6dof_')


def gender_of(npz_path: str | Path) -> str:
    """'male' / 'female' / 'standin' from knee_bend_anim_<gender>_<side>.npz
    or skel6dof_<motion>_<gender>_<side>_seed<k>.npz (the motion name may contain underscores)."""
    name_parts = Path(npz_path).stem.split('_')
    if is_skel6dof(npz_path):
        return name_parts[-3]
    return name_parts[-2]


def source_label(gender: str) -> str:
    """The mesh of a body of this gender ('male', 'female' or 'standin')."""
    return 'STAND-IN mesh (not SKEL)' if gender == 'standin' else f'SKEL {gender}'


def drift_note(gender: str) -> str:
    """What the 'skin drift' of a body of this gender really is (goes into every label)."""
    return STANDIN_NOTE if gender == 'standin' else SKEL_NOTE


def source_name(npz_path: str | Path, side: str) -> str:
    return f'{source_label(gender_of(npz_path))}, {side} knee'


def skin_note(npz_path: str | Path) -> str:
    """drift_note of this source, plus the 6-DOF generator label for its files."""
    note = drift_note(gender_of(npz_path))
    if is_skel6dof(npz_path):
        note = f'{note}; 6-DOF generator: {SKEL6DOF_LABEL}'
    return note


def farthest_points(X: np.ndarray, n: int, start: int) -> np.ndarray:
    """Indices of n points of X spread out by farthest-point sampling, beginning at index start."""
    chosen = [int(start)]
    d = np.linalg.norm(X - X[chosen[0]], axis=1)  # d: distance of every point to its nearest chosen point
    while len(chosen) < min(n, len(X)):
        chosen.append(int(np.argmax(d)))  # take the point farthest from all chosen ones
        d = np.minimum(d, np.linalg.norm(X - X[chosen[-1]], axis=1))
    return np.array(chosen)


def dense_trial(
    npz_path: str | Path,
    side: str | None = None,
    n_per_segment: int = 12,
    band_above_mm: float = 100.0,
    band_below_mm: float = 50.0,
    seed: int = 0,
    fps: float = 30.0,
) -> Trial:
    """Skin vertices outside the knee band as perfect markers (see module docstring)."""
    npz = io.load_npz(npz_path)
    side = side or str(npz['side'])
    fi, ti = bone_indices(side)
    verts = np.asarray(npz['skin_verts'], dtype=float)  # (P,V,3)
    label = np.asarray(npz['skin_label'])
    knee = np.asarray(npz['joints'], dtype=float)[0, ti]
    height = (verts[0] - knee) @ np.array([0.0, 1.0, 0.0])  # SKEL world y up, leg straight at pose 0
    segment_map, markers = {}, {p: {} for p in range(len(verts))}
    for seg, lab, keep, id0 in (
        ('FEMUR', fi, height > band_above_mm / 1000, FEMUR_ID0),
        ('TIBIA', ti, height < -band_below_mm / 1000, TIBIA_ID0),
    ):
        cand = np.flatnonzero((label == lab) & keep)  # skin vertices of this bone, outside the knee band
        if len(cand) < 3:
            raise ValueError(f'only {len(cand)} {seg} candidate vertices outside the knee band')
        start = np.random.default_rng(seed).integers(len(cand))  # same seed for each segment
        # n_per_segment spread-out vertices, chosen at pose 0
        pick = cand[farthest_points(verts[0, cand], n_per_segment, start)]
        for k, v in enumerate(pick):
            segment_map[id0 + k] = (seg, True)
            for p in range(len(verts)):
                markers[p][id0 + k] = verts[p, v]
    B_F, B_T = true_bone_frames(npz, side)
    truth = Truth(T_FT=inv_T(B_F) @ B_T, B_F=B_F, B_T=B_T, points=None, knee_deg=np.asarray(npz['knee_deg'], float))
    return Trial(
        name=f'dense_{Path(npz_path).stem.removeprefix("knee_bend_anim_")}',
        markers=markers,
        segment_map=segment_map,
        side=side,
        fps=fps,
        source=source_name(npz_path, side) + ', dense skin-vertex markers',
        notes=[skin_note(npz_path)],
        truth=truth,
        extras={'kind': 'dense', 'npz': str(Path(npz_path).resolve()), 'n_per_segment': n_per_segment, 'seed': seed},
    )


def marker_vertex_indices(trial: Trial, skin_verts: np.ndarray) -> dict[int, int]:
    """Skin vertex of each dense-trial tattoo (dense_trial), found by exact position match at frame 0.
    skin_verts: (P, V, 3). Raises ValueError if a tattoo is not on a vertex."""
    indices = {}
    for marker_id, position in trial.markers[0].items():
        distances = np.linalg.norm(skin_verts[0] - position, axis=1)
        indices[marker_id] = int(np.argmin(distances))
        if distances[indices[marker_id]] > 1e-12:
            raise ValueError(f'tattoo {marker_id} is not on a skin vertex; the dense trial changed')
    return indices


def markers_from_vertices(skin_verts: np.ndarray, vertex_of: dict[int, int]) -> dict:
    """{frame: {id: (3,)}} from a (P, V, 3) skin vertex array, e.g. the skin without STA."""
    return {
        frame: {marker_id: skin_verts[frame, vertex] for marker_id, vertex in vertex_of.items()}
        for frame in range(len(skin_verts))
    }
