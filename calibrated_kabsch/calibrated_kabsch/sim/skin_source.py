"""Skin sources (M12, E10 control 1): where the skin vertices come from before any skin family moves them.

skel (default): skin_verts_no_sta of the 6-DOF npz, as skinned by SKEL or the stand-in (left out of the dataset
    records, so the data made before M12 keeps its bytes).
bone_fixed: each skin vertex keeps its rest position in one bone's anatomical frame and moves rigidly with the
    true bone: no skinning, no deformation. The rest pose is frame 0 of the body's holds motion (its BodyRest, as
    the tattoo layout). A tattoo site follows its layout segment; every other vertex the segment with the larger
    SKEL skin weight (femur against the tibia chain). With the slide families' shared_slide on, every tattoo of a
    segment then gets the same slide: the cluster stays rigid in every frame (the strict negative control of E10).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from calibrated_kabsch.sim.sta_field import SEGMENT_WEIGHT_KEYS, SEGMENTS, anatomical_bone_frames

SKIN_SOURCES = ('skel', 'bone_fixed')
DEFAULT_SKIN_SOURCE = 'skel'
BONE_FIXED_LABEL = 'bone_fixed skin: tattoos fixed in their bone frame, no SKEL skinning'


@dataclass(frozen=True)
class BodyRest:
    """Per skin vertex: its bone (index into SEGMENTS) and its rest position in that bone's anatomical frame (m)."""

    segment: np.ndarray  # (V,) int
    in_bone: np.ndarray  # (V, 3)


def body_rest(npz: dict, sites: dict[str, np.ndarray]) -> BodyRest:
    """The rest of a body from frame 0 of its holds npz; sites: segment -> the tattoo vertices of the layout."""
    side = str(npz['side'])
    weights = np.stack([np.asarray(npz[SEGMENT_WEIGHT_KEYS[s]], dtype=float) for s in SEGMENTS])
    segment = np.argmax(weights, axis=0)
    for s, vertices in sites.items():
        segment[np.asarray(vertices, dtype=int)] = SEGMENTS.index(s)
    skin0 = np.asarray(npz['skin_verts_no_sta'], dtype=float)[0]
    frames = anatomical_bone_frames(npz, side)
    in_bone = np.empty_like(skin0)
    for i, s in enumerate(SEGMENTS):
        mine = segment == i
        R, t = frames[s][0, :3, :3], frames[s][0, :3, 3]
        in_bone[mine] = (skin0[mine] - t) @ R  # R^T (x - t), row vectors
    return BodyRest(segment, in_bone)


def bone_fixed_npz(npz: dict, rest: BodyRest) -> dict:
    """The npz with skin_verts_no_sta replaced: every vertex at its rest position, carried by its true bone in
    every frame. Bones and every other array unchanged."""
    frames = anatomical_bone_frames(npz, str(npz['side']))
    skin = np.asarray(npz['skin_verts_no_sta'], dtype=float)
    out = np.empty_like(skin)
    for i, s in enumerate(SEGMENTS):
        mine = rest.segment == i
        T = frames[s]  # (P, 4, 4)
        out[:, mine] = np.einsum('pij,nj->pni', T[:, :3, :3], rest.in_bone[mine]) + T[:, None, :3, 3]
    return {**npz, 'skin_verts_no_sta': out}
