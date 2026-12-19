"""Real recordings. rigid_scene_trial turns a recording of markers on one rigid object into a trial.

The markers are split into two halves along the object's long axis, standing in for femur and tibia. Since
nothing moves between them, the true knee pose is the identity, and whatever the estimator reports is
tracking error from the camera. The calibration positions are each marker's median position after aligning
all frames to the frame with the most markers.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from calibrated_kabsch.core.rigid_transforms import apply_T, kabsch, make_T
from calibrated_kabsch.data import io
from calibrated_kabsch.data.trial import Trial, Truth


def marker_map(markers: dict[int, dict[int, np.ndarray]], n_pass: int = 3) -> tuple[dict[int, np.ndarray], int]:
    """Rigid-scene map in the coordinates of the frame with the most markers: ({id: (3,)}, f0)."""
    f0 = max(markers, key=lambda f: len(markers[f]))  # reference frame: the one with the most markers
    ref = dict(markers[f0])
    for _ in range(n_pass):  # repeat, so the alignment uses the median map instead of one noisy frame
        collected = {}
        for fr in markers.values():
            shared = sorted(fr.keys() & ref.keys())
            if len(shared) < 4:
                continue
            # M moves this frame's markers onto the reference
            M = kabsch(np.array([fr[i] for i in shared]), np.array([ref[i] for i in shared]))
            for i, p in fr.items():
                collected.setdefault(i, []).append(apply_T(M, p))
        # median aligned position of each marker seen in at least 10 frames
        ref = {i: np.median(ps, axis=0) for i, ps in collected.items() if len(ps) >= 10}
    return ref, f0


def pick_groups(ref: dict[int, np.ndarray]) -> tuple[list[int], list[int]]:
    """Split the map into two spatial groups along its main axis."""
    ids = sorted(ref)
    P = np.array([ref[i] for i in ids])
    # position of each marker along the main axis (first principal direction)
    proj = (P - P.mean(0)) @ np.linalg.svd(P - P.mean(0))[2][0]
    order = np.argsort(proj)
    return [ids[k] for k in order[: len(ids) // 2]], [ids[k] for k in order[len(ids) // 2 :]]


def rigid_scene_trial(markers_csv: str | Path, name: str, fps: float = 30.0) -> Trial:
    markers = io.read_markers(markers_csv)
    ref, f0 = marker_map(markers)
    g1, g2 = pick_groups(ref)
    smap = {i: ('FEMUR', True) for i in g1} | {i: ('TIBIA', True) for i in g2}
    c1 = np.mean([ref[i] for i in g1], axis=0)
    c2 = np.mean([ref[i] for i in g2], axis=0)
    n = max(markers) + 1
    B = np.full((n, 4, 4), np.nan)
    # both bones get the same frame, halfway between the groups, so the true T_FT is the identity
    B[f0] = make_T(np.eye(3), (c1 + c2) / 2)
    truth = Truth(T_FT=np.tile(np.eye(4), (n, 1, 1)), B_F=B, B_T=B.copy())
    return Trial(
        name=name,
        markers=markers,
        segment_map=smap,
        side='right',
        fps=fps,
        source=f'REAL camera, rigid scene: {len(g1)}+{len(g2)} markers on one table',
        notes=['not a knee: every value is tracking error (truth = 0)'],
        calib_frames=[f0],
        calib_snapshot=ref,
        truth=truth,
        times=io.read_times(markers_csv),
        extras={'kind': 'rigid_scene', 'markers_csv': str(Path(markers_csv).resolve()), 'groups': [g1, g2]},
    )
