"""The strict tattoo layout of one body (M13b): surface points that pass the placement rules (sim/placement.py).

Candidates: the centroids of a subdivision x subdivision split of every skin triangle whose three vertices belong
to the segment's bone (skin_label, the largest SKEL skin weight), each standing for 1/subdivision^2 of its
triangle's area at pose 0. A candidate's position is the barycentric mix of its triangle's vertices and its normal
the normalised mix of their outward vertex normals, in every frame.

Admissible: in the segment's distance band and normal sector at pose 0 (tilt limit included), and facing the
segment's camera within max_view_deg in every frame of every motion given (all the body's motions, holds
included). Tattoos: greedy farthest-point sampling over the admissible points at pose 0, from the most distal
one, stopped when the next point would be closer than min_spacing_mm to a chosen one (`fit` points, a maximal
set at that spacing); the first n_per_segment of them are placed. Fewer than min_tattoos fitting points on a
segment stops the layout (StrictLayoutError): the rules are never relaxed to fit.

All positions are SKEL world (y up, x to the subject's left, z forward), metres, on skin_verts_no_sta.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from calibrated_kabsch.data.skel import bone_indices
from calibrated_kabsch.sim.placement import Placement
from calibrated_kabsch.sim.sta_field import SEGMENTS
from calibrated_kabsch.sim.tattoo_layout import SKEL_UP, look_at_cv, outward_vertex_normals

ANTERIOR = np.array([0.0, 0.0, 1.0])


class StrictLayoutError(ValueError):
    """A segment of a body has fewer fitting points than the placement's min_tattoos (stop rule)."""


@dataclass(frozen=True)
class SegmentLayout:
    """One segment's strict layout and its report numbers.

    triangles: (K, 3) skin vertex ids of each tattoo's triangle; weights: (K, 3) barycentric weights.
    candidates: (C, 3) candidate positions at pose 0; admissible: (C,) bool; placed: (K, 3) tattoo positions at pose 0.
    """

    segment: str
    triangles: np.ndarray
    weights: np.ndarray
    candidates: np.ndarray
    admissible: np.ndarray
    placed: np.ndarray
    admissible_area_cm2: float
    fit: int
    extent_mm: float  # largest distance between two placed tattoos at pose 0
    height_span_mm: tuple[float, float]  # lowest and highest placed tattoo, height above the knee centre


def lateral_direction(side: str) -> np.ndarray:
    """The subject's lateral direction of the leg in SKEL world (x points to the subject's left)."""
    return np.array([-1.0, 0.0, 0.0]) if side == 'right' else np.array([1.0, 0.0, 0.0])


def tibia_length(npz: dict) -> float:
    """Knee joint centre to ankle joint centre at pose 0, metres."""
    _, tibia = bone_indices(str(npz['side']))
    joints = np.asarray(npz['joints'], dtype=float)[0]
    return float(np.linalg.norm(joints[tibia] - joints[tibia + 1]))


def knee_centre(npz: dict) -> np.ndarray:
    _, tibia = bone_indices(str(npz['side']))
    return np.asarray(npz['joints'], dtype=float)[0, tibia]


def strict_cameras(npz: dict, placement: Placement) -> dict[str, np.ndarray]:
    """segment -> T_world_cam (OpenCV axes) of its camera: lateral of the femur band centre, along the
    horizontal anteromedial bisector from the tibia band centre, camera_distance_m away, looking at it."""
    side = str(npz['side'])
    knee, length = knee_centre(npz), tibia_length(npz)
    lateral = lateral_direction(side)
    directions = {'FEMUR': lateral, 'TIBIA': (ANTERIOR - lateral) / np.sqrt(2.0)}
    out = {}
    for segment, sign in (('FEMUR', 1.0), ('TIBIA', -1.0)):
        near, far = placement.rule(segment).band_m(length)
        centre = knee + sign * (near + far) / 2 * SKEL_UP
        out[segment] = look_at_cv(centre + placement.camera_distance_m * directions[segment], centre, SKEL_UP)
    return out


def subdivision_weights(n: int) -> np.ndarray:
    """(n^2, 3) barycentric weights of the centroids of the n x n split of a triangle."""
    up = [((i + 1 / 3) / n, (j + 1 / 3) / n) for i in range(n) for j in range(n - i)]
    down = [((i + 2 / 3) / n, (j + 2 / 3) / n) for i in range(n - 1) for j in range(n - 1 - i)]
    ab = np.array(up + down)
    return np.column_stack([ab, 1.0 - ab.sum(axis=1)])


def interpolate(values: np.ndarray, triangles: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """(..., V, 3) per-vertex values -> (..., C, 3) barycentric mixes over (C, 3) triangles and weights."""
    return np.einsum('...cki,ck->...ci', values[..., triangles, :], weights)


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def farthest_with_spacing(X: np.ndarray, start: int, spacing: float) -> np.ndarray:
    """Greedy farthest-point sampling of X from start, stopped when the next point is closer than spacing."""
    chosen = [int(start)]
    d = np.linalg.norm(X - X[start], axis=1)
    while len(chosen) < len(X):
        nxt = int(np.argmax(d))
        if d[nxt] < spacing:
            break
        chosen.append(nxt)
        d = np.minimum(d, np.linalg.norm(X - X[nxt], axis=1))
    return np.array(chosen)


def segment_layout(npzs: list[dict], segment: str, placement: Placement, n_per_segment: int) -> SegmentLayout:
    """The strict layout of one segment over all the body's motions (npzs; the first one's frame 0 is pose 0)."""
    first = npzs[0]
    side = str(first['side'])
    femur, tibia = bone_indices(side)
    bone = femur if segment == 'FEMUR' else tibia
    label = np.asarray(first['skin_label'])
    all_faces = np.asarray(first['skin_faces'])
    faces = all_faces[np.all(label[all_faces] == bone, axis=1)]
    w = subdivision_weights(placement.subdivision)
    triangles = np.repeat(faces, len(w), axis=0)  # (C, 3)
    weights = np.tile(w, (len(faces), 1))
    rule = placement.rule(segment)

    verts0 = np.asarray(first['skin_verts_no_sta'], dtype=float)[0]
    points0 = interpolate(verts0, triangles, weights)
    normals0 = unit(interpolate(outward_vertex_normals(verts0[None], all_faces)[0], triangles, weights))
    lateral = lateral_direction(side)
    toward = lateral if rule.toward == 'lateral' else -lateral
    azimuth = np.degrees(np.arctan2(normals0 @ toward, normals0 @ ANTERIOR))
    flat = np.hypot(normals0 @ toward, normals0 @ ANTERIOR) >= np.cos(np.radians(placement.max_tilt_deg))
    height = (points0 - knee_centre(first)) @ SKEL_UP
    near, far = rule.band_m(tibia_length(first))
    distance = height if segment == 'FEMUR' else -height
    ok = (
        (distance >= near)
        & (distance <= far)
        & flat
        & (azimuth >= rule.sector_deg[0])
        & (azimuth <= rule.sector_deg[1])
    )

    camera = strict_cameras(first, placement)[segment][:3, 3]
    cos_view = np.cos(np.radians(placement.max_view_deg))
    for npz in npzs:
        verts = np.asarray(npz['skin_verts_no_sta'], dtype=float)
        normals = unit(interpolate(outward_vertex_normals(verts, all_faces), triangles[ok], weights[ok]))
        points = interpolate(verts, triangles[ok], weights[ok])
        facing = (np.sum(normals * unit(camera - points), axis=-1) > cos_view).all(axis=0)
        ok[np.flatnonzero(ok)[~facing]] = False

    area = 0.5 * np.linalg.norm(
        np.cross(verts0[faces[:, 1]] - verts0[faces[:, 0]], verts0[faces[:, 2]] - verts0[faces[:, 0]]), axis=1
    )
    admissible_area_cm2 = float(np.repeat(area / len(w), len(w))[ok].sum() * 1e4)
    index = np.flatnonzero(ok)
    if len(index) == 0:
        raise StrictLayoutError(f'{segment}: no admissible surface point')
    fit = farthest_with_spacing(points0[index], int(np.argmin(height[index])), placement.min_spacing_mm / 1000)
    if len(fit) < placement.min_tattoos:
        raise StrictLayoutError(
            f'{segment}: {len(fit)} points fit at {placement.min_spacing_mm:g} mm spacing in {admissible_area_cm2:.1f} cm2, '
            f'fewer than {placement.min_tattoos}'
        )
    pick = index[fit[:n_per_segment]]
    placed = points0[pick]
    gaps = np.linalg.norm(placed[:, None] - placed[None], axis=-1)
    return SegmentLayout(
        segment=segment,
        triangles=triangles[pick],
        weights=weights[pick],
        candidates=points0,
        admissible=ok,
        placed=placed,
        admissible_area_cm2=admissible_area_cm2,
        fit=len(fit),
        extent_mm=float(gaps.max() * 1000),
        height_span_mm=(float(height[pick].min() * 1000), float(height[pick].max() * 1000)),
    )


def strict_segments(npzs: list[dict], placement: Placement, n_per_segment: int) -> dict[str, SegmentLayout]:
    """segment -> SegmentLayout for both segments (StrictLayoutError on the first segment that fails)."""
    return {segment: segment_layout(npzs, segment, placement, n_per_segment) for segment in SEGMENTS}


def layout_record(segments: dict[str, SegmentLayout], npz: dict, placement: Placement, body_id: str) -> dict:
    """Arrays for the layout file of a body (layout/<body_id>.npz; knee_viz draws them): pose-0 skin mesh, the
    cameras, and per segment the candidates, the admissible mask, the placed tattoos and the report numbers."""
    cams = strict_cameras(npz, placement)
    length = tibia_length(npz)
    out = {
        'body_id': np.array(body_id),
        'side': np.array(str(npz['side'])),
        'skin_verts0': np.asarray(npz['skin_verts_no_sta'], dtype=float)[0],
        'skin_faces': np.asarray(npz['skin_faces']),
        'knee0': knee_centre(npz),
        'tibia_length_m': np.array(length),
        'T_world_cam_FEMUR': cams['FEMUR'],
        'T_world_cam_TIBIA': cams['TIBIA'],
    }
    for segment, s in segments.items():
        near, far = placement.rule(segment).band_m(length)
        sign = 1.0 if segment == 'FEMUR' else -1.0
        out |= {
            f'{segment}_band_m': np.sort(sign * np.array([near, far])),  # signed heights above the knee centre
            f'{segment}_candidates': s.candidates,
            f'{segment}_admissible': s.admissible,
            f'{segment}_placed': s.placed,
            f'{segment}_area_cm2': np.array(s.admissible_area_cm2),
            f'{segment}_fit': np.array(s.fit),
            f'{segment}_extent_mm': np.array(s.extent_mm),
            f'{segment}_height_span_mm': np.array(s.height_span_mm),
        }
    return out
