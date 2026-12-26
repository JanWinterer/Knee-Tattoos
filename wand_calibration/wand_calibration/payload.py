"""A result as the demo page gets it: plain JSON, long arrays as base64 of little-endian float32 or uint32.

World of the page: SKEL axes in metres (y up, x to the subject's left, z forward). Bone meshes are in the frame of the
simulator's bone, which is that of the scan; without a scan an estimated pose is turned back to it, so every bone drawn has
the same shape at its own place. A leg from files is drawn with its scanned bones, or straight sticks, and no skin.
"""

from __future__ import annotations

import base64

import numpy as np

from calibrated_kabsch.core.rigid_transforms import apply_T, inv_T, make_T
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.data.skel import SKEL_TO_ANAT
from wand_calibration import correction as corrections
from wand_calibration.landmarks import LANDMARKS, N_DEFAULT
from wand_calibration.points import EXPOSED_M
from wand_calibration.procedure import ANGLES
from wand_calibration.run import DOF, Result

STICK_M = {'FEMUR': (0.0, 0.42), 'TIBIA': (-0.38, 0.0)}  # along Z
GRID = 60  # points of a correction curve


def array(values, kind: str = 'f4') -> dict:
    """{shape, data} of an array."""
    values = np.ascontiguousarray(values, dtype=f'<{kind}')
    return {'shape': list(values.shape), 'data': base64.b64encode(values.tobytes()).decode()}


def rows12(T: np.ndarray) -> np.ndarray:
    """(..., 4, 4) -> (..., 12), the first three rows, one after the other."""
    return np.asarray(T)[..., :3, :].reshape(*np.shape(T)[:-2], 12)


def numbers(values) -> list:
    """A list for JSON: rounded, None where there is no value."""
    return [None if not np.isfinite(v) else round(float(v), 4) for v in np.asarray(values, dtype=float)]


def stick(bone: str, radius: float = 0.012, sides: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """(verts, faces) of a straight bone, wider at the knee."""
    low, high = STICK_M[bone]
    angle = 2.0 * np.pi * np.arange(sides) / sides
    ring = lambda z, r: np.column_stack([r * np.cos(angle), r * np.sin(angle), np.full(sides, z)])  # noqa: E731
    knee, far = (low, high) if bone == 'FEMUR' else (high, low)
    neck = knee + 0.05 * np.sign(far - knee)
    verts = np.concatenate([ring(knee, 2.4 * radius), ring(neck, radius), ring(far, radius)])
    faces = [
        t
        for k in (0, 1)
        for i in range(sides)
        for j in [(i + 1) % sides]
        for t in (
            (k * sides + i, k * sides + j, k * sides + sides + i),
            (k * sides + j, k * sides + sides + j, k * sides + sides + i),
        )
    ]
    return verts, np.array(faces)


def scene_of(result: Result) -> tuple[dict, np.ndarray, dict[str, np.ndarray]]:
    """(what stays the same over the page, T_world_tracker, segment -> touched frame in the mesh frame)."""
    recording, picture = result.recording, result.recording.picture
    segments = [recording.segment_map[i][0] for i in sorted(recording.segment_map)]
    if picture is not None:
        scene = {
            'skin': array(picture.skin),
            'skinFaces': array(picture.skin_faces, 'u4'),
            'bones': {s: {'verts': array(b.verts), 'faces': array(b.faces, 'u4')} for s, b in picture.bones.items()},
            'poses': array(np.stack([rows12(picture.poses[s]) for s in SEGMENTS])),
            'tattoos': array(picture.tattoos),
            'segments': segments,
            'holdFrames': [[f[0], f[-1]] for f in picture.hold_frames],
            'firstTracked': picture.first_tracked,
        }
        return scene, picture.T_world_tracker, result.truth_frame
    T_world = make_T(SKEL_TO_ANAT.T, [0.0, 0.5, 0.0]) @ inv_T(result.base.B0['FEMUR'])
    best = result.poses.get('truth', result.poses['calibrated'])
    poses = {s: np.concatenate([np.stack([h.bones[s] for h in result.holds]), best[s]]) for s in SEGMENTS}
    ids = sorted(recording.segment_map)
    seen = [h.tattoos[0] for h in recording.holds] + list(recording.tracking)
    dots = np.array([[apply_T(T_world, f[i]) if i in f else np.full(3, np.nan) for i in ids] for f in seen])
    n = len(result.holds)
    scene = {
        'skin': None,
        'skinFaces': None,
        'bones': {s: _bone_shape(result, s) for s in SEGMENTS},
        'poses': array(np.stack([rows12(T_world @ poses[s]) for s in SEGMENTS])),
        'tattoos': array(dots),
        'segments': segments,
        'holdFrames': [[k, k] for k in range(n)],
        'firstTracked': n,
    }
    return scene, T_world, {s: np.eye(4) for s in SEGMENTS}


def _bone_shape(result: Result, bone: str) -> dict:
    scan = result.scans.get(bone)
    if scan is None or scan.surface is None:
        verts, faces = stick(bone)
    else:
        verts = scan.surface.reshape(-1, 3)
        faces = np.arange(len(verts)).reshape(-1, 3)
    return {'verts': array(verts), 'faces': array(faces, 'u4')}


def touches_of(result: Result, T_world: np.ndarray) -> list[list[dict]]:
    """Per hold its touches in the world: where the point is, what was measured, the wand's direction. Points that come
    without a wand picture get one straight out from the knee."""
    out = []
    picture = result.recording.picture
    for k, (hold, record) in enumerate(zip(result.holds, result.recording.holds, strict=True)):
        here = []
        contacts = picture.contacts[k] if picture is not None else [None] * len(record.touches)
        for touch, contact in zip(record.touches, contacts, strict=True):
            fit = hold.fits[touch.bone]
            measured = apply_T(T_world, touch.xyz)
            if contact is None:
                centre = (T_world @ hold.bones[touch.bone])[:3, 3]
                away = measured - centre + 1e-6
                tip, direction, blocked = measured, away / np.linalg.norm(away), False
            else:
                tip, direction, blocked = contact.tip, contact.direction, contact.blocked
            here.append(
                {
                    'bone': touch.bone,
                    'point': touch.point,
                    'source': touch.source,
                    'tip': [round(float(v), 6) for v in tip],
                    'measured': [round(float(v), 6) for v in measured],
                    'direction': [round(float(v), 6) for v in direction],
                    'blocked': bool(blocked),
                    'off_mm': round(dict(zip(fit.points, fit.off_mm, strict=True)).get(touch.point, 0.0), 3),
                }
            )
        out.append(here)
    return out


def points_of(result: Result, in_mesh: dict[str, np.ndarray]) -> list[dict]:
    """The marked points of both bones: where they are on the drawn bone, and at which holds they were touched."""
    out = []
    for s in SEGMENTS:
        marks = result.scans[s].points if s in result.scans else {}
        touched = [h.points(s) for h in result.recording.holds]
        for name, p in marks.items():
            at = [round(1000.0 * float(v), 1) for v in apply_T(in_mesh[s], p)]
            out.append(
                {'bone': s, 'point': name, 'at_mm': at, 'holds': [k for k, t in enumerate(touched) if name in t]}
            )
    return out


def curves_of(result: Result) -> dict:
    """The size of the correction over its first angle: one curve, or one per value of the second angle."""
    c, holds = result.correction, result.holds
    x = {a: np.array([h.shown[a] for h in holds]) for a in ANGLES}
    first, *others = c.angles
    grid = np.linspace(min(0.0, x[first].min()), max(90.0, x[first].max()), GRID)
    second = others[0] if others else None
    levels = (
        sorted({float(round(v)) for v in (x[second].min(), x[second].mean(), x[second].max())}) if second else [None]
    )
    lines = []
    for level in levels:
        at = {a: np.full(GRID, x[a].mean()) for a in ANGLES} | {first: grid}
        if second:
            at[second] = np.full(GRID, level)
        size = corrections.curves(c, at)
        lines.append({'level': level, **{s: _size(size[s]) for s in SEGMENTS}})
    return {
        'angles': list(c.angles),
        'method': 'surface' if isinstance(c, corrections.SurfaceThroughHolds) else 'through holds',
        'grid': numbers(grid),
        'lines': lines,
        'holds': [
            {'x': round(h.shown[first], 3), **{s: _size(h.twist[s][None], True) for s in SEGMENTS}} for h in holds
        ],
    }


def _size(twist: np.ndarray, one: bool = False) -> dict:
    """deg and mm of (N, 6) twists."""
    deg = numbers(np.degrees(np.linalg.norm(twist[:, :3], axis=1)))
    mm = numbers(1000.0 * np.linalg.norm(twist[:, 3:], axis=1))
    return {'deg': deg[0], 'mm': mm[0]} if one else {'deg': deg, 'mm': mm}


def payload_of(result: Result) -> dict:
    """Everything the page shows of one run."""
    scene, T_world, in_mesh = scene_of(result)
    from_touched = {s: inv_T(T) for s, T in in_mesh.items()}
    drawn = lambda s, B: rows12(T_world @ B @ from_touched[s])  # noqa: E731
    recording = result.recording
    solid = 'truth' if 'truth' in result.poses else 'calibrated'
    holds = [
        {
            'name': h.name,
            'measured': {a: round(v, 3) for a, v in h.measured.items()},
            'shown': {a: round(v, 3) for a, v in h.shown.items()},
            'error_deg': {s: round(v, 3) for s, v in h.error_deg.items()},
            'error_mm': {s: round(v, 3) for s, v in h.error_mm.items()},
            'fit_mm': {s: round(h.fits[s].rms_mm, 3) for s in SEGMENTS},
            'truth_mm': None if h.truth_mm is None else {s: round(v, 3) for s, v in h.truth_mm.items()},
            'truth_deg': None if h.truth_deg is None else {s: round(v, 3) for s, v in h.truth_deg.items()},
            'measuredPose': [drawn(s, h.bones[s]).tolist() for s in SEGMENTS],
            'tattooPose': [drawn(s, h.tattoo_bones[s]).tolist() for s in SEGMENTS],
            'axes': [rows12(T_world @ h.bones[s]).tolist() for s in SEGMENTS],
        }
        for h in result.holds
    ]
    return {
        'name': result.procedure.name,
        'body': recording.name,
        'side': recording.side,
        'labels': result.labels,
        'label': recording.label,
        'warnings': result.warnings,
        'settings': {k: v for k, v in result.procedure.to_dict().items() if k != 'source'}
        | {'source': {k: v for k, v in result.procedure.source.items() if k != 'folder'}},
        'simulated': recording.picture is not None,
        'scene': scene,
        'scanned': result.procedure.frames == 'scan' and bool(result.scans),
        'points': points_of(result, in_mesh),
        'touches': touches_of(result, T_world),
        'holds': holds,
        'correction': curves_of(result),
        'tracking': {
            'times': numbers(recording.times_s),
            'solid': solid,
            'values': {m: {d: numbers(v) for d, v in values.items()} for m, values in result.values.items()},
            'errors': {m: {d: numbers(v) for d, v in e.items()} for m, e in result.errors.items()},
            'poses': {
                m: array(np.stack([drawn(s, result.poses[m][s]) for s in SEGMENTS])) for m in ('tattoos', 'calibrated')
            },
            'outside': result.outside.astype(int).tolist(),
            'seen': {s: result.tracked.seen[s].tolist() for s in SEGMENTS},
            'status': result.tracked.status,
        },
        'rmse': {m: {d: round(v, 4) for d, v in e.items()} for m, e in result.rmse().items()},
        'dofs': list(DOF),
    }


def landmark_list() -> dict[str, list[dict]]:
    """Per bone the landmarks a procedure can name, with what surgeons use them for."""
    return {
        s.lower(): [
            {'name': x.name, 'use': x.use, 'joint': x.joint, 'usual': i < N_DEFAULT} for i, x in enumerate(LANDMARKS[s])
        ]
        for s in SEGMENTS
    }


def open_part_mm() -> dict[str, float]:
    """How far from the knee centre along each bone an opened knee shows it."""
    return {s.lower(): round(1000.0 * min(-low, high)) for s, (low, high) in EXPOSED_M.items()}
