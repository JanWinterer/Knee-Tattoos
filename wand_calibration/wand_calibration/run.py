"""One procedure from its settings to its result: measure, find the bones at every hold, build the correction, track.

    recording  = sources.record(procedure)           labelled points and tattoos
    bones      = scan laid onto the touches, every hold   frames.fit_bone
    base       = tattoos on the bones of the first hold   base_calibration
    correction = twist at every hold, and between    correction.build
    tracking   : K = tattoo fit (Kabsch), B = K @ exp(correction(angles of K)), T_FT = inv(B_femur) @ B_tibia

With a truth in the recording, the errors compare every value in the same bone frames, so they hold what the skin, the
tracking and the touches add, not a different choice of axes.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

from calibrated_kabsch import parallel
from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.calibration import Calibration, median_snapshot
from calibrated_kabsch.core.correction.hip import hip_flexion
from calibrated_kabsch.core.correction.se3 import se3_exp, se3_log
from calibrated_kabsch.core.estimate import estimate_frame
from calibrated_kabsch.core.rigid_transforms import inv_T
from calibrated_kabsch.core.segments import SEGMENTS, SegmentMap, usable_points
from wand_calibration import correction as corrections
from wand_calibration.frames import (
    BoneFit,
    check_against_tattoos,
    check_sides,
    fit_bone,
    knee_axes,
    scans_from_touches,
)
from wand_calibration.procedure import ANGLES, POSE_COLUMNS, Checks, Procedure, ProcedureError, with_setting
from wand_calibration.recording import HoldRecord, Recording, Scan
from wand_calibration.sources import record, simulator

DOF = knee_angles.DOF
EXACT = 'exact wand: the touches add no error'
logger = logging.getLogger(__name__)


@dataclass
class FirstPass:
    """The tattoo fit of a list of frames. K: segment -> (P, 4, 4), NaN where a segment could not be fitted; status (P,);
    rms_mm and seen: segment -> (P,); angles: angle name -> (P,)."""

    K: dict[str, np.ndarray]
    status: list[str]
    rms_mm: dict[str, np.ndarray]
    seen: dict[str, np.ndarray]
    angles: dict[str, np.ndarray]

    @property
    def ok(self) -> np.ndarray:
        return np.array([s == 'OK' for s in self.status]) & np.isfinite(self.angles['knee'])


def pose_angles(B: dict[str, np.ndarray], femur_reference: np.ndarray, side: str) -> dict[str, np.ndarray]:
    """angle name (procedure.ANGLES) -> (P,) from bone poses segment -> (P, 4, 4). The hip angles are those of the thigh
    since the reference hold, so they need a pelvis that has not moved."""
    knee = knee_angles.decompose(inv_T(B['FEMUR']) @ B['TIBIA'], side)
    out = {name: np.asarray(knee[column]) for name, column in POSE_COLUMNS.items() if column in knee}
    s = knee_angles.side_sign(side)
    out['hip'] = hip_flexion(B['FEMUR'], femur_reference)
    R = np.einsum('ji,pjk->pik', femur_reference[:3, :3], B['FEMUR'][:, :3, :3])  # the thigh in its first axes
    out['hip_side'] = -s * np.rad2deg(np.arcsin(np.clip(-R[:, 0, 2], -1.0, 1.0)))
    out['hip_rotation'] = np.full(len(R), np.nan)
    ok = np.isfinite(R).all(axis=(1, 2))
    if ok.any():  # turned about its own long axis: what is left after swinging the axis back
        axis, first = R[ok][:, :, 2], np.array([0.0, 0.0, 1.0])
        cross = np.cross(axis, first)
        sine = np.linalg.norm(cross, axis=1, keepdims=True)
        angle = np.arctan2(sine[:, 0], axis @ first)
        back = Rotation.from_rotvec(np.where(sine > 1e-12, cross / np.maximum(sine, 1e-12), 0.0) * angle[:, None])
        left = back.as_matrix() @ R[ok]
        out['hip_rotation'][ok] = s * np.rad2deg(np.arctan2(left[:, 1, 0], left[:, 0, 0]))
    return out


def first_pass(frames: list[dict], segment_map: SegmentMap, base: Calibration) -> FirstPass:
    """The bones as the tattoos show them, without a correction."""
    results = [estimate_frame(seen, segment_map, base) for seen in frames]
    K = {s: np.stack([r.B[s] for r in results]) for s in SEGMENTS}
    bad = np.array([r.status != 'OK' for r in results])
    for s in SEGMENTS:
        K[s][bad] = np.nan
    return FirstPass(
        K=K,
        status=[r.status for r in results],
        rms_mm={s: np.array([r.rms_mm[s] for r in results]) for s in SEGMENTS},
        seen={s: np.array([r.n_used[s] for r in results]) for s in SEGMENTS},
        angles=pose_angles(K, base.B0['FEMUR'], base.side),
    )


@dataclass
class HoldResult:
    """What one hold gave. bones: segment -> (4, 4) measured pose. fits: how the points fitted. twist: segment -> (6,), the
    skin error the hold shows (rad, m). shown and measured: angle -> value from the tattoos and from the touched bones.
    error_mm, error_deg: segment -> how far the tattoos put the bone off; truth_mm, truth_deg: the measured pose against the
    truth, None without one. drift_mm: movement of the tattoos during the hold. tattoo_bones: the poses the tattoos show."""

    name: str
    bones: dict[str, np.ndarray]
    fits: dict[str, BoneFit]
    twist: dict[str, np.ndarray]
    shown: dict[str, float]
    measured: dict[str, float]
    error_mm: dict[str, float]
    error_deg: dict[str, float]
    drift_mm: float
    tattoo_bones: dict[str, np.ndarray]
    truth_mm: dict[str, float] | None = None
    truth_deg: dict[str, float] | None = None


@dataclass
class Result:
    """The outcome of a procedure. poses: 'tattoos' and 'calibrated' (and 'truth') -> segment -> (P, 4, 4) while tracking;
    values: the same names -> DOF -> (P,); errors: 'tattoos', 'calibrated' -> DOF -> (P,), empty without truth."""

    procedure: Procedure
    recording: Recording
    base: Calibration
    holds: list[HoldResult]
    correction: object
    tracked: FirstPass
    poses: dict[str, dict[str, np.ndarray]]
    values: dict[str, dict[str, np.ndarray]]
    errors: dict[str, dict[str, np.ndarray]]
    outside: np.ndarray
    warnings: list[str]
    labels: list[str]
    scans: dict[str, Scan]  # what was laid onto the touches: the scans, or the points of the reference hold
    truth_frame: dict[str, np.ndarray] = field(default_factory=dict)  # bone frame of the run in the truth's bone frame

    def rmse(self) -> dict[str, dict[str, float]]:
        """'tattoos' and 'calibrated' -> DOF -> root mean square error over the tracked frames with an estimate."""
        return {
            m: {
                d: float(np.sqrt(np.nanmean(np.square(v)))) if np.isfinite(v).any() else float('nan')
                for d, v in e.items()
            }
            for m, e in self.errors.items()
        }


def drift_mm(frames: list[dict]) -> float:
    """rms distance the tattoos moved between the first and the last third of a hold's frames; 0 for a single frame."""
    n = len(frames) // 3
    if not n:
        return 0.0
    first, last = (median_snapshot(dict(enumerate(part)), range(n)) for part in (frames[:n], frames[-n:]))
    moved = [np.linalg.norm(first[i] - last[i]) for i in first if i in last]
    return 1000.0 * float(np.sqrt(np.mean(np.square(moved)))) if moved else 0.0


def base_calibration(recording: Recording, bones: dict[str, np.ndarray]) -> Calibration:
    """Tattoo positions and bones (segment -> (4, 4)) at the reference hold."""
    reference = recording.holds[0]
    if not reference.tattoos:
        raise ProcedureError(f'{reference.name}: no tattoos were seen at the reference hold')
    snapshot = median_snapshot(dict(enumerate(reference.tattoos)), range(len(reference.tattoos)))
    P0 = {s: usable_points(snapshot, recording.segment_map, s) for s in SEGMENTS}
    for s in SEGMENTS:
        if len(P0[s]) < 3:
            raise ProcedureError(f'reference hold: {len(P0[s])} tattoos seen on the {s.lower()}, at least 3 are needed')
    return Calibration(P0=P0, B0=bones, frame_source='landmarks', side=recording.side, calib_frame=0, method='touched')


def measure_hold(
    recording: Recording, base: Calibration, hold: HoldRecord, fits: dict[str, BoneFit], checks: Checks
) -> HoldResult:
    """What the tattoos make of the bones found at one hold."""
    bones = {s: fits[s].T for s in SEGMENTS}
    if not hold.tattoos:
        raise ProcedureError(f'{hold.name}: no tattoos were seen during this hold')
    seen = first_pass(hold.tattoos, recording.segment_map, base)
    ok = seen.ok
    if not ok.any():
        raise ProcedureError(f'{hold.name}: too few tattoos were seen to use this hold ({seen.status[0]})')
    y = {s: se3_log(inv_T(seen.K[s][ok]) @ bones[s]).mean(axis=0) for s in SEGMENTS}
    for s in SEGMENTS:
        check_against_tattoos(hold.name, s, bones[s], seen.K[s][ok][0], checks)
    shown = {s: bones[s] @ inv_T(se3_exp(y[s][None])[0]) for s in SEGMENTS}  # the mean tattoo fit of the hold
    off = {s: inv_T(bones[s]) @ shown[s] for s in SEGMENTS}
    at = pose_angles({s: bones[s][None] for s in SEGMENTS}, base.B0['FEMUR'], base.side)
    return HoldResult(
        name=hold.name,
        bones=bones,
        fits=fits,
        twist=y,
        shown={a: float(np.mean(v[ok])) for a, v in seen.angles.items()},
        measured={a: float(v[0]) for a, v in at.items()},
        error_mm={s: 1000.0 * float(np.linalg.norm(off[s][:3, 3])) for s in SEGMENTS},
        error_deg={s: float(np.degrees(Rotation.from_matrix(off[s][:3, :3]).magnitude())) for s in SEGMENTS},
        drift_mm=drift_mm(hold.tattoos),
        tattoo_bones=shown,
    )


def true_frames(frames: str, recording: Recording, base: Calibration) -> dict[str, np.ndarray]:
    """segment -> (4, 4) the bone frame of the run in the truth's own bone frame. With a scan they are the same. Without one
    the axes are made again from the exact landmarks where they are known, so an error of the touches counts as an error."""
    truth, exact = recording.truth, base.B0
    if frames == 'scan':
        return {s: np.eye(4) for s in SEGMENTS}
    if truth.reference_points is not None:
        exact = dict.fromkeys(SEGMENTS, knee_axes(truth.reference_points['FEMUR'], recording.side))
    return {s: inv_T(truth.holds[s][0]) @ exact[s] for s in SEGMENTS}


def calibrate(procedure: Procedure, recording: Recording) -> Result:
    """The calibration and the tracking of one recording."""
    warnings = list(recording.warnings)
    checks = procedure.checks
    scans = recording.scans if procedure.frames == 'scan' else scans_from_touches(recording.holds[0], recording.side)
    fits = [{s: fit_bone(s, scans.get(s), hold, checks) for s in SEGMENTS} for hold in recording.holds]
    base = base_calibration(recording, {s: fits[0][s].T for s in SEGMENTS})
    check_sides(base.B0)
    holds = [measure_hold(recording, base, h, fit, checks) for h, fit in zip(recording.holds, fits, strict=True)]
    for hold in holds:
        if hold.drift_mm > checks.still_mm:
            warnings.append(f'{hold.name}: the leg moved during the hold, the tattoos by {hold.drift_mm:.1f} mm')
    x = {a: np.array([h.shown[a] for h in holds]) for a in ANGLES}
    correction = corrections.build(
        procedure.correction, x, {s: np.array([h.twist[s] for h in holds]) for s in SEGMENTS}
    )
    tracked = first_pass(recording.tracking, recording.segment_map, base)
    if not tracked.ok.any():
        raise ProcedureError('tracking: no frame has enough tattoos on both bones')
    twists = corrections.curves(correction, tracked.angles)
    fixed = {s: np.full_like(tracked.K[s], np.nan) for s in SEGMENTS}
    ok = tracked.ok
    for s in SEGMENTS:
        fixed[s][ok] = tracked.K[s][ok] @ se3_exp(twists[s][ok])
    poses = {'tattoos': tracked.K, 'calibrated': fixed}
    frame = {}
    if recording.truth is not None:
        frame = true_frames(procedure.frames, recording, base)
        poses['truth'] = {s: recording.truth.tracking[s] @ frame[s] for s in SEGMENTS}
        for k, hold in enumerate(holds):
            off = {s: inv_T(recording.truth.holds[s][k] @ frame[s]) @ hold.bones[s] for s in SEGMENTS}
            hold.truth_mm = {s: 1000.0 * float(np.linalg.norm(T[:3, 3])) for s, T in off.items()}
            hold.truth_deg = {s: float(np.degrees(Rotation.from_matrix(T[:3, :3]).magnitude())) for s, T in off.items()}
    values = {name: values_of(B, recording.side) for name, B in poses.items()}
    errors = {
        name: {d: values[name][d] - values['truth'][d] for d in DOF}
        for name in ('tattoos', 'calibrated')
        if 'truth' in poses
    }
    beyond = corrections.outside(correction, tracked.angles) & ok
    if len(holds) == 1:
        warnings.append(
            'only the reference hold: there is nothing to learn the skin error from, so both results are about the same'
        )
    elif beyond.mean() > 0.1:
        warnings.append(f'{100 * beyond.mean():.0f} % of the tracked frames lie outside the range of the holds')
    return Result(
        procedure, recording, base, holds, correction, tracked, poses, values, errors, beyond, warnings,
        labels_of(procedure, recording), scans, frame,
    )  # fmt: skip


def values_of(B: dict[str, np.ndarray], side: str) -> dict[str, np.ndarray]:
    """DOF -> (P,) the six knee values of bone poses."""
    return {d: np.asarray(v) for d, v in knee_angles.decompose(inv_T(B['FEMUR']) @ B['TIBIA'], side).items()}


def labels_of(procedure: Procedure, recording: Recording) -> list[str]:
    """What every output of this run has to say about itself."""
    if procedure.source['kind'] != 'simulator':
        return [recording.label]
    wand = procedure.wand
    exact = not wand.miss_mm and not wand.tip_mm
    touched = EXACT if exact else f'wand errors set to {wand.miss_mm:g} mm (spot) and {wand.tip_mm:g} mm (tip)'
    frames = 'exact scan of the bones' if procedure.frames == 'scan' else 'no scan: angles from the reference hold'
    return ['SYNTHETIC', 'skin movement ASSUMED', touched, frames]


def run(procedure: Procedure) -> Result:
    """Measure, calibrate, track."""
    return calibrate(procedure, record(procedure))


def _rows_of_body(task: tuple) -> tuple[int, list[dict]]:
    """(place in the list of bodies, one row per value and repeat) of one body; the leg is posed once for all values that
    do not move it."""
    place, procedure, key, values, body, repeats = task
    rows = []
    for value, again in product(values, range(repeats)):
        changed = with_setting(procedure, key, value)
        if again:
            changed = with_setting(changed, 'wand.seed', changed.wand.seed + again)
        if body is not None:
            changed = replace(changed, source={**changed.source, 'body': body})
        row = {
            'body': body or changed.source.get('body', ''),
            'repeat': again,
            key: value if isinstance(value, int | float) else str(value),
        }
        try:
            rmse = run(changed).rmse()
        except ProcedureError as error:
            rows.append({**row, 'problem': str(error)})
            logger.warning('%s = %s: %s', key, value, error)
            continue
        rows.append({**row, **{f'{m}_{d}': v for m, e in rmse.items() for d, v in e.items()}})
    if body is not None:
        simulator.moved_leg.cache_clear()  # the next body needs none of it
    return place, rows


def sweep(
    procedure: Procedure, key: str, values: list, bodies: list[str] | None = None, workers: int = 1, repeats: int = 1
) -> list[dict]:
    """One row per body, value of one setting (with_setting) and repeat: the errors, or why it could not run. repeats: how
    often with other random touches (wand.seed); an exact wand gives the same each time. workers: bodies calculated at the
    same time, each in a process of its own."""
    tasks = [(i, procedure, key, values, body, repeats) for i, body in enumerate(bodies or [None])]
    many = workers > 1 and len(tasks) > 1
    done = parallel.map_unordered(_rows_of_body, tasks, workers) if many else map(_rows_of_body, tasks)
    return [row for _, rows in sorted(done, key=lambda d: d[0]) for row in rows]
