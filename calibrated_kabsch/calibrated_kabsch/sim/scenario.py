"""Simulated surgical scene for the demo (scripts/run_demo.py).

A supine right leg on a table, seen by one depth camera lateral and distal of the knee. The knee goes
through a calibration hold, a heel slide to 90 degrees, a rotation stress test, extension to 20 degrees, a
varus/valgus stress test and full extension.

The numbers are plausible guesses, except the camera noise, which comes from a real recording (NOISE).
Skin drift is zero at calibration and grows with flexion. The estimator cannot see it, so it appears as
estimation error. Camera noise and occlusion appear as tracking error.

Room frame W: Z up, table top at z = 0, head towards -X. For the right leg the anatomical axes are
X = -Y_W, Y = +Z_W, Z = -X_W.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.rigid_transforms import apply_T, inv_T, make_T
from calibrated_kabsch.data.trial import Trial, Truth
from calibrated_kabsch.sim import synth

SIDE = 'right'
FEMUR_LEN = 0.42
TIBIA_LEN = 0.40
HIP_W = np.array([0.0, -0.09, 0.10])
R_W_ANAT0 = np.column_stack([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])  # columns X, Y, Z

# Measured on the rigid 'timer' recording (D4xx camera, 0.3-0.7 m): about 1.7 mm 3D noise per marker
# and rare outliers up to ~20 mm. How it divides into lateral and depth noise is assumed.
NOISE = dict(sigma_xy_mm=0.5, sigma_z_mm=1.5, outlier_rate=0.004, outlier_mm=12.0, dropout=0.02, max_view_deg=70.0)


def _smooth(a: float, b: float, u: np.ndarray) -> np.ndarray:
    """Cosine ease from a to b for u in [0, 1]."""
    u = np.clip(u, 0.0, 1.0)
    return a + (b - a) * 0.5 * (1 - np.cos(np.pi * u))


PHASES = [  # (name, duration_s, flexion start, flexion end, stress)
    ('calibration hold', 1.0, 0, 0, None),
    ('heel slide 0 -> 90', 3.0, 0, 90, None),
    ('rotation stress at 90', 2.0, 90, 90, 'ie'),
    ('extend 90 -> 20', 2.5, 90, 20, None),
    ('varus/valgus stress at 20', 2.0, 20, 20, 'varus'),
    ('extend 20 -> 0', 1.0, 20, 0, None),
    ('hold', 0.5, 0, 0, None),
]
STRESS_AMPLITUDE = {'ie': 10.0, 'varus': 5.0}  # deg, two cycles per phase


@dataclass
class Motion:
    t: np.ndarray  # (n,) s
    dof: dict  # knee_angles.DOF -> (n,) true clinical values
    stress: dict  # 'ie', 'varus' -> (n,) imposed stress part (deg)
    phase: np.ndarray  # (n,) phase index
    T_FT: np.ndarray  # (n,4,4)
    calib_frames: np.ndarray  # frames of the still calibration window


def phase_spans(motion: Motion) -> list[tuple[str, float, float]]:
    """(name, start s, end s) of each phase in the motion; the end adds 1/30 s, one frame at the default fps."""
    spans = []
    for k, (name, *_rest) in enumerate(PHASES):
        idx = np.flatnonzero(motion.phase == k)
        if len(idx):
            spans.append((name, motion.t[idx[0]], motion.t[idx[-1]] + 1 / 30))
    return spans


def surgical_motion(fps: float = 30.0) -> Motion:
    """Knee motion through the phases above, with toy flexion couplings (screw-home, rollback)."""
    flex, phase, stress = [], [], {'ie': [], 'varus': []}
    for k, (_, dur, f0, f1, kind) in enumerate(PHASES):
        u = np.arange(int(round(dur * fps))) / (dur * fps)
        flex.append(_smooth(f0, f1, u))
        phase.append(np.full(len(u), k))
        for s in stress:
            amp = STRESS_AMPLITUDE[s] if kind == s else 0.0
            stress[s].append(amp * np.sin(2 * np.pi * 2 * u) * np.sin(np.pi * u))
    flex = np.concatenate(flex)
    stress = {k: np.concatenate(v) for k, v in stress.items()}
    phase = np.concatenate(phase)
    s = flex / 90.0
    dof = {
        'flexion_deg': flex,
        'varus_deg': 1.5 * np.sin(np.radians(flex)) + stress['varus'],
        'ie_deg': 8.0 * (1 - np.exp(-flex / 25.0)) + stress['ie'],
        'ml_mm': 1.0 * s + 0.15 * stress['varus'],
        'ap_mm': 4.0 * s,
        'pd_mm': 0.5 * s + 0.1 * np.abs(stress['varus']),
    }
    T_FT = np.stack([knee_angles.compose(*(dof[k][i] for k in knee_angles.DOF), side=SIDE) for i in range(len(flex))])
    t = np.arange(len(flex)) / fps
    return Motion(t, dof, stress, phase, T_FT, np.flatnonzero(phase == 0))


def leg_poses(motion: Motion) -> tuple[np.ndarray, np.ndarray]:
    """Femur and tibia anatomical frames in W. Heel slide: the hip flexes by half the knee flexion."""
    B_F, B_T = [], []
    for i, f in enumerate(motion.dof['flexion_deg']):
        # the hip flexes by half the knee flexion (heel slide)
        R = R_W_ANAT0 @ Rotation.from_euler('x', np.radians(f / 2)).as_matrix()
        # femur frame: start at the hip, then go down the femur to the knee
        BF = make_T(R, HIP_W) @ make_T(translation=[0.0, 0.0, -FEMUR_LEN])
        B_F.append(BF)
        B_T.append(BF @ motion.T_FT[i])  # tibia = femur frame followed by the knee motion
    return np.stack(B_F), np.stack(B_T)


@dataclass
class Skin:
    local: dict  # 'FEMUR'/'TIBIA' -> (N,3) marker sites in the bone frame at calibration
    ids: dict  # seg -> list of marker ids
    nonrigid: dict  # seg -> (N,3) per-marker drift direction * amplitude (m) at full drift


def make_skin(n_per_segment: int = 12, seed: int = 0) -> Skin:
    """Tattoo sites on the thigh and shank (outside the knee band), plus the toy non-rigid drift field."""
    P_F, P_T = synth.make_clouds(n_per_segment, seed)
    rng = np.random.default_rng(seed + 1)
    local = {'FEMUR': P_F, 'TIBIA': P_T}
    ids = {
        'FEMUR': [synth.FEMUR_ID0 + i for i in range(len(P_F))],
        'TIBIA': [synth.TIBIA_ID0 + i for i in range(len(P_T))],
    }
    nonrigid = {}
    for seg, P in local.items():
        d = rng.normal(size=P.shape)
        d /= np.linalg.norm(d, axis=1, keepdims=True)  # random unit direction per tattoo
        near_knee = np.exp(-(np.abs(P[:, 2]) - 0.05) / 0.08)  # skin near the joint moves more
        nonrigid[seg] = d * (0.0015 * (1 + 2 * near_knee))[:, None]
    return Skin(local, ids, nonrigid)


def skin_drift(seg: str, flexion_deg: float, ie_stress_deg: float) -> np.ndarray:
    """Made-up rigid offset (4,4) of a segment's skin relative to its bone, in the bone frame."""
    s = flexion_deg / 90.0
    if seg == 'FEMUR':  # thigh skin is pulled proximally and twists as the knee flexes
        rot = Rotation.from_euler('zx', np.radians([3.0 * s, 1.0 * s])).as_matrix()
        return make_T(rot, [0.0, 0.002 * s, 0.007 * s])
    # shank skin: smaller flexion drift, and it follows only 70 % of an imposed tibial rotation
    rot = Rotation.from_euler('z', np.radians(-1.5 * s - 0.3 * ie_stress_deg)).as_matrix()
    return make_T(rot, [0.0, 0.0, -0.003 * s])


def skin_points(skin: Skin, B_F: np.ndarray, B_T: np.ndarray, motion: Motion, drift: bool = True):
    """True skin marker positions and outward normals in W per frame: {frame: {id: (pos, normal)}}."""
    out = {}
    for i in range(len(B_F)):
        frame = {}
        for seg, B in (('FEMUR', B_F[i]), ('TIBIA', B_T[i])):
            P = skin.local[seg]
            N = P * np.array([1.0, 1.0, 0.0])  # outward normal of the cylinder: the radial direction
            N /= np.linalg.norm(N, axis=1, keepdims=True)
            if drift:
                D = skin_drift(seg, motion.dof['flexion_deg'][i], motion.stress['ie'][i])
                # rigid skin drift plus a per-tattoo part, both growing with flexion
                P = apply_T(D, P) + skin.nonrigid[seg] * motion.dof['flexion_deg'][i] / 90.0
                N = N @ D[:3, :3].T
            X = apply_T(B, P)  # into the room frame
            NW = N @ B[:3, :3].T
            for mid, x, n in zip(skin.ids[seg], X, NW, strict=True):
                frame[mid] = (x, n)
        out[i] = frame
    return out


def camera_pose(position=(0.70, -0.60, 0.80), target=(0.38, -0.09, 0.14)) -> np.ndarray:
    """T_W_C for an OpenCV-style camera lateral and distal of the knee, raised, looking at the knee.

    From the foot end the camera sees the thigh tattoos too edge-on and the femur fit fails in most
    frames, so it sits lateral and distal instead, about 0.8 m from the knee.
    """
    p, q = np.asarray(position, float), np.asarray(target, float)
    z = (q - p) / np.linalg.norm(q - p)  # viewing direction
    x = np.cross(z, [0.0, 0.0, 1.0])  # image x: horizontal, perpendicular to the view
    x /= np.linalg.norm(x)
    y = np.cross(z, x)  # image y points down (OpenCV)
    return make_T(np.column_stack([x, y, z]), p)


def hand_occludes(mid: int, local_z: float, phase_kind: str | None) -> bool:
    """During stress tests the surgeon's hand grips the distal shank and hides those tattoos."""
    return phase_kind is not None and mid >= synth.TIBIA_ID0 and local_z < -0.20


def track(true_pts: dict, T_W_C: np.ndarray, skin: Skin, motion: Motion, seed: int = 0, noise: dict = NOISE):
    """Tracker output in the camera frame: {frame: {id: xyz}}. Occluded markers are absent.

    Occlusion: tattoo turned away from the camera (> max_view_deg), the surgeon's hand during stress,
    random dropout. Noise: anisotropic Gaussian (depth worse), rare depth outliers.
    """
    rng = np.random.default_rng(seed)
    T_C_W = inv_T(T_W_C)
    cam = T_W_C[:3, 3]
    local_z = {mid: z for seg in skin.ids for mid, z in zip(skin.ids[seg], skin.local[seg][:, 2], strict=True)}
    cos_max = np.cos(np.radians(noise['max_view_deg']))
    out = {}
    for i, frame in true_pts.items():
        kind = PHASES[motion.phase[i]][4]
        seen = {}
        for mid, (x, n) in frame.items():
            view = (cam - x) / np.linalg.norm(cam - x)  # unit vector from the tattoo to the camera
            # missed: turned too far away, hidden by the hand, or randomly dropped
            if n @ view < cos_max or hand_occludes(mid, local_z[mid], kind) or rng.random() < noise['dropout']:
                continue
            xc = apply_T(T_C_W, x)
            # noise in metres, larger along the depth axis (camera z)
            e = rng.normal(size=3) * np.array([noise['sigma_xy_mm'], noise['sigma_xy_mm'], noise['sigma_z_mm']]) / 1000
            if rng.random() < noise['outlier_rate']:
                e[2] += rng.choice([-1, 1]) * noise['outlier_mm'] / 1000
            seen[mid] = xc + e
        out[i] = seen
    return out


@dataclass
class Simulation:
    motion: Motion
    skin: Skin
    B_F_W: np.ndarray
    B_T_W: np.ndarray
    T_W_C: np.ndarray
    true_W: dict  # {frame: {id: (pos_W, normal_W)}}
    true_C: dict  # {frame: {id: xyz}} true skin points in the camera frame (all markers)
    tracked_C: dict  # {frame: {id: xyz}} what the tracker reports
    segment_map: dict


def simulate(fps: float = 30.0, n_per_segment: int = 12, seed: int = 0, drift: bool = True) -> Simulation:
    """Run the whole scenario."""
    motion = surgical_motion(fps)
    skin = make_skin(n_per_segment, seed)
    B_F, B_T = leg_poses(motion)
    T_W_C = camera_pose()
    true_W = skin_points(skin, B_F, B_T, motion, drift=drift)
    T_C_W = inv_T(T_W_C)
    true_C = {i: {mid: apply_T(T_C_W, x) for mid, (x, _) in fr.items()} for i, fr in true_W.items()}
    tracked = track(true_W, T_W_C, skin, motion, seed)
    smap = synth.segment_map_for(len(skin.ids['FEMUR']), len(skin.ids['TIBIA']))
    return Simulation(motion, skin, B_F, B_T, T_W_C, true_W, true_C, tracked, smap)


LABEL_NOTES = ['toy skin drift', 'camera noise from a real recording']


def to_trial(sim: Simulation, name: str = 'demo_scenario', fps: float = 30.0) -> Trial:
    """Tracked points in the camera frame; truth: bone frames, T_FT and the true skin points (camera frame)."""
    T_C_W = inv_T(sim.T_W_C)
    truth = Truth(
        T_FT=sim.motion.T_FT,
        B_F=T_C_W @ sim.B_F_W,
        B_T=T_C_W @ sim.B_T_W,
        points=sim.true_C,
        knee_deg=sim.motion.dof['flexion_deg'],
    )
    return Trial(
        name=name,
        markers=sim.tracked_C,
        segment_map=sim.segment_map,
        side=SIDE,
        fps=fps,
        source='synthetic scene',
        notes=list(LABEL_NOTES),
        calib_frames=[int(f) for f in sim.motion.calib_frames],
        truth=truth,
        times={i: float(t) for i, t in enumerate(sim.motion.t)},
        extras={'kind': 'scenario'},
    )
