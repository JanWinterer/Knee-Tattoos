"""Shared parts of the artefact families: kinds, seeds, labels, the tissue link, and small helpers.

Kinds (MASTER_PLAN 6):
- skin: a displacement (P, V, 3) of the skin vertices of a 6-DOF npz, in metres. The bones are never
  touched. The coefficients, the body's sliding behaviour, come from the body seed's tissue stream, so the
  holds shard and the motion shards of one body share them (tissue seed rule, MASTER_PLAN 5.5).
- markers: recording noise on tattoo centres {frame: {id: (3,) m}}, from the shard seed.
- holds: recording error on measured hold bone frames {segment: (K, 4, 4)}, from the shard seed.

Each family gets its own child stream of the seed, so one family's draws never depend on which other
families are on. Every amplitude is ASSUMED: a test setting, not a measured tissue or camera value.

Population consistency (M8c, MASTER_PLAN 6): a slide family with population_consistency c > 0 gives a body
sqrt(1 - c) * own + sqrt(c) * a * shared. own: its coefficients from the body's tissue stream, as before.
shared: the same family's draw from a fixed population stream (pattern_rng), the same for every body of
every dataset. a: the body's amount (body_amount), one positive number per body from its tissue stream,
E[a^2] = 1, so a coefficient's mean square over bodies is (1 - c) sd^2 + c shared^2: the configured sd^2 on
average over pattern draws. The population mean is sqrt(c) E[a] shared, about 0 at c = 0. c = 0 draws nothing
more: the coefficients of before M8c, bit for bit. Draws that are not slide directions (saturation angle,
time constant) stay the body's own (each family's blend). ASSUMED: the shared pattern and the amount spread.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from calibrated_kabsch.data.dataset import point_ids, points_array
from calibrated_kabsch.sim.anthropometrics import TISSUE_KEYS
from calibrated_kabsch.sim.population import body_rng
from calibrated_kabsch.sim.sta_field import SEGMENTS, STAConfig, segment_skin_weights
from calibrated_kabsch.sim.tattoo_layout import LAYOUT_FPS

KINDS = ('skin', 'markers', 'holds')
TISSUE_LINK_LABEL = 'ASSUMED tissue link'
CONSISTENCY_LABEL = 'ASSUMED population consistency'
CONSISTENCY = 'population_consistency'  # the Params field of the slide families
SHARED_SLIDE = 'shared_slide'  # the switch of the slide families (E10 control 2); off: not in the records
SHARED_SLIDE_LABEL = 'shared slide: every tattoo site of a segment gets the same slide'
AMOUNT_LOG_SD = 0.3  # ASSUMED: log-normal spread of the body amount a (about 0.5 to 1.7 at +-2 SD)
PATTERN_ROOT = zlib.crc32(b'population pattern')  # root seed of the shared pattern streams
AMOUNT_KEY = zlib.crc32(b'population amount')  # child of the body's tissue stream that draws its amount
# Tissue link reference, metres: the average SKEL male (betas 0), from the M5 anthropometrics table in
# docs/plan/PROGRESS.md (sim/anthropometrics.measure_export). A body this thick keeps the configured amplitude.
TISSUE_REFERENCE_M = {'FEMUR': 0.054, 'TIBIA': 0.025}
KNEE_BAND = STAConfig()  # the knee band of sta_field (100 mm above, 50 mm below): skin slides fade out there
Markers = dict[int, dict[int, np.ndarray]]  # {frame: {tattoo id: (3,) metres}}


@dataclass(frozen=True)
class SkinMotion:
    """What a skin family moves: a 6-DOF npz (bones in place, skin_verts_no_sta), the motion table it was
    made with, the leg, the frame rate (s per frame matters for hysteresis only) and the tattoo sites (read
    only by a slide family with shared_slide on)."""

    npz: dict
    table: pd.DataFrame
    side: str
    fps: float = LAYOUT_FPS
    sites: dict[str, np.ndarray] | None = None  # segment -> the skin vertices of its tattoos (shared_slide only)


@dataclass(frozen=True)
class MarkerContext:
    """Where the camera is, for the marker families.

    T_markers_cam: the camera pose in the markers' coordinates (camera frame into marker frame). Identity
        for trials whose markers are in the camera frame, as layout and rendered trials are.
    keep_frames: frames dropout never touches, e.g. the calibration frames.
    T_markers_cam_of: marker id -> the pose of that marker's own camera in the markers' coordinates, for a
        two-camera layout (M13b); ids not in it use T_markers_cam. None: every marker uses T_markers_cam.
    """

    T_markers_cam: np.ndarray = field(default_factory=lambda: np.eye(4))
    keep_frames: tuple[int, ...] = ()
    T_markers_cam_of: dict[int, np.ndarray] | None = None


@dataclass(frozen=True)
class SkinFamily:
    """A skin family. coefficients(params, rng) draws the body's tissue coefficients; displacement(motion,
    params, coefficients, scale) gives (P, V, 3) metres, scale being segment -> tissue-link factor.
    drivers: what the slide follows ('flexion', 'flexion_speed', 'hip', 'hand_press'). The figures plot every
    skin family against flexion, plus against the hip angle ('hip') or time ('flexion_speed', 'hand_press').
    blend(own, shared, w_own, w_shared): the coefficients w_own * own + w_shared * shared (module docstring);
    None for a family without population_consistency.
    amplitudes: the parameters that set the size of the artefact (registry.scaled; at 0 it does nothing)."""

    name: str
    params: type
    coefficients: Callable
    displacement: Callable
    drivers: tuple[str, ...]
    kind: str = 'skin'
    blend: Callable | None = None
    amplitudes: tuple[str, ...] = ()


@dataclass(frozen=True)
class MarkerFamily:
    """A marker family: apply(markers, params, rng, context) -> new markers; the input is not changed.
    removes: True for a family that removes tattoos (dropout) instead of moving them; the figures then show
    the share missing, not a position error.
    amplitudes: as for a SkinFamily."""

    name: str
    params: type
    apply: Callable
    removes: bool = False
    kind: str = 'markers'
    amplitudes: tuple[str, ...] = ()


@dataclass(frozen=True)
class HoldFamily:
    """A holds family: apply(bone_frames, params, rng) -> new {segment: (K, 4, 4)}; the input is not changed."""

    name: str
    params: type
    apply: Callable
    kind: str = 'holds'


def family_seed(kind: str, body_seed: int, shard_seed: int) -> int:
    """The seed a family of this kind draws from (tissue seed rule, MASTER_PLAN 5.5): the body seed for a
    skin family, so every shard of a body shares its tissue; the shard seed for a markers or holds family."""
    if kind not in KINDS:
        raise ValueError(f'kind {kind!r}, expected one of {KINDS}')
    return body_seed if kind == 'skin' else shard_seed


def family_rng(name: str, kind: str, seed: int) -> np.random.Generator:
    """The family's own generator; seed is family_seed(kind, body seed, shard seed).

    skin: a child of the body seed's tissue stream (population.body_rng), keyed by the family name.
    markers, holds: a child of the shard seed, keyed by the family name.
    """
    key = zlib.crc32(name.encode())
    if kind not in KINDS:
        raise ValueError(f'kind {kind!r}, expected one of {KINDS}')
    if kind == 'skin':
        return body_rng(seed, 'tissue', key)
    return np.random.default_rng(np.random.SeedSequence(int(seed), spawn_key=(key,)))


def tissue_linked(params) -> bool:
    """Whether a family's tissue link is on (only skin families have one)."""
    return bool(getattr(params, 'tissue_link', False))


def with_tissue_link(label: str, linked: bool) -> str:
    """label, plus TISSUE_LINK_LABEL when a tissue link is on."""
    return f'{label}; {TISSUE_LINK_LABEL}' if linked else label


def consistency_of(params) -> float:
    """A family's population_consistency; 0 for a family without one."""
    return float(getattr(params, CONSISTENCY, 0.0))


def with_consistency(label: str, values) -> str:
    """label, plus 'ASSUMED population consistency <c>' for the nonzero values (one or more floats), unless
    the label says it already."""
    nonzero = sorted({float(c) for c in np.atleast_1d(values) if c > 0.0})
    text = f'{CONSISTENCY_LABEL} {", ".join(f"{c:g}" for c in nonzero)}'
    return f'{label}; {text}' if nonzero and text not in label else label


def pattern_rng(name: str) -> np.random.Generator:
    """The fixed population stream of a family: the shared pattern every body blends in (module docstring)."""
    return np.random.default_rng(np.random.SeedSequence(PATTERN_ROOT, spawn_key=(zlib.crc32(name.encode()),)))


def body_amount(body_seed: int) -> float:
    """A body's amount a of the shared pattern: exp(s z - s^2), z standard normal from its tissue stream,
    s = AMOUNT_LOG_SD, so E[a^2] = 1. One number per body, the same for every family."""
    z = body_rng(body_seed, 'tissue', AMOUNT_KEY).standard_normal()
    return float(np.exp(AMOUNT_LOG_SD * z - AMOUNT_LOG_SD**2))


def consistency_weights(consistency: float, amount: float) -> tuple[float, float]:
    """(w_own, w_shared) = (sqrt(1 - c), sqrt(c) * a)."""
    check_range(CONSISTENCY, consistency, 0.0, 1.0)
    return float(np.sqrt(1.0 - consistency)), float(np.sqrt(consistency) * amount)


def blend_tree(own, shared, w_own: float, w_shared: float, keep: tuple[str, ...] = ()):
    """w_own * own + w_shared * shared over matching dicts and tuples of arrays; dict keys in keep take own's
    value (draws that are not slide directions)."""
    if isinstance(own, dict):
        return {k: own[k] if k in keep else blend_tree(own[k], shared[k], w_own, w_shared, keep) for k in own}
    if isinstance(own, tuple):
        return tuple(blend_tree(o, s, w_own, w_shared, keep) for o, s in zip(own, shared, strict=True))
    return w_own * np.asarray(own) + w_shared * np.asarray(shared)


def tissue_scale(tissue_link: bool, anthropometrics: dict[str, float] | None) -> dict[str, float]:
    """Amplitude factor per segment: 1 with the link off; else the body's tissue thickness over
    TISSUE_REFERENCE_M (ASSUMED proportional, for an ablation run only)."""
    if not tissue_link:
        return {segment: 1.0 for segment in SEGMENTS}
    missing = [TISSUE_KEYS[s] for s in SEGMENTS if TISSUE_KEYS[s] not in (anthropometrics or {})]
    if missing:
        raise ValueError(f'tissue_link needs the body anthropometrics {missing}')
    return {s: float(anthropometrics[TISSUE_KEYS[s]]) / TISSUE_REFERENCE_M[s] for s in SEGMENTS}


def skin_weights(motion: SkinMotion) -> dict[str, np.ndarray]:
    """segment -> (V,) share of the segment's slide per skin vertex: skin weight times the knee-band fade."""
    return segment_skin_weights(motion.npz, KNEE_BAND, motion.side)


def shared_slide(params) -> bool:
    """Whether a family's shared_slide switch is on (only the four slide families have one)."""
    return bool(getattr(params, SHARED_SLIDE, False))


def slide_weights(motion: SkinMotion, params) -> dict[str, np.ndarray]:
    """skin_weights, or with the family's shared_slide on: weight exactly 1 for its own segment and 0 for the
    other at every tattoo site (motion.sites), so every tattoo of a segment gets the same rigid slide; the other
    vertices keep their skin weights (E10 control 2, user 2026-12-19)."""
    weights = skin_weights(motion)
    if not shared_slide(params):
        return weights
    if motion.sites is None:
        raise ValueError('shared_slide needs the tattoo sites (SkinMotion.sites)')
    out = {segment: w.copy() for segment, w in weights.items()}
    for site_segment, vertices in motion.sites.items():
        for segment in out:
            out[segment][np.asarray(vertices, dtype=int)] = 1.0 if segment == site_segment else 0.0
    return out


def slides_from_vectors(rotvecs: np.ndarray, translations: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(P, 3) rotation vectors (rad) and translations (m) -> ((P, 3, 3) rotations, (P, 3) translations).
    A zero rotation vector gives exactly the identity."""
    return Rotation.from_rotvec(rotvecs).as_matrix(), np.asarray(translations, dtype=float)


def check_range(name: str, value: float, low: float, high: float | None = None) -> None:
    """ValueError unless low <= value (<= high)."""
    if value < low or (high is not None and value > high):
        bound = f'between {low} and {high}' if high is not None else f'at least {low}'
        raise ValueError(f'{name} = {value}, expected {bound}')


def markers_to_array(markers: Markers) -> tuple[list[int], list[int], np.ndarray]:
    """Sorted frames, sorted marker ids (union of all frames) and (F, N, 3) positions, NaN where absent.
    data.dataset.points_dict is the inverse."""
    frames, ids = sorted(markers), point_ids(markers)
    return frames, ids, points_array(markers, frames, ids)
