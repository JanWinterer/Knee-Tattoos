"""Shared parts of the artefact families: kinds, seeds, labels, the tissue link, and small helpers.

Kinds (MASTER_PLAN 6):
- skin: a displacement (P, V, 3) of the skin vertices of a 6-DOF npz, in metres. The bones are never
  touched. The coefficients, the body's sliding behaviour, come from the body seed's tissue stream, so the
  holds shard and the motion shards of one body share them (tissue seed rule, MASTER_PLAN 5.5).
- markers: recording noise on tattoo centres {frame: {id: (3,) m}}, from the shard seed.
- holds: recording error on measured hold bone frames {segment: (K, 4, 4)}, from the shard seed.

Each family gets its own child stream of the seed, so one family's draws never depend on which other
families are on. Every amplitude is ASSUMED: a test setting, not a measured tissue or camera value.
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
# Tissue link reference, metres: the average SKEL male (betas 0), from the M5 anthropometrics table in
# docs/plan/PROGRESS.md (sim/anthropometrics.measure_export). A body this thick keeps the configured amplitude.
TISSUE_REFERENCE_M = {'FEMUR': 0.054, 'TIBIA': 0.025}
KNEE_BAND = STAConfig()  # the knee band of sta_field (100 mm above, 50 mm below): skin slides fade out there
Markers = dict[int, dict[int, np.ndarray]]  # {frame: {tattoo id: (3,) metres}}


@dataclass(frozen=True)
class SkinMotion:
    """What a skin family moves: a 6-DOF npz (bones in place, skin_verts_no_sta), the motion table it was
    made with, the leg, and the frame rate (s per frame matters for hysteresis only)."""

    npz: dict
    table: pd.DataFrame
    side: str
    fps: float = LAYOUT_FPS


@dataclass(frozen=True)
class MarkerContext:
    """Where the camera is, for the marker families.

    T_markers_cam: the camera pose in the markers' coordinates (camera frame into marker frame). Identity
        for trials whose markers are in the camera frame, as layout and rendered trials are.
    keep_frames: frames dropout never touches, e.g. the calibration frames.
    """

    T_markers_cam: np.ndarray = field(default_factory=lambda: np.eye(4))
    keep_frames: tuple[int, ...] = ()


@dataclass(frozen=True)
class SkinFamily:
    """A skin family. coefficients(params, rng) draws the body's tissue coefficients; displacement(motion,
    params, coefficients, scale) gives (P, V, 3) metres, scale being segment -> tissue-link factor.
    drivers: what the slide follows ('flexion', 'flexion_speed', 'hip', 'hand_press'). The figures plot every
    skin family against flexion, plus against the hip angle ('hip') or time ('flexion_speed', 'hand_press')."""

    name: str
    params: type
    coefficients: Callable
    displacement: Callable
    drivers: tuple[str, ...]
    kind: str = 'skin'


@dataclass(frozen=True)
class MarkerFamily:
    """A marker family: apply(markers, params, rng, context) -> new markers; the input is not changed.
    removes: True for a family that removes tattoos (dropout) instead of moving them; the figures then show
    the share missing, not a position error."""

    name: str
    params: type
    apply: Callable
    removes: bool = False
    kind: str = 'markers'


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
