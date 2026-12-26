"""The second skin model, fitted to measured legs (dataset config key `fitted_skin`; absent: SKEL's skin as it is).

Measured skin markers on true bone poses (Cereatti et al. 2017, doi 10.1016/j.jbiomech.2017.02.004) move differently from
the original simulated skin. docs/SKIN_MODELS.md has the comparison and its limits. What this model changes, on top of
the repair that keeps the bone under the skin (skin_cover.py, required):

    1. SKEL's own skin movement on the bone since the rest pose is scaled per bone and direction (sideways, forward,
       along the bone): thigh_follow, shank_follow. 1 keeps it, 0 drops it. Skin that SKEL gives mostly to one bone follows
       that bone alone; only in between (KNEE_BLEND) the two are mixed.
    2. The slides that follow the joint angles are larger. Each body draws one size, uniform between the two ends of
       thigh_slide and shank_slide (the same position between the ends for both bones), from its tissue stream.
    3. The slide that follows the knee speed (family hysteresis) is speed_slide times as large and at most
       speed_slide_max_mm. A leg with it needs a second slide family in its mix, or it hardly slides at all.

Only skin vertices move. SKEL's files, the bones, the true knee pose and the tattoo spots are the same in both models.
The factors come from a few people, so they are ASSUMED for any other leg.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from calibrated_kabsch.data.skel import true_bone_frames
from calibrated_kabsch.sim.artefacts.base import family_rng
from calibrated_kabsch.sim.skin_cover import BodyCover, SkinCover

FITTED_SKIN = 'fitted_skin'  # the dataset config key, and the name of the size draw in the tissue stream
FITTED_SKIN_LABEL = 'skin movement fitted to a few measured legs (sim/fitted_skin.py; ASSUMED for any other leg)'
SPEED_FAMILY = 'hysteresis'
KNEE_BLEND = (0.2, 0.8)  # SKEL's shank share of a skin point: below it is thigh skin, above it shank skin


@dataclass(frozen=True)
class FittedSkin:
    """The settings (module docstring). follow: (sideways, forward, along the bone); slide: (smallest, largest) factor."""

    thigh_follow: tuple[float, float, float] = (0.0, 0.0, 1.0)
    shank_follow: tuple[float, float, float] = (0.36, 0.40, 0.0)
    thigh_slide: tuple[float, float] = (1.0, 2.0)
    shank_slide: tuple[float, float] = (1.0, 1.5)
    speed_slide: float = 0.17
    speed_slide_max_mm: float = 2.0

    def __post_init__(self):
        for name, n in (('thigh_follow', 3), ('shank_follow', 3), ('thigh_slide', 2), ('shank_slide', 2)):
            values = tuple(float(v) for v in getattr(self, name))
            object.__setattr__(self, name, values)  # a JSON list becomes a tuple
            if len(values) != n or min(values) < 0:
                raise ValueError(f'{FITTED_SKIN}: {name} {list(values)}, expected {n} numbers of 0 or more')
        for name in ('thigh_slide', 'shank_slide'):
            low, high = getattr(self, name)
            if low > high:
                raise ValueError(f'{FITTED_SKIN}: {name} [{low}, {high}], expected the smaller number first')
        if self.speed_slide < 0 or self.speed_slide_max_mm <= 0:
            raise ValueError(f'{FITTED_SKIN}: speed_slide must be 0 or more and speed_slide_max_mm above 0')

    def to_dict(self) -> dict:
        return {name: list(v) if isinstance(v, tuple) else v for name, v in asdict(self).items()}

    def slide_sizes(self, body_seed: int) -> tuple[float, float]:
        """(thigh, shank) factor on the slides of one body."""
        share = family_rng(FITTED_SKIN, 'skin', body_seed).uniform()
        return tuple(low + share * (high - low) for low, high in (self.thigh_slide, self.shank_slide))


class FittedBodySkin(BodyCover):
    """The repair of one body (BodyCover) with the skin movement of this model."""

    def __init__(self, settings: SkinCover, fitted: FittedSkin, rest: dict, body_seed: int):
        super().__init__(settings, rest)
        self.fitted = fitted
        thigh, shank = fitted.slide_sizes(body_seed)
        self.slide_size = thigh * (1.0 - self.shank_share) + shank * self.shank_share  # (V, 1)
        low, high = KNEE_BLEND
        u = np.clip((self.shank_share - low) / (high - low), 0.0, 1.0)
        self.shank_part = u * u * (3.0 - 2.0 * u)  # (V, 1) smooth, 0 on the thigh, 1 on the shank

    def at_rest(self, npz: dict) -> dict:
        """BodyCover.at_rest, then the skin's movement on its bone since frame 0 (the rest pose) scaled per direction.
        SKEL's own skin weights cannot do the mixing: SKEL moves skin on the bone through them, so thigh skin with a
        small shank share would go on following the shank and hardly be scaled."""
        npz = super().at_rest(npz)
        skin = npz['skin_verts_no_sta']
        out = np.zeros_like(skin)
        shares = (1.0 - self.shank_part, self.shank_part)
        follows = (self.fitted.thigh_follow, self.fitted.shank_follow)
        for T, share, follow in zip(true_bone_frames(npz, str(npz['side'])), shares, follows, strict=True):
            R, t = T[:, :3, :3], T[:, None, :3, 3]
            on_bone = np.einsum('pji,pvj->pvi', R, skin - t)
            on_bone = on_bone[:1] + np.asarray(follow) * (on_bone - on_bone[:1])
            out += share * (np.einsum('pij,pvj->pvi', R, on_bone) + t)
        return {**npz, 'skin_verts_no_sta': out, 'skin_verts': out.copy()}

    def slide(self, npz: dict, family: str, moved: np.ndarray) -> np.ndarray:
        """A slide family's displacement (P, V, 3) in this model, along the surface."""
        if family == SPEED_FAMILY:
            moved = self.fitted.speed_slide * moved
            size = np.linalg.norm(moved, axis=-1, keepdims=True)
            moved = moved * np.minimum(1.0, self.fitted.speed_slide_max_mm / 1000.0 / np.maximum(size, 1e-12))
        else:
            moved = self.slide_size * moved
        return super().slide(npz, family, moved)


def body_skin(cover: SkinCover | None, fitted: FittedSkin | None, rest: dict, body_seed: int) -> BodyCover | None:
    """What a dataset config does to the skin of one body, from the 6-DOF npz of its holds motion; None: nothing."""
    if cover is None:
        return None
    return BodyCover(cover, rest) if fitted is None else FittedBodySkin(cover, fitted, rest, body_seed)
