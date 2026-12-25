"""Holds: the still poses a patient's correction is fine-tuned on, and the corrections made from them.

A hold is a frame group of the holds shard (Trial.calib_poses); its observation is the mean target and the mean
first-pass flexion over its usable frames. Every method gets the reference hold (index 0, where the calibration was
made) for free. K counts the extra holds, always added in the order EXTRA_HOLD_ORDER_DEG.

Two corrections come from K holds: holds_only (straight lines between them, no population) and prior_plus_holds (a
population prior updated by them). A simulator hold measures the true bone pose: TRACKING-ONLY.

With the hip (core/correction/hip.py) a hold has a knee and a hip angle, and the extra holds are HIP_HOLD_ORDER_DEG: they
vary the hip as well, in an order the surface through them supports.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from calibrated_kabsch.core.correction.hip import HoldSurface
from calibrated_kabsch.core.correction.model import CorrectionModel
from calibrated_kabsch.core.correction.piecewise import PiecewiseLinearCorrection
from calibrated_kabsch.core.correction.posterior import fine_tune
from calibrated_kabsch.core.correction.residual import ResidualCorrection, ResidualPrior, through_holds
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.data.dataset import HOLDS_MOTION
from calibrated_kabsch.data.trial import Trial
from calibrated_kabsch.learning.targets import Targets, ok_rows

EXTRA_HOLD_ORDER_DEG = (90.0, 30.0, 60.0, 110.0, 15.0)  # fixed before any result was seen
HIP_HOLD_ORDER_DEG = ((90.0, 45.0), (0.0, 45.0), (90.0, 90.0), (45.0, 45.0))  # (knee, hip); the first is also above
HOLD_MATCH_DEG = 2.5  # a hold is the one at a named angle when its true flexion is this close
CURVE_HOLDS = 3  # the K whose curves are drawn: always fitted and tuned, whatever K a run asks for

Prior = CorrectionModel | ResidualPrior
Correction = CorrectionModel | PiecewiseLinearCorrection | HoldSurface | ResidualCorrection

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HoldObservation:
    """One hold: its index in the holds shard (0 = the reference hold), its frames, mean first-pass and true
    flexion (deg), mean target per segment (6,), mean first-pass and true hip flexion (deg)."""

    index: int
    frames: list[int]
    flexion_deg: float
    true_flexion_deg: float
    y: dict[str, np.ndarray]
    hip_deg: float = 0.0
    true_hip_deg: float = 0.0
    motion: str = HOLDS_MOTION  # the shard its frames are in


def hold_observations(holds: Trial, targets: Targets, motion: str = HOLDS_MOTION) -> list[HoldObservation]:
    """One observation per hold of the holds shard; a hold without a usable frame is left out (logged)."""
    keep = ok_rows(targets)
    row_of = {frame: i for i, frame in enumerate(targets.frames)}
    out = []
    for index, frames in enumerate(holds.calib_poses or []):
        rows = [row_of[f] for f in frames if keep[row_of[f]]]
        if not rows:
            logger.warning('%s: hold %d has no usable frame', holds.name, index)
            continue
        y = {seg: targets.y[seg][rows].mean(axis=0) for seg in SEGMENTS}
        flexion, hip = (float(x[rows].mean()) for x in (targets.flexion_deg, targets.knee_hip_deg[:, 1]))
        true = float(np.mean(targets.true_angles['flexion_deg'][rows]))
        true_hip = float(np.mean(targets.true_hip_deg[rows]))
        out.append(HoldObservation(index, list(frames), flexion, true, y, hip, true_hip, motion))
    return out


def hold_order(
    holds: list[HoldObservation], order_deg: tuple[float, ...] = EXTRA_HOLD_ORDER_DEG
) -> list[HoldObservation]:
    """The reference hold first, then the extra holds in the order of order_deg, each the hold whose true flexion is
    within HOLD_MATCH_DEG of the angle. An angle without a hold is skipped; a hold at no named angle is left out
    (logged)."""
    reference = [h for h in holds if h.index == 0]
    if not reference:
        raise ValueError('no usable reference hold (index 0): every method needs it')
    extra = []
    for angle in order_deg:
        near = [h for h in holds if h.index != 0 and abs(h.true_flexion_deg - angle) <= HOLD_MATCH_DEG]
        if len(near) > 1:
            raise ValueError(f'holds {[h.index for h in near]} are all within {HOLD_MATCH_DEG} deg of {angle} deg')
        extra += near
    used = {h.index for h in reference + extra}
    left = [h.index for h in holds if h.index not in used]
    if left:
        logger.warning('holds %s are at no angle of %s deg: left out', left, list(order_deg))
    return reference + extra


def hip_hold_order(
    holds: Iterable[HoldObservation], order_deg: tuple[tuple[float, float], ...] = HIP_HOLD_ORDER_DEG
) -> list[HoldObservation]:
    """The reference hold first (the first of holds), then per (knee, hip) of order_deg the first hold whose true angles
    are both within HOLD_MATCH_DEG. Ends before the first pose without a hold: the later ones need it (HoldSurface)."""
    reference, *others = holds
    out = [reference]
    for knee, hip in order_deg:
        near = [h for h in others if max(abs(h.true_flexion_deg - knee), abs(h.true_hip_deg - hip)) <= HOLD_MATCH_DEG]
        if not near:
            logger.warning(
                'no usable hold at knee %g and hip %g deg: %d extra holds with the hip', knee, hip, len(out) - 1
            )
            break
        out.append(near[0])
    return out


def holds_xy(holds: list[HoldObservation], hip: bool = False) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """First-pass flexions (K,) deg of these holds, with hip rows (knee, hip) (K, 2), and twists per segment (K, 6)."""
    y = {seg: np.array([h.y[seg] for h in holds]).reshape(len(holds), 6) for seg in SEGMENTS}
    return np.array([[h.flexion_deg, h.hip_deg] if hip else h.flexion_deg for h in holds]), y


def holds_only(holds: list[HoldObservation], label: str, hip: bool = False) -> PiecewiseLinearCorrection | HoldSurface:
    """Straight lines between these holds in se(3) log coordinates (hip: the surface through them), the edge value outside
    them."""
    return through_holds(*holds_xy(holds, hip), label)


def prior_plus_holds(prior: Prior, holds: list[HoldObservation], label: str) -> CorrectionModel | ResidualCorrection:
    """The prior updated by these holds (the reference hold first): the posterior of a spline prior, or for a residual
    prior the line through the holds plus the posterior residual (core/correction/residual.py)."""
    if isinstance(prior, ResidualPrior):
        return prior.posterior(*holds_xy(holds, prior.hip), label=label)
    return fine_tune(prior, *holds_xy(holds), label=label)
