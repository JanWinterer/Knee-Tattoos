"""What a method is, what it gets, and what it returns.

A Method fits once per fold (Fold) and then estimates every motion of a test body (EvalBody), once per K. Its result is
a list of Estimate: the corrected bone poses, the error of every DOF, the flags and the bands. Tables, viewers and
studies all read Estimates, so a new method needs one file with a METHOD and one line in methods/__init__.py.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from calibrated_kabsch.core.correction.band import FlexionBand, flags
from calibrated_kabsch.core.correction.calibration import SD_DOFS, dof_sd
from calibrated_kabsch.core.correction.hip import KneeHipBand
from calibrated_kabsch.core.correction.noise import PredictiveNoise
from calibrated_kabsch.core.rigid_transforms import inv_T
from calibrated_kabsch.learning.folds import FoldData, motions_without_holds
from calibrated_kabsch.learning.holds import Correction, HoldObservation, Prior, prior_plus_holds
from calibrated_kabsch.learning.targets import Targets, inputs_for, knee_errors


@dataclass(frozen=True)
class Fold:
    """One train / test assignment. The test bodies may come from another dataset than the training bodies. n_folds is
    the inner split of the tuning."""

    name: str
    train_data: FoldData
    train_bodies: list[str]
    test_data: FoldData
    test_bodies: list[str]
    ks: tuple[int, ...]
    n_folds: int

    @property
    def tag(self) -> str:
        """Names the training set in a prior's label."""
        return f'{self.train_data.manifest.name}, {self.name}'

    @property
    def test_families(self) -> list[str]:
        return sorted({self.test_data.family_of[b] for b in self.test_bodies})


@dataclass(frozen=True)
class EvalBody:
    """A test body: its targets per tested motion, its holds in order and the K it can reach. Under a stress test the same
    body appears once per condition (tags)."""

    body_id: str
    family: str
    targets: dict[str, Targets]
    order: list[HoldObservation]
    ks: tuple[int, ...]
    tags: dict = field(default_factory=dict)  # extra columns of its rows, e.g. the stress test
    lost_ks: tuple[int, ...] = ()  # K it reaches normally, but not in this version
    hip_order: list[HoldObservation] = field(default_factory=list)  # the holds of a method that knows the hip

    @property
    def extra_holds(self) -> int:
        return len(self.order) - 1


def make_eval_body(
    body_id: str,
    family: str,
    targets: dict[str, Targets],
    order: list[HoldObservation],
    ks: tuple[int, ...],
    tags: dict | None = None,
    hip_order: list[HoldObservation] | None = None,
) -> EvalBody:
    """A test body from the targets of all its shards; a K above its number of extra holds is left out."""
    reach = tuple(k for k in ks if k <= len(order) - 1)
    return EvalBody(body_id, family, motions_without_holds(targets), order, reach, tags or {}, (), hip_order or [])


def eval_body(d: FoldData, body: str, ks: tuple[int, ...]) -> EvalBody:
    """A body of a loaded dataset as a test body, with the motions and holds of d.with_hip if there are any."""
    hip = d.with_hip
    targets, hip_order = (hip.targets[body], hip.orders[body]) if hip else (d.targets[body], None)
    return make_eval_body(body, d.family_of[body], targets, d.orders[body], ks, hip_order=hip_order)


@dataclass(frozen=True)
class Estimate:
    """One method on one motion of one test body with K extra holds. Arrays have one row per frame of targets."""

    method: str
    holds: int
    motion: str
    targets: Targets
    errors: dict[str, np.ndarray]  # DOF -> estimate minus truth (deg, mm), NaN without an estimate
    bones: dict[str, np.ndarray] | None = None  # segment -> (P, 4, 4) corrected bone poses
    band: FlexionBand | KneeHipBand | None = None  # the range of angles the correction was made for
    sd: dict[str, np.ndarray] = field(default_factory=dict)  # posterior sd (deg) of flexion and varus
    predictive_sd: dict[str, np.ndarray] = field(default_factory=dict)  # posterior plus frame-level noise

    @property
    def out_of_band(self) -> np.ndarray:
        """(P,) True where the first-pass angles lie outside the band."""
        if self.band is None:
            return np.zeros(len(self.targets.frames), bool)
        return self.band.out_of_band(inputs_for(self, self.targets))

    def table(self) -> pd.DataFrame:
        """One row per frame: the columns of an experiment's errors.csv that a method decides."""
        t, nan = self.targets, np.full(len(self.targets.frames), np.nan)
        return pd.DataFrame(
            {
                'motion': self.motion,
                'method': self.method,
                'holds': self.holds,
                'frame': t.frames,
                'flags': flags(self.out_of_band),
                'first_pass_flexion_deg': t.flexion_deg,
                **{dof: self.errors[dof] for dof in ('flexion_deg', 'varus_deg', 'ie_deg')},
                'true_flexion_deg': t.true_angles['flexion_deg'],
                **{f'sd_{dof}': self.sd.get(dof, nan) for dof in SD_DOFS},
                **{f'psd_{dof}': self.predictive_sd.get(dof, nan) for dof in SD_DOFS},
            }
        )


def apply(
    correction: Correction | None,
    body: EvalBody,
    method: str,
    holds: int,
    with_sd: bool = False,
    noise: PredictiveNoise | None = None,
) -> list[Estimate]:
    """A correction on every motion of a body (None: plain Kabsch). with_sd: the correction has a posterior sd.
    noise: adds the predictive sd, with a posterior sd of 0 when the correction has none."""
    out = []
    for motion, t in body.targets.items():
        bones = dict(t.K) if correction is None else correction.correct(t.K, inputs_for(correction, t))
        sd, predictive = {}, {}
        if with_sd:
            sd = dof_sd(correction, t.side, t.T_FT, inputs_for(correction, t))
        if noise is not None:
            zero = np.zeros(len(t.frames))
            predictive = {d: noise.predictive_sd(holds, d, sd.get(d, zero), t.flexion_deg) for d in SD_DOFS}
        errors = knee_errors(inv_T(bones['FEMUR']) @ bones['TIBIA'], t)
        band = None if correction is None else correction.band
        out.append(Estimate(method, holds, motion, t, errors, bones, band, sd, predictive))
    return out


def apply_prior(prior: Prior, body: EvalBody, method: str, noise: PredictiveNoise | None = None) -> list[Estimate]:
    """prior + K holds on every motion, for every K the body reaches."""
    out = []
    for k in body.ks:
        label = f'{prior.label}; the reference hold and {k} extra holds'
        out += apply(prior_plus_holds(prior, body.order[: k + 1], label), body, method, k, with_sd=True, noise=noise)
    return out


@dataclass(frozen=True)
class Method:
    """A registry entry. name: the id used in configs and saved files. fit(fold) -> (state, record), the record ready
    for JSON. estimate(state, body) -> one Estimate per K and motion. oracle: uses the test body's truth, a reference
    and never a result. same_family: needs training bodies of each test body's family. uses_holds: one Estimate per K of
    the body, otherwise a single one with holds 0."""

    name: str
    label: str
    fit: Callable[[Fold], tuple[object, dict]]
    estimate: Callable[[object, EvalBody], list[Estimate]]
    oracle: bool = False
    same_family: bool = False
    uses_holds: bool = True


def no_fit(fold: Fold) -> tuple[None, dict]:
    """For methods that learn nothing from the training bodies."""
    return None, {}
