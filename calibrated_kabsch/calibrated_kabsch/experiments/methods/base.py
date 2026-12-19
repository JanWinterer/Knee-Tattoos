"""What a method is and what it gets: a Method fits once per fold (Fold) and gives per-frame errors per test body
(EvalBody). The errors have the columns of learning/consistency.py renamed(), method set to the registry name and
row empty, so consistency.table_rows pools them exactly as M8c did. No new maths: every call is the M8c one.
M13 adds per frame: the IE error, the true flexion (knee-angle bands) and, for posterior methods, the posterior sd
of flexion and varus (core/correction/calibration.dof_sd; NaN for methods without one). M13b adds the predictive
sd, sqrt(posterior variance + noise variance) with the noise of learning/noise.py (NaN for methods without one)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.correction.band import flags
from calibrated_kabsch.core.correction.calibration import dof_sd
from calibrated_kabsch.core.rigid_transforms import inv_T
from calibrated_kabsch.data.dataset import HOLDS_MOTION
from calibrated_kabsch.learning.consistency import DOFS, FoldData
from calibrated_kabsch.learning.preview import corrected_knee, hold_observations, hold_order, knee_errors

COLUMNS = ['motion', 'method', 'row', 'holds', 'frame', 'flags', 'first_pass_flexion_deg', *DOFS]
M13_COLUMNS = ['ie_deg', 'true_flexion_deg', 'sd_flexion_deg', 'sd_varus_deg', 'psd_flexion_deg', 'psd_varus_deg']
ALL_COLUMNS = [*COLUMNS, *M13_COLUMNS]


def true_flexion(t) -> np.ndarray:
    """(P,) true flexion (deg) of a body's targets."""
    T_true = inv_T(t.B_true['FEMUR']) @ t.B_true['TIBIA']
    return np.asarray(knee_angles.decompose(T_true, t.side)['flexion_deg'], dtype=float)


@dataclass
class Fold:
    """One train / test assignment: train bodies of one dataset, test bodies of the same or another dataset (the
    cross-body-model and amplitude-shift splits). tag names it in prior labels; n_folds is the inner tuning split."""

    name: str
    train_data: FoldData
    train_bodies: list[str]
    test_data: FoldData
    test_bodies: list[str]
    n_folds: int
    ks: tuple[int, ...]
    feature_set: str
    tag: str = ''

    def family_of_test(self, body: str) -> str:
        return self.test_data.family_of[body]


@dataclass
class EvalBody:
    """A test body's trials, targets, holds in order (preview.hold_order) and the K it can reach."""

    body_id: str
    family: str
    trials: dict
    targets: dict
    order: list = field(default_factory=list)
    ks: tuple[int, ...] = ()

    @property
    def extra_holds(self) -> int:
        return len(self.order) - 1


def eval_body(d: FoldData, body: str, ks: tuple[int, ...]) -> EvalBody:
    """The EvalBody of a body of d: K above its number of extra holds are left out (the runner lists them)."""
    order = hold_order(hold_observations(d.trials[body][HOLDS_MOTION], d.targets[body][HOLDS_MOTION]))
    reach = tuple(k for k in ks if k <= len(order) - 1)
    return EvalBody(body, d.family_of[body], d.trials[body], d.targets[body], order, reach)


def model_rows(model, targets: dict, method: str, holds: int, with_sd: bool = False, noise=None) -> pd.DataFrame:
    """Per-frame errors of one correction model (None: plain Kabsch) on every test motion of a body: the calls of
    preview.preview_body for one method, so the numbers are the same bits. with_sd: the model's posterior sd.
    noise: a PredictiveNoise with this K (holds), for the predictive sd (posterior sd 0 without with_sd)."""
    parts = []
    for motion, t in targets.items():
        if motion == HOLDS_MOTION:
            continue
        T_FT = t.T_FT if model is None else corrected_knee(model, t)
        banded = model is not None and model.band is not None
        frame_flags = flags(model.band.out_of_band(t.flexion_deg) if banded else np.zeros(len(t.frames), bool))
        errors = knee_errors(T_FT, t)
        columns = {'motion': motion, 'method': method, 'row': '', 'holds': holds, 'frame': t.frames}
        extra = {'flags': frame_flags, 'first_pass_flexion_deg': t.flexion_deg}
        nan = np.full(len(t.frames), np.nan)
        sd = dof_sd(model, t.side, t.T_FT, t.flexion_deg) if with_sd else {'flexion_deg': nan, 'varus_deg': nan}
        m13 = {
            'ie_deg': errors['ie_deg'],
            'true_flexion_deg': true_flexion(t),
            'sd_flexion_deg': sd['flexion_deg'],
            'sd_varus_deg': sd['varus_deg'],
        }
        for dof in ('flexion_deg', 'varus_deg'):
            post = sd[dof] if with_sd else np.zeros(len(t.frames))
            m13[f'psd_{dof}'] = nan if noise is None else noise.predictive_sd(holds, dof, post, t.flexion_deg)
        parts.append(pd.DataFrame({**columns, **extra, **{d: errors[d] for d in DOFS}, **m13}))
    return pd.concat(parts, ignore_index=True)[ALL_COLUMNS]


@dataclass(frozen=True)
class Method:
    """A registry entry. fit(fold) -> (state, record) once per fold, record JSON-ready; errors(state, body) ->
    per-frame errors (COLUMNS). oracle: labelled CALIB_ORACLE, a reference, never a result. same_family: needs
    train bodies of each test body's family (refused under leave_family_out)."""

    name: str
    label: str
    fit: Callable[[Fold], tuple[object, dict]]
    errors: Callable[[object, EvalBody], pd.DataFrame]
    oracle: bool = False
    same_family: bool = False
    uses_features: bool = False


def no_fit(fold: Fold) -> tuple[None, dict]:
    """For methods without a population fit."""
    return None, {}
