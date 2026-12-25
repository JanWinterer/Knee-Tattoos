"""The learned correction in the estimator: a calibration whose bone frame depends on the knee pose.

calibrate_correction takes a base calibration (P0, B0 at the reference hold), a fitted correction (store.py) and
the patient's holds. At every hold frame the base calibration gives the Kabsch bone pose K; the hold's twist is
the mean of se3_log(inv(K) @ measured bone pose) over its fitted frames, at the mean first-pass flexion. The
correction is the straight line through the reference hold and K extra holds plus the residual posterior under
the K-th prior (residual.py), as the main method of the experiments does.

In the estimator (core/estimate.py) the first pass uses B0 and gives the first-pass knee pose; reference(seg,
knee_pose) then gives B0 @ se3_exp(c(flexion)), so the second pass gives M @ B0 @ se3_exp(c) = K @ se3_exp(c),
row A's corrected bone pose (to rounding).

describe_frame gives per frame: the sd of flexion and varus, the per-DOF policy and the flags. The posterior sd
comes from the delta method on the residual's posterior covariance (the curve's uncertainty, without the frame
noise; holds only: 0, the holds taken as exact). A model with a predictive noise reports the predictive sd,
sqrt(posterior variance + the noise variance of its K and knee-angle band); without one, the posterior sd. The knee pose inv(K_F E_F) K_T E_T = inv(E_F) T1 E_T depends
only on the first-pass pose T1 and the twists, so no tattoo is needed.

Flags: OUT_OF_FLEX_BAND (first-pass flexion outside the correction's band),
SUBSET_CHANGE (a calibration tattoo is not seen in this frame, either segment; yes or no, no share threshold),
HIGH_RESIDUAL (a segment's Kabsch rms above the model's gate, ASSUMED rule; not computed without a gate; the gate
is for the plain Kabsch fit, store.py),
CALIB_ORACLE (base calibration or holds from ground truth). OUT_OF_HIP_BAND, DEFORM_OOD and STAGE_DRIFT are not
computed (NOT_COMPUTED).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.calibration.base import Calibration
from calibrated_kabsch.core.correction.holds import Hold, order_holds
from calibrated_kabsch.core.correction.noise import PredictiveNoise
from calibrated_kabsch.core.correction.residual import ResidualCorrection
from calibrated_kabsch.core.correction.se3 import se3_exp, se3_log
from calibrated_kabsch.core.correction.store import FittedCorrection
from calibrated_kabsch.core.estimate import EstimatorConfig, PoseResult, estimate_frame
from calibrated_kabsch.core.rigid_transforms import inv_T
from calibrated_kabsch.core.segments import SEGMENTS, SegmentMap

OUT_OF_FLEX_BAND = 'OUT_OF_FLEX_BAND'
SUBSET_CHANGE = 'SUBSET_CHANGE'
HIGH_RESIDUAL = 'HIGH_RESIDUAL'
CALIB_ORACLE = 'CALIB_ORACLE'
FLAGS = (OUT_OF_FLEX_BAND, SUBSET_CHANGE, HIGH_RESIDUAL, CALIB_ORACLE)  # the order in the flags column
NOT_COMPUTED = ('OUT_OF_HIP_BAND', 'DEFORM_OOD', 'STAGE_DRIFT')
FLAG_SEPARATOR = ';'
# policy per DOF, from the clinical review: flexion REPORT, varus-valgus QUALIFY, IE change only, translations WITHHOLD
POLICY = {
    'flexion': 'REPORT',
    'varus': 'QUALIFY',
    'ie': 'CHANGE_ONLY',
    'ml': 'WITHHOLD',
    'ap': 'WITHHOLD',
    'pd': 'WITHHOLD',
}
SD_DOFS = ('flexion_deg', 'varus_deg')
JACOBIAN_STEP = 1e-6  # rad or m, central differences of the delta method


@dataclass(frozen=True)
class HoldTwist:
    """One hold as the correction sees it: mean first-pass flexion (deg) and mean twist per segment (6,)."""

    index: int
    nominal_flexion_deg: float
    flexion_deg: float
    y: dict[str, np.ndarray]
    n_frames: int


def hold_twists(
    holds: list[Hold], segment_map: SegmentMap, base: Calibration, config: EstimatorConfig | None = None
) -> list[HoldTwist]:
    """Per hold the mean twist se3_log(inv(K) @ bone) and mean first-pass flexion over the frames the base
    calibration fits (status OK, finite flexion and twists); a hold without one is left out."""
    config = config if config is not None else EstimatorConfig()
    out = []
    for hold in holds:
        results = [estimate_frame(m, segment_map, base, config) for m in hold.markers]
        K = {seg: np.stack([r.B[seg] for r in results]) for seg in SEGMENTS}
        failed = np.array([r.status != 'OK' for r in results])
        for seg in SEGMENTS:
            K[seg][failed] = np.nan
        y = {seg: se3_log(inv_T(K[seg]) @ hold.bone[seg]) for seg in SEGMENTS}
        flexion = knee_angles.decompose(inv_T(K['FEMUR']) @ K['TIBIA'], base.side)['flexion_deg']
        keep = ~failed & np.isfinite(flexion)
        for seg in SEGMENTS:
            keep &= np.isfinite(y[seg]).all(axis=1)
        if not keep.any():
            continue
        out.append(
            HoldTwist(
                hold.index,
                hold.nominal_flexion_deg,
                float(np.asarray(flexion)[keep].mean()),
                {seg: y[seg][keep].mean(axis=0) for seg in SEGMENTS},
                int(keep.sum()),
            )
        )
    return out


def measurement_covariance(holds: list[Hold]) -> dict[str, np.ndarray] | None:
    """diag(noise_sd^2) per segment when the holds give a noise sd (one value for all); None when every hold is
    exact (no sd, or 0), so simulator holds pass no measurement covariance. noise_sd is the sd of the hold's twist
    as the source reports it (already for the hold's mean over its frames); no division by the frame count here."""
    sds = {tuple(h.noise_sd) for h in holds if h.noise_sd is not None and any(h.noise_sd)}
    if not sds:
        return None
    if len(sds) > 1 or any(h.noise_sd is None or not any(h.noise_sd) for h in holds):
        raise ValueError(f'the holds give different noise sd {sorted(sds)}; one value for all is supported')
    cov = np.diag(np.square(np.asarray(sds.pop(), dtype=float)))
    return {seg: cov for seg in SEGMENTS}


def dof_sd(correction, side: str, knee_poses: np.ndarray, flexion_deg) -> dict[str, np.ndarray]:
    """CorrectionCalibration.posterior_sd for many frames at once (coverage): sd (deg) of flexion and varus,
    (N,) each, of the corrected knee poses (N, 4, 4) at their first-pass flexions (N,) deg, by the same delta
    method. correction: anything with predict(segment, flexion_deg) -> (mean (N, 6), cov (N, 6, 6)); with the hip
    (hip.py) flexion_deg is (N, 2)."""
    T = np.asarray(knee_poses, dtype=float).reshape(-1, 4, 4)
    x = np.atleast_1d(np.asarray(flexion_deg, dtype=float))
    means, covs = zip(*(correction.predict(seg, x) for seg in SEGMENTS), strict=True)
    c0 = np.concatenate(means, axis=1)  # (N, 12) femur twist, tibia twist
    steps = np.concatenate([np.eye(12), -np.eye(12)]) * JACOBIAN_STEP  # (24, 12)
    shifted = c0[:, None, :] + steps[None]  # (N, 24, 12)
    E_F, E_T = se3_exp(shifted[..., :6].reshape(-1, 6)), se3_exp(shifted[..., 6:].reshape(-1, 6))
    poses = np.repeat(T, 24, axis=0)
    angles = knee_angles.decompose(inv_T(E_F) @ poses @ E_T, side)
    sigma = np.zeros((len(x), 12, 12))
    sigma[:, :6, :6], sigma[:, 6:, 6:] = covs  # femur and tibia residuals are independent
    out = {}
    for dof in SD_DOFS:
        a = np.asarray(angles[dof]).reshape(len(x), 24)
        jac = (a[:, :12] - a[:, 12:]) / (2.0 * JACOBIAN_STEP)  # (N, 12) deg per unit twist
        var = np.einsum('ni,nij,nj->n', jac, sigma, jac)
        out[dof] = np.sqrt(np.maximum(var, 0.0))
    return out


@dataclass
class CorrectionCalibration(Calibration):
    """The base calibration's P0 and B0 plus one patient's correction (module docstring). Build it with
    calibrate_correction."""

    correction: ResidualCorrection | None = None
    k: int = 0  # extra holds used
    holds_used: tuple[int, ...] = ()  # hold indices, reference hold first
    hold_flexion_deg: tuple[float, ...] = ()  # their mean first-pass flexions
    residual_gate_mm: dict[str, float] = field(default_factory=dict)
    oracle: bool = True  # base calibration or holds from ground truth
    model_hash: str = ''
    model_label: str = ''
    base_label: str = ''
    noise: PredictiveNoise | None = None  # frame-level noise of the predictive sd; None: posterior sd

    @property
    def label(self) -> str:
        return f'{self.base_label}; learned correction ({self.model_label}), reference hold and {self.k} extra holds'

    @property
    def depends_on_pose(self) -> bool:
        return True

    def flexion(self, knee_pose: np.ndarray) -> float:
        return float(np.asarray(knee_angles.decompose(knee_pose, self.side)['flexion_deg']).reshape(-1)[0])

    def reference(self, seg: str, knee_pose: np.ndarray | None = None) -> tuple[dict[int, np.ndarray], np.ndarray]:
        """(P0, B0) without a knee pose (first pass); with one, B0 @ se3_exp(correction at its flexion)."""
        if knee_pose is None:
            return self.P0[seg], self.B0[seg]
        mean, _ = self.correction.predict(seg, [self.flexion(knee_pose)])
        return self.P0[seg], self.B0[seg] @ se3_exp(mean[0])

    def posterior_sd(self, knee_pose: np.ndarray) -> dict[str, float]:
        """sd (deg) of flexion and varus of the corrected knee pose from the residual's posterior covariance."""
        flexion = self.flexion(knee_pose)
        means, covs = [], []
        for seg in SEGMENTS:
            mean, cov = self.correction.predict(seg, [flexion])
            means.append(mean[0])
            covs.append(cov[0])  # holds only: zeros
        c0 = np.concatenate(means)  # (12,) femur twist, tibia twist
        steps = np.concatenate([np.eye(12), -np.eye(12)]) * JACOBIAN_STEP + c0  # (24, 12)
        E_F, E_T = se3_exp(steps[:, :6]), se3_exp(steps[:, 6:])
        angles = knee_angles.decompose(inv_T(E_F) @ knee_pose @ E_T, self.side)
        out = {}
        sigma = np.zeros((12, 12))
        sigma[:6, :6], sigma[6:, 6:] = covs  # femur and tibia residuals are independent
        for dof in SD_DOFS:
            a = np.asarray(angles[dof])
            jac = (a[:12] - a[12:]) / (2.0 * JACOBIAN_STEP)  # deg per unit twist
            out[dof] = float(np.sqrt(max(jac @ sigma @ jac, 0.0)))
        return out

    def predictive_sd(self, knee_pose: np.ndarray) -> dict[str, float]:
        """sd (deg) of flexion and varus: the posterior sd plus the model's noise at this K and first-pass flexion
        (the posterior sd alone without a noise)."""
        sd = self.posterior_sd(knee_pose)
        if self.noise is None:
            return sd
        flexion = self.flexion(knee_pose)
        return {dof: float(self.noise.predictive_sd(self.k, dof, [v], [flexion])[0]) for dof, v in sd.items()}

    def flags(self, knee_pose: np.ndarray, result: PoseResult | None) -> list[str]:
        """The flags of FLAGS that hold for this frame (module docstring), in that order."""
        on = {OUT_OF_FLEX_BAND: bool(self.correction.band.out_of_band(self.flexion(knee_pose))[0])}
        if result is not None:
            on[SUBSET_CHANGE] = any(result.n_used[seg] < len(self.P0[seg]) for seg in SEGMENTS)
            on[HIGH_RESIDUAL] = any(
                result.rms_mm[seg] > gate for seg, gate in self.residual_gate_mm.items() if seg in result.rms_mm
            )
        on[CALIB_ORACLE] = self.oracle
        return [f for f in FLAGS if on.get(f, False)]

    def describe(self, knee_pose: np.ndarray, result: PoseResult | None = None) -> dict:
        """Per frame (second pass): sd of flexion and varus (deg; predictive_sd), the policy per DOF, the flags."""
        sd = self.predictive_sd(knee_pose)
        info = {'sd_flexion_deg': sd['flexion_deg'], 'sd_varus_deg': sd['varus_deg']}
        info.update({f'policy_{dof}': policy for dof, policy in POLICY.items()})
        info['flags'] = FLAG_SEPARATOR.join(self.flags(knee_pose, result))
        return info

    def describe_frame(self, result: PoseResult) -> dict:
        return self.describe(result.T_FT_first_pass, result)

    def to_dict(self) -> dict:
        d = super().to_dict()
        d['correction'] = {
            'model_config_hash': self.model_hash,
            'model_label': self.model_label,
            'k': self.k,
            'holds_used': list(self.holds_used),
            'hold_flexion_deg': list(self.hold_flexion_deg),
            'band': self.correction.band.to_dict(),
            'residual_gate_mm': self.residual_gate_mm,
            'flags_computed': list(FLAGS),
            'flags_not_computed': list(NOT_COMPUTED),
            'policy': POLICY,
        }
        if self.noise is not None:
            d['correction']['sd'] = f'predictive: posterior plus noise ({self.noise.label})'
        return d


def calibrate_correction(
    base: Calibration,
    fitted: FittedCorrection,
    holds: list[Hold],
    segment_map: SegmentMap,
    k: int | None = None,
    config: EstimatorConfig | None = None,
) -> CorrectionCalibration:
    """One patient's CorrectionCalibration: the holds placed in the model's order, the first k extra ones used
    (None: as many as the holds and the model allow), the line through them plus the residual posterior."""
    if base.depends_on_pose:
        raise ValueError('the base calibration must be a single-pose one (P0 and B0 at the reference hold)')
    twists = order_holds(hold_twists(holds, segment_map, base, config), fitted.hold_order_deg)
    available = len(twists) - 1
    k = min(available, max(fitted.ks)) if k is None else k
    if k > available:
        raise ValueError(f'{k} extra holds asked for, {available} usable in the order {fitted.hold_order_deg}')
    if k not in fitted.ks:
        raise ValueError(f'the model has no prior for K = {k}; fitted for {fitted.ks}')
    used = twists[: k + 1]
    x = [h.flexion_deg for h in used]
    y = {seg: np.array([h.y[seg] for h in used]).reshape(len(used), 6) for seg in SEGMENTS}
    by_index = {h.index: h for h in holds}
    meas_cov = measurement_covariance([by_index[h.index] for h in used])
    correction = fitted.prior.posterior(x, y, label=f'{fitted.label}; K = {k}', meas_cov=meas_cov)
    oracle = base.frame_source == 'oracle' or any(by_index[h.index].oracle for h in used)
    return CorrectionCalibration(
        P0=base.P0,
        B0=base.B0,
        frame_source=base.frame_source,
        side=base.side,
        calib_frame=base.calib_frame,
        method='correction',
        correction=correction,
        k=k,
        holds_used=tuple(h.index for h in used),
        hold_flexion_deg=tuple(x),
        residual_gate_mm=dict(fitted.residual_gate_mm),
        oracle=oracle,
        model_hash=fitted.config_hash,
        model_label=fitted.label,
        base_label=base.label,
        noise=fitted.noise,
    )
