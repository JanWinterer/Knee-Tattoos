"""Holds only with the hip: a surface over knee and hip flexion through the reference hold and K extra holds, which also vary
the hip (learning/holds.HIP_HOLD_ORDER_DEG). No population."""

from __future__ import annotations

from calibrated_kabsch.core.correction.noise import PredictiveNoise
from calibrated_kabsch.experiments.methods.base import Estimate, EvalBody, Fold, Method, apply
from calibrated_kabsch.learning.folds import FoldData
from calibrated_kabsch.learning.holds import HIP_HOLD_ORDER_DEG, holds_only
from calibrated_kabsch.learning.noise import holds_only_noise


def hip_data(fold: Fold) -> tuple[FoldData, tuple[int, ...]]:
    """The training data with the hip, and the K there are holds for."""
    d = fold.train_data.with_hip
    if d is None:
        raise ValueError(f'{fold.tag}: no holds with the hip moved on its own (learning/folds.add_hip)')
    return d, tuple(k for k in fold.ks if k <= len(HIP_HOLD_ORDER_DEG))


def hip_ks(body: EvalBody, noise: PredictiveNoise) -> tuple[int, ...]:
    """The K this was fitted for and the body has holds for."""
    return tuple(k for k in noise.ks if k < len(body.hip_order))


def fit(fold: Fold):
    d, ks = hip_data(fold)
    noise = holds_only_noise(d, fold.train_bodies, ks)
    return noise, {'noise': noise.to_dict()}


def estimate(noise, body: EvalBody) -> list[Estimate]:
    out = []
    for k in hip_ks(body, noise):
        surface = holds_only(body.hip_order[: k + 1], f'holds only, knee and hip: {k} extra holds', hip=True)
        out += apply(surface, body, 'holds_hip', k, noise=noise)
    return out


METHOD = Method('holds_hip', 'holds only, a surface over knee and hip', fit, estimate)
