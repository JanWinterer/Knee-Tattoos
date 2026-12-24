"""Holds only: straight lines between the reference hold and K extra holds, no population. Its predictive sd is the
mean squared error on the training bodies."""

from __future__ import annotations

from calibrated_kabsch.experiments.methods.base import Estimate, EvalBody, Fold, Method, apply
from calibrated_kabsch.learning.holds import holds_only
from calibrated_kabsch.learning.noise import holds_only_noise


def fit(fold: Fold):
    noise = holds_only_noise(fold.train_data, fold.train_bodies, fold.ks)
    return noise, {'noise': noise.to_dict()}


def estimate(noise, body: EvalBody) -> list[Estimate]:
    out = []
    for k in body.ks:
        line = holds_only(body.order[: k + 1], f'holds only: the reference hold and {k} extra holds')
        out += apply(line, body, 'holds_only', k, noise=noise)
    return out


METHOD = Method('holds_only', 'holds only, piecewise linear between the holds', fit, estimate)
