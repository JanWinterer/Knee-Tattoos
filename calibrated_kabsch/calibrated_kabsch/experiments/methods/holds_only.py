"""Holds only: piecewise linear between the reference hold and K extra holds, no prior (preview.holds_only). M13b:
its band, the predictive sd from its mean squared error on the fold's train bodies (learning/noise.py)."""

from __future__ import annotations

import pandas as pd

from calibrated_kabsch.experiments.methods.base import EvalBody, Fold, Method, model_rows
from calibrated_kabsch.learning.noise import holds_only_noise
from calibrated_kabsch.learning.preview import holds_only


def fit(fold: Fold):
    noise = holds_only_noise(fold.train_data, fold.train_bodies, fold.ks)
    return noise, {'noise': noise.to_dict()}


def errors(noise, body: EvalBody) -> pd.DataFrame:
    parts = []
    for k in body.ks:
        model = holds_only(body.order[: k + 1], f'holds only, piecewise linear: the reference hold and {k} extra holds')
        parts.append(model_rows(model, body.targets, 'holds_only', k, noise=noise))
    return pd.concat(parts, ignore_index=True)


METHOD = Method('holds_only', 'holds only, piecewise linear between the holds', fit, errors)
