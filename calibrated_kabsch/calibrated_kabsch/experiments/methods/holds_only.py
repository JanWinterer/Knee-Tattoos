"""Holds only: piecewise linear between the reference hold and K extra holds, no prior (preview.holds_only)."""

from __future__ import annotations

import pandas as pd

from calibrated_kabsch.experiments.methods.base import EvalBody, Method, model_rows, no_fit
from calibrated_kabsch.learning.preview import holds_only


def errors(state, body: EvalBody) -> pd.DataFrame:
    parts = []
    for k in body.ks:
        model = holds_only(body.order[: k + 1], f'holds only, piecewise linear: the reference hold and {k} extra holds')
        parts.append(model_rows(model, body.targets, 'holds_only', k))
    return pd.concat(parts, ignore_index=True)


METHOD = Method('holds_only', 'holds only, piecewise linear between the holds', no_fit, errors)
