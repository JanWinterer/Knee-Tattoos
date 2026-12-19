"""Plain Kabsch: the first-pass bone poses, no correction (M8c method kabsch)."""

from __future__ import annotations

from calibrated_kabsch.experiments.methods.base import EvalBody, Method, model_rows, no_fit


def errors(state, body: EvalBody):
    return model_rows(None, body.targets, 'kabsch', 0)


METHOD = Method('kabsch', 'plain Kabsch (oracle reference-hold calibration)', no_fit, errors)
