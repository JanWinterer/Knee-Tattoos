"""Plain Kabsch: the first-pass bone poses, no correction."""

from __future__ import annotations

from calibrated_kabsch.experiments.methods.base import EvalBody, Method, apply, no_fit


def estimate(state, body: EvalBody):
    return apply(None, body, 'kabsch', 0)


METHOD = Method('kabsch', 'plain Kabsch (oracle reference-hold calibration)', no_fit, estimate, uses_holds=False)
