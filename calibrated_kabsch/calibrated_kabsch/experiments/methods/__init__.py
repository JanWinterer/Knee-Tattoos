"""The method registry: one file per method, one dict (id in configs and saved files -> Method)."""

from __future__ import annotations

from calibrated_kabsch.experiments.methods import (
    holds_hip,
    holds_only,
    kabsch,
    oracle_angle,
    oracle_floor,
    prior_all_families,
    prior_hip,
    prior_same_family,
    prior_spline,
    prior_spline_untuned,
)
from calibrated_kabsch.experiments.methods.base import Estimate, EvalBody, Fold, Method

METHODS: dict[str, Method] = {
    m.METHOD.name: m.METHOD
    for m in (
        kabsch,
        holds_only,
        prior_all_families,
        prior_same_family,
        oracle_floor,
        oracle_angle,
        prior_spline,
        prior_spline_untuned,
        holds_hip,
        prior_hip,
    )
}

__all__ = ['METHODS', 'Estimate', 'EvalBody', 'Fold', 'Method']
