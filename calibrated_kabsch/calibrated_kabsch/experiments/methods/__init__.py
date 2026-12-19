"""The method registry (M12): one file per method, one dict."""

from __future__ import annotations

from calibrated_kabsch.experiments.methods import holds_only, kabsch, oracle_floor, row_a, row_b
from calibrated_kabsch.experiments.methods.base import EvalBody, Fold, Method

METHODS: dict[str, Method] = {m.METHOD.name: m.METHOD for m in (kabsch, holds_only, row_a, row_b, oracle_floor)}

__all__ = ['METHODS', 'Fold', 'Method', 'EvalBody']
