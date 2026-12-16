"""Selector 'lowest_loo_error': the candidate mode with the smallest leave-one-pose-out error.

metric picks which error counts: 'translation_mm' (how far the knee centre would move; it goes straight
into the ML, AP and PD values) or 'rotation_deg'. Ties go to the candidate listed first. If no candidate
has a score (for example only 2 calibration poses with held_out='inner'), fallback_mode is returned.

With 3 or 4 calibration poses the score rests on 1 or 2 held-out poses, so a mode can win by luck.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

METRICS = ('translation_mm', 'rotation_deg')


@dataclass(frozen=True)
class LowestLooErrorSelector:
    """candidates: mode names to choose from. metric: one of METRICS. fallback_mode: used without scores."""

    candidates: tuple = ('avg', 'nearest', 'weighted', 'interp')
    metric: str = 'translation_mm'
    fallback_mode: str = 'avg'
    name: str = 'lowest_loo_error'

    def __post_init__(self) -> None:
        if self.metric not in METRICS:
            raise ValueError(f'selector metric must be one of {METRICS}, got {self.metric!r}.')
        if not self.candidates:
            raise ValueError('lowest_loo_error needs at least one candidate mode.')

    def choose(self, scores: dict) -> str:
        best_name, best_error = None, np.inf
        for name in self.candidates:
            score = scores.get(name)
            error = getattr(score, self.metric) if score is not None and score.n_predicted > 0 else np.nan
            if np.isfinite(error) and error < best_error:
                best_name, best_error = name, error
        return best_name if best_name is not None else self.fallback_mode
