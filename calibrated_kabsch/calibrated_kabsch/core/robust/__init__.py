"""Robust per-segment fit: find bad tattoos and give them less (or no) say in the segment's rigid fit.

Where things are:

    config.py    RobustConfig: the switches and numbers (JSON, CLI). RobustConfig.steps() decides which
                 methods a fit includes; it is the only place that does.
    fit.py       robust_fit: before-fit steps, Kabsch, then the reweighting loop. Knows no method by name.
    steps/       one file per method:
                     distance_pregate.py  before the first fit: drop tattoos whose distances changed too much
                     residual_gate.py     each iteration: weight 0 for tattoos far from the fit
                     huber.py, tukey.py   each iteration: soft weights from the scaled residual
    scale.py     the robust scale (MAD about zero, with a floor) the steps measure distances in
    presets.py   named RobustConfigs ('off', 'pregate_only', ..., 'full_tukey')
    info.py      RobustFitInfo: what one fit did (weights, which step dropped which tattoo, iterations)

All methods are off by default; then the estimator runs plain Kabsch, unchanged.

These methods handle the non-rigid part of skin motion and gross tracking errors. The rigid part of the
skin artefact (the whole tattoo cluster moving over the bone) changes no distance and leaves no residual,
so none of them can see it. See docs/ROBUST_FIT.md.
"""

from calibrated_kabsch.core.robust.config import WEIGHT_FUNCTIONS, RobustConfig, RobustSteps
from calibrated_kabsch.core.robust.fit import robust_fit
from calibrated_kabsch.core.robust.info import RobustFitInfo

__all__ = ['RobustConfig', 'RobustFitInfo', 'RobustSteps', 'WEIGHT_FUNCTIONS', 'robust_fit']
