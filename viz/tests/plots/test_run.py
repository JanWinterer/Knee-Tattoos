"""Run figures (knee_viz/plots/run.py) render without errors."""

import numpy as np

from calibrated_kabsch.core import knee_angles as jcs
from calibrated_kabsch.evaluation import metrics as evaluate
from knee_viz.plots import run as plots


def _poses(n, rng, scale, flex=0.0):
    """n random T_FT: every DOF ~ N(0, scale) (deg / mm), flexion offset by flex * 0..90 deg."""
    out = []
    for i in range(n):
        dof = {k: rng.normal(0, scale) for k in jcs.DOF}
        dof['flexion_deg'] += flex * 90 * i / max(n - 1, 1)
        out.append(jcs.compose(**dof, side='right'))
    return np.array(out)


def test_plot_error_budget_runs(rng, tmp_path):
    T_true = _poses(15, rng, 1.0, flex=1)
    e = evaluate.split_errors(T_true @ _poses(15, rng, 0.2), T_true @ _poses(15, rng, 0.3), T_true, 'right')
    x = np.linspace(0, 90, 15)
    n = np.full(15, 6)
    for ctx in (None, ('context', x, 'deg')):
        p = tmp_path / f'budget_{ctx is None}.png'
        plots.plot_error_budget(
            x,
            'flexion (deg)',
            e,
            x * 0.01,
            x * 0.02,
            n,
            n,
            p,
            'title',
            'label',
            context=ctx,
            spans=[('calibration', 0, 5)],
            notes=['note'],
        )
        assert p.stat().st_size > 10_000


def test_plot_error_budget_draws_rejected_counts(rng, tmp_path):
    T_true = _poses(15, rng, 1.0, flex=1)
    e = evaluate.split_errors(T_true @ _poses(15, rng, 0.2), T_true @ _poses(15, rng, 0.3), T_true, 'right')
    x, n = np.linspace(0, 90, 15), np.full(15, 6)
    rejected = np.r_[np.zeros(10), np.ones(5)]
    plain, robust = tmp_path / 'plain.png', tmp_path / 'robust.png'
    for path, kept in ((plain, None), (robust, rejected)):
        plots.plot_error_budget(
            x,
            'flexion (deg)',
            e,
            x * 0.01,
            x * 0.02,
            n,
            n,
            path,
            't',
            'l',
            n_rejected_femur=kept,
            n_rejected_tibia=kept,
        )
    assert plain.read_bytes() != robust.read_bytes()  # the rejected lines are drawn
