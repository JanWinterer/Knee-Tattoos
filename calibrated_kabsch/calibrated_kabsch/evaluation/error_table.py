"""Median, 95th percentile and RMSE of |error|, and the table of them per method, K and DOF."""

from __future__ import annotations

import numpy as np
import pandas as pd


def error_stats(values: np.ndarray, suffix: str = '') -> dict[str, float]:
    """{'median_abs', 'p95_abs', 'rmse_abs'} (+ suffix) of the finite values; NaN if none."""
    values = np.asarray(values)[np.isfinite(values)]
    if not len(values):
        return {f'{name}{suffix}': np.nan for name in ('median_abs', 'p95_abs', 'rmse_abs')}
    size = np.abs(values)
    return {
        f'median_abs{suffix}': float(np.median(size)),
        f'p95_abs{suffix}': float(np.percentile(size, 95)),
        f'rmse_abs{suffix}': float(np.sqrt(np.mean(np.square(values)))),
    }


def n_finite(values: np.ndarray) -> int:
    return int(np.isfinite(values).sum())


def error_table(errors: pd.DataFrame, group: list[str], dofs: tuple[str, ...]) -> pd.DataFrame:
    """One row per group and DOF, the frames of the group pooled in the order given: error_stats of every frame and
    (suffix _in_band) of the frames without a flag, n_frames, n_in_band, n_flagged.

    errors: per-frame errors, one column per DOF, NaN without an estimate; flags '' or the flag's name.
    """
    out = []
    for key, part in errors.groupby(group, sort=False):
        flagged = part['flags'].fillna('').to_numpy() != ''
        for dof in dofs:
            values = part[dof].to_numpy()
            n, n_in = n_finite(values), n_finite(values[~flagged])
            out.append(
                {
                    **dict(zip(group, key, strict=True)),
                    'dof': dof,
                    **error_stats(values),
                    'n_frames': n,
                    **error_stats(values[~flagged], '_in_band'),
                    'n_in_band': n_in,
                    'n_flagged': n - n_in,
                }
            )
    return pd.DataFrame(out)
