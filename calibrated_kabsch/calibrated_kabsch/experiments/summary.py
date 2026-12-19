"""summary.csv of an experiment run (M13): per test and train dataset, family, method and K, every test body and
motion pooled, flagged frames included. Three kinds of row:

- band: median, p95 and RMSE of |error| of flexion and varus per knee-angle band of the true flexion
  (evaluation/angle_bands.py), band 'all' = the pooled numbers of table.csv;
- change: the same of |change error| at matched first-pass flexion (evaluation/change.py) for the DOFs whose
  council policy allows change errors (varus, IE), pairs within one body and motion;
- coverage: share of frames inside the 68 and 95 % bands (evaluation/uncertainty.py), flexion and varus, per
  sd_kind: 'posterior' (sd_*, the posterior sd alone) and 'predictive' (psd_*, posterior plus frame-level noise,
  M13b), for methods with that sd.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from calibrated_kabsch.evaluation import angle_bands, change, policy, uncertainty
from calibrated_kabsch.learning.consistency import DOFS, rmse
from calibrated_kabsch.learning.preview import abs_stats

KEYS = ['dataset', 'train_dataset', 'family', 'method', 'holds']
ALL_BANDS = 'all'
SD_KINDS = (('posterior', 'sd_'), ('predictive', 'psd_'))  # coverage: kind and column prefix
CHANGE_DOFS = tuple(policy.change_dofs(['flexion_deg', 'varus_deg', 'ie_deg']))


def _stats(values: np.ndarray) -> dict:
    median, p95, n = abs_stats(values)
    return {'median_abs': median, 'p95_abs': p95, 'rmse_abs': rmse(values), 'n': n}


def band_rows(errors: pd.DataFrame) -> pd.DataFrame:
    """kind 'band': per KEYS, DOF (flexion, varus) and knee-angle band (and 'all')."""
    band = angle_bands.band_of(errors['true_flexion_deg'].to_numpy())
    names = [ALL_BANDS, *angle_bands.band_names(), angle_bands.OUTSIDE]
    out = []
    for key, part in errors.assign(_band=band).groupby(KEYS, sort=False):
        for dof in DOFS:
            for name in names:
                values = part[dof].to_numpy() if name == ALL_BANDS else part.loc[part['_band'] == name, dof].to_numpy()
                if name == angle_bands.OUTSIDE and len(values) == 0:
                    continue
                out.append(
                    {**dict(zip(KEYS, key, strict=True)), 'kind': 'band', 'dof': dof, 'band': name, **_stats(values)}
                )
    return pd.DataFrame(out)


def change_rows(errors: pd.DataFrame, tol_deg: float = change.MATCH_TOL_DEG) -> pd.DataFrame:
    """kind 'change': per KEYS and DOF of CHANGE_DOFS, |e_j - e_i| over matched pairs of every body and motion."""
    out = []
    for key, part in errors.groupby(KEYS, sort=False):
        pooled = {dof: [] for dof in CHANGE_DOFS}
        for _, trial in part.groupby(['body_id', 'motion'], sort=False):
            flexion = trial['first_pass_flexion_deg'].to_numpy()
            for dof in CHANGE_DOFS:
                pooled[dof].append(change.change_errors(trial[dof].to_numpy(), flexion, tol_deg))
        for dof in CHANGE_DOFS:
            values = np.concatenate(pooled[dof])
            out.append(
                {**dict(zip(KEYS, key, strict=True)), 'kind': 'change', 'dof': dof, 'band': ALL_BANDS, **_stats(values)}
            )
    return pd.DataFrame(out)


def coverage_rows(errors: pd.DataFrame) -> pd.DataFrame:
    """kind 'coverage': per KEYS, DOF (flexion, varus) and sd kind with a finite sd somewhere, coverage_68 and
    coverage_95."""
    out = []
    kinds = [(kind, prefix) for kind, prefix in SD_KINDS if f'{prefix}{DOFS[0]}' in errors]
    for key, part in errors.groupby(KEYS, sort=False):
        for dof, (kind, prefix) in ((d, k) for d in DOFS for k in kinds):
            sd = part[f'{prefix}{dof}'].to_numpy()
            if not np.isfinite(sd).any():
                continue
            row = {**dict(zip(KEYS, key, strict=True)), 'kind': 'coverage', 'dof': dof, 'band': ALL_BANDS}
            row['sd_kind'] = kind
            for level in uncertainty.LEVELS:
                share, n = uncertainty.coverage(part[dof].to_numpy(), sd, level)
                row[f'coverage_{round(level * 100)}'] = share
            row['n'] = n
            row['median_sd'] = float(np.nanmedian(sd))
            out.append(row)
    return pd.DataFrame(out)


def summary(errors: pd.DataFrame, tol_deg: float = change.MATCH_TOL_DEG) -> pd.DataFrame:
    """The three kinds of row, one table (columns a kind does not use are NaN)."""
    parts = [band_rows(errors), change_rows(errors, tol_deg), coverage_rows(errors)]
    return pd.concat([p for p in parts if len(p)], ignore_index=True)
