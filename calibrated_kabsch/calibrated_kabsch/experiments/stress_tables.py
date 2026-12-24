"""The tables of a stress test: stress.csv (every body pooled), stress_bodies.csv (per body) and table.md.

One row per disturbance, level, fit, method, K and DOF: median, p95 and RMSE of |error| over the frames that have an
estimate, and no_estimate_share, the share of frames that have none. Read the two together: when tattoos are missing the
hard frames drop out of the error and into that share. coverage_95: share of the estimated frames inside the 95 %
predictive band (flexion and varus, methods with a band). The undisturbed level is in every disturbance's rows.
"""

from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd

from calibrated_kabsch.core.correction.calibration import SD_DOFS
from calibrated_kabsch.core.knee_angles import DOF
from calibrated_kabsch.evaluation.error_table import error_stats, n_finite
from calibrated_kabsch.evaluation.uncertainty import coverage
from calibrated_kabsch.experiments.evaluate import FoldResult
from calibrated_kabsch.experiments.methods import METHODS
from calibrated_kabsch.experiments.stress import FITS, STRESSES, StressConfig

GROUP = ['stress', 'level', 'fit', 'method', 'holds']
STRESS_LABEL = 'disturbance levels are test settings, not measurements'


def frame_errors(result: FoldResult) -> pd.DataFrame:
    """Per frame: the condition, body, method, K, the error of every DOF and the predictive sd. A K the body lost under
    the condition has every frame, without an estimate."""
    parts = []
    for r in result.bodies:
        body = {**r.body.tags, 'body_id': r.body.body_id, 'family': r.body.family}
        for e in (e for part in r.estimates.values() for e in part):
            nan = np.full(len(e.targets.frames), np.nan)
            columns = {**e.errors, **{f'psd_{dof}': e.predictive_sd.get(dof, nan) for dof in SD_DOFS}}
            parts.append(pd.DataFrame(columns).assign(**body, method=e.method, holds=e.holds, motion=e.motion))
        for method, k in product((m for m in r.estimates if METHODS[m].uses_holds), r.body.lost_ks):
            for motion, t in r.body.targets.items():
                nothing = dict.fromkeys([*DOF, *(f'psd_{dof}' for dof in SD_DOFS)], np.full(len(t.frames), np.nan))
                parts.append(pd.DataFrame(nothing).assign(**body, method=method, holds=k, motion=motion))
    return pd.concat(parts, ignore_index=True)


def _rows(errors: pd.DataFrame, group: list[str]) -> pd.DataFrame:
    out = []
    for key, part in errors.groupby(group, sort=False):
        for dof in DOF:
            values = part[dof].to_numpy()
            n = n_finite(values)
            band = coverage(values, part[f'psd_{dof}'], 0.95)[0] if dof in SD_DOFS else np.nan
            out.append(
                {
                    **dict(zip(group, key, strict=True)),
                    'dof': dof,
                    **error_stats(values),
                    'coverage_95': band,
                    'n_estimated': n,
                    'n_frames': len(part),
                    'no_estimate_share': 1 - n / len(part),
                    'n_bodies': part['body_id'].nunique(),
                }
            )
    return pd.DataFrame(out)


def stress_table(errors: pd.DataFrame, config: StressConfig, by_body: bool = False) -> pd.DataFrame:
    """One row per GROUP and DOF (by_body: and body), disturbances and levels in the order of the config."""
    table = _rows(errors, [*GROUP, 'body_id', 'family'] if by_body else GROUP)
    undisturbed = table[table['stress'] == '']
    parts = []
    for name, levels in config.levels.items():
        parts.append(undisturbed.assign(stress=name, level=float(levels[0])))
        parts.append(table[table['stress'] == name])
    return pd.concat(parts, ignore_index=True)


def markdown(table: pd.DataFrame, record: dict) -> str:
    """table.md: per disturbance, flexion and varus RMSE and the share of frames without an estimate."""
    config = record['config']
    lines = [
        f'# Stress test {config["name"]}',
        '',
        f'> **{"; ".join(record["labels"])}. Research prototype, not clinically valid.** {record["label"]}',
        '',
        f'config_hash `{record["config_hash"]}`; {config["split"]["n_folds"]} folds by body; the priors are trained on '
        'undisturbed data with the plain fit. Cells: median / p95 / RMSE of |error| in deg over the frames that have an '
        'estimate, then the share of frames without one. An RMSE far above the p95 means a few very wrong frames.',
        '',
        'Fits: ' + '; '.join(f'{name}: {FITS[name].label}' for name in config['stress']['fits']) + '.',
        '',
    ]
    for name, part in table.groupby('stress', sort=False):
        s = STRESSES[name]
        where = 'motions and calibration holds' if s.on_holds else 'motions only'
        levels = list(dict.fromkeys(part['level']))
        lines += [f'## {s.label} ({s.unit}; {where})', '']
        for dof in ('flexion_deg', 'varus_deg'):
            lines += [
                f'{dof}:',
                '',
                '| fit | method | K | ' + ' | '.join(f'{x:g}' for x in levels) + ' |',
                '|---|---|---|' + '---|' * len(levels),
            ]
            for (fit, method, k), rows in part[part['dof'] == dof].groupby(['fit', 'method', 'holds'], sort=False):
                at = rows.set_index('level')
                cells = [
                    '{median_abs:.2f} / {p95_abs:.2f} / {rmse_abs:.2f} ({no_estimate_share:.1%})'.format(**at.loc[x])
                    if x in at.index
                    else 'none'
                    for x in levels
                ]
                lines.append(f'| {fit} | {method} | {k} | ' + ' | '.join(cells) + ' |')
            lines.append('')
    return '\n'.join(lines) + '\n'
