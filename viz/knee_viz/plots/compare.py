"""Comparison figures of the dashboard (M14 step 5), drawn from saved results only.

Inputs are the files of the M12 runner (<experiment>/<hash>/summary.csv, errors.csv, run.json) and of
python -m calibrated_kabsch learning (held-out bone poses of every body, which carry all six DOFs). Every number
comes from the fold models on their own test bodies (4-fold split by body); nothing is fitted here.

Pooling over families: RMSE = sqrt(sum n * rmse^2 / sum n) and coverage = sum n * coverage / sum n, both exact.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from calibrated_kabsch.evaluation.policy import policy_of
from knee_viz.style import BLUE, LABELS, ORANGE, TEXT, TEXT_2, plt, style_axis
from knee_viz.viewers.learning import SEGMENTS, dof_errors, joint_centre_error, read_json

PRIOR = '#00a383'  # the learning viewer's colours: Kabsch orange, holds only blue, prior + holds green
METHOD_STYLE = {  # method: (label, colour, line style)
    'kabsch': ('plain Kabsch', ORANGE, '--'),
    'holds_only': ('holds only', BLUE, '-'),
    'row_A': ('prior + holds (row A)', PRIOR, '-'),
    'oracle_angle': ('angle-space floor (CALIB_ORACLE, a reference)', TEXT, ':'),
}
LEARNING_METHOD = {'kabsch': 'kabsch', 'holds_only': 'holds_only', 'prior_A': 'row_A'}  # learning file -> runner
SIX = ('flexion_deg', 'varus_deg', 'ie_deg', 'ml_mm', 'ap_mm', 'pd_mm')
JC = 'jc_mm'
BANDS = ('-5..15', '15..30', '30..45', '45..60', '60..75', '75..90', '90..105')
COVERAGE_TARGET = {68: (60.0, 76.0), 95: (90.0, 98.0)}  # percent of test frames (MASTER_PLAN 9)
OLD_VS_STRICT_MOTIONS = ('exam', 'random')  # unchanged between the layouts (M13b)
DIAGNOSTIC_NOTE = 'IE, translations and joint centre: diagnostic display, not a result'
FOOTER = 'SYNTHETIC · ASSUMED amplitudes · TRACKING-ONLY · fold models on their own test bodies (4-fold split by body)'


def run_record(folder: str | Path) -> dict:
    """run.json of a runner folder; the split must be by body so every number is on test bodies."""
    record = read_json(Path(folder) / 'run.json')
    split = record['config']['split']['type']
    if split != 'body_kfold':
        raise ValueError(f'{folder}: split {split!r}, the dashboard shows test bodies of a body_kfold split only')
    return record


def pooled(rows: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Pool summary.csv rows over everything not in by (families): exact RMSE and coverage, n-weighted."""
    r = rows.assign(
        sq=rows['n'] * rows['rmse_abs'] ** 2,
        c68=rows['n'] * rows.get('coverage_68', np.nan),
        c95=rows['n'] * rows.get('coverage_95', np.nan),
    )
    g = r.groupby(by, sort=True)[['n', 'sq', 'c68', 'c95']].sum(min_count=1).reset_index()
    return g.assign(rmse=np.sqrt(g['sq'] / g['n']), coverage_68=g['c68'] / g['n'], coverage_95=g['c95'] / g['n'])


def errors_rmse(errors: pd.DataFrame, by: list[str], dof: str = 'flexion_deg') -> pd.DataFrame:
    """RMSE of the per-frame errors (errors.csv) per group; NaN frames left out."""
    e = errors[errors[dof].notna()]
    g = e.groupby(by, sort=True)[dof].agg(n='size', sq=lambda v: float(np.sum(v**2))).reset_index()
    return g.assign(rmse=np.sqrt(g['sq'] / g['n']))


def six_dof_table(learning: str | Path) -> tuple[dict, pd.DataFrame]:
    """Index and RMSE per method, K and DOF (six DOFs and the joint centre distance) from the learning files.

    Every body's predictions come from the fold model that did not see it; all its motions are pooled.
    """
    folder = Path(learning) / 'predictions'
    index = read_json(folder / 'predictions.json')
    ks = [int(k) for k in index['holds']]
    names = {'kabsch': ('kabsch', 0)} | {
        f'{m}_{k}': (LEARNING_METHOD[m], k) for k in ks for m in ('holds_only', 'prior_A')
    }
    acc: dict[tuple[str, int, str], list[float]] = {}
    for body in index['bodies']:
        meta = read_json(folder / f'{body}.json')
        if meta['config_hash'] != index['config_hash'] or 'fold' not in meta:
            raise ValueError(f'{folder / body}.json: other config hash or no fold')
        pred = np.load(folder / f'{body}.npz')
        for motion in meta['motions']:
            true = {seg: pred[f'{motion}__true__{seg}'] for seg in SEGMENTS}
            for name, (method, k) in names.items():
                est = {seg: pred[f'{motion}__{name}__{seg}'] for seg in SEGMENTS}
                six = dof_errors(true, est, meta['side'])
                values = {
                    col: six[dof] for dof, col in zip(('flexion', 'varus', 'ie', 'ml', 'ap', 'pd'), SIX, strict=True)
                }
                values[JC] = np.linalg.norm(joint_centre_error(true['FEMUR'], est['FEMUR']), axis=1)
                for col, v in values.items():
                    v = v[np.isfinite(v)]
                    a = acc.setdefault((method, k, col), [0.0, 0])
                    a[0] += float(np.sum(v**2))
                    a[1] += len(v)
    table = pd.DataFrame(
        [(m, k, d, s, n) for (m, k, d), (s, n) in acc.items()], columns=['method', 'holds', 'dof', 'sq', 'n']
    )
    return index, table.assign(rmse=np.sqrt(table['sq'] / table['n']))


def _footer(fig, source: str) -> None:
    fig.text(0.01, 0.005, f'{FOOTER}. {source}', fontsize=6.5, color=TEXT_2, va='bottom', wrap=True)


def _header(fig, title: str, methods: list[str], extra: list | None = None) -> None:
    """Title, and the method legend on its own line below it."""
    fig.suptitle(title, x=0.01, y=0.99, ha='left', va='top', fontsize=11)
    handles = [
        plt.Line2D([], [], color=METHOD_STYLE[m][1], ls=METHOD_STYLE[m][2], lw=1.6, label=METHOD_STYLE[m][0])
        for m in methods
    ] + (extra or [])
    fig.legend(
        handles=handles, loc='upper left', bbox_to_anchor=(0.005, 0.93), ncol=len(handles), fontsize=7, frameon=False
    )


def empty_figure(title: str, why: str, source: str):
    """A panel whose inputs are not in this run: says so instead of failing the page."""
    fig = plt.figure(figsize=(12, 1.4))
    fig.suptitle(title, x=0.01, y=0.95, ha='left', va='top', fontsize=11)
    fig.text(0.01, 0.45, f'Not shown: {why}.', fontsize=9, color=TEXT_2)
    _footer(fig, source)
    return fig


def _k_line(ax, ks, ys, method: str, marker: str = 'o', **kw) -> None:
    label, colour, ls = METHOD_STYLE[method]
    ax.plot(ks, ys, color=colour, ls=ls, lw=1.6, marker=marker, markersize=3.5, **kw)


def six_dof_figure(index: dict, table: pd.DataFrame, floor: pd.DataFrame | None, source: str):
    """Error vs K for the six DOFs and the joint centre distance, each panel with its council badge."""
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.6), constrained_layout=False)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.80, bottom=0.14, wspace=0.32, hspace=0.55)
    ks = sorted(table['holds'].unique())
    titles = dict(LABELS) | {JC: 'Knee joint centre distance'}
    for ax, dof in zip(axes.ravel()[:7], (*SIX, JC), strict=True):
        part = table[table['dof'] == dof]
        kab = part[part['method'] == 'kabsch']['rmse'].iloc[0]
        ax.plot([ks[0], ks[-1]], [kab, kab], color=ORANGE, ls='--', lw=1.4)
        for method in ('holds_only', 'row_A'):
            p = part[part['method'] == method].sort_values('holds')
            _k_line(ax, p['holds'], p['rmse'], method)
        if floor is not None and dof in set(floor['dof']):
            f = floor[floor['dof'] == dof]['rmse'].iloc[0]
            ax.plot([ks[0], ks[-1]], [f, f], color=TEXT, ls=':', lw=1.4)
        badge = 'WITHHOLD' if dof == JC else policy_of(dof.rsplit('_', 1)[0]).replace('_', ' ')
        unit = 'mm' if dof.endswith('_mm') else 'deg'
        ax.set_title(f'{titles[dof]}  [{badge}]', fontsize=8.5, color=TEXT, loc='left')
        style_axis(ax, f'RMSE ({unit})')
        ax.set_ylim(bottom=0)
        ax.set_xticks(ks)
        ax.set_xlabel('K extra holds', fontsize=7.5, color=TEXT_2)
    axes.flat[-1].axis('off')
    axes.flat[-1].text(
        0.0, 0.9,
        'Badges: council policy per DOF\n(REPORT, QUALIFY, CHANGE ONLY,\nWITHHOLD). Joint centre: femur frame\n'
        'origin placed by the estimated femur\nminus the true one.',
        fontsize=7.5, color=TEXT_2, va='top', transform=axes.flat[-1].transAxes,
    )  # fmt: skip
    _header(
        fig,
        f'Error vs K holds, all six DOFs and the joint centre: {index["dataset"]}. {DIAGNOSTIC_NOTE}',
        ['kabsch', 'holds_only', 'row_A', 'oracle_angle'],
    )
    _footer(fig, source)
    return fig


def band_figure(summary: pd.DataFrame, dataset: str, source: str):
    """Flexion and varus RMSE per knee-angle band for Kabsch, holds only K = 1, row A K = 0 and 1, the floor."""
    rows = summary[(summary['dataset'] == dataset) & (summary['kind'] == 'band') & (summary['band'] != 'all')]
    p = pooled(rows, ['method', 'holds', 'dof', 'band'])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.0))
    fig.subplots_adjust(left=0.06, right=0.99, top=0.76, bottom=0.2, wspace=0.18)
    x = np.arange(len(BANDS))
    curves = [
        ('kabsch', 0, 's'),
        ('holds_only', 1, 'o'),
        ('row_A', 0, '^'),
        ('row_A', 1, 'o'),
        ('oracle_angle', 0, 'D'),
    ]
    for ax, dof in zip(axes, ('flexion_deg', 'varus_deg'), strict=True):
        for method, k, marker in curves:
            c = p[(p['method'] == method) & (p['holds'] == k) & (p['dof'] == dof)].set_index('band').reindex(BANDS)
            if c['n'].notna().any():
                _k_line(ax, x, c['rmse'], method, marker=marker, alpha=0.55 if (method, k) == ('row_A', 0) else 1.0)
        ax.set_xticks(x, [f'{b} deg' for b in BANDS], fontsize=7)
        ax.set_title(f'{LABELS[dof]}  [{policy_of(dof.rsplit("_", 1)[0])}]', fontsize=8.5, color=TEXT, loc='left')
        style_axis(ax, 'RMSE (deg)')
        ax.set_ylim(bottom=0)
        ax.set_xlabel('true knee flexion band', fontsize=7.5, color=TEXT_2)
    markers = [
        plt.Line2D([], [], color=TEXT_2, marker=m, ls='', label=t)
        for m, t in (('s', 'K = 0'), ('^', 'row A K = 0 (faint)'), ('o', 'K = 1'), ('D', 'floor'))
    ]
    _header(fig, f'Error by knee-angle band: {dataset}', ['kabsch', 'holds_only', 'row_A', 'oracle_angle'], markers)
    _footer(fig, source)
    return fig


def coverage_figure(summary: pd.DataFrame, source: str):
    """Coverage of the 68 and 95 % predictive bands per K (row A and holds only), target ranges shaded."""
    rows = summary[(summary['kind'] == 'coverage') & (summary['sd_kind'] == 'predictive')]
    p = pooled(rows, ['dataset', 'method', 'holds', 'dof'])
    datasets = sorted(p['dataset'].unique())
    fig, axes = plt.subplots(len(datasets), 2, figsize=(12, 3.0 * len(datasets)), squeeze=False)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.86, bottom=0.12, wspace=0.18, hspace=0.5)
    for i, dataset in enumerate(datasets):
        for ax, dof in zip(axes[i], ('flexion_deg', 'varus_deg'), strict=True):
            for level, (lo, hi) in COVERAGE_TARGET.items():
                ax.axhspan(lo, hi, color='#bdbdbd', alpha=0.25, lw=0)
                ax.axhline(level, color=TEXT_2, lw=0.8, ls=':')
            for method in ('holds_only', 'row_A'):
                c = p[(p['dataset'] == dataset) & (p['method'] == method) & (p['dof'] == dof)].sort_values('holds')
                for level, marker in ((68, 'o'), (95, 's')):
                    _k_line(ax, c['holds'], 100 * c[f'coverage_{level}'], method, marker=marker)
            ax.set_title(f'{dataset}, {LABELS[dof]}', fontsize=8.5, color=TEXT, loc='left')
            style_axis(ax, 'test frames inside (%)')
            ax.set_ylim(40, 101)
            ax.set_xlabel('K extra holds', fontsize=7.5, color=TEXT_2)
    _header(
        fig, 'Coverage of the 68 % (circles) and 95 % (squares) bands per K; targets shaded', ['holds_only', 'row_A']
    )
    _footer(fig, source + ' Bands not calibrated per family.')
    return fig


def old_vs_strict_figure(errors: pd.DataFrame, source: str):
    """Flexion RMSE vs K, old layout (faint, open markers) against strict placement (solid), exam and random only."""
    e = errors[errors['motion'].isin(OLD_VS_STRICT_MOTIONS) & (errors['method'] != 'oracle_angle')]
    r = errors_rmse(e, ['dataset', 'method', 'holds'])
    names = set(r['dataset'])
    pairs = sorted(
        (d.replace('_strict_', '_'), d) for d in names if '_strict_' in d and d.replace('_strict_', '_') in names
    )
    if not pairs:
        return empty_figure(
            'Old layout against strict placement', 'no dataset with its _strict twin in this run', source
        )
    fig, axes = plt.subplots(1, len(pairs), figsize=(12, 3.6), squeeze=False)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.74, bottom=0.2, wspace=0.2)
    for ax, pair in zip(axes[0], pairs, strict=True):
        for dataset, alpha, face in ((pair[0], 0.4, 'white'), (pair[1], 1.0, None)):
            d = r[r['dataset'] == dataset]
            ks = sorted(d['holds'].unique())
            kab = d[d['method'] == 'kabsch']['rmse'].iloc[0]
            ax.plot([ks[0], ks[-1]], [kab, kab], color=ORANGE, ls='--', alpha=alpha, lw=1.4)
            for method in ('holds_only', 'row_A'):
                c = d[d['method'] == method].sort_values('holds')
                colour = METHOD_STYLE[method][1]
                ax.plot(
                    c['holds'],
                    c['rmse'],
                    color=colour,
                    alpha=alpha,
                    lw=1.6,
                    marker='o',
                    markersize=3.5,
                    markerfacecolor=face or colour,
                )
        ax.set_title(f'{pair[0]} against {pair[1]}', fontsize=8.5, color=TEXT, loc='left')
        style_axis(ax, 'flexion RMSE (deg)')
        ax.set_ylim(bottom=0)
        ax.set_xlabel('K extra holds', fontsize=7.5, color=TEXT_2)
    _header(
        fig,
        'Old layout (faint, open markers) against strict placement (solid), exam and random motions',
        ['kabsch', 'holds_only', 'row_A'],
    )
    _footer(fig, source)
    return fig


def sta_off_figure(summary: pd.DataFrame, source: str):
    """Flexion RMSE vs K with every skin artefact on against all off (SKEL skinning left), every test motion."""
    rows = summary[(summary['kind'] == 'band') & (summary['band'] == 'all') & (summary['dof'] == 'flexion_deg')]
    p = pooled(rows, ['dataset', 'method', 'holds'])
    datasets = sorted(p['dataset'].unique())
    fig, axes = plt.subplots(1, len(datasets), figsize=(12, 3.6), sharey=True, squeeze=False)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.74, bottom=0.2, wspace=0.12)
    for ax, dataset in zip(axes[0], datasets, strict=True):
        d = p[p['dataset'] == dataset]
        ks = sorted(d['holds'].unique())
        for method in ('kabsch', 'oracle_angle'):
            v = d[d['method'] == method]['rmse']
            if len(v):
                ax.plot(
                    [ks[0], ks[-1]], [v.iloc[0]] * 2, color=METHOD_STYLE[method][1], ls=METHOD_STYLE[method][2], lw=1.4
                )
        for method in ('holds_only', 'row_A'):
            c = d[d['method'] == method].sort_values('holds')
            _k_line(ax, c['holds'], c['rmse'], method)
        what = 'every skin artefact off (SKEL skinning only)' if 'sta_off' in dataset else 'all skin artefacts on'
        ax.set_title(f'{dataset}: {what}', fontsize=8.5, color=TEXT, loc='left')
        style_axis(ax, 'flexion RMSE (deg)')
        ax.set_ylim(bottom=0)
        ax.set_xlabel('K extra holds', fontsize=7.5, color=TEXT_2)
    _header(
        fig,
        'STA-off control: the error left with no skin artefact is SKEL skinning, shared by all bodies',
        ['kabsch', 'holds_only', 'row_A', 'oracle_angle'],
    )
    _footer(fig, source)
    return fig


def describe(folder: str | Path) -> str:
    """Source line for a caption: experiment name and config hash."""
    record = json.loads((Path(folder) / 'run.json').read_text())
    return f'Source: {record["config"]["name"]} ({record["config_hash"][:12]}).'
