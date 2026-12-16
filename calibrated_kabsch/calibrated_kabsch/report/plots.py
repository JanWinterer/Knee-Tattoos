"""Figures for any run: estimate vs truth per DOF, the error budget, and the real-camera noise floor."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.report.style import (
    BLUE,
    LABELS,
    ORANGE,
    SOURCES,
    TEXT,
    TEXT_2,
    TRUTH,
    UNITS,
    plt,
    style_axis,
)


def plot_dof(
    est_df: pd.DataFrame,
    true_df: pd.DataFrame,
    path: str | Path,
    label: str = '',
    x: np.ndarray | None = None,
    xlabel: str = 'frame',
) -> None:
    """Six stacked panels, estimate (blue) over truth (gray), saved as an image."""
    x = est_df['frame'].to_numpy() if x is None else x
    fig, axes = plt.subplots(6, 1, figsize=(9, 11), sharex=True)
    for ax, k in zip(axes, knee_angles.DOF, strict=True):
        ax.plot(x, true_df[k], color=TRUTH, linewidth=2.5, label='Truth')
        ax.plot(x, est_df[k], color=BLUE, linewidth=1.4, label='Estimate')
        ax.set_title(LABELS[k], loc='left', fontsize=9, color=TEXT)
        style_axis(ax, UNITS[k])
    axes[0].legend(loc='upper right', frameon=False, fontsize=8, ncol=2)
    axes[-1].set_xlabel(xlabel, color=TEXT_2, fontsize=8)
    fig.suptitle(f'Tibia relative to femur, estimate vs truth   {label}', x=0.01, ha='left', fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _shade(ax, spans, labels=False):
    for name, a, b in spans:
        if 'stress' in name or 'calibration' in name:
            ax.axvspan(a, b, color='#f1f1f1', zorder=0, linewidth=0)
        if labels:
            ax.text(
                (a + b) / 2,
                1.02,
                name.replace(' -> ', '→'),
                transform=ax.get_xaxis_transform(),
                ha='center',
                va='bottom',
                fontsize=7,
                color=TEXT_2,
            )


def plot_error_budget(
    x,
    xlabel: str,
    errs: dict,
    marker_med,
    marker_max,
    n_femur,
    n_tibia,
    path,
    title: str,
    label: str,
    context=None,
    spans=(),
    notes=(),
    n_max: int = 14,
    n_rejected_femur=None,
    n_rejected_tibia=None,
) -> None:
    """Error-budget figure. context = (title, y, ylabel) for the top strip, spans = [(name, x0, x1)].
    n_rejected_femur/tibia: tattoos the robust fit rejected per frame; drawn only when any is non-zero."""
    o = 1 if context else 0  # row offset: the context strip is optional
    fig = plt.figure(figsize=(13, 13 if context else 11.5))
    gs = fig.add_gridspec(
        4 + o, 3, height_ratios=[0.8, 1, 1, 1, 1.1][1 - o :], hspace=0.75, wspace=0.28, top=0.915 if context else 0.905
    )
    if context:
        ax = fig.add_subplot(gs[0, :])
        _shade(ax, spans, labels=True)
        ax.plot(x, context[1], color=TRUTH, linewidth=2.5)
        ax.set_title(context[0], loc='left', fontsize=9, color=TEXT, pad=16)
        style_axis(ax, context[2])

    ax = fig.add_subplot(gs[o, :2])
    _shade(ax, spans)
    ax.plot(x, marker_max, color=ORANGE, linewidth=0.8, alpha=0.5, label='worst marker')
    ax.plot(x, marker_med, color=ORANGE, linewidth=1.6, label='median marker')
    ax.set_ylim(0, max(2, np.nanpercentile(marker_max, 99) * 1.15))
    ax.set_title(
        'Step 1, tracking: 3D error of each tracked tattoo vs its true position', loc='left', fontsize=9, color=TEXT
    )
    ax.legend(frameon=False, fontsize=8, loc='upper right', ncol=2)
    style_axis(ax, 'mm')
    ax = fig.add_subplot(gs[o, 2])
    _shade(ax, spans)
    ax.plot(x, n_femur, color=TEXT, linewidth=1.4, label='thigh')
    ax.plot(x, n_tibia, color=TEXT_2, linewidth=1.4, linestyle='--', label='shank')
    ax.axhline(3, color=TEXT_2, linewidth=0.8, linestyle=':')
    if n_rejected_femur is not None and np.nansum(n_rejected_femur) + np.nansum(n_rejected_tibia) > 0:
        ax.plot(x, n_rejected_femur, color=ORANGE, linewidth=1.2, label='thigh rejected')
        ax.plot(x, n_rejected_tibia, color=ORANGE, linewidth=1.2, linestyle='--', label='shank rejected')
    ax.set_title('Tattoos used by the estimator', loc='left', fontsize=9, color=TEXT)
    ax.legend(frameon=False, fontsize=8, loc='upper right', ncol=2)
    ax.set_ylim(0, n_max)
    style_axis(ax, 'count')

    for k, key in enumerate(knee_angles.DOF):
        ax = fig.add_subplot(gs[o + 1 + k // 3, k % 3])
        _shade(ax, spans)
        ax.axhline(0, color='#bdbdbd', linewidth=0.8)
        for src, name, colour in SOURCES:
            ax.plot(x, errs[src][key], color=colour, linewidth=1.6 if src != 'total' else 1.1, label=name)
        ax.set_title(f'{LABELS[key]} error', loc='left', fontsize=9, color=TEXT)
        style_axis(ax, UNITS[key])
        if k == 0:
            ax.text(
                0,
                1.28,
                'Step 2, estimation: pose error per DOF (estimate minus truth), split by cause',
                transform=ax.transAxes,
                fontsize=9,
                color=TEXT,
            )
        if k == 2:
            ax.legend(frameon=False, fontsize=8, loc='lower right', bbox_to_anchor=(1.0, 1.12), ncol=3)
        if k >= 3:
            ax.set_xlabel(xlabel, color=TEXT_2, fontsize=8)

    for col, keys, unit in ((0, knee_angles.DOF[:3], 'deg'), (1, knee_angles.DOF[3:], 'mm')):
        ax = fig.add_subplot(gs[o + 3, col])
        xs = np.arange(3)
        for j, (src, name, colour) in enumerate(SOURCES):
            a = errs[src][list(keys)].abs()
            ax.bar(xs + (j - 1) * 0.26, a.median(), width=0.24, color=colour, label=name)
            ax.errorbar(
                xs + (j - 1) * 0.26,
                a.median(),
                yerr=[np.zeros(3), a.quantile(0.95) - a.median()],
                fmt='none',
                ecolor=colour,
                elinewidth=1,
                capsize=2,
            )
        ax.set_xticks(xs, [LABELS[k].split(' (')[0].replace(' rot.', '') for k in keys], fontsize=8)
        ax.set_title(f'Summary: median |error| (bar) and p95 (whisker), {unit}', loc='left', fontsize=9, color=TEXT)
        style_axis(ax, unit)
    ax = fig.add_subplot(gs[o + 3, 2])
    ax.axis('off')
    tot = errs['total'][list(knee_angles.DOF)].abs()
    lines = list(notes) + [
        '',
        f'Total, median: {tot.median()[:3].max():.1f} deg worst angle, {tot.median()[3:].max():.1f} mm worst shift.',
    ]
    ax.text(0, 1, '\n'.join(lines), va='top', fontsize=8.5, color=TEXT_2, linespacing=1.5)
    fig.suptitle(title, x=0.01, ha='left', fontsize=13, color=TEXT, y=0.992)
    fig.text(0.01, 0.968, label, fontsize=8, color=TEXT_2, va='top')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_rigid_noise(
    est: pd.DataFrame, table: pd.DataFrame, dev_mm: np.ndarray, sigma_marker_mm: float, path, subtitle: str
) -> None:
    """Real camera, rigid scene: marker noise histogram, markers used per group, 6 DOF (all tracking error).

    est: estimates (time_s, n_markers_*, status, DOF); table: summary of |DOF| (median per DOF);
    dev_mm: every pair distance minus its median (mm)."""
    ok = est['status'] == 'OK'
    fig = plt.figure(figsize=(11, 7.5))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1], hspace=0.6, wspace=0.35)
    ax = fig.add_subplot(gs[0, 0])
    ax.hist(np.clip(dev_mm, -10, 10), bins=np.arange(-10, 10.5, 0.5), color=BLUE, edgecolor='white', linewidth=0.8)
    ax.set_title('Marker tracking noise (clipped ±10 mm)', loc='left', fontsize=9, color=TEXT)
    ax.set_xlabel('pair distance minus its median (mm)', color=TEXT_2, fontsize=8)
    style_axis(ax, 'count')
    ax.text(
        0.02,
        0.97,
        f'~{sigma_marker_mm:.1f} mm\nper marker',
        transform=ax.transAxes,
        ha='left',
        va='top',
        fontsize=8,
        color=TEXT_2,
    )
    ax = fig.add_subplot(gs[0, 1:])
    t = est['time_s']
    ax.plot(t, est['n_markers_femur'], color=BLUE, linewidth=1.4, label='Group A ("femur")')
    ax.plot(t, est['n_markers_tibia'], color=ORANGE, linewidth=1.4, label='Group B ("tibia")')
    ax.axhline(3, color=TEXT_2, linewidth=0.8, linestyle=':')
    ax.text(t.iloc[-1], 3.15, 'minimum 3', ha='right', fontsize=7, color=TEXT_2)
    ax.set_title('Markers used per group (handheld camera)', loc='left', fontsize=9, color=TEXT)
    ax.legend(frameon=False, fontsize=8, loc='lower right', bbox_to_anchor=(1.0, 1.0), ncol=2)
    style_axis(ax, 'markers')
    for k, (key, colour) in enumerate(zip(knee_angles.DOF, [BLUE, BLUE, BLUE, ORANGE, ORANGE, ORANGE], strict=True)):
        ax = fig.add_subplot(gs[1 + k // 3, k % 3])
        ax.plot(t, est[key].where(ok), color=colour, linewidth=1.0)
        ax.axhline(0, color=TEXT_2, linewidth=0.8)
        ax.set_title(
            f'{LABELS[key]}  (median |err| {table.loc[key, "median"]:.1f} {UNITS[key]})',
            loc='left',
            fontsize=8.5,
            color=TEXT,
        )
        style_axis(ax, UNITS[key])
        if k // 3 == 1:
            ax.set_xlabel('time (s)', color=TEXT_2, fontsize=8)
    fig.suptitle(
        'REAL camera, rigid scene: pose error caused by tracking alone (truth = 0)',
        x=0.01,
        ha='left',
        fontsize=11,
        color=TEXT,
    )
    fig.text(0.01, 0.935, subtitle, fontsize=8, color=TEXT_2)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
