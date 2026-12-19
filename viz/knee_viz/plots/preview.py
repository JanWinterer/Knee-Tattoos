"""Figures of the learning slice (M8b), drawn from the saved numbers of `python -m calibrated_kabsch preview`.

Reads preview.json and the CSVs of one test body folder (calibrated_kabsch/learning/preview.py) and writes
    correction.png      the learned correction per segment and twist component against first-pass flexion:
                        population prior mean with a 1 SD band between bodies, the prior fine-tuned on the
                        reference hold and K extra holds, the holds, and the body's true targets as dots
    flexion_error.png   flexion error over each motion: plain Kabsch, prior + K, holds only with K
K is the preview's curve_holds, the extra holds besides the reference hold that every method gets (M8c step 6;
3 unless fewer exist). Every figure carries the dataset's labels (synthetic, ASSUMED amplitudes) and
TRACKING-ONLY (oracle calibration, simulator holds).
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

from calibrated_kabsch.paths import PREVIEW_JSON
from knee_viz.style import AQUA, BLUE, ORANGE, TEXT, TEXT_2, TRUTH, plt, style_axis

CORRECTION_PNG, FLEXION_ERROR_PNG = 'correction.png', 'flexion_error.png'
SEGMENT_NAMES = {'FEMUR': 'Femur (thigh tattoos)', 'TIBIA': 'Tibia (shank tattoos)'}
COMPONENTS = {  # twist in the bone frame: X right, Y anterior, Z proximal; translation is the twist's rho
    'rx_rad': 'Rotation about X (deg)',
    'ry_rad': 'Rotation about Y (deg)',
    'rz_rad': 'Rotation about Z (deg)',
    'tx_m': 'Translation along X (mm)',
    'ty_m': 'Translation along Y (mm)',
    'tz_m': 'Translation along Z (mm)',
}
MOTION_NAMES = {'exam': 'Exam', 'screw_home': 'Screw home', 'random': 'Random'}
BASELINE = TRUTH  # neutral grey: the references (true targets, plain Kabsch), never a learned curve
NO_DATA = '#f2f2f2'  # shade OUT_OF_FLEX_BAND regions (MASTER_PLAN 4.7), one step off the surface
FLAG = 'OUT_OF_FLEX_BAND'
WRAP = 170  # characters per label line (fontsize 7 across 10 in)


def read_preview(folder: str | Path) -> tuple[dict, dict[str, pd.DataFrame]]:
    """(meta, tables) of one body folder written by python -m calibrated_kabsch preview."""
    folder = Path(folder)
    if not (folder / PREVIEW_JSON).exists():
        raise ValueError(f'{folder}: no {PREVIEW_JSON}; run python -m calibrated_kabsch preview first')
    meta = json.loads((folder / PREVIEW_JSON).read_text())
    if 'extra_hold_order_deg' not in meta:
        raise ValueError(
            f'{folder}: written before M8c step 6 (K counted the reference hold); run python -m calibrated_kabsch '
            'preview again'
        )
    return meta, {Path(name).stem: pd.read_csv(folder / name) for name in meta['files']}


def display(column: str, values) -> np.ndarray:
    """rad to deg and m to mm for the figure."""
    values = np.asarray(values, dtype=float)
    return np.degrees(values) if column.endswith('_rad') else values * 1000.0


def holds_text(k: int) -> str:
    """The holds of K extra holds: the reference hold always comes with them."""
    return 'reference hold' if k == 0 else f'reference + {k} holds'


def holds_note(meta: dict) -> str:
    """Which holds the K curves use (the reference hold and K extra holds), and the K asked for when the body
    has fewer extra holds."""
    k = meta['curve_holds']
    used = ', '.join(f'{h["flexion_deg"]:.0f}' for h in meta['holds'][: k + 1])
    note = f'K = {k}: the {holds_text(k)} at first-pass flexion {used} deg'
    if meta['holds_k'] != sorted(set(meta['holds_k_asked'])):
        extra = len(meta['holds']) - 1
        note += f'; K asked {meta["holds_k_asked"]}, the body has {extra} extra holds, so K = {meta["holds_k"]}'
    return note


def wrapped(lines: list[str]) -> list[str]:
    """The label lines, wrapped to the figure width."""
    return [part for line in lines for part in textwrap.wrap(line, WRAP)]


def header_inches(lines: list[str]) -> float:
    """Height above the plots: title, the (wrapped) label lines, the legend."""
    return 0.87 + 0.17 * len(lines)


def add_header(fig, axes, height: float, title: str, lines: list[str]) -> None:
    """Title, label lines (wrapped) and the legend of the first panel above the plots (as plots/artefacts.py)."""
    fig.tight_layout(rect=(0, 0, 1, 1.0 - header_inches(lines) / height))
    inch = 1.0 / height  # one inch as a fraction of the figure height
    fig.suptitle(title, x=0.01, y=1.0 - 0.1 * inch, ha='left', va='top', fontsize=11, color=TEXT)
    for i, line in enumerate(lines):
        fig.text(0.01, 1.0 - (0.38 + 0.17 * i) * inch, line, fontsize=7, color=TEXT_2, va='top')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc='upper left',
        bbox_to_anchor=(0.01, 1.0 - (0.42 + 0.17 * len(lines)) * inch),
        fontsize=8,
        frameon=False,
        ncol=len(handles),
        handlelength=1.6,
        columnspacing=1.4,
        borderaxespad=0.0,
    )


def band_of(meta: dict, method: str) -> list[list[float]]:
    """The method's flexion band intervals (deg) from preview.json; the training range for folders written
    before M8c step 5 (no bands)."""
    band = meta.get('bands', {}).get(method)
    return band['intervals_deg'] if band else [meta['fit']['flexion_range_deg']]


def outside(intervals: list[list[float]], low: float, high: float) -> list[tuple[float, float]]:
    """The parts of [low, high] outside the intervals."""
    spans, start = [], low
    for a, b in sorted(intervals):
        if a > start:
            spans.append((start, min(a, high)))
        start = max(start, b)
    if start < high:
        spans.append((start, high))
    return [(a, b) for a, b in spans if b > a]


def plot_correction(meta: dict, tables: dict[str, pd.DataFrame], path: str | Path) -> Path:
    """correction.png: one row per twist component, one column per segment."""
    k = meta['curve_holds']
    curves, targets, holds = tables['curves'], tables['targets'], tables['holds']
    shaded = f'prior_{k}'
    band = band_of(meta, shaded)
    band_text = ', '.join(f'{a:.0f} to {b:.0f}' for a, b in band)
    lines = wrapped(
        [
            meta['label'],
            f'Artefacts: {meta["family"]}. Correction = twist from the Kabsch bone pose to the true one; '
            f'{holds_note(meta)}. Shaded: {FLAG} for the prior + {holds_text(k)} (band {band_text} deg, '
            'the flexion it was fitted on): every curve holds its edge value there.',
        ]
    )
    height = 1.75 * len(COMPONENTS) + 0.5 + header_inches(lines)
    fig, axes = plt.subplots(len(COMPONENTS), len(SEGMENT_NAMES), figsize=(10, height), sharex=True, squeeze=False)
    for col, (segment, segment_name) in enumerate(SEGMENT_NAMES.items()):
        mine = curves[curves['segment'] == segment]
        mean, sd = mine[mine['curve'] == 'prior_mean'], mine[mine['curve'] == 'prior_sd']
        tuned = mine[mine['curve'] == f'prior_{k}_mean']
        dots = targets[targets['segment'] == segment]
        used = holds[(holds['segment'] == segment) & (holds['rank'] <= k)]
        for row, (column, name) in enumerate(COMPONENTS.items()):
            ax = axes[row, col]
            x, m, s = mean['flexion_deg'], display(column, mean[column]), display(column, sd[column])
            for start, stop in outside(band, x.min(), x.max()):
                ax.axvspan(start, stop, color=NO_DATA, linewidth=0, zorder=0)
            ax.axhline(0.0, color=TEXT_2, linewidth=1.0, linestyle=(0, (6, 4)), zorder=1, label='0: plain Kabsch')
            ax.plot(
                dots['flexion_deg'],
                display(column, dots[column]),
                'o',
                color=BASELINE,
                markersize=2.2,
                markeredgewidth=0,
                alpha=0.45,
                zorder=2,
                label='true targets of this body (its motions)',
            )
            ax.fill_between(x, m - s, m + s, color=BLUE, alpha=0.15, linewidth=0, zorder=3, label='prior ±1 SD')
            ax.plot(x, m, color=BLUE, linewidth=1.8, zorder=4, label='population prior mean')
            if k:
                ax.plot(
                    tuned['flexion_deg'],
                    display(column, tuned[column]),
                    color=ORANGE,
                    linewidth=1.8,
                    zorder=5,
                    label=f'prior + {k} holds',
                )
                ax.plot(
                    used['flexion_deg'],
                    display(column, used[column]),
                    'o',
                    color=ORANGE,
                    markersize=6,
                    markeredgecolor='white',
                    markeredgewidth=1.5,
                    zorder=6,
                    label=f'the {k} holds',
                )
            style_axis(ax, name)
            if row == 0:
                ax.set_title(segment_name, loc='left', fontsize=9, color=TEXT)
        axes[-1, col].set_xlabel('First-pass (plain Kabsch) knee flexion (deg)', color=TEXT_2, fontsize=8)
    title = (
        f'Learned correction of {meta["body_id"]} (test body), prior from {meta["fit"]["n_bodies"]} train bodies '
        f'of {meta["dataset"]}'
    )
    add_header(fig, axes, height, title, lines)
    path = Path(path)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def median_abs(summary: pd.DataFrame, motion: str, method: str) -> float:
    """Median absolute flexion error (deg) of one motion and method from summary.csv."""
    row = summary[(summary['motion'] == motion) & (summary['method'] == method) & (summary['dof'] == 'flexion_deg')]
    return float(row['median_abs'].iloc[0]) if len(row) else float('nan')


def flagged_spans(part: pd.DataFrame) -> list[tuple[float, float]]:
    """Time spans (s) of consecutive flagged frames of one method and motion (half a frame each side)."""
    if 'flags' not in part or part.empty:
        return []
    time = part['time_s'].to_numpy()
    flagged = part['flags'].fillna('').str.contains(FLAG).to_numpy()
    half = np.median(np.diff(time)) / 2 if len(time) > 1 else 0.05
    spans = []
    for index in np.flatnonzero(flagged):
        start, stop = time[index] - half, time[index] + half
        if spans and start <= spans[-1][1] + 1e-9:
            spans[-1] = (spans[-1][0], stop)
        else:
            spans.append((start, stop))
    return spans


def plot_flexion_error(meta: dict, tables: dict[str, pd.DataFrame], path: str | Path) -> Path:
    """flexion_error.png: one row per motion, estimated minus true flexion over time; shaded where the
    prior + K holds frames are flagged OUT_OF_FLEX_BAND."""
    k = meta['curve_holds']
    errors, summary = tables['errors'], tables['summary']
    methods = [
        ('kabsch', 'plain Kabsch', BASELINE),
        (f'prior_{k}', f'prior + {holds_text(k)}', ORANGE),
        (f'holds_only_{k}', f'holds only, {holds_text(k)}', AQUA),
    ]
    motions = list(dict.fromkeys(errors['motion']))
    shade = (
        f' Shaded: frames of the prior + {holds_text(k)} flagged {FLAG} (first-pass flexion outside its band, edge '
        'value held).'
    )
    lines = wrapped(
        [meta['label'], f'Artefacts: {meta["family"]}. {holds_note(meta)}; the estimator is unchanged.{shade}']
    )
    height = 2.2 * len(motions) + 0.5 + header_inches(lines)
    fig, axes = plt.subplots(len(motions), 1, figsize=(10, height), squeeze=False)
    for row, motion in enumerate(motions):
        ax = axes[row, 0]
        ax.axhline(0.0, color=TEXT_2, linewidth=1.0, linestyle=(0, (6, 4)), zorder=1)
        for start, stop in flagged_spans(errors[(errors['motion'] == motion) & (errors['method'] == f'prior_{k}')]):
            ax.axvspan(start, stop, color=NO_DATA, linewidth=0, zorder=0)
        numbers = []
        for method, name, colour in methods:
            part = errors[(errors['motion'] == motion) & (errors['method'] == method)]
            ax.plot(part['time_s'], part['flexion_deg'], color=colour, linewidth=1.5, label=name, zorder=2)
            numbers.append(f'{name} {median_abs(summary, motion, method):.2f}')
        if k and 'prior_0' in meta['methods']:
            numbers.append(f'(prior + reference hold {median_abs(summary, motion, "prior_0"):.2f})')
        ax.set_title(
            f'{MOTION_NAMES.get(motion, motion)}: median |error| (deg) {", ".join(numbers)}',
            loc='left',
            fontsize=8,
            color=TEXT,
        )
        style_axis(ax, 'Flexion error (deg)\nestimate - true')
    axes[-1, 0].set_xlabel('Time (s)', color=TEXT_2, fontsize=8)
    title = f'Flexion error of {meta["body_id"]} (test body) with the learned correction applied offline'
    add_header(fig, axes, height, title, lines)
    path = Path(path)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def write_preview_figures(folder: str | Path) -> list[Path]:
    """correction.png and flexion_error.png of one body folder, written into it."""
    meta, tables = read_preview(folder)
    folder = Path(folder)
    return [
        plot_correction(meta, tables, folder / CORRECTION_PNG),
        plot_flexion_error(meta, tables, folder / FLEXION_ERROR_PNG),
    ]
