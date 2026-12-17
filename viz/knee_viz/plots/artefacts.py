"""One PNG per artefact family, drawn from the saved figure data of `python -m calibrated_kabsch artefacts`.

Reads curves.csv and artefacts.json (calibrated_kabsch/sim/artefacts/curves.py) from a folder. Small
multiples: one row per segment (thigh, shank), one column per x quantity (flexion, hip flexion, time,
depth, hold), one colour per body. Every figure carries the synthetic and ASSUMED labels.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from knee_viz.style import AQUA, BLUE, ORANGE, TEXT, TEXT_2, plt, style_axis

CURVES_CSV, ARTEFACTS_JSON = 'curves.csv', 'artefacts.json'  # as in calibrated_kabsch.sim.artefacts.curves
BODY_COLOURS = (BLUE, ORANGE, AQUA)  # validated categorical slots 1 to 3; more bodies are not drawn
SEGMENT_NAMES = {'FEMUR': 'Thigh (femur)', 'TIBIA': 'Shank (tibia)'}
AXIS_NAMES = {
    'flexion_deg': 'Knee flexion (deg), hip still',
    'hip_flex_deg': 'Hip flexion (deg), knee straight',
    'time_s': 'Time (s)',
    'depth_m': 'Mean tattoo depth from the camera (m)',
    'hold_flexion_deg': 'Calibration hold, knee flexion (deg)',
    'patch_displacement_mm': 'Mean skin displacement\nof the tattoo patch (mm)',
    'missing_share': 'Share of tattoos missing',
    'ray_error_rms_mm': 'RMS error along the ray (mm)',
    'rotation_error_deg': 'Frame rotation error (deg)',
    'translation_error_mm': 'Frame origin error (mm)',
}
TITLES = {
    'linear_rigid': 'linear_rigid: rigid skin slide, linear in flexion and hip angles',
    'nonlinear_flexion': 'nonlinear_flexion: rigid skin slide, saturating in flexion',
    'hip_driven': 'hip_driven: rigid skin slide driven by the hip angles only',
    'hysteresis': 'hysteresis: skin lags behind flexion, so it depends on the direction and dies away when still',
    'nonuniform': 'nonuniform: smooth non-rigid skin deformation, growing with flexion',
    'press': 'press: a hand presses a dent into the skin while the knee is straight',
    'dropout': 'dropout: tattoos missing in bursts',
    'depth_noise_d456': 'depth_noise_d456: noise along the camera ray, growing with depth squared',
    'frame_error_d0': 'frame_error_d0: one fixed rotation error of each measured bone frame',
    'hold_touch_noise': 'hold_touch_noise: bone frames refitted from noisy divot touches at each hold',
}


def read_artefact_data(folder: str | Path) -> tuple[pd.DataFrame, dict]:
    """(curves, meta) from a folder written by python -m calibrated_kabsch artefacts."""
    folder = Path(folder)
    for name in (CURVES_CSV, ARTEFACTS_JSON):
        if not (folder / name).exists():
            raise ValueError(f'{folder}: no {name}; run python -m calibrated_kabsch artefacts <config> first')
    return pd.read_csv(folder / CURVES_CSV), json.loads((folder / ARTEFACTS_JSON).read_text())


def family_label(meta: dict, family: str) -> str:
    """The family's label (ASSUMED, plus the tissue link if on) and its settings, for the second header line."""
    info = meta['families'][family]
    settings = ', '.join(f'{key} {value}' for key, value in info['params'].items())
    return f'{family}: {info["label"]}. Settings: {settings}'


HEADER_IN = 1.05  # inches above the plots: title, the two label lines, the legend


def plot_family(curves: pd.DataFrame, meta: dict, family: str, path: str | Path) -> Path:
    """Write the PNG of one family and return its path."""
    data = curves[curves['family'] == family]
    panels = list(dict.fromkeys(data['panel']))  # in the order written
    segments = [s for s in SEGMENT_NAMES if s in set(data['segment'])]
    bodies = list(dict.fromkeys(data['body_id']))[: len(BODY_COLOURS)]
    width, height = max(10.0, 4.4 * len(panels) + 0.8), 2.6 * len(segments) + 0.5 + HEADER_IN
    fig, axes = plt.subplots(len(segments), len(panels), figsize=(width, height), squeeze=False)
    for row, segment in enumerate(segments):
        for col, panel in enumerate(panels):
            ax = axes[row, col]
            cell = data[(data['segment'] == segment) & (data['panel'] == panel)]
            for body, colour in zip(bodies, BODY_COLOURS, strict=False):
                points = cell[cell['body_id'] == body]
                if points.empty:
                    continue
                if points['style'].iloc[0] == 'points':
                    ax.plot(points['x'], points['y'], 'o', color=colour, markersize=5, alpha=0.8, label=body)
                else:
                    ax.plot(points['x'], points['y'], '-', color=colour, linewidth=1.5, label=body)
            y_name = AXIS_NAMES.get(cell['y_name'].iloc[0], cell['y_name'].iloc[0]) if not cell.empty else ''
            style_axis(ax, f'{SEGMENT_NAMES[segment]}\n{y_name}' if col == 0 else y_name)
            if row == len(segments) - 1 and not cell.empty:
                x_name = cell['x_name'].iloc[0]
                ax.set_xlabel(AXIS_NAMES.get(x_name, x_name), color=TEXT_2, fontsize=8)
    top = 1.0 - HEADER_IN / height
    fig.tight_layout(rect=(0, 0, 1, top))
    inch = 1.0 / height  # one inch as a fraction of the figure height
    fig.suptitle(TITLES.get(family, family), x=0.01, y=1.0 - 0.1 * inch, ha='left', va='top', fontsize=11, color=TEXT)
    fig.text(0.01, 1.0 - 0.38 * inch, meta['label'], fontsize=8, color=TEXT_2, va='top')
    fig.text(0.01, 1.0 - 0.56 * inch, family_label(meta, family), fontsize=7, color=TEXT_2, va='top', wrap=True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if len(handles) > 1:
        fig.legend(
            handles,
            labels,
            loc='upper left',
            bbox_to_anchor=(0.01, 1.0 - 0.74 * inch),
            fontsize=8,
            frameon=False,
            ncol=len(handles),
            title='Body:',
            alignment='left',
            title_fontsize=8,
            handlelength=1.6,
            columnspacing=1.4,
            borderaxespad=0.0,
        )
    path = Path(path)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def write_artefact_figures(folder: str | Path) -> list[Path]:
    """One <family>.png per family in the folder's figure data, written into the folder."""
    curves, meta = read_artefact_data(folder)
    return [plot_family(curves, meta, family, Path(folder) / f'{family}.png') for family in meta['families']]
