"""Figures for rendered trials: detection rates, and rendered frames with tattoos and bone axes drawn in."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from calibrated_kabsch.data.rendered import RENDER_DIR
from calibrated_kabsch.data.trial import Trial
from knee_viz.style import AQUA, GRID, ORANGE, TEXT, TEXT_2, TRUTH, plt, style_axis


def plot_detection(d: pd.DataFrame, path: Path, label: str) -> None:
    """Detection rate vs viewing angle and vs tattoo size, and 3D error vs viewing angle."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), gridspec_kw={'wspace': 0.3})
    for ax, col, step, xl in (
        (axes[0], 'view_deg', 10, 'viewing angle (deg, 0 = facing the camera)'),
        (axes[1], 'size_px', 4, 'tattoo width in the image (px)'),
    ):
        b = (d[col] // step) * step
        g = d.groupby(b)['valid'].agg(['mean', 'size'])
        ax.bar(g.index + step / 2, g['mean'] * 100, width=step * 0.85, color=ORANGE)
        for x, (m, n) in g.iterrows():
            ax.text(x + step / 2, m * 100 + 2, f'n={int(n)}', ha='center', fontsize=7, color=TEXT_2)
        ax.set_ylim(0, 112)
        ax.set_xlabel(xl, color=TEXT_2, fontsize=8)
        style_axis(ax, '% detected')
    axes[0].set_title('Detection rate by viewing angle', loc='left', fontsize=9, color=TEXT)
    axes[1].set_title('Detection rate by tattoo size', loc='left', fontsize=9, color=TEXT)
    ok = d['valid'] == 1
    axes[2].scatter(d.loc[ok, 'view_deg'], d.loc[ok, 'err_mm'], s=10, color=ORANGE, alpha=0.6, linewidths=0)
    axes[2].set_title('3D error of detected tattoos', loc='left', fontsize=9, color=TEXT)
    axes[2].set_xlabel('viewing angle (deg)', color=TEXT_2, fontsize=8)
    axes[2].set_ylim(0, max(2, np.nanpercentile(d['err_mm'], 99) * 1.15))
    style_axis(axes[2], 'mm')
    for ax in axes:
        ax.grid(axis='x', visible=False)
        ax.grid(axis='y', color=GRID)
    fig.suptitle(
        f'Tracker on the rendered take: {ok.sum()} of {len(d)} frame-tattoo slots detected',
        x=0.01,
        ha='left',
        fontsize=12,
        color=TEXT,
        y=1.1,
    )
    fig.text(0.01, 1.03, label, fontsize=8, color=TEXT_2, va='top')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_frames(
    folder: Path,
    d: pd.DataFrame,
    trial: Trial,
    B_est: dict,
    path: Path,
    label: str,
    n_show: int = 6,
    axis_m: float = 0.15,
) -> None:
    """Rendered colour frames: tracked tattoos (ring), missed ones (cross), bone axes true (gray) vs estimated."""
    truth = {'B_F': trial.truth.B_F, 'B_T': trial.truth.B_T, 'knee_deg': trial.truth.knee_deg}
    cam = pd.read_json(folder / RENDER_DIR / 'camera.json', typ='series')

    def proj(P):
        """Pinhole projection of camera-frame points to pixels."""
        return np.stack(
            [cam['fx'] * P[..., 0] / P[..., 2] + cam['cx'], cam['fy'] * P[..., 1] / P[..., 2] + cam['cy']], -1
        )

    show = np.linspace(0, len(truth['knee_deg']) - 1, n_show).round().astype(int)
    u0, u1 = d['u_px'].min() - 60, d['u_px'].max() + 60
    v0, v1 = d['v_px'].min() - 60, d['v_px'].max() + 60
    w = 13.0 / n_show
    fig, axes = plt.subplots(1, n_show, figsize=(13, w * (v1 - v0) / (u1 - u0) + 0.6), gridspec_kw={'wspace': 0.04})
    for ax, f in zip(axes.ravel(), show, strict=True):
        ax.imshow(plt.imread(folder / RENDER_DIR / 'color' / f'{f:06d}.png'))
        for seg, key, sign in (('FEMUR', 'B_F', 1), ('TIBIA', 'B_T', -1)):
            for B, colour, lw in ((truth[key][f], TRUTH, 5), (B_est[seg][f], AQUA, 1.8)):
                if np.all(np.isfinite(B)):
                    # bone origin and a point axis_m along its long axis (Z)
                    uv = proj(np.array([B[:3, 3], B[:3, 3] + sign * axis_m * B[:3, 2]]))
                    ax.plot(uv[:, 0], uv[:, 1], color=colour, linewidth=lw, solid_capstyle='round')
        g = d[d['frame'] == f]
        ok = g['valid'] == 1
        ax.scatter(g.loc[ok, 'u_px'], g.loc[ok, 'v_px'], s=150, facecolors='none', edgecolors=AQUA, linewidths=1.6)
        ax.scatter(g.loc[~ok, 'u_px'], g.loc[~ok, 'v_px'], s=70, marker='x', color=ORANGE, linewidths=2)
        ax.set_xlim(u0, u1)
        ax.set_ylim(v1, v0)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(
            f'knee {truth["knee_deg"][f]:.0f}°: {int(ok.sum())}/{len(g)} tracked', loc='left', fontsize=9, color=TEXT
        )
    handles = [
        plt.Line2D(
            [], [], marker='o', markerfacecolor='none', markeredgecolor=AQUA, linestyle='', label='tracked tattoo'
        ),
        plt.Line2D([], [], marker='x', color=ORANGE, linestyle='', label='missed tattoo'),
        plt.Line2D([], [], color=TRUTH, linewidth=5, label='true bone axis'),
        plt.Line2D([], [], color=AQUA, linewidth=1.8, label='estimated bone axis'),
    ]
    fig.legend(handles=handles, loc='upper left', ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.12, 0.08))
    fig.suptitle(
        'What the camera sees: rendered frames, tracker output, bone estimate',
        x=0.125,
        ha='left',
        fontsize=12,
        color=TEXT,
        y=1.06,
    )
    fig.text(0.125, 1.0, label, fontsize=8, color=TEXT_2, va='top')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def notes(segment_map: dict, calibrated_ids: set[int]) -> list:
    """Notes panel of the error-budget figure for a rendered trial. calibrated_ids: tattoos with a
    calibration position; the others were not detected in the calibration frame."""
    lost = [m for m in sorted(segment_map) if m not in calibrated_ids]
    return [
        'How to read this',
        '',
        'Estimation error: the estimator gets the',
        'true centres of the tattoos the tracker',
        'saw. What is left is SKEL skin sliding',
        'over its bones (skinning), NOT real',
        'soft-tissue artefact.',
        '',
        'Tracking error: the same estimator on the',
        "tracker's points (rendered colour + depth),",
        'compared with its result on true centres.',
        '',
        'Calibration: oracle bones at frame 0',
        '(knee straight). Tattoos not detected in',
        f'frame 0 are never used: {lost if lost else "none"}.',
        'SKEL knee = hinge: the other 5 DOF are 0.',
    ]
