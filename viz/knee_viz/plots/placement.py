"""Strict tattoo placement on the SKEL mesh (M13b step 2), drawn from saved layout files; nothing is computed here.

A layout file (layout/<body_id>.npz, calibrated_kabsch/sim/strict_layout.layout_record) holds the pose-0 skin
mesh, both cameras and per segment the candidate surface points, the admissible mask and the placed tattoos.

One PNG per segment, placement_<segment>.png: one panel per body, the skin as the segment's own camera sees it
(orthographic, looking along the camera axis; the camera is level, so the vertical axis is the height above the
knee centre at pose 0, mm). Admissible surface points in aqua, placed tattoos in orange with their index, the
distance band as dashed lines. Every panel of a figure has the same window height.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.collections import PolyCollection

from knee_viz.style import AQUA, ORANGE, TEXT, TEXT_2, plt

SEGMENTS = ('FEMUR', 'TIBIA')
CAMERA_NAMES = {'FEMUR': 'lateral camera', 'TIBIA': 'anteromedial camera'}
HALF_WIDTH_MM = 130.0  # half width of the drawn window around the band centre
MARGIN_MM = 60.0  # drawn above and below the band
LABEL = 'synthetic: SKEL body at pose 0; placement rules of council report 02, A2.7 (MASTER_PLAN 9)'


def figure_name(segment: str) -> str:
    return f'placement_{segment.lower()}.png'


def read_layout(path: str | Path) -> dict:
    """The arrays of one layout file; refused without the segment keys the figure needs."""
    with np.load(path, allow_pickle=False) as f:
        record = {key: f[key] for key in f.files}
    for segment in SEGMENTS:
        for key in ('candidates', 'admissible', 'placed', 'band_m', 'area_cm2', 'fit'):
            if f'{segment}_{key}' not in record:
                raise ValueError(f'{path}: no {segment}_{key}; write the layout again with the current generator')
    return record


def camera_view(record: dict, segment: str, points_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N, 2) view coordinates in mm (across, height above the knee centre) and (N,) depth in m of world points."""
    T = record[f'T_world_cam_{segment}']
    R, t = T[:3, :3], T[:3, 3]
    in_cam = (points_m - t) @ R  # R^T (p - t), OpenCV axes: x right, y down, z forward
    knee = (record['knee0'] - t) @ R
    across = (in_cam[:, 0] - knee[0]) * 1e3
    height = -(in_cam[:, 1] - knee[1]) * 1e3
    return np.column_stack([across, height]), in_cam[:, 2]


def mesh_polygons(record: dict, segment: str, window: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Faces of the skin that face the camera and fall in the window, far to near, with a Lambert shade."""
    verts, faces = record['skin_verts0'], record['skin_faces']
    xy, depth = camera_view(record, segment, verts)
    (x0, x1), (y0, y1) = window
    tri = xy[faces]  # (F, 3, 2)
    inside = (
        (tri[..., 0] > x0 - 20) & (tri[..., 0] < x1 + 20) & (tri[..., 1] > y0 - 20) & (tri[..., 1] < y1 + 20)
    ).any(1)
    # view-plane winding: positive area faces the camera (OpenCV y flipped to height, so counter-clockwise)
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    area = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    p = verts[faces]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    view = record[f'T_world_cam_{segment}'][:3, 2]
    shade = np.clip(-(n @ view), 0.0, 1.0)
    keep = inside & (np.abs(area) > 0) & (shade > 0)
    order = np.argsort(-depth[faces[keep]].mean(1))  # painter's algorithm: far faces first
    return tri[keep][order], shade[keep][order]


def draw_panel(ax, record: dict, segment: str, half_height_mm: float) -> None:
    band = record[f'{segment}_band_m'] * 1e3
    centre = band.mean()
    window = ((-HALF_WIDTH_MM, HALF_WIDTH_MM), (centre - half_height_mm, centre + half_height_mm))
    polygons, shade = mesh_polygons(record, segment, window)
    grey = 0.55 + 0.4 * shade
    ax.add_collection(
        PolyCollection(polygons, facecolors=np.column_stack([grey, grey, grey]), edgecolors='#9a9a9a', linewidths=0.25)
    )
    admissible = record[f'{segment}_candidates'][record[f'{segment}_admissible'].astype(bool)]
    xy, _ = camera_view(record, segment, admissible)
    ax.scatter(*xy.T, s=2.5, color=AQUA, lw=0, zorder=4, label='admissible')
    placed, _ = camera_view(record, segment, record[f'{segment}_placed'])
    ax.scatter(*placed.T, s=60, facecolor=ORANGE, edgecolor='white', lw=1.0, zorder=5, label='tattoo placed')
    for index, (x, y) in enumerate(placed):
        ax.annotate(str(index), (x, y), xytext=(5, 5), textcoords='offset points', fontsize=7, color=TEXT, zorder=6)
    for h in band:
        ax.axhline(h, color=TEXT_2, lw=0.8, ls=(0, (4, 3)), zorder=2)
    ax.set_xlim(*window[0])
    ax.set_ylim(*window[1])
    ax.set_aspect('equal')
    ax.set_xlabel('across the view (mm)', color=TEXT_2, fontsize=8)
    ax.set_ylabel('height above the knee centre (mm)', color=TEXT_2, fontsize=8)
    ax.tick_params(colors=TEXT_2, labelsize=7)
    area, fit = float(record[f'{segment}_area_cm2']), int(record[f'{segment}_fit'])
    ax.set_title(
        f'{record["body_id"]}: {area:.1f} cm2 admissible, {fit} fit at 15 mm, {len(placed)} placed',
        fontsize=9,
        color=TEXT,
    )


def draw(records: list[dict], segment: str):
    fig, axes = plt.subplots(1, len(records), figsize=(4.6 * len(records), 5.8), squeeze=False)
    half_height_mm = max(np.ptp(r[f'{segment}_band_m']) * 1e3 / 2 for r in records) + MARGIN_MM
    for ax, record in zip(axes[0], records, strict=True):
        draw_panel(ax, record, segment, half_height_mm)
    axes[0, 0].legend(loc='lower left', fontsize=7, frameon=True, markerscale=1.5)
    fig.suptitle(
        f'{segment.title()}: admissible region and placed tattoos, seen from the {CAMERA_NAMES[segment]}\n{LABEL}',
        fontsize=10,
        color=TEXT,
    )
    fig.tight_layout()
    return fig


def pick_bodies(records: list[dict], segment: str) -> list[dict]:
    """The bodies with the smallest, median and largest admissible area of the segment (or all, if 3 or fewer)."""
    if len(records) <= 3:
        return records
    order = sorted(records, key=lambda r: float(r[f'{segment}_area_cm2']))
    return [order[0], order[len(order) // 2], order[-1]]


def write_placement_figures(folder: str | Path, out: str | Path) -> list[Path]:
    """placement_<segment>.png in out from the layout files (*.npz) in folder: 3 bodies per segment."""
    files = sorted(Path(folder).glob('*.npz'))
    if not files:
        raise ValueError(f'{folder}: no layout files (*.npz)')
    records = [read_layout(path) for path in files]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for segment in SEGMENTS:
        fig = draw(pick_bodies(records, segment), segment)
        path = out / figure_name(segment)
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(path)
    return written
