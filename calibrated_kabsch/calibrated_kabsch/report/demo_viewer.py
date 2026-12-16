"""3D viewer for the surgical demo: <run>/viewer.html and <run>/web/ (page: templates/demo_viewer.html)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.rigid_transforms import apply_T
from calibrated_kabsch.evaluation.metrics import SOURCE_NAMES

TEMPLATE = Path(__file__).parent / 'templates' / 'demo_viewer.html'


def r(a, nd):
    """Round an array and turn it into nested lists, NaN -> None."""
    a = np.round(np.asarray(a, dtype=float), nd)
    return [None if not np.isfinite(v) else float(v) for v in a] if a.ndim == 1 else [r(x, nd) for x in a]


def pose12(T):
    return None if not np.all(np.isfinite(T)) else [round(float(v), 5) for v in T[:3, :].ravel()]


def viewer_data(
    sim, res_trk, est_trk, errs, marker_med, spans, real, label: str, femur_len: float, tibia_len: float
) -> dict:
    """Data for the page. The Simulation is passed in because report/ may not import sim/."""
    m = sim.motion
    T_W_C = sim.T_W_C
    ids = sorted(sim.true_W[0])
    true_pos = [[[round(float(c), 4) for c in sim.true_W[i][mid][0]] for mid in ids] for i in range(len(m.t))]
    normals = [[[round(float(c), 3) for c in sim.true_W[i][mid][1]] for mid in ids] for i in range(len(m.t))]
    tracked = []
    for i in range(len(m.t)):
        row = []
        for mid in ids:
            p = sim.tracked_C[i].get(mid)
            row.append(None if p is None else [round(float(c), 4) for c in apply_T(T_W_C, p)])
        tracked.append(row)
    est_F = [pose12(T_W_C @ rr.B['FEMUR']) if rr.status == 'OK' else None for rr in res_trk]
    est_T = [pose12(T_W_C @ rr.B['TIBIA']) if rr.status == 'OK' else None for rr in res_trk]
    summ = {
        src: {
            k: {'median': float(errs[src][k].abs().median()), 'p95': float(errs[src][k].abs().quantile(0.95))}
            for k in knee_angles.DOF
        }
        for src in SOURCE_NAMES
    }
    return {
        'label': label,
        'fps': 30,
        't': r(m.t, 3),
        'phases': [{'name': n, 'start': float(a), 'end': float(b)} for n, a, b in spans],
        'phase': [int(p) for p in m.phase],
        'cam': [round(float(v), 5) for v in T_W_C[:3, :].ravel()],
        'femur_len': femur_len,
        'tibia_len': tibia_len,
        'radius': {'FEMUR': 0.07, 'TIBIA': 0.055},
        'ids': ids,
        'seg': ['FEMUR' if i < 200 else 'TIBIA' for i in ids],
        'BF': [pose12(B) for B in sim.B_F_W],
        'BT': [pose12(B) for B in sim.B_T_W],
        'BF_est': est_F,
        'BT_est': est_T,
        'markers': true_pos,
        'normals': normals,
        'tracked': tracked,
        'truth': {k: r(m.dof[k], 3) for k in knee_angles.DOF},
        'est': {k: r(est_trk[k], 3) for k in knee_angles.DOF},
        'err': {src: {k: r(errs[src][k], 3) for k in knee_angles.DOF} for src in SOURCE_NAMES},
        'n_used': {
            'FEMUR': [int(v) for v in est_trk['n_markers_femur']],
            'TIBIA': [int(v) for v in est_trk['n_markers_tibia']],
        },
        'marker_err_mm': r(marker_med, 2),
        'summary': summ,
        'real': real,
    }


def load_real(run_folder) -> dict | None:
    """Summary of the real rigid-scene run (scripts/make_rigid_trial.py), if present."""
    p = Path(run_folder)
    if not (p / 'summary.csv').exists() or not (p / 'pair_distances.csv').exists():
        return None
    s = pd.read_csv(p / 'summary.csv', header=[0, 1], index_col=0)['total']
    est = pd.read_csv(p / 'estimates.csv')
    pairs = pd.read_csv(p / 'pair_distances.csv')
    return {
        'sigma_marker_mm': float(np.median(pairs['sd_mm']) / np.sqrt(2)),
        'frames': int(len(est)),
        'frames_ok': int((est['status'] == 'OK').sum()),
        'markers': int(len(set(pairs['id_a']) | set(pairs['id_b']))),
        'dof': {k: {'median': float(s.loc[k, 'median']), 'p95': float(s.loc[k, 'p95'])} for k in knee_angles.DOF},
    }


def write_viewer(data: dict, out) -> Path:
    """out/viewer.html (self-contained) and out/web/{index.html,data.json}."""
    out = Path(out)
    (out / 'web').mkdir(parents=True, exist_ok=True)
    template = TEMPLATE.read_text()
    payload = json.dumps(data, separators=(',', ':'))
    (out / 'viewer.html').write_text(template.replace('/*__INLINE_DATA__*/', f'window.KT_DATA={payload};'))
    (out / 'web' / 'index.html').write_text(template)
    (out / 'web' / 'data.json').write_text(payload)
    return out / 'viewer.html'
