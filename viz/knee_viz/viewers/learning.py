"""The learning viewer (M8c step 7, user 2026-12-18): one page with the median and the worst test body of a dataset.

Reads only the files of python -m calibrated_kabsch learning (learning/predictions.py, sim/body_view.py):
<folder>/predictions/predictions.json, <body>.npz and .json, and <folder>/mesh/<body>__<motion>.npz and .json. The
config hash must be the same in all of them. Nothing is computed again apart from moving the poses into the SKEL
world (T_world_cam) and the error magnifier.

Shown: the leg skin with its artefacts (semi-transparent) and the observed tattoo markers; femur and tibia for
truth, plain Kabsch, holds only and prior plus holds (row A), each in its own colour; a K selector (extra holds
besides the reference hold), a time slider with play; flexion and varus error over time for the three methods, with
the frames near a hold used at this K marked. Error magnifier: each estimate's bone pose E = inv(B_true) @ B_est is
drawn as B_true @ se3_exp(m * se3_log(E)), m = 1 or 10, labelled on screen. The errors in the panels are never
magnified.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from calibrated_kabsch.core.correction.se3 import se3_exp, se3_log
from calibrated_kabsch.core.rigid_transforms import inv_T
from knee_viz.viewers import page
from knee_viz.viewers.payload import b64, flat12, rounded

TEMPLATE = 'learning.html'
VARIABLE = 'LEARN'
MAGNIFY = (1, 10)
HOLD_NEAR_DEG = 2.0  # frames whose true flexion is this close to a hold used are marked in the panels
METHODS = {
    'kabsch': 'plain Kabsch',
    'holds_only': 'holds only (straight lines between the holds)',
    'prior_A': 'prior plus holds (row A: residual prior, all families, tau tuned per K and DOF)',
}
BANNER = 'SYNTHETIC · ASSUMED amplitudes · TRACKING-ONLY (oracle calibration, simulator holds) · not for clinical use'
SEGMENTS = ('FEMUR', 'TIBIA')


def magnified(B_true: np.ndarray, B_est: np.ndarray, factor: float) -> np.ndarray:
    """(P, 4, 4) B_true @ se3_exp(factor * se3_log(inv(B_true) @ B_est)); NaN frames stay NaN."""
    if factor == 1:
        return B_est
    out = np.full_like(B_est, np.nan)
    ok = np.all(np.isfinite(B_est), axis=(1, 2)) & np.all(np.isfinite(B_true), axis=(1, 2))
    if ok.any():
        xi = se3_log(inv_T(B_true[ok]) @ B_est[ok])
        out[ok] = B_true[ok] @ se3_exp(factor * xi)
    return out


def read_json(path: Path) -> dict:
    if not path.exists():
        raise ValueError(f'{path}: missing; run python -m calibrated_kabsch learning first')
    return json.loads(path.read_text())


def body_payload(folder: Path, body: str, choice: dict, ks: list[int], config_hash: str) -> dict:
    """One body: mesh, markers, transforms per method and magnifier, errors, holds."""
    pred_json = read_json(folder / 'predictions' / f'{body}.json')
    meshes = sorted((folder / 'mesh').glob(f'{body}__*.npz'))
    if len(meshes) != 1:
        raise ValueError(f'{folder / "mesh"}: {len(meshes)} meshes of {body}, expected 1')
    mesh_json = read_json(meshes[0].with_suffix('.json'))
    for name, h in (('predictions', pred_json['config_hash']), ('mesh', mesh_json['config_hash'])):
        if h != config_hash:
            raise ValueError(f'{body}: {name} config hash {h[:12]}, the index has {config_hash[:12]}')
    motion = mesh_json['motion']
    pred = dict(np.load(folder / 'predictions' / f'{body}.npz'))
    mesh = dict(np.load(meshes[0]))
    key = f'{motion}__'
    frames = pred[key + 'frames']
    if not np.array_equal(frames, mesh['frames']):
        raise ValueError(f'{body} {motion}: the predictions and the mesh have different frames')
    T_wc = np.asarray(pred_json['T_world_cam'], dtype=float).reshape(4, 4)
    if not np.allclose(T_wc, mesh['T_world_cam']):
        raise ValueError(f'{body}: the predictions and the mesh have different cameras')
    true = {seg: T_wc @ pred[f'{key}true__{seg}'] for seg in SEGMENTS}
    names = ['kabsch', *(f'{m}_{k}' for k in ks for m in ('holds_only', 'prior_A'))]
    missing = [n for n in names if f'{key}{n}__FEMUR' not in pred]
    if missing:
        raise ValueError(f'{body}: no predictions for {missing}')
    poses, errors = {}, {}
    for n in names:
        poses[n] = {
            f'x{m}': {seg: flat12(magnified(true[seg], T_wc @ pred[f'{key}{n}__{seg}'], m)) for seg in SEGMENTS}
            for m in MAGNIFY
        }
        errors[n] = {
            'flexion': rounded(pred[f'{key}{n}__flexion_err_deg'], 3),
            'varus': rounded(pred[f'{key}{n}__varus_err_deg'], 3),
            'flagged': [int(f) for f in np.flatnonzero(pred[f'{key}{n}__flags'])],
        }
    markers = pred[key + 'markers']  # (P, N, 3) camera frame, NaN where missing
    world = np.einsum('ij,pnj->pni', T_wc[:3, :3], markers) + T_wc[:3, 3]
    holds = pred_json['holds']
    true_flex = pred[key + 'true_flexion_deg']
    near = {
        str(k): [
            int(p)
            for p in np.flatnonzero(
                np.min([np.abs(true_flex - h['true_flexion_deg']) for h in holds[: k + 1]], axis=0) <= HOLD_NEAR_DEG
            )
        ]
        for k in ks
    }
    return {
        'body_id': body,
        'which': choice,
        'family': pred_json['family'],
        'mix': pred_json['mix'],
        'fold': pred_json['fold'],
        'motion': motion,
        'side': pred_json['side'],
        'n': int(len(frames)),
        'true_flexion': rounded(true_flex, 2),
        'holds': holds,
        'near_holds': near,
        'tau_per_k': pred_json['tau_per_k'],
        'skin': {
            'nv': int(mesh['skin_verts'].shape[1]),
            'pos': b64(mesh['skin_verts'], np.float32),
            'faces': b64(mesh['skin_faces'], np.uint32),
        },
        'markers': {
            'n': int(world.shape[1]),
            'pos': b64(world, np.float32),
            'seg': pred_json['marker_segments'],
        },
        'bones': {
            seg: {
                'pos': b64(mesh[f'{seg.lower()}_verts'], np.float32),
                'faces': b64(mesh[f'{seg.lower()}_faces'], np.uint32),
            }
            for seg in SEGMENTS
        },
        'truth': {seg: flat12(true[seg]) for seg in SEGMENTS},
        'poses': poses,
        'errors': errors,
        'mesh_check_max_abs_m': mesh_json['check_max_abs_m'],
    }


def learning_payload(folder: str | Path) -> dict:
    """The page data of the learning files in folder (module docstring)."""
    folder = Path(folder)
    index = read_json(folder / 'predictions' / 'predictions.json')
    ks = [int(k) for k in index['holds']]
    bodies = {
        which: body_payload(folder, index[which]['body_id'], index[which], ks, index['config_hash'])
        for which in ('median', 'worst')
    }
    return {
        'banner': BANNER,
        'label': index['label'],
        'population_consistency': index.get('population_consistency'),  # None in files before M11
        'dataset': index['dataset'],
        'config_hash': index['config_hash'],
        'holds': ks,
        'rank_holds': index['rank_holds'],
        'ranking': index['ranking'],
        'methods': METHODS,
        'magnify': list(MAGNIFY),
        'hold_near_deg': HOLD_NEAR_DEG,
        'bodies': bodies,
    }


def write_learning_viewer(folder: str | Path, out: str | Path) -> Path:
    """One self-contained HTML page (works offline)."""
    return page.write_page(out, TEMPLATE, VARIABLE, learning_payload(folder))
