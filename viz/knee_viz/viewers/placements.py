"""The tattoos of the explorer page: where they sit (placements), and what the page needs to fit them itself.

A placement is a dataset with the same bodies, motions and skin, and the tattoos somewhere else; its viewer files hold its
own estimates and priors. The page shows the saved estimates for the dataset it is built from while every tattoo is on.
For another placement, or with tattoos switched off, static/explorer/fit.js fits the tattoos in the page: the one place
where a figure computes an estimate. The saved RMSE of every body goes along (rmse), so the page can check its fit.

Tattoos are packed in the true frame of their own bone, as the way they moved from their calibration position P0. These are
small numbers, so 16 bits resolve 0.002 mm. In these frames a perfect fit is the identity, and only the true knee pose is
needed to turn two bone fits into knee values.

Names in the pack of a body: 'tattoos/<placement>/<motion>' (N, 3, P), NaN where missing or never seen in the reference hold,
for every motion and holds shard; '<holds shard>/truth' (6, H) the true DOF values at its frames. In files with the hip
also 'thigh/<motion>' (9, P) for every motion and holds shard: the true femur's rotation since the reference hold.
"""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.correction.calibration import JACOBIAN_STEP
from calibrated_kabsch.core.correction.hip import FULL_DEG
from calibrated_kabsch.core.rigid_transforms import apply_T, inv_T
from calibrated_kabsch.core.segment_fit import MIN_MARKERS, MIN_SPREAD_M
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.data.dataset import HIP_HOLDS_MOTION, HOLDS_MOTION
from knee_viz.viewers.estimates import error_rows, motion_errors, rmse_of, runs_of, saved_name
from knee_viz.viewers.payload import Pack, read_json, rounded

STEP_TATTOO_M, STEP_TRUTH, STEP_ROTATION = 2e-6, 1e-3, 3.1e-5  # of the packed numbers; rotation 0.002 deg
SAME_KNEE = 1e-6  # rad and m: true knee poses of two placements of one body
MAY_DIFFER = ('name', 'label', 'placement', 'layout_from')  # in the dataset configs of two placements
STRESS_ONLY = 'stress test only'  # in the label of a dataset with tattoos where a surgeon could not put them


@dataclass(frozen=True)
class Placement:
    """One placement: its name on the page and its viewer files (predictions/, no meshes needed)."""

    name: str
    files: Path
    index: dict

    @property
    def id(self) -> str:
        return re.sub(r'\W+', '_', self.name.lower())

    @property
    def folder(self) -> Path:
        return self.files / 'predictions'


def load_placements(files: Path, index: dict, named: dict[str, Path]) -> list[Placement]:
    """The placements by name; files, index: the viewer files the page is built from, which must be one of them (they are
    the only one if none is named). Refuses files of other bodies, motions or skin."""
    out = [
        Placement(name, folder, index if folder == files else read_json(folder / 'predictions' / 'predictions.json'))
        for name, folder in (named or {'As recorded': files}).items()
    ]
    if files not in [p.files for p in out]:
        raise ValueError(f'placements {list(named)}: none of them is {files}, the files the page is built from')
    if 'config' not in index:
        raise ValueError(f'{files}: older viewer files; run python -m calibrated_kabsch viewer-files again')
    for p in out:
        mine, main = (about_bodies(i) for i in (p.index, index))
        differ = [key for key in sorted(set(mine) | set(main)) if mine.get(key) != main.get(key)]
        if set(differ) - set(MAY_DIFFER):
            raise ValueError(f'{p.files}: not the same bodies as {files}, {", ".join(differ)} differ')
    return out


def about_bodies(index: dict) -> dict:
    """What two placements must have in common, but for MAY_DIFFER; the second dataset's settings with 'hip ' in front."""
    second = {f'hip {key}': v for key, v in index.get('hip', {}).get('config', {}).items() if key not in MAY_DIFFER}
    return {**index['config'], **second, 'holds': index['holds'], 'bodies': index['bodies']}


def about(config: dict) -> str:
    """Where the tattoos sit, in words, from the placement rules of a dataset config."""
    rules = config.get('placement')
    if rules is None:
        return 'the layout of this dataset'
    text = []
    for name, segment, ends in (('thigh', 'femur', 'above the knee'), ('shin', 'tibia', 'below the knee')):
        near, far = rules[segment]['distance']
        if rules[segment]['distance_unit'] == 'mm':
            text.append(f'{name} {near:g} to {far:g} mm {ends}')
        else:
            text.append(f'{name} {100 * near:.0f} to {100 * far:.0f} % of the way from the knee to the ankle')
    return ', '.join(text)


def priors_payload(folder: Path) -> dict:
    """The priors of every fold: '<fold>' -> '<K>' (with the hip 'hip_<K>') -> band, noise_var and start, the position of
    its numbers in data (float32, base64). There, femur then tibia: mean (6 p), the lower triangle of cov (6 p, 6 p) row by
    row, noise (6, 6)."""
    record = read_json(folder / 'priors.json')
    arrays = np.load(folder / 'priors.npz')
    numbers, size = [], 0
    folds: dict[str, dict] = {}
    for fold, ks in record['folds'].items():
        folds[fold] = {}
        for k, rest in ks.items():
            mean, cov, noise = (arrays[f'{fold}__{k}__{name}'] for name in ('mean', 'cov', 'noise'))
            lower = np.tril_indices(cov.shape[-1])
            parts = [part for s in range(2) for part in (mean[s], cov[s][lower], noise[s].ravel())]
            folds[fold][k] = {**rest, 'start': size}
            numbers += parts
            size += sum(len(x) for x in parts)
    data = base64.b64encode(np.concatenate(numbers).astype('<f4').tobytes()).decode()
    return {'folds': folds, 'data': data}


def fit_settings(folder: Path) -> dict:
    """What the fit needs besides the priors, the same for every placement."""
    record = read_json(folder / 'priors.json')
    return {
        'knots_deg': record['basis']['knots_deg'],
        'degree': record['basis']['degree'],
        'noise_edges_deg': record['noise_edges_deg'],
        'min_markers': MIN_MARKERS,
        'min_spread_m': MIN_SPREAD_M,
        'step': JACOBIAN_STEP,
        'holds': HOLDS_MOTION,
        'hip_full_deg': FULL_DEG,
    }


def placement_payload(p: Placement, main: Path) -> dict:
    return {
        'id': p.id,
        'name': p.name,
        'about': about(p.index['config']),
        'dataset': p.index['dataset'],
        'saved': p.files == main,
        'stress_only': STRESS_ONLY in p.index['config']['label'],
        'priors': priors_payload(p.folder),
    }


def true_poses(pred: dict, motion: str) -> dict[str, np.ndarray]:
    return {seg: pred[f'{motion}__true__{seg}'] for seg in SEGMENTS}


def true_knee(pred: dict, motion: str) -> np.ndarray:
    true = true_poses(pred, motion)
    return inv_T(true['FEMUR']) @ true['TIBIA']


def in_bone_frames(points: np.ndarray, bones: dict[str, np.ndarray], segments: list[str]) -> np.ndarray:
    """(P, N, 3) points and segment -> (P, 4, 4) bone poses -> (N, 3, P) the points, each in the frame of its bone."""
    inverse = {seg: inv_T(T) for seg, T in bones.items()}
    T = np.stack([inverse[seg] for seg in segments], axis=1)  # (P, N, 4, 4)
    return np.moveaxis(np.einsum('pnij,pnj->pni', T[..., :3, :3], points) + T[..., :3, 3], 0, -1)


def holds_shards(record: dict) -> list[str]:
    """The holds shards of a body: with the hip there is a second one."""
    return [HOLDS_MOTION, HIP_HOLDS_MOTION] if 'hip_holds' in record else [HOLDS_MOTION]


def add_tattoos(
    pack: Pack, p: Placement, body: str, index: dict, main_pred: dict
) -> tuple[dict, dict[str, list[dict]]]:
    """The tattoos of one body in one placement into its pack; (its page data, its rows of the error tables: per motion, and
    'all' for the main motions together). main_pred: the body in the files the page is built from."""
    record = read_json(p.folder / f'{body}.json')
    pred = main_pred if p.index is index else dict(np.load(p.folder / f'{body}.npz'))
    if 'calibration__P0' not in pred:
        raise ValueError(f'{p.files}: older viewer files; run python -m calibrated_kabsch viewer-files again')
    segments, runs = record['marker_segments'], runs_of(record, index['holds'])
    calibration = zip(segments, pred['calibration__P0'], strict=True)
    P0 = np.array([apply_T(inv_T(pred[f'calibration__{seg}']), x) for seg, x in calibration])  # (N, 3) in the bone
    errors, extra = {}, record.get('extra_motions', [])
    for motion in (*record['motions'], *extra, *holds_shards(record)):
        if not np.allclose(true_knee(pred, motion), true_knee(main_pred, motion), rtol=0, atol=SAME_KNEE):
            raise ValueError(f'{p.files}: {body} moves differently in {motion}')
        at = in_bone_frames(pred[f'{motion}__markers'], true_poses(pred, motion), segments)
        pack.add(f'tattoos/{p.id}/{motion}', at - P0[:, :, None], STEP_TATTOO_M)
        if motion not in holds_shards(record):
            true = true_poses(pred, motion)
            errors[motion] = np.stack([motion_errors(pred, motion, saved_name(*r), true, record['side']) for r in runs])
    rows = {motion: error_rows(body, runs, e) for motion, e in errors.items()}

    def together(motions: list[str]) -> tuple[list[dict], dict]:
        every = np.concatenate([errors[m] for m in motions], axis=-1)
        pooled = error_rows(body, runs, every)
        missing = np.isnan(every[:, 0]).mean(axis=-1)
        return pooled, {'rmse': rounded(rmse_of(pooled, len(runs)), 4), 'missing': rounded(missing, 4)}

    rows['all'], main = together(record['motions'])
    data = {'segments': segments, 'P0_mm': rounded(1000 * P0, 4), **main}
    return data | ({'extra': together(extra)[1]} if extra else {}), rows


def add_holds(pack: Pack, pred: dict, record: dict) -> dict:
    """The true knee at the holds into the pack. Page data: per hold, in the order the holds are used, its shard and the
    positions of its frames there; 'hip_hold_frames' the same for the methods that know the hip."""
    at = {}
    for shard in holds_shards(record):
        values = knee_angles.decompose(true_knee(pred, shard), record['side'])
        pack.add(f'{shard}/truth', np.stack([values[dof] for dof in knee_angles.DOF]), STEP_TRUTH)
        at[shard] = {int(frame): i for i, frame in enumerate(pred[f'{shard}__frames'])}
    out = {'hold_frames': [[HOLDS_MOTION, [at[HOLDS_MOTION][f] for f in h['frames']]] for h in record['holds']]}
    if 'hip_holds' not in record:
        return out
    reference = pred['calibration__FEMUR'][:3, :3]
    for motion in (*record['motions'], *record['extra_motions'], *at):
        turned = reference.T @ pred[f'{motion}__true__FEMUR'][:, :3, :3]
        pack.add(f'thigh/{motion}', turned.reshape(-1, 9).T, STEP_ROTATION)
    holds = record['hip_holds']
    return out | {
        'hip_hold_frames': [[h['motion'], [at[h['motion']][f] for f in h['frames']]] for h in holds],
        'hip_holds': [[round(h['knee_deg']), round(h['hip_deg'])] for h in holds],
    }
