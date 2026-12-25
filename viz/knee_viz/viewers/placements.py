"""The tattoos of the explorer page: where they sit (placements), and what the page needs to fit them itself.

A placement is a dataset with the same bodies, motions and skin, and the tattoos somewhere else; its viewer files hold its
own estimates and priors. The page shows the saved estimates for the dataset it is built from while every tattoo is on.
For another placement, or with tattoos switched off, static/explorer/fit.js fits the tattoos in the page: the one place
where a figure computes an estimate. The saved RMSE of every body goes along (rmse), so the page can check its fit.

Tattoos are packed in the true frame of their own bone, as the way they moved from their calibration position P0. These are
small numbers, so 16 bits resolve 0.002 mm. In these frames a perfect fit is the identity, and only the true knee pose is
needed to turn two bone fits into knee values.

Names in the pack of a body: 'tattoos/<placement>/<motion>' (N, 3, P), NaN where missing or never seen in the reference hold,
for every motion and for the holds shard; 'holds/truth' (6, H) the true DOF values at the frames of the holds shard.
"""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.correction.calibration import JACOBIAN_STEP
from calibrated_kabsch.core.rigid_transforms import apply_T, inv_T
from calibrated_kabsch.core.segment_fit import MIN_MARKERS, MIN_SPREAD_M
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.data.dataset import HOLDS_MOTION
from knee_viz.viewers.estimates import error_rows, motion_errors, runs_of, saved_name
from knee_viz.viewers.payload import Pack, read_json, rounded

STEP_TATTOO_M, STEP_TRUTH = 2e-6, 1e-3
SAME_KNEE = 1e-6  # rad and m: true knee poses of two placements of one body
MAY_DIFFER = ('name', 'label', 'placement')  # in the dataset configs of two placements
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
        mine, main = ({**i['config'], 'holds': i['holds'], 'bodies': i['bodies']} for i in (p.index, index))
        differ = [key for key in sorted(set(mine) | set(main)) if mine.get(key) != main.get(key)]
        if set(differ) - set(MAY_DIFFER):
            raise ValueError(f'{p.files}: not the same bodies as {files}, {", ".join(differ)} differ')
    return out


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
    """The priors of every fold: '<fold>' -> '<K>' -> band, noise_var and start, the position of its numbers in data
    (float32, base64). There, femur then tibia: mean (6 p), cov (6 p, 6 p), noise (6, 6)."""
    record = read_json(folder / 'priors.json')
    arrays = np.load(folder / 'priors.npz')
    numbers, size = [], 0
    folds: dict[str, dict] = {}
    for fold, ks in record['folds'].items():
        folds[fold] = {}
        for k, rest in ks.items():
            parts = [arrays[f'{fold}__{k}__{name}'][s].ravel() for s in range(2) for name in ('mean', 'cov', 'noise')]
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


def add_tattoos(pack: Pack, p: Placement, body: str, index: dict, main_pred: dict) -> tuple[dict, list[dict]]:
    """The tattoos of one body in one placement into its pack; (its page data, its rows of the error table). main_pred: the
    body in the files the page is built from."""
    record = read_json(p.folder / f'{body}.json')
    pred = main_pred if p.index is index else dict(np.load(p.folder / f'{body}.npz'))
    if 'calibration__P0' not in pred:
        raise ValueError(f'{p.files}: older viewer files; run python -m calibrated_kabsch viewer-files again')
    segments, runs = record['marker_segments'], runs_of(record, index['holds'])
    calibration = zip(segments, pred['calibration__P0'], strict=True)
    P0 = np.array([apply_T(inv_T(pred[f'calibration__{seg}']), x) for seg, x in calibration])  # (N, 3) in the bone
    errors = []
    for motion in (*record['motions'], HOLDS_MOTION):
        if not np.allclose(true_knee(pred, motion), true_knee(main_pred, motion), rtol=0, atol=SAME_KNEE):
            raise ValueError(f'{p.files}: {body} moves differently in {motion}')
        at = in_bone_frames(pred[f'{motion}__markers'], true_poses(pred, motion), segments)
        pack.add(f'tattoos/{p.id}/{motion}', at - P0[:, :, None], STEP_TATTOO_M)
        if motion != HOLDS_MOTION:
            true = true_poses(pred, motion)
            errors.append(np.stack([motion_errors(pred, motion, saved_name(*r), true, record['side']) for r in runs]))
    every = np.concatenate(errors, axis=-1)
    rows = error_rows(body, runs, every)
    rmse = [np.sqrt(r['sq'] / r['n']) if r['n'] else np.nan for r in rows]
    return {
        'segments': segments,
        'P0_mm': rounded(1000 * P0, 4),
        'rmse': rounded(np.reshape(rmse, (len(runs), -1)), 4),
        'missing': rounded(np.isnan(every[:, 0]).mean(axis=-1), 4),
    }, rows


def add_holds(pack: Pack, pred: dict, record: dict) -> list[list[int]]:
    """The true knee at the holds into the pack; the positions of each hold's frames in the holds shard, in the order the
    holds are used."""
    values = knee_angles.decompose(true_knee(pred, HOLDS_MOTION), record['side'])
    pack.add('holds/truth', np.stack([values[dof] for dof in knee_angles.DOF]), STEP_TRUTH)
    at = {int(frame): i for i, frame in enumerate(pred[f'{HOLDS_MOTION}__frames'])}
    return [[at[f] for f in hold['frames']] for hold in record['holds']]
