"""Hand-made saved files for the explorer page: viewer files of two toy bodies and five runner folders. Every error is a
number written here, so a test knows what the page must show. Synthetic toy numbers only.

Body b0 has 6 tattoos, b1 has 8; motions exam (5 frames) and random (4 frames). K 0 to 2, but b1 has one extra hold, so
its K = 2 is missing. The last exam frame of b0 has no estimate.

Two placements. In the page's own one the tattoos move like the saved Kabsch bones, so a fit in the page must give the
saved Kabsch errors; the other saved errors are free numbers that no fit repeats, and the page must say so. Elsewhere the
tattoos are fixed to the true bones: every error is 0, saved and fitted.

With hip=True also what viewer-files --hip adds: the motion knee_hip (3 frames), the holds HIP_HOLDS and two more methods.

skin_pages gives the pages of two skin models. In the fitted one every tattoo is fixed to its bone: every error is 0.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.correction.se3 import se3_exp
from calibrated_kabsch.core.rigid_transforms import apply_T, inv_T
from calibrated_kabsch.data.dataset import HIP_HOLDS_MOTION, HIP_MOTION, HOLDS_MOTION
from calibrated_kabsch.experiments.stress import FITS, STRESSES
from knee_viz.results import BANDS
from knee_viz.viewers.explorer import DOFS, ExplorerInputs, SkinPage

DATASET, ELSEWHERE = 'toy_strict_c00', 'toy_elsewhere'
HASH = 'a' * 40
HIP_HASH = 'b' * 40
FRAMES = {'exam': 5, 'random': 4}
HIP_DEG = (0.0, 40.0, 80.0)  # true hip flexion in the motion knee_hip
ALL_FRAMES = FRAMES | {HIP_MOTION: len(HIP_DEG)}
BODIES = {'b0': (6, 2), 'b1': (8, 1)}  # tattoos, extra holds
HOLD_DEG = (0.0, 90.0, 30.0)  # true flexion of the holds, two frames each
FLEXION_ERROR = {'kabsch': 8.0, 'holds_only_0': 6.0, 'prior_A_0': 3.0, 'holds_only_1': 2.0, 'prior_A_1': 1.0}
FLEXION_ERROR |= {'holds_only_2': 0.75, 'prior_A_2': 0.5}  # deg, every frame
HIP_ERROR = {'holds_hip_0': 5.0, 'prior_hip_0': 4.0, 'holds_hip_1': 1.5, 'prior_hip_1': 0.25}
HIP_ERROR |= {'holds_hip_2': 0.7, 'prior_hip_2': 0.2}
HIP_HOLDS = ((0.0, 0.0), (90.0, 45.0), (0.0, 45.0))  # true knee and hip flexion; the first is the reference hold
REFERENCE = se3_exp(np.array([0.1, 0.3, 0, 0, 0.05, 0.9]))  # the femur at the reference hold
VARUS_DEG, VARUS_ERROR = 2.0, -0.25
FEMUR_SHIFT_M = 0.003  # every estimated femur, along its own x axis: 3 mm of joint centre error
SD_DEG = 0.4
T_WORLD_CAM = se3_exp(np.array([0.3, -0.2, 0.5, 0.1, 0.9, 1.5]))  # any camera pose
TETRA = np.array([[0, 0, 0], [0.02, 0, 0], [0, 0.02, 0], [0, 0, 0.02]])
TETRA_FACES = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
TISSUE_MM = np.array([[12.0], [4.5]])  # thinnest tissue over femur and tibia, one more mm per frame
STORY = '# Story\n\n## The limit\n\nThe **shared** slide.\n\n## Findings so far\n\n1. **One hold** helps.\n2. Two.\n\n## Next\n'


def flexion(motion: str) -> np.ndarray:
    return np.linspace(0, 80, ALL_FRAMES[motion])


def knees(flexion_deg: np.ndarray, varus_deg: float) -> np.ndarray:
    return np.stack([knee_angles.compose(flexion_deg=f, varus_deg=varus_deg, side='right') for f in flexion_deg])


def sites(n_tattoos: int) -> np.ndarray:
    """(N, 3) where each tattoo sits, in the frame of its bone."""
    return np.random.default_rng(n_tattoos).normal(0, 0.04, (n_tattoos, 3)) + [0.05, 0, 0.1]


def carried(bones: list[np.ndarray], local: np.ndarray) -> np.ndarray:
    """(P, N, 3) the tattoos when the first half moves with bones[0] and the rest with bones[1], (P, 4, 4) each."""
    half = len(local) // 2
    return np.stack(
        [np.concatenate([apply_T(F, local[:half]), apply_T(T, local[half:])]) for F, T in zip(*bones, strict=True)]
    )


def thighs(hip_deg) -> np.ndarray:
    """(P, 4, 4) the reference femur turned forward by hip_deg."""
    return np.stack([REFERENCE @ se3_exp(np.array([np.deg2rad(h), 0, 0, 0, 0, 0])) for h in hip_deg])


def shard_arrays(body: str, motion: str, knee_deg, hip_deg) -> dict:
    """A holds shard with two frames per hold, the tattoos fixed to the true bones."""
    femur = thighs(np.repeat(hip_deg, 2))
    tibia = femur @ knees(np.repeat(knee_deg, 2), VARUS_DEG)
    return {
        f'{motion}__frames': np.arange(len(femur)),
        f'{motion}__markers': carried([femur, tibia], sites(BODIES[body][0])),
        f'{motion}__true__FEMUR': femur,
        f'{motion}__true__TIBIA': tibia,
    }


def hold_arrays(body: str, hip: bool = False) -> dict:
    """The holds shards and the calibration."""
    used = BODIES[body][1] + 1
    out = shard_arrays(body, HOLDS_MOTION, HOLD_DEG[:used], np.zeros(used))
    first = {key: out[f'{HOLDS_MOTION}__{key}'][0] for key in ('markers', 'true__FEMUR', 'true__TIBIA')}
    out |= {'calibration__P0': first['markers']}
    out |= {f'calibration__{seg}': first[f'true__{seg}'] for seg in ('FEMUR', 'TIBIA')}
    return out | (shard_arrays(body, HIP_HOLDS_MOTION, *np.transpose(HIP_HOLDS[:used])) if hip else {})


def motion_arrays(body: str, motion: str, perfect: bool = False, hip: bool = False) -> dict:
    """The arrays of one motion as experiments/viewer_predictions.py names them. perfect: every error is 0."""
    n_tattoos, extra = BODIES[body]
    P, true_flexion = ALL_FRAMES[motion], flexion(motion)
    femur = np.stack([se3_exp(np.array([0.1 * p, 0.2, 0, 0, 0.05, 0.9])) for p in range(P)])
    femur = thighs(HIP_DEG) if motion == HIP_MOTION else femur
    status = np.array(['OK'] * P, dtype=object)
    if (body, motion) == ('b0', 'exam'):
        status[-1] = 'TOO_FEW'
    failed = status != 'OK'
    shift = np.eye(4)
    shift[0, 3] = 0.0 if perfect else FEMUR_SHIFT_M
    scale = 0.0 if perfect else 1.0
    kabsch = femur @ shift
    kabsch_tibia = kabsch @ knees(true_flexion + scale * FLEXION_ERROR['kabsch'], VARUS_DEG + scale * VARUS_ERROR)
    markers = carried([kabsch, kabsch_tibia], sites(n_tattoos))
    markers[1, -1] = np.nan
    markers[failed, :2] = np.nan
    out = {
        'frames': np.arange(P),
        'status': status.astype(str),
        'true__FEMUR': femur,
        'true__TIBIA': femur @ knees(true_flexion, VARUS_DEG),
        'markers': markers,
        'rms_mm__FEMUR': np.where(failed, np.nan, 1.25),
        'rms_mm__TIBIA': np.where(failed, np.nan, 1.5),
    }
    for name, error in (FLEXION_ERROR | (HIP_ERROR if hip else {})).items():
        if name[-1].isdigit() and int(name[-1]) > extra:
            continue
        error, varus_error = scale * error, scale * VARUS_ERROR
        est_femur = femur @ shift
        est_tibia = est_femur @ knees(true_flexion + error, VARUS_DEG + varus_error)
        est_femur[failed], est_tibia[failed] = np.nan, np.nan
        out |= {f'{name}__FEMUR': est_femur, f'{name}__TIBIA': est_tibia}
        out[f'{name}__flexion_err_deg'] = np.where(failed, np.nan, error)
        out[f'{name}__varus_err_deg'] = np.where(failed, np.nan, varus_error)
        out[f'{name}__flags'] = np.arange(P) == (2 if name.startswith('holds') else -1)
        if name != 'kabsch':
            out[f'{name}__flexion_sd_deg'] = np.full(P, SD_DEG)
            out[f'{name}__varus_sd_deg'] = np.full(P, SD_DEG)
    return {f'{motion}__{key}': value for key, value in out.items()}


def write_priors(predictions: Path, hip: bool) -> None:
    """One fold; a prior without a shape of its own (mean 0), so it adds nothing to the holds."""
    arrays, per_k = {}, {}
    band = [[0.0, 100.0]]
    kinds = [('', 42, band, ('row_A', 'holds_only'))]
    kinds += [('hip_', 84, {'knee': band, 'hip': band}, ('prior_hip', 'holds_hip'))] if hip else []
    for prefix, p, band, methods in kinds:
        for k in (0, 1, 2):
            at = f'{prefix}{k}'
            arrays |= {f'0__{at}__mean': np.zeros((2, p)), f'0__{at}__cov': np.stack([1e-9 * np.eye(p)] * 2)}
            arrays[f'0__{at}__noise'] = np.stack([1e-6 * np.eye(6)] * 2)
            noise = {dof: [SD_DEG**2] * 7 for dof in ('flexion_deg', 'varus_deg')}
            per_k[at] = {'band': band, 'noise_var': dict.fromkeys(methods, noise)}
    np.savez(predictions / 'priors.npz', **arrays)
    basis = {'kind': 'flexion_bspline', 'knots_deg': [0.0, 30.0, 60.0, 90.0, 120.0], 'degree': 3}
    edges = [-5.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0, 105.0]
    record = {'basis': basis, 'noise_edges_deg': edges, 'folds': {'0': per_k}}
    (predictions / 'priors.json').write_text(json.dumps(record))


def placement_rules(femur_mm: list[int]) -> dict:
    tibia = {'distance': [0.25, 0.5], 'distance_unit': 'tibia_length'}
    return {'femur': {'distance': femur_mm, 'distance_unit': 'mm'}, 'tibia': tibia}


def write_viewer_files(root: Path, dataset: str = DATASET, hip: bool = False, fitted: bool = False) -> Path:
    """The viewer files of one placement: DATASET or ELSEWHERE (tattoos fixed to the true bones, as with fitted)."""
    elsewhere = dataset == ELSEWHERE
    perfect = elsewhere or fitted
    predictions, mesh = root / 'predictions', root / 'mesh'
    predictions.mkdir(parents=True)
    mesh.mkdir()
    write_priors(predictions, hip)
    label = 'synthetic toy files' + (', stress test only' if elsewhere else '')
    index = {
        'dataset': dataset,
        'config': {
            'name': dataset,
            'label': label,
            'n_bodies': 2,
            'placement': placement_rules([200, 300] if elsewhere else [80, 150]),
        }
        | ({'fitted_skin': {'thigh_follow': 0.5}} if fitted else {}),
        'config_hash': HASH,
        'label': label,
        'holds': [0, 1, 2],
        'rank_holds': 1,
        'bodies': list(BODIES),
        'median': {'body_id': 'b0'},
        'worst': {'body_id': 'b1'},
    }
    if hip:
        config = {'name': f'{dataset}_hip', 'label': label, 'motions': [HIP_HOLDS_MOTION, HIP_MOTION]}
        index['hip'] = {'dataset': config['name'], 'config_hash': HIP_HASH, 'config': config}
    (predictions / 'predictions.json').write_text(json.dumps(index))
    pd.DataFrame({'body_id': list(BODIES), 'rank': [1, 2]}).to_csv(predictions / 'ranking.csv', index=False)
    for body, (n_tattoos, extra) in BODIES.items():
        motions = ALL_FRAMES if hip else FRAMES
        arrays = {key: a for motion in motions for key, a in motion_arrays(body, motion, perfect, hip).items()}
        np.savez(predictions / f'{body}.npz', **arrays, **hold_arrays(body, hip))
        record = {
            'body_id': body,
            'config_hash': HASH,
            'family': 'linear_rigid',
            'mix': 'linear_rigid',
            'fold': 0,
            'side': 'right',
            'motions': list(FRAMES),
            'methods': {n: {} for n in (*FLEXION_ERROR, *HIP_ERROR) if f'exam__{n}__flags' in arrays},
            'T_world_cam': T_WORLD_CAM.tolist(),
            'marker_segments': ['FEMUR'] * (n_tattoos // 2) + ['TIBIA'] * (n_tattoos // 2),
            'holds': [
                {'nominal_deg': d, 'true_flexion_deg': d, 'frames': [2 * i, 2 * i + 1]}
                for i, d in enumerate(HOLD_DEG[: extra + 1])
            ],
        }
        if hip:
            shard = [HOLDS_MOTION, *[HIP_HOLDS_MOTION] * extra]
            record |= {
                'extra_motions': [HIP_MOTION],
                'hip_holds': [
                    {'knee_deg': knee, 'hip_deg': angle, 'motion': shard[i], 'frames': [2 * i, 2 * i + 1]}
                    for i, (knee, angle) in enumerate(HIP_HOLDS[: extra + 1])
                ],
            }
        (predictions / f'{body}.json').write_text(json.dumps(record))
        for motion, P in motions.items():
            path = mesh / f'{body}__{motion}.npz'
            skin = np.random.default_rng(P).normal(0, 0.05, (P, 6, 3)) + [0, 0.9, 0]
            bones = {f'{b}_{k}': v for b in ('femur', 'tibia') for k, v in (('verts', TETRA), ('faces', TETRA_FACES))}
            faces = np.array([[0, 1, 2], [3, 4, 5]])
            skin = {'skin_verts': skin, 'skin_faces': faces, 'tissue_mm': TISSUE_MM + np.arange(P)}
            np.savez(path, frames=np.arange(P), T_world_cam=T_WORLD_CAM, **skin, **bones)
            path.with_suffix('.json').write_text(
                json.dumps({'config_hash': HIP_HASH if motion == HIP_MOTION else HASH})
            )
    return root


def runner_folder(root: Path, name: str, split: str = 'body_kfold', datasets: tuple = (DATASET,)) -> Path:
    folder = root / name / ('c' * 40)
    folder.mkdir(parents=True)
    config = {'name': name, 'split': {'type': split}, 'datasets': list(datasets)}
    record = {'config': config, 'config_hash': 'c' * 40}
    (folder / 'run.json').write_text(json.dumps(record))
    return folder


METHOD_KS = [('kabsch', 0), ('oracle_angle', 0), *((m, k) for m in ('holds_only', 'row_A') for k in (0, 1, 2))]


def write_errors(folder: Path, datasets: dict[str, float]) -> None:
    """errors.csv: every error of a dataset is its number, on three motions."""
    rows = [
        {'dataset': d, 'motion': motion, 'method': m, 'holds': k, 'flexion_deg': e, 'varus_deg': e, 'ie_deg': e}
        for d, error in datasets.items()
        for motion, e in (('exam', error), ('random', error), ('screw_home', 10 * error))
        for m, k in METHOD_KS
    ]
    pd.DataFrame(rows).to_csv(folder / 'errors.csv', index=False)


def write_summary(folder: Path, dataset: str) -> None:
    rows = []
    for family, n, rmse in (('fam_a', 10, 1.0), ('fam_b', 30, 3.0)):
        for m, k in METHOD_KS:
            for dof in ('flexion_deg', 'varus_deg'):
                base = {'dataset': dataset, 'family': family, 'method': m, 'holds': k, 'dof': dof, 'n': n}
                rows += [{**base, 'kind': 'band', 'band': b, 'rmse_abs': rmse} for b in ('all', *reversed(BANDS))]
                cover = {'sd_kind': 'predictive', 'coverage_68': 0.7, 'coverage_95': 0.9 if family == 'fam_a' else 0.98}
                rows.append({**base, 'kind': 'coverage', 'band': 'all', **cover})
    pd.DataFrame(rows).to_csv(folder / 'summary.csv', index=False)


def write_stress(folder: Path) -> None:
    rows = [
        {'stress': s, 'level': level, 'fit': fit, 'method': m, 'holds': k, 'dof': dof['id']}
        | {'median_abs': 1.0 + i, 'p95_abs': 3.0 + i, 'rmse_abs': 2.0 + i, 'coverage_95': 0.9}
        | {'n_estimated': 90, 'n_frames': 100, 'no_estimate_share': 0.1, 'n_bodies': 2}
        for s in STRESSES
        for i, level in enumerate((0.0, 1.0))
        for fit in FITS
        for m, k in METHOD_KS
        if m != 'oracle_angle'
        for dof in DOFS[:6]
    ]
    pd.DataFrame(rows).to_csv(folder / 'stress.csv', index=False)


def write_inputs(root: Path, hip: bool = False, fitted: bool = False) -> ExplorerInputs:
    """Everything the page can show; hip: also the methods that know the hip; fitted: the other skin model."""
    runs = root / 'experiments'
    e0, coverage, stress, sta_off = (runner_folder(runs, n) for n in ('e0', 'coverage', 'stress', 'sta_off'))
    write_summary(e0, DATASET)
    write_errors(e0, {'toy_c00': 4.0, DATASET: 5.0, 'toy_covered_c00': 6.0})
    write_summary(coverage, DATASET)
    write_stress(stress)
    write_errors(sta_off, {DATASET: 5.0, 'toy_strict_sta_off': 1.0})
    shift = runner_folder(runs, 'shift', 'placement_shift', (DATASET, ELSEWHERE))
    write_errors(shift, {ELSEWHERE: 7.0})
    story = root / 'STORY.md'
    story.write_text(STORY)
    files = write_viewer_files(root / 'files', hip=hip, fitted=fitted)
    placements = {'Medium': files, 'Elsewhere': write_viewer_files(root / 'elsewhere', ELSEWHERE, hip, fitted)}
    saved = {'e0': e0, 'coverage': coverage, 'stress': stress, 'sta_off': sta_off, 'shift': shift, 'story': story}
    return ExplorerInputs(files, placements=placements, note='Toy.', **saved)


def skin_pages(root: Path, hip: bool = False) -> list[SkinPage]:
    """The pages of two skin models, root/page.html and root/page_fitted.html, not written yet."""
    return [
        SkinPage(id, name, f'toy skin {id}', write_inputs(root / id, hip, id == 'fitted'), root / out)
        for id, name, out in (('original', 'Original', 'page.html'), ('fitted', 'Fitted', 'page_fitted.html'))
    ]


def true_knee(body: str, motion: str) -> np.ndarray:
    a = motion_arrays(body, motion)
    return inv_T(a[f'{motion}__true__FEMUR']) @ a[f'{motion}__true__TIBIA']
