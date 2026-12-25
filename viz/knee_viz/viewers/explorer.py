"""The explorer: one offline page to look at every value of every test body, and at the results over all of them.

Reads saved files only: the viewer files of python -m calibrated_kabsch viewer-files (predictions/ and mesh/, one config
hash) and the experiment runner's folders (results.py). Nothing is fitted here. Every body is shown with the fold model
that did not see it.

What is computed for the page: the poses in the SKEL world (T_world_cam), and all six DOF errors and the knee joint centre
error from the saved poses. Flexion and varus errors are checked against the saved ones. The knee joint centre is the
origin of the femur frame (the SKEL knee joint at pose 0, carried by the femur); its error is where the estimated femur
puts it minus where the true femur does, in the true femur's axes (X right, Y anterior, Z proximal), mm.

Each body is one compressed block (payload.Pack), opened when it is selected. Names in the pack, per motion '<m>/':
truth (6, P) true DOF values; error (R, 9, P) six DOFs and three joint centre components per run R; sd (R, 2, P)
predictive sd of flexion and varus; flag (R, P); status (P,) index into statuses; rms (2, P) fit residual mm; tissue (2, P)
thinnest tissue over femur and tibia mm, negative where bone is outside the skin, NaN if not saved; true_R (2, 9, P),
true_t (2, 3, P), R (R, 2, 9, P), t (R, 2, 3, P) bone poses; markers (N, 3, P); skin (V, 3, P). Per body: skin_faces
(3, F), femur (3, V), femur_faces, tibia, tibia_faces.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from calibrated_kabsch.core import knee_angles
from calibrated_kabsch.core.rigid_transforms import inv_T
from calibrated_kabsch.core.segments import SEGMENTS
from calibrated_kabsch.evaluation.policy import WITHHOLD, policy_of
from knee_viz import results
from knee_viz.viewers import page
from knee_viz.viewers.payload import Pack, read_json

TEMPLATE = 'explorer.html'
TITLE = 'Knee tattoos: what does the skin tell us about the bone?'
LABELS = ('SYNTHETIC', 'ASSUMED amplitudes', 'TRACKING-ONLY', 'Research prototype, not clinically valid')
# The methods shown, the main one last; its uncertainty band is drawn. color: a colour of static/explorer/explorer.css
METHODS = [
    {'id': 'kabsch', 'name': 'Kabsch', 'color': '--kabsch', 'about': 'rigid fit to the tattoos, no correction'},
    {'id': 'holds_only', 'name': 'Holds only', 'color': '--holds', 'about': 'lines between the calibration holds'},
    {
        'id': 'row_A',
        'name': 'Prior + holds',
        'color': '--prior',
        'about': 'prior from other bodies, updated by the holds',
    },
]
SAVED_AS = {'kabsch': 'kabsch', 'holds_only': 'holds_only', 'row_A': 'prior_A'}  # method id -> name in the viewer files
DOFS = [
    {'id': 'flexion_deg', 'name': 'Flexion', 'unit': '°'},
    {'id': 'varus_deg', 'name': 'Varus', 'unit': '°'},
    {'id': 'ie_deg', 'name': 'Internal rotation', 'unit': '°'},
    {'id': 'ml_mm', 'name': 'Lateral shift', 'unit': 'mm'},
    {'id': 'ap_mm', 'name': 'Anterior drawer', 'unit': 'mm'},
    {'id': 'pd_mm', 'name': 'Distraction', 'unit': 'mm'},
    {'id': 'jc_mm', 'name': 'Joint centre distance', 'unit': 'mm'},
]
SAVED_CHECK_DEG = 1e-6
# steps of the packed numbers: angles and mm 0.001, skin and tattoos 0.1 mm, bone poses 0.02 mm and 3e-5 (0.002 deg)
STEP_VALUE, STEP_SKIN_M, STEP_BONE_M, STEP_ROTATION = 1e-3, 1e-4, 2e-5, 3.1e-5


@dataclass
class ExplorerInputs:
    """Saved results the page is built from. A folder that is None leaves its tab empty, and the tab says so."""

    files: Path  # viewer files of one dataset: predictions/ and mesh/
    e0: Path | None = None  # runner folder with the dataset: floor, knee-angle bands, before/after tables
    coverage: Path | None = None
    stress: Path | None = None
    sta_off: Path | None = None
    story: Path | None = None  # docs/plan/STORY.md
    note: str = ''
    title: str = TITLE
    labels: tuple[str, ...] = field(default=LABELS)


def dof_errors(true: dict, est: dict, side: str) -> np.ndarray:
    """(6, P) estimated minus true value of each DOF (deg, mm) from (P, 4, 4) bone poses; NaN stays NaN."""
    e = knee_angles.decompose(inv_T(est['FEMUR']) @ est['TIBIA'], side)
    t = knee_angles.decompose(inv_T(true['FEMUR']) @ true['TIBIA'], side)
    return np.stack([e[dof] - t[dof] for dof in knee_angles.DOF])


def joint_centre_error(true_femur: np.ndarray, est_femur: np.ndarray) -> np.ndarray:
    """(3, P) mm: the knee joint centre placed by the estimated femur minus by the true one, in the true femur's axes."""
    return (inv_T(true_femur) @ est_femur)[:, :3, 3].T * 1000.0


def runs_of(record: dict, ks: list[int]) -> list[tuple[str, int]]:
    """(method id, K) of every estimate the page shows for a body: Kabsch, then the others per K."""
    with_holds = [m['id'] for m in METHODS if m['id'] != 'kabsch']
    runs = [(m, k) for k in ks for m in with_holds if saved_name(m, k) in record['methods']]
    return [('kabsch', 0), *runs]


def saved_name(method: str, k: int) -> str:
    return SAVED_AS[method] if method == 'kabsch' else f'{SAVED_AS[method]}_{k}'


def motion_errors(pred: dict, motion: str, name: str, true: dict, side: str) -> np.ndarray:
    """(9, P) the six DOF errors and the joint centre error of one estimate, checked against the saved errors."""
    est = {seg: pred[f'{motion}__{name}__{seg}'] for seg in SEGMENTS}
    six = dof_errors(true, est, side)
    for row, saved in ((0, 'flexion_err_deg'), (1, 'varus_err_deg')):
        if not np.allclose(six[row], pred[f'{motion}__{name}__{saved}'], rtol=0, atol=SAVED_CHECK_DEG, equal_nan=True):
            raise ValueError(f'{motion} {name}: the recomputed {saved} differs from the saved one')
    return np.concatenate([six, joint_centre_error(true['FEMUR'], est['FEMUR'])])


def add_poses(pack: Pack, prefix: str, poses: np.ndarray) -> None:
    """(..., P, 4, 4) transforms as <prefix>R (..., 9, P) and <prefix>t (..., 3, P)."""
    rotation = poses[..., :3, :3].reshape(*poses.shape[:-2], 9)
    pack.add(f'{prefix}R', np.moveaxis(rotation, -2, -1), STEP_ROTATION)
    pack.add(f'{prefix}t', np.moveaxis(poses[..., :3, 3], -2, -1), STEP_BONE_M)


def tissue_of(mesh: dict) -> np.ndarray:
    """(2, P) mm: the thinnest tissue over the femur and the tibia; NaN for mesh files saved without it."""
    return mesh.get('tissue_mm', np.full((2, len(mesh['frames'])), np.nan))


def add_motion(pack: Pack, motion: str, pred: dict, mesh: dict, record: dict, runs: list, statuses: list[str]):
    """One motion of a body into its pack; returns the (R, 9, P) errors."""
    key = f'{motion}__'
    if not np.array_equal(pred[key + 'frames'], mesh['frames']):
        raise ValueError(f'{record["body_id"]} {motion}: the predictions and the mesh have different frames')
    T_wc = np.asarray(record['T_world_cam'], dtype=float).reshape(4, 4)
    if not np.allclose(T_wc, mesh['T_world_cam']):
        raise ValueError(f'{record["body_id"]}: the predictions and the mesh have different cameras')
    names = [saved_name(*run) for run in runs]
    true = {seg: pred[f'{key}true__{seg}'] for seg in SEGMENTS}
    errors = np.stack([motion_errors(pred, motion, name, true, record['side']) for name in names])
    values = knee_angles.decompose(inv_T(true['FEMUR']) @ true['TIBIA'], record['side'])
    missing = np.full(len(pred[key + 'frames']), np.nan)
    sd = [[pred.get(f'{key}{n}__{dof}_sd_deg', missing) for dof in ('flexion', 'varus')] for n in names]
    m = f'{motion}/'
    pack.add(m + 'truth', np.stack([values[dof] for dof in knee_angles.DOF]), STEP_VALUE)
    pack.add(m + 'error', errors, STEP_VALUE)
    pack.add(m + 'sd', np.array(sd), STEP_VALUE)
    pack.add_ints(m + 'flag', np.stack([pred[f'{key}{n}__flags'] for n in names]))
    pack.add_ints(m + 'status', np.array([statuses.index(s) for s in pred[key + 'status']]))
    pack.add(m + 'rms', np.stack([pred[f'{key}rms_mm__{seg}'] for seg in SEGMENTS]), STEP_VALUE)
    pack.add(m + 'tissue', tissue_of(mesh), STEP_VALUE)
    add_poses(pack, m + 'true_', T_wc @ np.stack([true[seg] for seg in SEGMENTS]))
    add_poses(pack, m, T_wc @ np.stack([[pred[f'{key}{n}__{seg}'] for seg in SEGMENTS] for n in names]))
    markers = np.einsum('ij,pnj->nip', T_wc[:3, :3], pred[key + 'markers']) + T_wc[:3, 3][None, :, None]
    pack.add(m + 'markers', markers, STEP_SKIN_M)
    pack.add(m + 'skin', np.moveaxis(mesh['skin_verts'], 0, -1), STEP_SKIN_M)
    return errors


def body_payload(folder: Path, body: str, index: dict, rank: dict) -> tuple[dict, list[dict], list[dict]]:
    """(page data of one body, its rows of the error table, its rows of the tissue table)."""
    record = read_json(folder / 'predictions' / f'{body}.json')
    pred = dict(np.load(folder / 'predictions' / f'{body}.npz'))
    if f'{record["motions"][0]}__status' not in pred:
        raise ValueError(f'{folder}: older viewer files; run python -m calibrated_kabsch viewer-files again')
    runs = runs_of(record, index['holds'])
    statuses = sorted({str(s) for m in record['motions'] for s in pred[f'{m}__status']} | {'OK'})
    pack, errors, tissue, frames = Pack(), [], [], {}
    for motion in record['motions']:
        path = folder / 'mesh' / f'{body}__{motion}.npz'
        mesh_record = read_json(path.with_suffix('.json'))
        for name, found in (('predictions', record['config_hash']), ('mesh', mesh_record['config_hash'])):
            if found != index['config_hash']:
                raise ValueError(f'{body}: {name} config hash {found[:12]}, the index has {index["config_hash"][:12]}')
        mesh = dict(np.load(path))
        errors.append(add_motion(pack, motion, pred, mesh, record, runs, statuses))
        tissue += tissue_rows(body, motion, tissue_of(mesh))
        frames[motion] = len(mesh['frames'])
    for part in ('femur', 'tibia'):
        pack.add(part, mesh[f'{part}_verts'].T, STEP_BONE_M)
        pack.add_ints(f'{part}_faces', mesh[f'{part}_faces'].T)
    pack.add_ints('skin_faces', mesh['skin_faces'].T)
    data = {
        **{key: record[key] for key in ('family', 'mix', 'fold', 'side')},
        'rank': int(rank['rank']),
        'frames': frames,
        'runs': runs,
        'statuses': statuses,
        'segments': record['marker_segments'],
        'holds': [[h['nominal_deg'], round(h['true_flexion_deg'], 2)] for h in record['holds']],
        'pack': pack.encoded(),
    }
    return data, error_rows(body, runs, np.concatenate(errors, axis=-1)), tissue


def tissue_rows(body: str, motion: str, tissue_mm: np.ndarray) -> list[dict]:
    """Thinnest tissue over each bone in one motion, and the frames where the bone is outside the skin."""
    return [
        {
            'body': body,
            'motion': motion,
            'bone': seg,
            'thinnest_mm': mm.min(),
            'frames_outside': np.sum(mm < 0),
            'n': len(mm),
        }
        for seg, mm in zip(SEGMENTS, tissue_mm, strict=True)
        if np.isfinite(mm).all()
    ]


def error_rows(body: str, runs: list, errors: np.ndarray) -> list[dict]:
    """Per run and DOF: the squared error sum and the number of frames of one body, all motions."""
    rows = []
    for (method, k), e in zip(runs, errors, strict=True):
        seven = [*e[:6], np.linalg.norm(e[6:], axis=0)]
        for dof, values in zip(DOFS, seven, strict=True):
            v = values[np.isfinite(values)]
            source = {'body': body, 'method': method, 'holds': k, 'dof': dof['id']}
            rows.append({**source, 'sq': float(np.sum(v**2)), 'n': len(v)})
    return rows


def vs_k_table(rows: list[dict]) -> pd.DataFrame:
    """RMSE per method, K and DOF: body 'all' (every frame of every body pooled), then each body."""
    each = pd.DataFrame(rows)
    pooled = each.groupby(['method', 'holds', 'dof'], sort=False)[['sq', 'n']].sum().reset_index().assign(body='all')
    table = pd.concat([pooled, each], ignore_index=True)
    return table.assign(rmse=np.sqrt(table['sq'] / table['n']))[['body', 'method', 'holds', 'dof', 'rmse', 'n']]


def table_payload(table: pd.DataFrame, source: str) -> dict:
    """{'source', 'columns', 'rows'}: numbers to 5 digits, NaN as null."""

    def plain(value):
        if isinstance(value, (float, np.floating)):
            return None if not np.isfinite(value) else float(f'{value:.5g}')
        return value.item() if isinstance(value, np.generic) else value

    rows = [[plain(v) for v in row] for row in table.itertuples(index=False)]
    return {'source': source, 'columns': list(table.columns), 'rows': rows}


def result_tables(inputs: ExplorerInputs, dataset: str, vs_k: pd.DataFrame, tissue: pd.DataFrame) -> dict:
    """Tab id -> table, or None where this run has no such result. Every run must include the dataset of the page."""
    for folder in (inputs.e0, inputs.coverage, inputs.stress, inputs.sta_off):
        if folder is not None:
            results.check_dataset(folder, dataset)
    out = dict.fromkeys(('floor', 'bands', 'coverage', 'stress', 'sta_off', 'tissue', *results.TWINS))
    line = f'viewer files {inputs.files.name}, every body and motion'
    out['vs_k'] = table_payload(vs_k, line)
    if len(tissue):
        out['tissue'] = table_payload(tissue, line)
    if inputs.e0 is not None:
        line = results.source_line(inputs.e0)
        out['floor'] = table_payload(results.floor_table(inputs.e0, dataset), line)
        out['bands'] = table_payload(results.band_table(inputs.e0, dataset), line)
        for which in results.TWINS:
            twins = results.twins_table(inputs.e0, which)
            out[which] = table_payload(twins, line) if len(twins) else None
    for name, folder, read in (
        ('coverage', inputs.coverage, results.coverage_table),
        ('stress', inputs.stress, results.stress_table),
        ('sta_off', inputs.sta_off, results.sta_off_table),
    ):
        if folder is not None:
            out[name] = table_payload(read(folder), results.source_line(folder))
    return out


def explorer_payload(inputs: ExplorerInputs) -> dict:
    """The data of the page (module docstring)."""
    index = read_json(inputs.files / 'predictions' / 'predictions.json')
    ranking = pd.read_csv(inputs.files / 'predictions' / 'ranking.csv').set_index('body_id')
    bodies, rows, tissue = {}, [], []
    for body in index['bodies']:
        bodies[body], errors, thinnest = body_payload(inputs.files, body, index, ranking.loc[body])
        rows += errors
        tissue += thinnest
    policy = {d['id']: WITHHOLD if d['id'] == 'jc_mm' else policy_of(d['id']) for d in DOFS}
    return {
        'title': inputs.title,
        'labels': list(inputs.labels),
        'note': inputs.note,
        'dataset': index['dataset'],
        'config_hash': index['config_hash'],
        'label': index['label'],
        'ks': index['holds'],
        'rank_holds': index['rank_holds'],
        'median': index['median']['body_id'],
        'worst': index['worst']['body_id'],
        'methods': METHODS,
        'dofs': [{**d, 'policy': policy[d['id']]} for d in DOFS],
        'bodies': bodies,
        'results': result_tables(inputs, index['dataset'], vs_k_table(rows), pd.DataFrame(tissue)),
        'story': None if inputs.story is None else results.story_points(inputs.story),
    }


def write_explorer(inputs: ExplorerInputs, out: str | Path) -> Path:
    """One self-contained HTML file that works offline."""
    return page.write_page(out, TEMPLATE, explorer_payload(inputs))
