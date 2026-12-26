"""The explorer: one offline page to look at every value of every test body, and at the results over all of them.

Reads saved files only: the viewer files of python -m calibrated_kabsch viewer-files (predictions/ and mesh/, one config
hash) and the experiment runner's folders (results.py). Nothing is fitted here; the page itself fits when a tattoo is
switched off or another placement is chosen (placements.py). Every body is shown with the fold model that did not see it.

What is computed for the page: the poses in the SKEL world (T_world_cam), and all six DOF errors and the knee joint centre
error from the saved poses (estimates.py).

Each body is one compressed block (payload.Pack), opened when it is selected. Names in the pack, per motion '<m>/':
truth (6, P) true DOF values; error (R, 9, P) six DOFs and three joint centre components per run R; sd (R, 2, P)
predictive sd of flexion and varus; flag (R, P); status (P,) index into statuses; rms (2, P) fit residual mm; tissue (2, P)
thinnest tissue over femur and tibia mm, negative where bone is outside the skin, NaN if not saved; true_R (2, 9, P),
true_t (2, 3, P), R (R, 2, 9, P), t (R, 2, 3, P) bone poses; skin (V, 3, P). Per body: skin_faces (3, F), femur (3, V),
femur_faces, tibia, tibia_faces, and the tattoos (placements.py).

write_skin_models writes one page per skin model (sim/skin_cover.py: the original, sim/fitted_skin.py: fitted to measured
legs), with a switch from one to the other that keeps the view, and a table with the errors of both.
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
from knee_viz.viewers.estimates import (
    DOFS,
    MAIN_METHOD,
    METHODS,
    by_motion_table,
    motion_errors,
    runs_of,
    saved_name,
    vs_k_table,
)
from knee_viz.viewers.payload import Pack, read_json
from knee_viz.viewers.placements import (
    MAY_DIFFER,
    Placement,
    about_bodies,
    add_holds,
    add_tattoos,
    fit_settings,
    load_placements,
    placement_payload,
)

TEMPLATE = 'explorer.html'
TITLE = 'Knee tattoos: what does the skin tell us about the bone?'
LABELS = ('SYNTHETIC', 'ASSUMED amplitudes', 'TRACKING-ONLY', 'Research prototype, not clinically valid')
FIT_STATUSES = {'OK', 'TOO_FEW', 'COLLINEAR'}  # what the fit in the page can say (core/segment_fit.py)
# steps of the packed numbers: angles and mm 0.001; what is only drawn: skin 0.5 mm, bones 0.02 mm and 1e-4 (0.006 deg)
STEP_VALUE, STEP_SKIN_M, STEP_BONE_M, STEP_ROTATION = 1e-3, 5e-4, 2e-5, 1e-4


@dataclass
class ExplorerInputs:
    """Saved results the page is built from. A folder that is None leaves its tab empty, and the tab says so."""

    files: Path  # viewer files of one dataset: predictions/ and mesh/
    e0: Path | None = None  # runner folder with the dataset: floor, knee-angle bands, before/after tables
    coverage: Path | None = None
    stress: Path | None = None
    sta_off: Path | None = None
    placements: dict[str, Path] = field(default_factory=dict)  # name -> viewer files, files among them; {}: files only
    shift: Path | None = None  # runner folder: the prior of the page's dataset on every other placement
    story: Path | None = None  # docs/plan/STORY.md
    note: str = ''
    title: str = TITLE
    labels: tuple[str, ...] = field(default=LABELS)


def add_poses(pack: Pack, prefix: str, poses: np.ndarray) -> None:
    """(..., P, 4, 4) transforms as <prefix>R (..., 9, P) and <prefix>t (..., 3, P)."""
    rotation = poses[..., :3, :3].reshape(*poses.shape[:-2], 9)
    pack.add(f'{prefix}R', np.moveaxis(rotation, -2, -1), STEP_ROTATION)
    pack.add(f'{prefix}t', np.moveaxis(poses[..., :3, 3], -2, -1), STEP_BONE_M)


def tissue_of(mesh: dict) -> np.ndarray:
    """(2, P) mm: the thinnest tissue over the femur and the tibia; NaN for mesh files saved without it."""
    return mesh.get('tissue_mm', np.full((2, len(mesh['frames'])), np.nan))


def add_motion(pack: Pack, motion: str, pred: dict, mesh: dict, record: dict, runs: list, statuses: list[str]) -> None:
    """One motion of a body into its pack."""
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
    pack.add(m + 'skin', np.moveaxis(mesh['skin_verts'], 0, -1), STEP_SKIN_M)


def body_payload(
    folder: Path, body: str, index: dict, rank: dict, placements: list[Placement]
) -> tuple[dict, dict[str, dict[str, list[dict]]], list[dict]]:
    """(page data of one body, its rows of the error tables per placement (add_tattoos), its rows of the tissue table). The
    motion with the hip moved on its own is only in the tables made for it."""
    record = read_json(folder / 'predictions' / f'{body}.json')
    pred = dict(np.load(folder / 'predictions' / f'{body}.npz'))
    if f'{record["motions"][0]}__status' not in pred:
        raise ValueError(f'{folder}: older viewer files; run python -m calibrated_kabsch viewer-files again')
    runs = runs_of(record, index['holds'])
    statuses = sorted({str(s) for m in record['motions'] for s in pred[f'{m}__status']} | FIT_STATUSES)
    pack, tissue, frames, extra = Pack(), [], {}, record.get('extra_motions', [])
    for motion in (*record['motions'], *extra):
        path = folder / 'mesh' / f'{body}__{motion}.npz'
        mesh_record = read_json(path.with_suffix('.json'))
        mesh_hash = (index['hip'] if motion in extra else index)['config_hash']
        for name, found, expected in (
            ('predictions', record['config_hash'], index['config_hash']),
            ('mesh', mesh_record['config_hash'], mesh_hash),
        ):
            if found != expected:
                raise ValueError(f'{body}: {name} config hash {found[:12]}, the index has {expected[:12]}')
        mesh = dict(np.load(path))
        add_motion(pack, motion, pred, mesh, record, runs, statuses)
        tissue += [] if motion in extra else tissue_rows(body, motion, tissue_of(mesh))
        frames[motion] = len(mesh['frames'])
    for part in ('femur', 'tibia'):
        pack.add(part, mesh[f'{part}_verts'].T, STEP_BONE_M)
        pack.add_ints(f'{part}_faces', mesh[f'{part}_faces'].T)
    pack.add_ints('skin_faces', mesh['skin_faces'].T)
    holds = add_holds(pack, pred, record)
    tattoos = {p.id: add_tattoos(pack, p, body, index, pred) for p in placements}
    data = {
        **{key: record[key] for key in ('family', 'mix', 'fold', 'side')},
        'rank': int(rank['rank']),
        'frames': frames,
        'extra': extra,
        'runs': runs,
        'statuses': statuses,
        'tattoos': {id: page_data for id, (page_data, _) in tattoos.items()},
        **holds,
        'holds': [[h['nominal_deg'], round(h['true_flexion_deg'], 2)] for h in record['holds']],
        'pack': pack.encoded(),
    }
    return data, {id: rows for id, (_, rows) in tattoos.items()}, tissue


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


def placement_results(shift: Path | None, dataset: str, placements: list[Placement], tables: dict) -> dict | None:
    """RMSE over all bodies per placement; None for a page with one placement. prior 'own': trained on the same
    placement; 'standard': trained on the dataset of the page and tested on the others (shift, a runner folder)."""
    if len(placements) < 2:
        return None
    own = [tables[p.id].query('body == "all"').assign(placement=p.id, prior='own') for p in placements]
    source = f'viewer files of {len(placements)} placements, every body and motion'
    if shift is not None:
        id_of = {p.index['dataset']: p.id for p in placements}
        own.append(results.shift_table(shift, dataset, id_of).assign(prior='standard'))
        source += f'; prior standard: {results.source_line(shift)}'
    columns = ['placement', 'prior', 'method', 'holds', 'dof', 'rmse', 'n']
    return table_payload(pd.concat(own, ignore_index=True)[columns], source)


def explorer_payload(inputs: ExplorerInputs) -> dict:
    """The data of the page (module docstring)."""
    index = read_json(inputs.files / 'predictions' / 'predictions.json')
    ranking = pd.read_csv(inputs.files / 'predictions' / 'ranking.csv').set_index('body_id')
    placements = load_placements(inputs.files, index, inputs.placements)
    bodies, tissue = {}, []
    rows: dict[str, list[dict]] = {p.id: [] for p in placements}
    by_motion: list[dict] = []
    for body in index['bodies']:
        bodies[body], errors, thinnest = body_payload(inputs.files, body, index, ranking.loc[body], placements)
        tissue += thinnest
        for id in rows:
            rows[id] += errors[id].pop('all')
            by_motion += [{**r, 'placement': id, 'motion': m} for m, motion in errors[id].items() for r in motion]
    tables = {p.id: vs_k_table(rows[p.id]) for p in placements}
    main = next(p for p in placements if p.files == inputs.files)
    hip = by_motion_table(by_motion) if 'hip' in index else None
    source = f'viewer files of {len(placements)} placements, every body, each motion on its own'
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
        'methods': [m for m in METHODS if 'hip' in index or not m.get('hip')],
        'main': MAIN_METHOD,
        'dofs': [{**d, 'policy': policy[d['id']]} for d in DOFS],
        'bodies': bodies,
        'placements': [placement_payload(p, inputs.files) for p in placements],
        'fit': fit_settings(main.folder),
        'results': result_tables(inputs, index['dataset'], tables[main.id], pd.DataFrame(tissue))
        | {
            'placements': placement_results(inputs.shift, index['dataset'], placements, tables),
            'hip': None if hip is None else table_payload(hip, source),
        },
        'story': None if inputs.story is None else results.story_points(inputs.story),
    }


def write_explorer(inputs: ExplorerInputs, out: str | Path) -> Path:
    """One self-contained HTML file that works offline."""
    return page.write_page(out, TEMPLATE, explorer_payload(inputs))


@dataclass(frozen=True)
class SkinPage:
    """The page of one skin model. id: 'original' or 'fitted' (explorer.css has their colours)."""

    id: str
    name: str
    about: str
    inputs: ExplorerInputs
    out: Path


SKIN_SETTINGS = {'fitted_skin', 'mixes'}  # in a dataset config: all that two skin models may differ in


def check_same_legs(pages: list[SkinPage]) -> None:
    """Refuses pages of other bodies, motions or tattoo spots: then a difference between them is not the skin alone."""
    first = pages[0].inputs
    names = first.placements or {'': first.files}
    for other in pages[1:]:
        theirs = other.inputs.placements or {'': other.inputs.files}
        if list(names) != list(theirs):
            raise ValueError(f'{other.name}: placements {list(theirs)}, {pages[0].name} has {list(names)}')
        for name in names:
            a, b = (read_json(folder[name] / 'predictions' / 'predictions.json') for folder in (names, theirs))
            mine, main = (about_bodies(i) | {'placement': i['config'].get('placement')} for i in (b, a))
            differ = {key for key in mine.keys() | main.keys() if mine.get(key) != main.get(key)}
            allowed = SKIN_SETTINGS | {f'hip {key}' for key in SKIN_SETTINGS} | set(MAY_DIFFER) - {'placement'}
            if differ - allowed:
                raise ValueError(f'{theirs[name]}: not the legs of {names[name]}, {", ".join(sorted(differ))} differ')


def skin_table(pages: list[SkinPage], payloads: list[dict]) -> pd.DataFrame:
    """RMSE over all bodies of every skin model: skin, placement, motions ('usual': all but the ones with the hip moved on
    its own, which are 'extra'), method, holds, dof, rmse, n."""

    def table(payload: dict, name: str) -> pd.DataFrame | None:
        found = payload['results'].get(name)
        return None if found is None else pd.DataFrame(found['rows'], columns=found['columns'])

    parts = []
    for p, payload in zip(pages, payloads, strict=True):
        usual, hip = table(payload, 'placements'), table(payload, 'hip')
        if usual is None:
            usual = table(payload, 'vs_k').query('body == "all"').assign(placement=payload['placements'][0]['id'])
        else:
            usual = usual[usual['prior'] == 'own']
        parts.append(usual.assign(skin=p.id, motions='usual'))
        if hip is not None:
            extra = {m for body in payload['bodies'].values() for m in body['extra']}
            parts.append(hip[hip['motion'].isin(extra)].assign(skin=p.id, motions='extra'))
    columns = ['skin', 'placement', 'motions', 'method', 'holds', 'dof', 'rmse', 'n']
    return pd.concat(parts, ignore_index=True)[columns]


def write_skin_models(pages: list[SkinPage]) -> list[Path]:
    """One page per skin model, in one folder, each with a switch to the others and the errors of all of them."""
    if len({p.out.parent for p in pages}) != 1 or len({p.out.name for p in pages}) != len(pages):
        raise ValueError('the pages of the skin models need different names in one folder: they link to each other')
    check_same_legs(pages)
    payloads = [explorer_payload(p.inputs) for p in pages]
    source = f'viewer files of {len(pages)} skin models, every body, motion and placement'
    table = table_payload(skin_table(pages, payloads), source)
    models = [
        {'id': p.id, 'name': p.name, 'about': p.about, 'dataset': payload['dataset'], 'page': p.out.name}
        for p, payload in zip(pages, payloads, strict=True)
    ]
    for p, payload in zip(pages, payloads, strict=True):
        payload['skins'] = {'current': p.id, 'models': models}
        payload['results']['skins'] = table
        page.write_page(p.out, TEMPLATE, payload)
    return [p.out for p in pages]
