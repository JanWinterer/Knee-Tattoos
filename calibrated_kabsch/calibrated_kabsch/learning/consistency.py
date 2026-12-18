"""Population consistency results (M8c step 6): from which consistency level and K on does the population prior
beat holds only?

Holds (user, 2026-12-18; MASTER_PLAN 5.5): every method gets the reference hold for free; K counts the extra
holds (preview.EXTRA_HOLD_ORDER_DEG), K = 0 is the reference hold only, so prior + 0 is the "prior only" row.

Split (user, 2026-12-18): 4-fold by body, stratified by mix (per mix a permutation with seed 0, fold = position
mod 4), so every body is tested once. Per fold the priors are fitted once per row: row A on the fold's train
bodies of every mix (the main, realistic row), row B on its train bodies of the test body's family (an upper
bound). Every test body goes through preview.preview_body with its fold's priors; holds only comes from the
row A call (it uses that prior's residual noise, which barely matters next to the flat prior). The test
families are the skin families of the mixes: MAIN_FAMILY gets the reading, the others are secondary.

Methods: kabsch, prior_holds (the prior after the reference hold and K extra holds), holds_only; row 'A' or 'B'
for prior_holds, '' else.

Clear margin (user, 2026-12-18): a row beats holds only at a dataset, family, consistency and K when, for
flexion and for varus, (a) its median |error| is at most 0.8 x holds only, (b) its p95 |error| is not larger,
and (c) it has the lower per-body median |error| in at least 75 % of the test bodies, pooled over the folds.
Medians and p95 pool the test bodies and motions, flagged frames included (they are still output; see
preview.py for OUT_OF_FLEX_BAND).

Files in <out>/ (errors in deg):
    errors.csv        dataset, generator, consistency, family, fold, body_id, motion, method, row, holds, frame,
                      flags, first_pass_flexion_deg, flexion_deg, varus_deg
    per_body.csv      dataset .. family, method, row, holds, body_id, dof, median_abs
    table.csv         dataset, generator, consistency, family, method, row, holds, dof, median_abs, p95_abs,
                      n_frames, median_abs_in_band, p95_abs_in_band, n_in_band, n_flagged
    verdicts.csv      dataset, generator, consistency, family, row, holds, dof, median_abs,
                      holds_only_median_abs, ratio, p95_abs, holds_only_p95_abs, wins, n_bodies, median_ok,
                      p95_ok, wins_ok, clear, clear_both (flexion and varus)
    table.md          the tables and verdicts in Markdown (main family, then the secondary ones), with the labels
    consistency.json  labels, command settings, datasets (folds, fits), sanity, first clear wins, git commit

Synthetic data, ASSUMED artefact amplitudes and population consistency, oracle calibration and simulator holds:
TRACKING-ONLY.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from calibrated_kabsch.core.correction.basis import FlexionBasis
from calibrated_kabsch.data import dataset
from calibrated_kabsch.learning.fit_population import RIDGE, fit_population
from calibrated_kabsch.learning.preview import (
    EXTRA_HOLD_ORDER_DEG,
    SLICE_LABEL,
    abs_stats,
    body_targets,
    body_trials,
    preview_body,
    training_rows,
)
from calibrated_kabsch.paths import CONSISTENCY_JSON, DATASETS

MAIN_FAMILY = 'linear_rigid'  # the test family of the reading (MILESTONES M8c step 6)
HOLDS = (0, 1, 2, 3, 5)  # extra holds besides the reference hold
DOFS = ('flexion_deg', 'varus_deg')
N_FOLDS, SPLIT_SEED = 4, 0
MARGIN, WIN_SHARE = 0.8, 0.75  # clear margin (user, 2026-12-18)
ROWS = {'A': 'prior, all families', 'B': 'prior, same family (upper bound)'}
DATASET_NAMES = tuple(f'{base}_{c}' for base in ('skel_pop32', 'standin_pop64') for c in ('c00', 'c05', 'c09'))
DEFAULT_DATASETS = tuple(DATASETS / name for name in DATASET_NAMES)
LABEL = (
    'synthetic: SKEL and stand-in bodies; ASSUMED artefact amplitudes and ASSUMED population consistency, not '
    f'measured; {SLICE_LABEL}'
)
KEYS = ['dataset', 'generator', 'consistency']
FILES = ('errors.csv', 'per_body.csv', 'table.csv', 'verdicts.csv', 'table.md', CONSISTENCY_JSON)

logger = logging.getLogger(__name__)


def skin_family(mix: str) -> str:
    """The skin family of a mix: its first family ('linear_rigid+nonuniform+...' -> 'linear_rigid')."""
    return mix.split('+')[0]


def fold_split(rows: pd.DataFrame, n_folds: int = N_FOLDS, seed: int = SPLIT_SEED) -> dict[str, int]:
    """body_id -> its test fold: per mix (sorted), a permutation of its sorted body ids, fold = position mod
    n_folds; one generator for all mixes. A mix needs at least 2 bodies (row B trains on the others)."""
    rng = np.random.default_rng(seed)
    bodies = rows.drop_duplicates('body_id')
    out = {}
    for mix in sorted(bodies['family'].unique()):
        ids = sorted(bodies.loc[bodies['family'] == mix, 'body_id'])
        if len(ids) < 2:
            raise ValueError(f'mix {mix!r} has {len(ids)} body; a split needs at least 2')
        out.update({ids[i]: position % n_folds for position, i in enumerate(rng.permutation(len(ids)))})
    return out


def dataset_consistency(params: dict) -> float:
    """The population consistency of a dataset from its family params: the families that record it share one
    value; none records it at 0 (left out, so the bytes stay)."""
    values = {float(p['population_consistency']) for p in params.values() if 'population_consistency' in p}
    if len(values) > 1:
        raise ValueError(f'the families record different population consistencies: {sorted(values)}')
    return values.pop() if values else 0.0


def renamed(errors: pd.DataFrame, row: str) -> pd.DataFrame:
    """preview_body's errors with method names split into method and row (module docstring)."""
    name = errors['method']
    method = np.select(
        [name == 'kabsch', name.str.startswith('prior_'), name.str.startswith('holds_only_')],
        ['kabsch', 'prior_holds', 'holds_only'],
        default='?',
    )
    out = errors.assign(method=method, row=np.where(method == 'prior_holds', row, ''))
    return out[['motion', 'method', 'row', 'holds', 'frame', 'flags', 'first_pass_flexion_deg', *DOFS]]


def dataset_errors(folder: Path, ks: tuple[int, ...], n_folds: int = N_FOLDS) -> tuple[pd.DataFrame, dict]:
    """Per-frame errors of every body of one dataset, each tested in its fold, and its record (folds, fits)."""
    manifest = dataset.read_manifest(folder)
    rows = manifest.shards
    fold_of = fold_split(rows, n_folds)
    family_of = {b: skin_family(m) for b, m in rows.drop_duplicates('body_id').set_index('body_id')['family'].items()}
    bodies = sorted(fold_of)
    logger.info('%s: targets of %d bodies', manifest.name, len(bodies))
    train_rows = {b: training_rows(b, body_targets(body_trials(folder, rows, b))) for b in bodies}
    basis = FlexionBasis()
    parts, folds = [], []
    for fold in sorted(set(fold_of.values())):
        test = [b for b in bodies if fold_of[b] == fold]
        train = [b for b in bodies if fold_of[b] != fold]
        tag = f'{manifest.name}, fold {fold}'
        prior_a, fit_a = fit_population([train_rows[b] for b in train], basis, RIDGE, label=f'{ROWS["A"]}: {tag}')
        priors_b, fits_b = {}, {}
        for family in sorted({family_of[b] for b in test}):
            mine = [b for b in train if family_of[b] == family]
            priors_b[family], fits_b[family] = fit_population(
                [train_rows[b] for b in mine], basis, RIDGE, label=f'{ROWS["B"]} {family}: {tag}'
            )
            fits_b[family]['train_bodies'] = mine
        for body in test:
            trials = body_trials(folder, rows, body)
            targets = body_targets(trials)
            a = renamed(preview_body(prior_a, trials, ks, targets=targets)['errors'], 'A')
            b = renamed(preview_body(priors_b[family_of[body]], trials, ks, targets=targets)['errors'], 'B')
            meta = {'family': family_of[body], 'fold': fold, 'body_id': body}
            parts += [a.assign(**meta), b[b['row'] == 'B'].assign(**meta)]
        folds.append({'fold': fold, 'test_bodies': test, 'fits': {'A': {**fit_a, 'train_bodies': train}, 'B': fits_b}})
    consistency = dataset_consistency(manifest.config['params'])
    errors = pd.concat(parts, ignore_index=True).assign(
        dataset=manifest.name, generator=manifest.config['generator'], consistency=consistency
    )
    record = {
        'name': manifest.name,
        'folder': str(folder),
        'label': manifest.config['label'],
        'generator': manifest.config['generator'],
        'consistency': consistency,
        'config_hash': manifest.config_hash,
        'folds': folds,
    }
    columns = ['motion', 'method', 'row', 'holds', 'frame', 'flags', 'first_pass_flexion_deg', *DOFS]
    return errors[[*KEYS, 'family', 'fold', 'body_id', *columns]], record


GROUP = [*KEYS, 'family', 'method', 'row', 'holds']


def table_rows(errors: pd.DataFrame) -> pd.DataFrame:
    """Median and p95 |error| per dataset, family, method, row, K and DOF, pooled over the test bodies of every
    fold and their motions, flagged frames included and excluded."""
    out = []
    for key, part in errors.groupby(GROUP, sort=False):
        flagged = part['flags'].fillna('').to_numpy() != ''
        for dof in DOFS:
            values = part[dof].to_numpy()
            median, p95, n = abs_stats(values)
            median_in, p95_in, n_in = abs_stats(values[~flagged])
            out.append(
                {
                    **dict(zip(GROUP, key, strict=True)),
                    'dof': dof,
                    'median_abs': median,
                    'p95_abs': p95,
                    'n_frames': n,
                    'median_abs_in_band': median_in,
                    'p95_abs_in_band': p95_in,
                    'n_in_band': n_in,
                    'n_flagged': n - n_in,
                }
            )
    return pd.DataFrame(out)


def per_body_rows(errors: pd.DataFrame) -> pd.DataFrame:
    """Median |error| per test body, family, method, row, K and DOF over its motions (all frames)."""
    long = errors.melt(id_vars=[*GROUP, 'body_id'], value_vars=list(DOFS), var_name='dof', value_name='error')
    long['error'] = long['error'].abs()
    return long.groupby([*GROUP, 'body_id', 'dof'], sort=False)['error'].median().rename('median_abs').reset_index()


def verdict_rows(table: pd.DataFrame, per_body: pd.DataFrame) -> pd.DataFrame:
    """Each prior row with K extra holds against holds only with K extra holds, per dataset, family and DOF:
    conditions (a) to (c) of the clear margin, and clear_both (flexion and varus)."""
    tab = table.set_index([*GROUP, 'dof']).sort_index()
    body = per_body.set_index([*GROUP, 'dof', 'body_id'])['median_abs'].sort_index()
    out = []
    candidates = table[table['method'] == 'prior_holds'][[*GROUP, 'dof']].drop_duplicates()
    for c in candidates.itertuples(index=False):
        key = (c.dataset, c.generator, c.consistency, c.family, 'prior_holds', c.row, c.holds, c.dof)
        ref = (c.dataset, c.generator, c.consistency, c.family, 'holds_only', '', c.holds, c.dof)
        mine, theirs = body.loc[key], body.loc[ref]
        wins, n = int((mine < theirs.reindex(mine.index)).sum()), len(mine)
        median, ref_median = tab.loc[key, 'median_abs'], tab.loc[ref, 'median_abs']
        p95, ref_p95 = tab.loc[key, 'p95_abs'], tab.loc[ref, 'p95_abs']
        row = {
            **{k: getattr(c, k) for k in (*KEYS, 'family', 'row', 'holds', 'dof')},
            'median_abs': median,
            'holds_only_median_abs': ref_median,
            'ratio': median / ref_median,
            'p95_abs': p95,
            'holds_only_p95_abs': ref_p95,
            'wins': wins,
            'n_bodies': n,
            'median_ok': bool(median <= MARGIN * ref_median),
            'p95_ok': bool(p95 <= ref_p95),
            'wins_ok': bool(wins >= WIN_SHARE * n),
        }
        row['clear'] = row['median_ok'] and row['p95_ok'] and row['wins_ok']
        out.append(row)
    verdicts = pd.DataFrame(out)
    both = verdicts.groupby([*KEYS, 'family', 'row', 'holds'])['clear'].transform(
        lambda s: bool(s.all() and len(s) == 2)
    )
    return verdicts.assign(clear_both=both.astype(bool))


def first_clear(verdicts: pd.DataFrame, family: str = MAIN_FAMILY) -> dict:
    """generator -> row -> the lowest consistency, then the lowest K, where the row clearly wins for the family;
    None if never."""
    verdicts = verdicts[verdicts['family'] == family]
    out: dict = {}
    for generator in sorted(verdicts['generator'].unique()):
        out[generator] = {}
        for row in ROWS:
            hits = verdicts[(verdicts['generator'] == generator) & (verdicts['row'] == row) & verdicts['clear_both']]
            hit = hits.sort_values(['consistency', 'holds']).head(1)
            out[generator][row] = (
                None
                if hit.empty
                else {'consistency': float(hit['consistency'].iloc[0]), 'holds': int(hit['holds'].iloc[0])}
            )
    return out


def sanity(verdicts: pd.DataFrame, family: str = MAIN_FAMILY) -> dict:
    """At consistency 0 the prior must add nothing over holds only (user, 2026-12-18): no clear win there for
    the main family. Clear wins of the other families at 0 are listed too; they do not decide."""
    zero = verdicts[(verdicts['consistency'] == 0.0) & verdicts['clear_both']]

    def hits(part: pd.DataFrame) -> list[dict]:
        found = part[['dataset', 'family', 'row', 'holds']].drop_duplicates().to_dict('records')
        return [{k: _plain(v) for k, v in h.items()} for h in found]

    main = hits(zero[zero['family'] == family])
    return {
        'ok': not main,
        'family': family,
        'clear_wins_at_consistency_0': main,
        'secondary_clear_wins_at_consistency_0': hits(zero[zero['family'] != family]),
    }


def _plain(value):
    return value.item() if isinstance(value, np.generic) else value


def _cell(median: float, p95: float) -> str:
    return f'{median:.2f} / {p95:.2f}'


def method_name(method: str, row: str, holds: int) -> str:
    """Readable method name of a table row."""
    extra = 'reference hold' + (f' + {holds} extra' if holds else ' only')
    return {
        'kabsch': 'plain Kabsch',
        'prior_holds': f'{ROWS.get(row, "")}, {extra}',
        'holds_only': f'holds only, {extra}',
    }[method]


def family_section(table: pd.DataFrame, verdicts: pd.DataFrame, family: str, names: list[str]) -> list[str]:
    """Markdown of one test family: per DOF and frame set, median / p95 |error| (deg), datasets side by side;
    then the verdicts."""
    order = {'kabsch': 0, 'holds_only': 1, 'prior_holds': 2}
    table, verdicts = table[table['family'] == family], verdicts[verdicts['family'] == family]
    methods = (
        table[['method', 'row', 'holds']]
        .drop_duplicates()
        .assign(o=lambda d: d['method'].map(order))
        .sort_values(['holds', 'o', 'row'])
    )
    cells_of = table.set_index(['dataset', 'method', 'row', 'holds', 'dof'])
    lines = []
    for dof in DOFS:
        for suffix, title in (('', 'all frames, flagged included'), ('_in_band', 'flagged frames excluded')):
            lines += [f'### {family}: {dof[:-4]} |error| (deg), median / p95, {title}', '']
            lines += ['| method | ' + ' | '.join(names) + ' |', '|---|' + '---|' * len(names)]
            for m in methods.itertuples(index=False):
                cells = []
                for name in names:
                    key = (name, m.method, m.row, m.holds, dof)
                    if key not in cells_of.index:
                        cells.append('')
                        continue
                    h = cells_of.loc[key]
                    cell = _cell(h[f'median_abs{suffix}'], h[f'p95_abs{suffix}'])
                    if suffix and h['n_flagged']:
                        cell += f' ({h["n_flagged"]} of {h["n_frames"]} flagged)'
                    cells.append(cell)
                lines.append(f'| {method_name(m.method, m.row, m.holds)} | ' + ' | '.join(cells) + ' |')
            lines.append('')
    lines += [
        f'### {family}: clear margin, prior + K extra holds against holds only with K extra holds',
        '',
        '| dataset | row | K | flexion ratio | flexion p95 (prior / holds only) | flexion wins | varus ratio '
        '| varus p95 (prior / holds only) | varus wins | clear |',
        '|---|---|---|---|---|---|---|---|---|---|',
    ]
    wide = verdicts.set_index(['dataset', 'row', 'holds', 'dof'])
    for name in names:
        for row in ROWS:
            for k in sorted(verdicts.loc[verdicts['dataset'] == name, 'holds'].unique()):
                if (name, row, k, DOFS[0]) not in wide.index:
                    continue
                f, v = wide.loc[(name, row, k, DOFS[0])], wide.loc[(name, row, k, DOFS[1])]
                lines.append(
                    f'| {name} | {row} | {k} | {f["ratio"]:.2f} | {f["p95_abs"]:.2f} / {f["holds_only_p95_abs"]:.2f} '
                    f'| {f["wins"]} of {f["n_bodies"]} bodies | {v["ratio"]:.2f} '
                    f'| {v["p95_abs"]:.2f} / {v["holds_only_p95_abs"]:.2f} | {v["wins"]} of {v["n_bodies"]} bodies '
                    f'| {"yes" if f["clear_both"] else "no"} |'
                )
    return [*lines, '']


def markdown(table: pd.DataFrame, verdicts: pd.DataFrame, record: dict) -> str:
    """table.md: the main family with the sanity row and first clear wins, then the secondary families."""
    datasets = table[KEYS].drop_duplicates().sort_values(['generator', 'consistency'])
    names = list(datasets['dataset'])
    main, secondary = record['family'], [f for f in record['families'] if f != record['family']]
    lines = ['# Population consistency results (M8c step 6)', '', f'Label: {record["label"]}.', '']
    lines += [f'- {d["name"]}: {d["label"]}' for d in record['datasets']]
    lines += [
        '',
        f'Command: `{record["command"]}`. Git commit {record["git_commit"]} (dirty: {record["git_dirty"]}).',
        f'Holds: every method gets the reference hold (0 deg) for free; K counts the extra holds, added in the '
        f'order {", ".join(f"{a:g}" for a in EXTRA_HOLD_ORDER_DEG)} deg; K = 0 is the reference hold only.',
        f'Split: {N_FOLDS}-fold by body, stratified by mix (seed {SPLIT_SEED}), every body tested once; the priors '
        'are fitted once per fold and row. Row B is an upper bound: its prior is trained on the test family only.',
        f'Clear when, for flexion and varus: median at most {MARGIN} x holds only, p95 not larger, and the prior '
        f'wins in at least {WIN_SHARE:.0%} of the test bodies pooled over the folds (per-body median over its '
        'motions). All frames.',
        '',
        f'## Main table: {main}',
        '',
        *family_section(table, verdicts, main, names),
    ]
    s = record['sanity']
    lines += [f'Sanity ({main}, consistency 0, no clear win): {"passed" if s["ok"] else "FAILED"}.']
    if s['secondary_clear_wins_at_consistency_0']:
        hits = ', '.join(
            f'{h["dataset"]} {h["family"]} row {h["row"]} K = {h["holds"]}'
            for h in s['secondary_clear_wins_at_consistency_0']
        )
        lines.append(f'Secondary families with a clear win at consistency 0 (not deciding): {hits}.')
    lines.append('')
    for generator, rows in record['first_clear'].items():
        for row, hit in rows.items():
            where = 'never' if hit is None else f'consistency {hit["consistency"]}, K = {hit["holds"]}'
            lines.append(f'- First clear win, {main}, {generator}, row {row} ({ROWS[row]}): {where}.')
    if secondary:
        lines += ['', f'## Secondary table: {", ".join(secondary)} (same format, no reading)', '']
        for family in secondary:
            lines += family_section(table, verdicts, family, names)
    return '\n'.join(lines) + '\n'


def run_consistency(
    folders: list[str | Path],
    out: str | Path,
    ks: tuple[int, ...] = HOLDS,
    family: str = MAIN_FAMILY,
    command: str = '',
    git_commit: str | None = None,
    git_dirty: bool | None = None,
) -> Path:
    """Write every file of the module docstring to out for the given dataset folders; family gets the
    sanity row and the first clear wins."""
    out = Path(out)
    parts, records = [], []
    for folder in folders:
        logger.info('consistency: %s', folder)
        errors, record = dataset_errors(Path(folder), tuple(ks))
        parts.append(errors)
        records.append(record)
    errors = pd.concat(parts, ignore_index=True)
    families = sorted(errors['family'].unique())
    if family not in families:
        raise ValueError(f'no body of the family {family!r}; the datasets have {families}')
    table, per_body = table_rows(errors), per_body_rows(errors)
    verdicts = verdict_rows(table, per_body)
    record = {
        'label': LABEL,
        'family': family,
        'families': [family, *(f for f in families if f != family)],
        'holds_k_asked': list(ks),
        'extra_hold_order_deg': list(EXTRA_HOLD_ORDER_DEG),
        'rows': ROWS,
        'rule': {'median_ratio_at_most': MARGIN, 'p95': 'not larger than holds only', 'win_share_at_least': WIN_SHARE},
        'split': {'folds': N_FOLDS, 'seed': SPLIT_SEED, 'stratified_by': 'mix', 'every_body_tested_once': True},
        'command': command,
        'git_commit': git_commit,
        'git_dirty': git_dirty,
        'datasets': records,
        'sanity': sanity(verdicts, family),
        'first_clear': first_clear(verdicts, family),
        'files': list(FILES),
    }
    out.mkdir(parents=True, exist_ok=True)
    errors.to_csv(out / 'errors.csv', index=False)
    per_body.to_csv(out / 'per_body.csv', index=False)
    table.to_csv(out / 'table.csv', index=False)
    verdicts.to_csv(out / 'verdicts.csv', index=False)
    (out / 'table.md').write_text(markdown(table, verdicts, record))
    (out / CONSISTENCY_JSON).write_text(json.dumps(record, indent=2, default=_plain) + '\n')
    return out
