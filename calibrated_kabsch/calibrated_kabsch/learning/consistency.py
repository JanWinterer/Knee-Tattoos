"""Population consistency results (M8c step 6): from which consistency level and K on does the population prior
beat holds only?

Per dataset (the consistency variants of skel_pop32 and standin_pop64): a family-stratified split (per skin mix,
round(0.25 n) test bodies from a permutation with seed 0, so every variant of a dataset has the same test bodies),
then two priors fitted once (user, 2026-12-18): row A on the train bodies of every mix (the main, realistic row),
row B on the train bodies of the test family only (an upper bound). Each test body of the test family goes
through preview.preview_body with each prior; holds only comes from the row A call (it uses that prior's residual
noise, which barely matters next to the flat prior).

Methods: kabsch, prior (holds 0), prior_holds, holds_only; row 'A' or 'B' for the two prior methods, '' else.

Clear margin (user, 2026-12-18): a row beats holds only at a dataset, consistency and K when, for flexion and for
varus, (a) its median |error| is at most 0.8 x holds only, (b) its p95 |error| is not larger, and (c) it has the
lower per-body median |error| in at least 75 % of the test bodies. Medians and p95 pool the test bodies and
motions, flagged frames included (they are still output; see preview.py for OUT_OF_FLEX_BAND).

Files in <out>/ (errors in deg):
    errors.csv        dataset, generator, consistency, body_id, motion, method, row, holds, frame, flags,
                      first_pass_flexion_deg, flexion_deg, varus_deg
    per_body.csv      dataset .. body_id, method, row, holds, dof, median_abs
    table.csv         dataset, generator, consistency, method, row, holds, dof, median_abs, p95_abs, n_frames,
                      median_abs_in_band, p95_abs_in_band, n_in_band, n_flagged
    verdicts.csv      dataset, generator, consistency, row, holds, dof, median_abs, holds_only_median_abs, ratio,
                      p95_abs, holds_only_p95_abs, wins, n_bodies, median_ok, p95_ok, wins_ok, clear,
                      clear_both (flexion and varus)
    table.md          the tables and verdicts in Markdown, with the labels and the rule
    consistency.json  labels, command settings, datasets (split, fits), sanity, first clear wins, git commit

Synthetic data, ASSUMED artefact amplitudes and population consistency, oracle calibration and simulator holds:
TRACKING-ONLY.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from calibrated_kabsch.core.correction.basis import FlexionBasis
from calibrated_kabsch.data import dataset
from calibrated_kabsch.learning.fit_population import RIDGE, fit_population
from calibrated_kabsch.learning.preview import (
    SLICE_LABEL,
    abs_stats,
    body_targets,
    body_trials,
    preview_body,
    training_rows,
)
from calibrated_kabsch.paths import CONSISTENCY_JSON, DATASETS

FAMILY = 'linear_rigid'  # the test family (MILESTONES M8c step 6)
HOLDS = (1, 2, 3, 5)
DOFS = ('flexion_deg', 'varus_deg')
TEST_FRACTION, SPLIT_SEED = 0.25, 0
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


def stratified_split(
    rows: pd.DataFrame, test_fraction: float = TEST_FRACTION, seed: int = SPLIT_SEED
) -> dict[str, list[str]]:
    """mix -> its sorted test body ids: round(test_fraction n) of its n bodies (at least 1, at most n - 1), from
    a permutation of its sorted body ids; one generator, the mixes in sorted order."""
    rng = np.random.default_rng(seed)
    bodies = rows.drop_duplicates('body_id')
    out = {}
    for mix in sorted(bodies['family'].unique()):
        ids = sorted(bodies.loc[bodies['family'] == mix, 'body_id'])
        if len(ids) < 2:
            raise ValueError(f'mix {mix!r} has {len(ids)} body; a split needs at least 2')
        n_test = min(len(ids) - 1, max(1, round(test_fraction * len(ids))))
        out[mix] = sorted(ids[i] for i in rng.permutation(len(ids))[:n_test])
    return out


@dataclass(frozen=True)
class Split:
    """Test bodies of the test family, train bodies of every mix (row A) and of the test family (row B)."""

    test: list[str]
    train_all: list[str]
    train_family: list[str]

    @classmethod
    def of(cls, rows: pd.DataFrame, family: str = FAMILY) -> Split:
        test_by_mix = stratified_split(rows)
        held = {b for ids in test_by_mix.values() for b in ids}
        mixes = rows.drop_duplicates('body_id').set_index('body_id')['family']
        mine = {b for b, mix in mixes.items() if skin_family(mix) == family}
        if not mine:
            raise ValueError(f'no body of the family {family!r}')
        return cls(sorted(mine & held), sorted(set(mixes.index) - held), sorted(mine - held))


def renamed(errors: pd.DataFrame, row: str) -> pd.DataFrame:
    """preview_body's errors with method names split into method and row (module docstring)."""
    name = errors['method']
    method = np.select(
        [name == 'kabsch', name == 'prior', name.str.startswith('prior_'), name.str.startswith('holds_only_')],
        ['kabsch', 'prior', 'prior_holds', 'holds_only'],
        default='?',
    )
    out = errors.assign(method=method, row=np.where(np.isin(method, ['prior', 'prior_holds']), row, ''))
    return out[['motion', 'method', 'row', 'holds', 'frame', 'flags', 'first_pass_flexion_deg', *DOFS]]


def dataset_errors(folder: Path, ks: tuple[int, ...], family: str = FAMILY) -> tuple[pd.DataFrame, dict]:
    """Per-frame errors of every test body of the family in one dataset, and its record (split, fits)."""
    manifest = dataset.read_manifest(folder)
    rows = manifest.shards
    split = Split.of(rows, family)
    targets = {b: training_rows(b, body_targets(body_trials(folder, rows, b))) for b in split.train_all}
    basis = FlexionBasis()
    priors, fits = {}, {}
    for row, train in (('A', split.train_all), ('B', split.train_family)):
        label = f'{ROWS[row]}: {len(train)} train bodies of {manifest.name}'
        priors[row], fits[row] = fit_population([targets[b] for b in train], basis, RIDGE, label=label)
        fits[row]['train_bodies'] = train
    parts = []
    for body in split.test:
        trials = body_trials(folder, rows, body)
        a = renamed(preview_body(priors['A'], trials, ks)['errors'], 'A')
        b = renamed(preview_body(priors['B'], trials, ks)['errors'], 'B')
        parts += [a.assign(body_id=body), b[b['row'] == 'B'].assign(body_id=body)]
    consistency = float(manifest.config['params'][family].get('population_consistency', 0.0))  # 0: left out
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
        'test_bodies': split.test,
        'fits': fits,
    }
    columns = ['motion', 'method', 'row', 'holds', 'frame', 'flags', 'first_pass_flexion_deg', *DOFS]
    return errors[[*KEYS, 'body_id', *columns]], record


GROUP = [*KEYS, 'method', 'row', 'holds']


def table_rows(errors: pd.DataFrame) -> pd.DataFrame:
    """Median and p95 |error| per dataset, method, row, K and DOF, pooled over test bodies and motions, flagged
    frames included and excluded."""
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
    """Median |error| per test body, method, row, K and DOF over its motions (all frames)."""
    long = errors.melt(id_vars=[*GROUP, 'body_id'], value_vars=list(DOFS), var_name='dof', value_name='error')
    long['error'] = long['error'].abs()
    return long.groupby([*GROUP, 'body_id', 'dof'], sort=False)['error'].median().rename('median_abs').reset_index()


def verdict_rows(table: pd.DataFrame, per_body: pd.DataFrame) -> pd.DataFrame:
    """Each prior row with K holds against holds only with K holds, per dataset and DOF: conditions (a) to (c)
    of the clear margin, and clear_both (flexion and varus)."""
    tab = table.set_index([*GROUP, 'dof']).sort_index()
    body = per_body.set_index([*GROUP, 'dof', 'body_id'])['median_abs'].sort_index()
    out = []
    candidates = table[table['method'] == 'prior_holds'][[*GROUP, 'dof']].drop_duplicates()
    for c in candidates.itertuples(index=False):
        key = (c.dataset, c.generator, c.consistency, 'prior_holds', c.row, c.holds, c.dof)
        ref = (c.dataset, c.generator, c.consistency, 'holds_only', '', c.holds, c.dof)
        mine, theirs = body.loc[key], body.loc[ref]
        wins, n = int((mine < theirs.reindex(mine.index)).sum()), len(mine)
        median, ref_median = tab.loc[key, 'median_abs'], tab.loc[ref, 'median_abs']
        p95, ref_p95 = tab.loc[key, 'p95_abs'], tab.loc[ref, 'p95_abs']
        row = {
            **{k: getattr(c, k) for k in (*KEYS, 'row', 'holds', 'dof')},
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
    both = verdicts.groupby([*KEYS, 'row', 'holds'])['clear'].transform(lambda s: bool(s.all() and len(s) == 2))
    return verdicts.assign(clear_both=both.astype(bool))


def first_clear(verdicts: pd.DataFrame) -> dict:
    """generator -> row -> the lowest consistency, then the lowest K, where the row clearly wins; None if never."""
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


def sanity(verdicts: pd.DataFrame) -> dict:
    """At consistency 0 the prior must add nothing over holds only (user, 2026-12-18): no clear win there."""
    zero = verdicts[(verdicts['consistency'] == 0.0) & verdicts['clear_both']]
    hits = zero[['dataset', 'row', 'holds']].drop_duplicates().to_dict('records')
    return {'ok': not hits, 'clear_wins_at_consistency_0': [{k: _plain(v) for k, v in h.items()} for h in hits]}


def _plain(value):
    return value.item() if isinstance(value, np.generic) else value


def _cell(median: float, p95: float) -> str:
    return f'{median:.2f} / {p95:.2f}'


def method_name(method: str, row: str, holds: int) -> str:
    """Readable method name of a table row."""
    return {
        'kabsch': 'plain Kabsch',
        'prior': f'{ROWS.get(row, "")}, no hold',
        'prior_holds': f'{ROWS.get(row, "")} + {holds} holds',
        'holds_only': f'holds only, {holds}',
    }[method]


def markdown(table: pd.DataFrame, verdicts: pd.DataFrame, record: dict) -> str:
    """table.md: per DOF and per frame set, median / p95 |error| (deg), datasets side by side; then the
    verdicts."""
    order = {'kabsch': 0, 'prior': 1, 'holds_only': 2, 'prior_holds': 3}
    datasets = table[KEYS].drop_duplicates().sort_values(['generator', 'consistency'], ascending=[True, True])
    names = list(datasets['dataset'])
    lines = ['# Population consistency results (M8c step 6)', '', f'Label: {record["label"]}.', '']
    lines += [f'- {d["name"]}: {d["label"]}' for d in record['datasets']]
    lines += [
        '',
        f'Command: `{record["command"]}`. Git commit {record["git_commit"]} (dirty: {record["git_dirty"]}).',
        f'Test bodies: family {record["family"]}, family-stratified split (per mix round({TEST_FRACTION} n), '
        f'seed {SPLIT_SEED}). Row B is an upper bound: its prior is trained on the test family only.',
        '',
    ]
    methods = (
        table[['method', 'row', 'holds']]
        .drop_duplicates()
        .assign(o=lambda d: d['method'].map(order))
        .sort_values(['holds', 'o', 'row'])
    )
    for dof in DOFS:
        for suffix, title in (('', 'all frames, flagged included'), ('_in_band', 'flagged frames excluded')):
            lines += [f'## {dof[:-4]} |error| (deg), median / p95, {title}', '']
            lines += ['| method | ' + ' | '.join(names) + ' |', '|---|' + '---|' * len(names)]
            for m in methods.itertuples(index=False):
                cells = []
                for name in names:
                    hit = table[
                        (table['dataset'] == name)
                        & (table['method'] == m.method)
                        & (table['row'] == m.row)
                        & (table['holds'] == m.holds)
                        & (table['dof'] == dof)
                    ]
                    if hit.empty:
                        cells.append('')
                        continue
                    h = hit.iloc[0]
                    cell = _cell(h[f'median_abs{suffix}'], h[f'p95_abs{suffix}'])
                    if suffix:
                        cell += f' ({h["n_flagged"]} of {h["n_frames"]} flagged)' if h['n_flagged'] else ''
                    cells.append(cell)
                lines.append(f'| {method_name(m.method, m.row, m.holds)} | ' + ' | '.join(cells) + ' |')
            lines.append('')
    lines += [
        '## Clear margin: prior + K holds against holds only, K holds',
        '',
        f'Clear when, for flexion and varus: median at most {MARGIN} x holds only, p95 not larger, and the prior '
        f'wins in at least {WIN_SHARE:.0%} of the test bodies (per-body median over its motions). All frames.',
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
    s = record['sanity']
    lines += ['', f'Sanity (consistency 0, no clear win): {"passed" if s["ok"] else "FAILED"}.', '']
    for generator, rows in record['first_clear'].items():
        for row, hit in rows.items():
            where = 'never' if hit is None else f'consistency {hit["consistency"]}, K = {hit["holds"]}'
            lines.append(f'- First clear win, {generator}, row {row} ({ROWS[row]}): {where}.')
    return '\n'.join(lines) + '\n'


def run_consistency(
    folders: list[str | Path],
    out: str | Path,
    ks: tuple[int, ...] = HOLDS,
    family: str = FAMILY,
    command: str = '',
    git_commit: str | None = None,
    git_dirty: bool | None = None,
) -> Path:
    """Write every file of the module docstring to out for the given dataset folders."""
    out = Path(out)
    parts, records = [], []
    for folder in folders:
        logger.info('consistency: %s', folder)
        errors, record = dataset_errors(Path(folder), tuple(ks), family)
        parts.append(errors)
        records.append(record)
    errors = pd.concat(parts, ignore_index=True)
    table, per_body = table_rows(errors), per_body_rows(errors)
    verdicts = verdict_rows(table, per_body)
    record = {
        'label': LABEL,
        'family': family,
        'holds_k_asked': list(ks),
        'rows': ROWS,
        'rule': {'median_ratio_at_most': MARGIN, 'p95': 'not larger than holds only', 'win_share_at_least': WIN_SHARE},
        'split': {'test_fraction': TEST_FRACTION, 'seed': SPLIT_SEED, 'stratified_by': 'mix'},
        'command': command,
        'git_commit': git_commit,
        'git_dirty': git_dirty,
        'datasets': records,
        'sanity': sanity(verdicts),
        'first_clear': first_clear(verdicts),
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
