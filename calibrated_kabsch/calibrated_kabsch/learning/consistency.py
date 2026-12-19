"""Population consistency results (M8c step 6): from which consistency level and K on does the population prior
beat holds only?

Holds (user, 2026-12-18; MASTER_PLAN 5.5): every method gets the reference hold for free; K counts the extra
holds (preview.EXTRA_HOLD_ORDER_DEG), K = 0 is the reference hold only, so prior + 0 is the "prior only" row.

Split (user, 2026-12-18): 4-fold by body, stratified by mix (per mix a permutation with seed 0, fold = position
mod 4), so every body is tested once. Per fold the priors are fitted once per row. Rows (user, 2026-12-18):
A, the residual prior on the fold's train bodies of every mix (the main, realistic row); B, the residual prior on
its train bodies of the test body's family (an upper bound); A-spline, the spline prior on the same bodies as A, for
transparency; A-untuned, that spline prior as fitted (tau = s = 1), in the CSV files only. The residual prior
(core/correction/residual.py, learning/residual.py): prior + K holds = the line through the holds plus a learned
residual. Every test body goes through preview.preview_body with its fold's priors; holds only comes from the
row A-untuned call (piecewise linear between its holds, no prior; preview.holds_only). The test families are the
skin families of the mixes: MAIN_FAMILY gets the reading, the others are secondary.

Prior strength (user, 2026-12-18; prior_strength.py): rows A, B and A-spline are scaled by tau and the noise scale
s, chosen per fold and row by inner cross-validation over that row's training bodies only (inner split: fold_split
of those bodies). Rows A and B choose them per K (each with its K-th residual prior, the objective at that K) and
per DOF (user, 2026-12-18: one tau per K could not serve flexion and varus; prior_strength.per_dof_choice);
A-spline one pair for every K, tuned on TUNE_HOLDS.

Sanity row (user, 2026-12-18): only datasets with an explicit consistency of 0, the key population_consistency in
their config file configs/datasets/<name>.json (dataset.json leaves it out at 0, so its bytes stay).

Methods: kabsch, prior_holds (the prior after the reference hold and K extra holds), holds_only, and oracle_floor
(learning/oracle_floor.py: the body's own best flexion curve on its test motions, label CALIB_ORACLE, never a result,
never in a verdict; K 0 like kabsch, it does not depend on K); for prior_holds the row (ROWS), '' else.

Holds saved (user, 2026-12-18): for rows A and B at K = 0 and 1, per dataset and family, the smallest K of the run
at which holds only's median |flexion error| (all frames) is at most the row's; '> <largest K>' if none. At K = 0
also the fraction of the first hold's gain (user, 2026-12-18): (holds only K0 - row) / (holds only K0 - holds only
K1), unrounded medians.

RMSE (user, 2026-12-18): sqrt(mean |error|^2) over the same frames as median and p95, in every table. The oracle
floor is a least-squares fit: compare against it on RMSE and p95, not the median.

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
                      rmse_abs, n_frames, median_abs_in_band, p95_abs_in_band, rmse_abs_in_band, n_in_band,
                      n_flagged
    verdicts.csv      dataset, generator, consistency, family, row, holds, dof, median_abs,
                      reference_median_abs, ratio, p95_abs, reference_p95_abs, rmse_abs, reference_rmse_abs,
                      wins, n_bodies, median_ok,
                      p95_ok, wins_ok, clear, clear_both (flexion and varus); the reference is holds only
    kabsch_verdicts.csv  the same against plain Kabsch, every family pooled (family 'all')
    holds_saved.csv   dataset, generator, consistency, family, row, holds, median_abs, rmse_abs (flexion, deg),
                      holds_only_needs (K, NaN if none), holds_only_needs_text, holds_saved (that K minus holds),
                      fraction_of_first_hold (K = 0 rows; NaN else)
    tau.csv           dataset, generator, consistency, fold, row, family, holds (the K of a per-K tau; empty for
                      A-spline), dof (rows A and B; empty for A-spline), tuned, tau, noise_scale, median (the
                      DOF's inner median at its tau), median_assembled, objective (rows A, B: the assembled
                      prior's), objective_uniform, tau_uniform, objective_untuned, tau_at_edge, noise_at_edge,
                      at_grid_edge, n_bodies
    table.md          the tables and verdicts in Markdown (main family, then the secondary ones, the tau per fold
                      with the grid-edge counts, against plain Kabsch), with the labels; rows TABLE_ROWS only
    consistency.json  labels, command settings, datasets (folds, fits, tuning grids), sanity, first clear wins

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
from calibrated_kabsch.core.rigid_transforms import inv_T
from calibrated_kabsch.data import dataset
from calibrated_kabsch.data.dataset import HOLDS_MOTION
from calibrated_kabsch.learning.fit_population import RIDGE, fit_population
from calibrated_kabsch.learning.oracle_floor import CALIB_ORACLE, oracle_floor
from calibrated_kabsch.learning.oracle_floor import METHOD as ORACLE
from calibrated_kabsch.learning.preview import (
    CURVE_HOLDS,
    EXTRA_HOLD_ORDER_DEG,
    SLICE_LABEL,
    abs_stats,
    body_targets,
    body_trials,
    knee_errors,
    preview_body,
    training_rows,
)
from calibrated_kabsch.learning.prior_strength import (
    NOISE_GRID,
    TAU_GRID,
    TUNE_HOLDS,
    tune_prior,
    tune_prior_per_k,
    tuning_body,
)
from calibrated_kabsch.learning.residual import fit_residual_prior
from calibrated_kabsch.paths import CONSISTENCY_JSON, DATASET_CONFIGS, DATASETS

MAIN_FAMILY = 'linear_rigid'  # the test family of the reading (MILESTONES M8c step 6)
HOLDS = (0, 1, 2, 3, 4, 5)  # extra holds besides the reference hold (K = 4 added, user 2026-12-18)
DOFS = ('flexion_deg', 'varus_deg')
N_FOLDS, SPLIT_SEED = 4, 0
MARGIN, WIN_SHARE = 0.8, 0.75  # clear margin (user, 2026-12-18)
ROWS = {
    'A': 'residual prior, all families, tau per K and DOF',
    'B': 'residual prior, same family, tau per K and DOF (upper bound)',
    'A-spline': 'spline prior, all families, tau tuned',
    'A-untuned': 'spline prior, all families, untuned (tau = 1)',
}
TABLE_ROWS = ('A', 'B', 'A-spline')  # table.md, the sanity row and the first clear wins; A-untuned: CSV only
DATASET_NAMES = tuple(f'{base}_{c}' for base in ('skel_pop32', 'standin_pop64') for c in ('c00', 'c05', 'c09'))
DEFAULT_DATASETS = tuple(DATASETS / name for name in DATASET_NAMES)
BODIES = {'skel': 'SKEL bodies', 'standin': 'stand-in bodies (CI and no-licence fallback)'}


def consistency_text(datasets: list[dict]) -> str:
    """'population consistency 0 (skel_pop32), 0.5 (skel_pop32_c05)': each dataset's own value (records with
    'name' and 'consistency', the value of manifest_consistency), in the order given (user, 2026-12-19)."""
    return 'population consistency ' + ', '.join(f'{float(d["consistency"]):g} ({d["name"]})' for d in datasets)


def run_label(datasets: list[dict]) -> str:
    """The run's label, naming the body kinds and the datasets used, SKEL first, and each dataset's population
    consistency (dataset records with 'name', 'generator' and 'consistency')."""
    order = [g for g in BODIES if any(d['generator'] == g for d in datasets)]
    order += sorted({d['generator'] for d in datasets} - set(order))
    parts = [
        f'{BODIES.get(g, f"{g} bodies")} ({", ".join(d["name"] for d in datasets if d["generator"] == g)})'
        for g in order
    ]
    return (
        f'synthetic: {" and ".join(parts)}; ASSUMED artefact amplitudes and ASSUMED {consistency_text(datasets)}, '
        f'not measured; {SLICE_LABEL}'
    )


def dataset_record(manifest: dataset.Manifest) -> dict:
    """name, generator and consistency of a dataset: what run_label needs."""
    return {
        'name': manifest.name,
        'generator': manifest.config['generator'],
        'consistency': manifest_consistency(manifest),
    }


KEYS = ['dataset', 'generator', 'consistency']
FILES = (
    'errors.csv',
    'per_body.csv',
    'table.csv',
    'verdicts.csv',
    'kabsch_verdicts.csv',
    'holds_saved.csv',
    'tau.csv',
    'table.md',
    CONSISTENCY_JSON,
)
TAU_COLUMNS = [
    'tuned',
    'tau',
    'noise_scale',
    'median',
    'median_assembled',
    'objective',
    'objective_uniform',
    'tau_uniform',
    'objective_untuned',
    'tau_at_edge',
    'noise_at_edge',
    'at_grid_edge',
    'n_bodies',
]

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


def manifest_consistency(manifest: dataset.Manifest) -> float:
    """The dataset's population consistency from its config (dataset_consistency of its family params); refused
    when configs/datasets/<name>.json says another value."""
    consistency = dataset_consistency(manifest.config['params'])
    explicit = explicit_consistency(manifest.name)
    if explicit is not None and explicit != consistency:
        raise ValueError(f'{manifest.name}: its config says consistency {explicit}, the dataset records {consistency}')
    return consistency


def explicit_consistency(name: str) -> float | None:
    """The population_consistency key of configs/datasets/<name>.json; None without the file or the key."""
    path = DATASET_CONFIGS / f'{name}.json'
    if not path.exists():
        return None
    value = json.loads(path.read_text()).get('population_consistency')
    return None if value is None else float(value)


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


def tuned_prior(raw, bodies: list[str], rows: pd.DataFrame, data: dict, fit, n_folds: int):
    """raw scaled by the tau and noise scale of an inner cross-validation over these training bodies (fit: the
    population fit of raw's kind), and the tuning record (prior_strength.tune_prior)."""
    inner = fold_split(rows[rows['body_id'].isin(bodies)], n_folds)
    record = tune_prior(bodies, inner, data, fit)
    label = f'{raw.label}; tau {record["tau"]:g}, noise scale {record["noise_scale"]:g}'
    return raw.scaled(record['tau'], record['noise_scale'], label=label), record


def tuned_prior_per_k(raw, bodies: list[str], rows: pd.DataFrame, data: dict, fit, n_folds: int, ks):
    """The residual prior raw with a tau and noise scale per K of ks and per DOF (prior_strength.tune_prior_per_k),
    and the record."""
    inner = fold_split(rows[rows['body_id'].isin(bodies)], n_folds)
    record = tune_prior_per_k(bodies, inner, data, fit, tuple(ks), per_dof=True)
    strengths = {k: (t['tau'], t['noise_scale']) for k, t in record['per_k'].items()}
    return raw.scaled_per_k(strengths), record


@dataclass
class FoldData:
    """One dataset loaded for the fold scheme: the fold and skin family of each body, and per body its trials,
    targets, training rows and tuning data (holds in order)."""

    folder: Path
    manifest: dataset.Manifest
    rows: pd.DataFrame
    fold_of: dict[str, int]
    family_of: dict[str, str]
    trials: dict
    targets: dict
    train_rows: dict
    data: dict
    basis: FlexionBasis

    @property
    def bodies(self) -> list[str]:
        return sorted(self.fold_of)

    def spline_fit(self, train: list[str], label: str):
        return fit_population([self.train_rows[b] for b in train], self.basis, RIDGE, label=label)[0]

    def residual_fit(self, ks_fit):
        """The population fit of a residual prior for these K (prior_strength.PriorFit)."""
        orders = {b: d.order for b, d in self.data.items()}
        return lambda train, label: fit_residual_prior(train, self.train_rows, orders, ks_fit, self.basis, RIDGE, label)


def load_fold_data(folder: Path, n_folds: int = N_FOLDS) -> FoldData:
    """Read a dataset and make every body's targets once (fold_split for the folds)."""
    manifest = dataset.read_manifest(folder)
    rows = manifest.shards
    fold_of = fold_split(rows, n_folds)
    family_of = {b: skin_family(m) for b, m in rows.drop_duplicates('body_id').set_index('body_id')['family'].items()}
    bodies = sorted(fold_of)
    logger.info('%s: targets of %d bodies', manifest.name, len(bodies))
    trials = {b: body_trials(folder, rows, b) for b in bodies}
    targets = {b: body_targets(trials[b]) for b in bodies}
    train_rows = {b: training_rows(b, targets[b]) for b in bodies}
    data = {b: tuning_body(b, trials[b], targets[b]) for b in bodies}
    return FoldData(Path(folder), manifest, rows, fold_of, family_of, trials, targets, train_rows, data, FlexionBasis())


def tune_holds(ks: tuple[int, ...]) -> tuple[int, ...]:
    """The K that get their own tau in rows A and B: the run's K and the preview's curve K."""
    return tuple(sorted({*ks, CURVE_HOLDS}))


def row_a_prior(d: FoldData, train: list[str], tag: str, ks: tuple[int, ...], n_folds: int = N_FOLDS):
    """Row A of a fold: the residual prior on these train bodies of every mix, tau tuned per K; (prior, the fit
    as made, the tuning record)."""
    fit = d.residual_fit(range(max(tune_holds(ks)) + 1))
    raw = fit(train, f'{ROWS["A"]}: {tag}')
    prior, tuning = tuned_prior_per_k(raw, train, d.rows, d.data, fit, n_folds, tune_holds(ks))
    return prior, raw, tuning


def dataset_errors(folder: Path, ks: tuple[int, ...], n_folds: int = N_FOLDS) -> tuple[pd.DataFrame, dict]:
    """Per-frame errors of every body of one dataset, each tested in its fold, and its record (folds, fits,
    tuning)."""
    d = load_fold_data(folder, n_folds)
    manifest, rows, fold_of, family_of = d.manifest, d.rows, d.fold_of, d.family_of
    bodies, trials, targets, train_rows, data = d.bodies, d.trials, d.targets, d.train_rows, d.data
    tune_ks = tune_holds(ks)
    residual = d.residual_fit(range(max(tune_ks) + 1))
    parts, folds = [], []
    for fold in sorted(set(fold_of.values())):
        test = [b for b in bodies if fold_of[b] == fold]
        train = [b for b in bodies if fold_of[b] != fold]
        tag = f'{manifest.name}, fold {fold}'
        raw_s, fit_s = fit_population(
            [train_rows[b] for b in train], d.basis, RIDGE, label=f'{ROWS["A-spline"]}: {tag}'
        )
        priors = {'A-untuned': raw_s.scaled(1.0, 1.0, label=f'{ROWS["A-untuned"]}: {tag}')}
        priors['A-spline'], tuning_s = tuned_prior(raw_s, train, rows, data, d.spline_fit, n_folds)
        priors['A'], raw_a, tuning_a = row_a_prior(d, train, tag, ks, n_folds)
        priors_b, fits_b, tuning_b = {}, {}, {}
        for family in sorted({family_of[b] for b in test}):
            mine = [b for b in train if family_of[b] == family]
            raw_b = residual(mine, f'{ROWS["B"]} {family}: {tag}')
            fits_b[family] = {'train_bodies': mine, 'per_k': raw_b.info}
            priors_b[family], tuning_b[family] = tuned_prior_per_k(raw_b, mine, rows, data, residual, n_folds, tune_ks)
        for body in test:
            meta = {'family': family_of[body], 'fold': fold, 'body_id': body}
            run = {
                row: renamed(preview_body(prior, trials[body], ks, targets=targets[body])['errors'], row)
                for row, prior in (*priors.items(), ('B', priors_b[family_of[body]]))
            }
            parts.append(run['A-untuned'].assign(**meta))  # kabsch and holds only come from this call
            parts.append(oracle_rows(targets[body]).assign(**meta))
            parts += [run[row][run[row]['row'] == row].assign(**meta) for row in ('A', 'B', 'A-spline')]
        folds.append(
            {
                'fold': fold,
                'test_bodies': test,
                'fits': {
                    'A-spline': {**fit_s, 'train_bodies': train},
                    'A': {'train_bodies': train, 'per_k': raw_a.info},
                    'B': fits_b,
                },
                'tuning': {'A-spline': tuning_s, 'A': tuning_a, 'B': tuning_b},
            }
        )
    consistency = manifest_consistency(manifest)
    explicit = explicit_consistency(manifest.name)
    errors = pd.concat(parts, ignore_index=True).assign(
        dataset=manifest.name, generator=manifest.config['generator'], consistency=consistency
    )
    record = {
        'name': manifest.name,
        'folder': str(folder),
        'label': manifest.config['label'],
        'generator': manifest.config['generator'],
        'consistency': consistency,
        'consistency_explicit': explicit,
        'config_hash': manifest.config_hash,
        'folds': folds,
    }
    columns = ['motion', 'method', 'row', 'holds', 'frame', 'flags', 'first_pass_flexion_deg', *DOFS]
    return errors[[*KEYS, 'family', 'fold', 'body_id', *columns]], record


def oracle_rows(targets: dict) -> pd.DataFrame:
    """Per-frame errors of one body's oracle floor (CALIB_ORACLE), in the columns of renamed()."""
    model = oracle_floor(targets)
    parts = []
    for motion, t in targets.items():
        if motion == HOLDS_MOTION:
            continue
        B = model.correct(t.K, t.flexion_deg)
        errors = knee_errors(inv_T(B['FEMUR']) @ B['TIBIA'], t)
        columns = {'motion': motion, 'method': ORACLE, 'row': '', 'holds': 0, 'frame': t.frames, 'flags': ''}
        parts.append(pd.DataFrame({**columns, 'first_pass_flexion_deg': t.flexion_deg, **{d: errors[d] for d in DOFS}}))
    return pd.concat(parts, ignore_index=True)


def holds_saved_rows(table: pd.DataFrame, rows: tuple[str, ...] = ('A', 'B'), ks: tuple[int, ...] = (0, 1)):
    """holds_saved.csv (module docstring), from table_rows."""
    flex = table[table['dof'] == 'flexion_deg']
    out = []
    for key, part in flex.groupby([*KEYS, 'family'], sort=False):
        holds_only = part[part['method'] == 'holds_only'].set_index('holds')['median_abs'].sort_index()
        largest = int(holds_only.index.max())
        first_gain = holds_only.get(0, np.nan) - holds_only.get(1, np.nan)
        for row in rows:
            for k in ks:
                mine = part[(part['method'] == 'prior_holds') & (part['row'] == row) & (part['holds'] == k)]
                if mine.empty:
                    continue
                median = float(mine['median_abs'].iloc[0])
                fraction = (holds_only.get(0, np.nan) - median) / first_gain if k == 0 else np.nan
                reach = [int(h) for h, v in holds_only.items() if v <= median]
                need = min(reach) if reach else None
                out.append(
                    {
                        **dict(zip([*KEYS, 'family'], key, strict=True)),
                        'row': row,
                        'holds': k,
                        'median_abs': median,
                        'rmse_abs': float(mine['rmse_abs'].iloc[0]),
                        'holds_only_needs': np.nan if need is None else need,
                        'holds_only_needs_text': f'> {largest}' if need is None else str(need),
                        'holds_saved': np.nan if need is None else need - k,
                        'fraction_of_first_hold': float(fraction),
                    }
                )
    return pd.DataFrame(out)


def holds_saved_section(saved: pd.DataFrame, names: list[str], families: list[str]) -> list[str]:
    """Markdown of holds_saved.csv, the main family first."""
    lines = [
        '## Holds saved (flexion, all frames)',
        '',
        'For rows A and B at K = 0 and 1: the smallest K of this run at which holds only reaches the same median '
        '|flexion error|, and the holds saved (that K minus the row\'s K; "> 5": never within the run). At K = 0 also '
        'the fraction of the first hold\'s gain, (holds only K0 - row) / (holds only K0 - holds only K1), unrounded '
        'medians; negative: worse than holds only. RMSE for reference (holds saved is defined on the median).',
        '',
        '| dataset | family | row | K | median (deg) | RMSE (deg) | holds only needs K | holds saved '
        '| fraction of the first hold |',
        '|---|---|---|---|---|---|---|---|---|',
    ]
    for family in families:
        for name in names:
            for r in saved[(saved['dataset'] == name) & (saved['family'] == family)].itertuples(index=False):
                gain = '' if np.isnan(r.holds_saved) else f'{int(r.holds_saved)}'
                fraction = '' if np.isnan(r.fraction_of_first_hold) else f'{100 * r.fraction_of_first_hold:.0f} %'
                lines.append(
                    f'| {name} | {family} | {r.row} | {r.holds} | {r.median_abs:.2f} | {r.rmse_abs:.2f} '
                    f'| {r.holds_only_needs_text} | {gain if gain else r.holds_only_needs_text} | {fraction} |'
                )
    return [*lines, '']


def tau_rows(records: list[dict]) -> pd.DataFrame:
    """tau.csv: the chosen tau and noise scale per dataset, fold, row, (row B) family and (rows A, B) K."""
    out = []
    for r in records:
        base = {'dataset': r['name'], 'generator': r['generator'], 'consistency': r['consistency']}
        for f in r['folds']:
            tunings = [
                ('A-spline', '', np.nan, f['tuning']['A-spline']),
                *(('A', '', k, t) for k, t in f['tuning']['A']['per_k'].items()),
                *(('B', fam, k, t) for fam, rec in f['tuning']['B'].items() for k, t in rec['per_k'].items()),
            ]
            for row, family, k, t in tunings:
                here = {'fold': f['fold'], 'row': row, 'family': family, 'holds': k}
                per_dof = t.get('per_dof') or {'': {}}
                for dof, d in per_dof.items():
                    out.append({**base, **here, 'dof': dof, **{c: d.get(c, t.get(c)) for c in TAU_COLUMNS}})
    return pd.DataFrame(out)


GROUP = [*KEYS, 'family', 'method', 'row', 'holds']


def rmse(values: np.ndarray) -> float:
    """sqrt(mean of squared values) over the finite ones; NaN if none."""
    values = values[np.isfinite(values)]
    return float(np.sqrt(np.mean(np.square(values)))) if len(values) else np.nan


def table_rows(errors: pd.DataFrame) -> pd.DataFrame:
    """Median, p95 and RMSE of |error| per dataset, family, method, row, K and DOF, pooled over the test bodies of
    every fold and their motions, flagged frames included and excluded."""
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
                    'rmse_abs': rmse(values),
                    'n_frames': n,
                    'median_abs_in_band': median_in,
                    'p95_abs_in_band': p95_in,
                    'rmse_abs_in_band': rmse(values[~flagged]),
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


def verdict_rows(table: pd.DataFrame, per_body: pd.DataFrame, reference: str = 'holds_only') -> pd.DataFrame:
    """Each prior row with K extra holds against the reference, per dataset, family and DOF: conditions (a) to
    (c) of the clear margin, and clear_both (flexion and varus). reference: 'holds_only' (with the same K) or
    'kabsch' (no correction)."""
    if reference not in ('holds_only', 'kabsch'):
        raise ValueError(f'reference {reference!r}, expected holds_only or kabsch')
    tab = table.set_index([*GROUP, 'dof']).sort_index()
    body = per_body.set_index([*GROUP, 'dof', 'body_id'])['median_abs'].sort_index()
    out = []
    candidates = table[table['method'] == 'prior_holds'][[*GROUP, 'dof']].drop_duplicates()
    for c in candidates.itertuples(index=False):
        key = (c.dataset, c.generator, c.consistency, c.family, 'prior_holds', c.row, c.holds, c.dof)
        ref_k = c.holds if reference == 'holds_only' else 0
        ref = (c.dataset, c.generator, c.consistency, c.family, reference, '', ref_k, c.dof)
        mine, theirs = body.loc[key], body.loc[ref]
        wins, n = int((mine < theirs.reindex(mine.index)).sum()), len(mine)
        median, ref_median = tab.loc[key, 'median_abs'], tab.loc[ref, 'median_abs']
        p95, ref_p95 = tab.loc[key, 'p95_abs'], tab.loc[ref, 'p95_abs']
        row = {
            **{k: getattr(c, k) for k in (*KEYS, 'family', 'row', 'holds', 'dof')},
            'median_abs': median,
            'reference_median_abs': ref_median,
            'ratio': median / ref_median,
            'p95_abs': p95,
            'reference_p95_abs': ref_p95,
            'rmse_abs': tab.loc[key, 'rmse_abs'],
            'reference_rmse_abs': tab.loc[ref, 'rmse_abs'],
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
        for row in TABLE_ROWS:
            hits = verdicts[(verdicts['generator'] == generator) & (verdicts['row'] == row) & verdicts['clear_both']]
            hit = hits.sort_values(['consistency', 'holds']).head(1)
            out[generator][row] = (
                None
                if hit.empty
                else {'consistency': float(hit['consistency'].iloc[0]), 'holds': int(hit['holds'].iloc[0])}
            )
    return out


def sanity(verdicts: pd.DataFrame, datasets: list[str], family: str = MAIN_FAMILY) -> dict:
    """At consistency 0 the prior must add nothing over holds only (user, 2026-12-18): no clear win of a row of
    TABLE_ROWS for the main family, on the given datasets (those with an explicit consistency of 0). Clear wins of
    the other families are listed too; they do not decide. No dataset: ok is None (no sanity row)."""
    if not datasets:
        return {'ok': None, 'family': family, 'datasets': []}
    zero = verdicts[verdicts['dataset'].isin(datasets) & verdicts['row'].isin(TABLE_ROWS) & verdicts['clear_both']]

    def hits(part: pd.DataFrame) -> list[dict]:
        found = part[['dataset', 'family', 'row', 'holds']].drop_duplicates().to_dict('records')
        return [{k: _plain(v) for k, v in h.items()} for h in found]

    main = hits(zero[zero['family'] == family])
    return {
        'ok': not main,
        'family': family,
        'datasets': list(datasets),
        'clear_wins_at_consistency_0': main,
        'secondary_clear_wins_at_consistency_0': hits(zero[zero['family'] != family]),
    }


def _plain(value):
    return value.item() if isinstance(value, np.generic) else value


def _cell(median: float, p95: float, rmse_value: float) -> str:
    return f'{median:.2f} / {p95:.2f} / {rmse_value:.2f}'


def method_name(method: str, row: str, holds: int) -> str:
    """Readable method name of a table row."""
    extra = 'reference hold' + (f' + {holds} extra' if holds else ' only')
    return {
        'kabsch': 'plain Kabsch',
        'prior_holds': f'{ROWS.get(row, "")}, {extra}',
        'holds_only': f'holds only, {extra}',
        ORACLE: f'oracle floor ({CALIB_ORACLE}, never a result)',
    }[method]


def family_section(table: pd.DataFrame, verdicts: pd.DataFrame, family: str, names: list[str]) -> list[str]:
    """Markdown of one test family: per DOF and frame set, median / p95 / RMSE of |error| (deg), datasets side by side;
    then the verdicts."""
    order = {'kabsch': 0, 'holds_only': 1, 'prior_holds': 2, ORACLE: 3}
    table = table[(table['family'] == family) & (table['row'].isin(TABLE_ROWS) | (table['row'] == ''))]
    verdicts = verdicts[verdicts['family'] == family]
    methods = (
        table[['method', 'row', 'holds']]
        .drop_duplicates()
        .assign(o=lambda d: d['method'].map(order), h=lambda d: np.where(d['method'] == ORACLE, 99, d['holds']))
        .sort_values(['h', 'o', 'row'])
    )
    cells_of = table.set_index(['dataset', 'method', 'row', 'holds', 'dof'])
    lines = []
    for dof in DOFS:
        for suffix, title in (('', 'all frames, flagged included'), ('_in_band', 'flagged frames excluded')):
            lines += [f'### {family}: {dof[:-4]} |error| (deg), median / p95 / RMSE, {title}', '']
            lines += ['| method | ' + ' | '.join(names) + ' |', '|---|' + '---|' * len(names)]
            for m in methods.itertuples(index=False):
                cells = []
                for name in names:
                    key = (name, m.method, m.row, m.holds, dof)
                    if key not in cells_of.index:
                        cells.append('')
                        continue
                    h = cells_of.loc[key]
                    cell = _cell(h[f'median_abs{suffix}'], h[f'p95_abs{suffix}'], h[f'rmse_abs{suffix}'])
                    if suffix and h['n_flagged']:
                        cell += f' ({h["n_flagged"]} of {h["n_frames"]} flagged)'
                    cells.append(cell)
                lines.append(f'| {method_name(m.method, m.row, m.holds)} | ' + ' | '.join(cells) + ' |')
            lines.append('')
    title = f'### {family}: clear margin, prior + K extra holds against holds only with K extra holds'
    return [*lines, *verdict_table(verdicts, names, title, 'holds only'), '']


def verdict_table(verdicts: pd.DataFrame, names: list[str], title: str, against: str) -> list[str]:
    """Markdown of the clear-margin verdicts of one family, datasets in the order of names."""
    lines = [
        title,
        '',
        f'| dataset | row | K | flexion ratio | flexion p95 (prior / {against}) | flexion RMSE (prior / {against}) '
        f'| flexion wins | varus ratio | varus p95 (prior / {against}) | varus RMSE (prior / {against}) | varus wins '
        '| clear |',
        '|---|---|---|---|---|---|---|---|---|---|---|---|',
    ]
    wide = verdicts.set_index(['dataset', 'row', 'holds', 'dof'])
    for name in names:
        for row in TABLE_ROWS:
            for k in sorted(verdicts.loc[verdicts['dataset'] == name, 'holds'].unique()):
                if (name, row, k, DOFS[0]) not in wide.index:
                    continue
                f, v = wide.loc[(name, row, k, DOFS[0])], wide.loc[(name, row, k, DOFS[1])]
                lines.append(
                    f'| {name} | {row} | {k} | {f["ratio"]:.2f} | {f["p95_abs"]:.2f} / {f["reference_p95_abs"]:.2f} '
                    f'| {f["rmse_abs"]:.2f} / {f["reference_rmse_abs"]:.2f} | {f["wins"]} of {f["n_bodies"]} bodies '
                    f'| {v["ratio"]:.2f} | {v["p95_abs"]:.2f} / {v["reference_p95_abs"]:.2f} '
                    f'| {v["rmse_abs"]:.2f} / {v["reference_rmse_abs"]:.2f} | {v["wins"]} of {v["n_bodies"]} bodies '
                    f'| {"yes" if f["clear_both"] else "no"} |'
                )
    return lines


def tau_section(taus: pd.DataFrame, names: list[str], family: str) -> list[str]:
    """Markdown: the chosen tau (noise scale) per dataset and fold: A-spline one per fold; rows A and B of the main
    family one per K and DOF, flexion and varus shown (the other DOFs and families of row B in tau.csv)."""
    lines = [
        '## Prior strength: chosen tau (noise scale) per fold',
        '',
        f'Inner cross-validation over each row\'s training bodies only; tau grid {TAU_GRID[0]:g} to {TAU_GRID[-1]:g} '
        f'({len(TAU_GRID)} values), noise scale grid {NOISE_GRID[0]:g} to {NOISE_GRID[-1]:g} ({len(NOISE_GRID)}); '
        'A-spline: one tau, objective median |flexion| + median |varus| error of prior + K holds averaged over '
        f'K = {", ".join(map(str, TUNE_HOLDS))}. Rows A and B: one tau per K and DOF, the grid value with the lowest '
        'median |error| of that DOF at that K (flexion and varus here, all six DOFs in tau.csv). '
        f'* at a grid edge; "untuned": too few bodies for an inner split. Row B: {family} only here.',
        '',
    ]

    def cell(t) -> str:
        if not t['tuned']:
            return 'untuned'
        return f'{t["tau"]:g} ({t["noise_scale"]:g})' + ('*' if t['at_grid_edge'] else '')

    folds = sorted(taus['fold'].unique())
    lines += [
        '| dataset | row | K | DOF | ' + ' | '.join(f'fold {f}' for f in folds) + ' |',
        '|---|---|---|---|' + '---|' * len(folds),
    ]
    shown = taus[((taus['row'] != 'B') | (taus['family'] == family)) & taus['dof'].isin(['', *DOFS])]
    for name in names:
        part = shown[shown['dataset'] == name]
        for (row, k, dof), here in part.groupby(['row', 'holds', 'dof'], sort=False, dropna=False):
            pick = {r.fold: r._asdict() for r in here.itertuples(index=False)}
            cells = [cell(pick[f]) if f in pick else '' for f in folds]
            k_text = 'all' if pd.isna(k) else str(int(k))
            lines.append(f'| {name} | {row} | {k_text} | {dof[:-4] if dof else "all"} | ' + ' | '.join(cells) + ' |')
    return [*lines, '', *edge_lines(taus), '']


def edge_counts(taus: pd.DataFrame) -> dict:
    """row -> choices (tuned ones: per fold, and per K for rows A and B), how many with tau at a grid edge, the
    noise scale at one, either; row B pools its families."""
    out = {}
    for row, part in taus[taus['tuned'].fillna(False).astype(bool)].groupby('row', sort=False):
        out[row] = {
            'choices': len(part),
            'tau_at_edge': int(part['tau_at_edge'].astype(bool).sum()),
            'noise_at_edge': int(part['noise_at_edge'].astype(bool).sum()),
            'at_grid_edge': int(part['at_grid_edge'].astype(bool).sum()),
        }
    return out


def edge_lines(taus: pd.DataFrame) -> list[str]:
    """Markdown bullets of edge_counts."""
    return [
        f'- Row {row}: tau at a grid edge in {c["tau_at_edge"]} of {c["choices"]} choices, the noise scale in '
        f'{c["noise_at_edge"]}, either in {c["at_grid_edge"]}.'
        for row, c in edge_counts(taus).items()
    ]


def markdown(
    table: pd.DataFrame,
    verdicts: pd.DataFrame,
    record: dict,
    taus: pd.DataFrame,
    kabsch: pd.DataFrame,
    saved: pd.DataFrame,
) -> str:
    """table.md: the main family with the sanity row and first clear wins, the secondary families, the tau per
    fold, and prior + K against plain Kabsch."""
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
        'are fitted once per fold and row. Rows A and B: the residual prior, prior + K holds = the straight lines '
        'between the holds plus a learned residual (tau -> 0: holds only). Row B is an upper bound: its prior is '
        'trained on the test family only. Row A-spline: the spline posterior of the same training bodies as A. '
        'Rows A, B and A-spline are scaled by tau and the noise scale, chosen per fold by inner cross-validation '
        'over their training bodies (rows A and B: per K and per DOF). Row A-untuned (spline, tau = 1) is in the CSV '
        'files only.',
        f'Cells: median / p95 / RMSE of |error|. The oracle floor ({CALIB_ORACLE}, never a result) is a least-squares '
        'fit: compare against it on RMSE and p95, not the median.',
        f'Clear when, for flexion and varus: median at most {MARGIN} x holds only, p95 not larger, and the prior '
        f'wins in at least {WIN_SHARE:.0%} of the test bodies pooled over the folds (per-body median over its '
        'motions). All frames.',
        '',
        f'## Main table: {main}',
        '',
        *family_section(table, verdicts, main, names),
    ]
    s = record['sanity']
    if s['ok'] is not None:
        lines += [
            f'Sanity ({main}, explicit consistency 0: {", ".join(s["datasets"])}; rows {", ".join(TABLE_ROWS)}; no '
            f'clear win): {"passed" if s["ok"] else "FAILED"}.'
        ]
    if s.get('secondary_clear_wins_at_consistency_0'):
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
    lines += ['', *holds_saved_section(saved, names, [main, *secondary])]
    lines += ['', *tau_section(taus, names, main)]
    title = '## Prior + K extra holds against plain Kabsch, every family pooled'
    lines += [*verdict_table(kabsch, names, title, 'Kabsch'), '']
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
    pooled = errors.assign(family='all')
    kabsch = verdict_rows(table_rows(pooled), per_body_rows(pooled), reference='kabsch')
    taus = tau_rows(records)
    saved = holds_saved_rows(table)
    record = {
        'label': run_label(records),
        'family': family,
        'families': [family, *(f for f in families if f != family)],
        'holds_k_asked': list(ks),
        'extra_hold_order_deg': list(EXTRA_HOLD_ORDER_DEG),
        'rows': ROWS,
        'rule': {'median_ratio_at_most': MARGIN, 'p95': 'not larger than holds only', 'win_share_at_least': WIN_SHARE},
        'prior_strength': {
            'tau_grid': list(TAU_GRID),
            'noise_grid': list(NOISE_GRID),
            'holds_k': list(TUNE_HOLDS),
            'objective': 'mean over K of median |flexion error| + median |varus error|, deg, pooled',
        },
        'split': {'folds': N_FOLDS, 'seed': SPLIT_SEED, 'stratified_by': 'mix', 'every_body_tested_once': True},
        'table_rows': list(TABLE_ROWS),
        'grid_edges': edge_counts(taus),
        'command': command,
        'git_commit': git_commit,
        'git_dirty': git_dirty,
        'datasets': records,
        'sanity': sanity(verdicts, [r['name'] for r in records if r['consistency_explicit'] == 0.0], family),
        'first_clear': first_clear(verdicts, family),
        'files': list(FILES),
    }
    out.mkdir(parents=True, exist_ok=True)
    errors.to_csv(out / 'errors.csv', index=False)
    per_body.to_csv(out / 'per_body.csv', index=False)
    table.to_csv(out / 'table.csv', index=False)
    verdicts.to_csv(out / 'verdicts.csv', index=False)
    kabsch.to_csv(out / 'kabsch_verdicts.csv', index=False)
    taus.to_csv(out / 'tau.csv', index=False)
    saved.to_csv(out / 'holds_saved.csv', index=False)
    (out / 'table.md').write_text(markdown(table, verdicts, record, taus, kabsch, saved))
    (out / CONSISTENCY_JSON).write_text(json.dumps(record, indent=2, default=_plain) + '\n')
    return out
