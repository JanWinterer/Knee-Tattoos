"""Error against K holds (M8c step 6), drawn from the saved results of python -m calibrated_kabsch consistency
(table.csv, consistency.json); nothing is computed here.

One PNG per test family, error_vs_k_<family>.png in the results folder: rows flexion and varus, columns the body
generators (SKEL, stand-in). Per consistency level, one step of a single blue ramp (darker = more consistent):
prior + K holds of row A (solid), holds only (dotted, drawn on top with hollow markers, so where it equals row A
it shows as rings on the solid line) and the oracle floor (dashed, one line across all K, as it does not depend on
K; CALIB_ORACLE, never a result). Values: RMSE of |error| (deg) over the test bodies and motions, every frame
(flagged frames included), as table.md: the oracle is a least-squares fit, so it is compared on RMSE, not the
median (user, 2026-12-18). Plain Kabsch is in table.md, not here: it would set the scale.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from matplotlib.lines import Line2D

from calibrated_kabsch.paths import CONSISTENCY_JSON
from knee_viz.plots.preview import wrapped
from knee_viz.style import LABELS, TEXT, TEXT_2, plt, style_axis

ROW = 'A'  # the main, realistic row (all families)
DOFS = ('flexion_deg', 'varus_deg')
ORACLE = 'oracle_floor'
STAT = 'rmse_abs'  # the plotted value (user, 2026-12-18: compare against the oracle on RMSE and p95)
# Ordinal blue ramp, steps 250 to 700 of the dataviz reference palette (250 is the lightest that clears 2:1 on white)
RAMP = ('#84b9f3', '#6aabf1', '#519ced', '#338ced', '#257de0', '#2370cd', '#1b64be', '#1757ac', '#0f4a96', '#0e3d7e')
GENERATORS = {'skel': 'SKEL bodies', 'standin': 'stand-in bodies (CI and no-licence fallback)'}
STYLES = {  # method -> (legend text, line style, marker face)
    'prior_holds': (f'prior + K holds (row {ROW})', '-', 'full'),
    'holds_only': ('holds only', ':', 'white'),
    ORACLE: ('oracle floor (CALIB_ORACLE, never a result)', (0, (6, 4)), None),
}


def figure_name(family: str) -> str:
    return f'error_vs_k_{family}.png'


def colour(consistency: float) -> str:
    """The ramp step of a consistency level in [0, 1]: fixed by the value, never by its rank among the levels."""
    if not 0.0 <= consistency <= 1.0:
        raise ValueError(f'consistency {consistency} outside [0, 1]')
    return RAMP[int(round(consistency * (len(RAMP) - 1)))]


def read_consistency(folder: str | Path) -> tuple[dict, pd.DataFrame]:
    """(consistency.json, table.csv) of a results folder; refused without the oracle floor rows."""
    folder = Path(folder)
    if not (folder / CONSISTENCY_JSON).exists():
        raise ValueError(f'{folder}: no {CONSISTENCY_JSON}; run python -m calibrated_kabsch consistency first')
    record = json.loads((folder / CONSISTENCY_JSON).read_text())
    table = pd.read_csv(folder / 'table.csv', keep_default_na=False, na_values={STAT: ['', 'nan']})
    if ORACLE not in set(table['method']):
        raise ValueError(f'{folder}: no {ORACLE} rows (written before the oracle floor); run the command again')
    if STAT not in table.columns:
        raise ValueError(f'{folder}: no {STAT} column (written before the RMSE); run the command again')
    return record, table


def curve(part: pd.DataFrame, method: str, row: str = '') -> pd.Series:
    """STAT by K of one method (and row) in one panel and consistency level."""
    rows = part[(part['method'] == method) & (part['row'] == row)]
    return rows.set_index('holds')[STAT].sort_index()


def draw(record: dict, table: pd.DataFrame, family: str):
    """The figure of one test family (module docstring)."""
    part = table[table['family'] == family]
    if part.empty:
        raise ValueError(f'no rows of the family {family!r}; the table has {sorted(set(table["family"]))}')
    shared = part.groupby(['generator', 'consistency'])['dataset'].unique()
    shared = shared[shared.map(len) > 1]
    if not shared.empty:  # one line per generator and level: two datasets there would merge into one zigzag
        clash = '; '.join(f'{g} at {c:g}: {", ".join(sorted(d))}' for (g, c), d in shared.items())
        raise ValueError(f'datasets share a generator and consistency level, so their curves would merge: {clash}')
    generators = [g for g in GENERATORS if g in set(part['generator'])] + sorted(
        set(part['generator']) - set(GENERATORS)
    )
    levels = sorted(set(part['consistency']))
    ks = sorted(set(part.loc[part['method'] == 'holds_only', 'holds']))
    lines = [
        record['label'],
        'RMSE of |error| over the test bodies and motions, every frame (OUT_OF_FLEX_BAND frames included), as '
        f'table.md. K = extra holds besides the 0 deg reference hold, added in the order '
        f'{", ".join(f"{d:g}" for d in record["extra_hold_order_deg"])} deg. Plain Kabsch: table.md.',
        'Oracle floor: CALIB_ORACLE, each test body\'s own best flexion curve fitted on its own test motions '
        '(in-sample), never a result; one value per dataset, drawn across all K. It is a least-squares fit in se(3) '
        'log coordinates per bone, hence RMSE here (medians and p95 in table.md); it minimises the squared twist '
        'error of each bone, not of one knee angle, so it is not a guaranteed floor for this RMSE either.',
        f'Source: table.csv of {record["command"]} (git {str(record.get("git_commit", ""))[:7]}'
        f'{", dirty" if record.get("git_dirty") else ""}).',
    ]
    lines = wrapped(lines)
    panel_h, width = 2.7, 10.0
    header = 0.9 + 0.17 * len(lines)
    height = header + panel_h * len(DOFS)
    fig, axes = plt.subplots(len(DOFS), len(generators), figsize=(width, height), sharey='row', squeeze=False)
    for col, generator in enumerate(generators):
        for r, dof in enumerate(DOFS):
            ax = axes[r, col]
            here = part[(part['generator'] == generator) & (part['dof'] == dof)]
            for c in levels:
                level = here[here['consistency'] == c]
                ink = colour(c)
                for method in ('holds_only', 'prior_holds'):
                    text, style, face = STYLES[method]
                    y = curve(level, method, ROW if method == 'prior_holds' else '')
                    if y.empty:
                        continue
                    ax.plot(
                        y.index,
                        y.values,
                        color=ink,
                        linestyle=style,
                        linewidth=2.0 if method == 'prior_holds' else 1.6,
                        marker='o',
                        markersize=4.5,
                        markerfacecolor=ink if face == 'full' else face,
                        markeredgewidth=1.2,
                        zorder=4
                        if method == 'prior_holds'
                        else 5,  # holds only on top: hollow rings on row A where equal
                    )
                floor = curve(level, ORACLE)
                if not floor.empty:
                    ax.plot([ks[0], ks[-1]], [floor.iloc[0]] * 2, color=ink, linestyle=STYLES[ORACLE][1], lw=1.2)
            style_axis(ax, f'{LABELS[dof]}: RMSE of |error| (deg)' if col == 0 else '')
            ax.set_xticks(ks)
            ax.set_ylim(bottom=0.0)
            if r == 0:
                names = ', '.join(sorted(set(here['dataset'])))
                ax.set_title(f'{GENERATORS.get(generator, generator)}\n{names}', fontsize=8, color=TEXT, loc='left')
            if r == len(DOFS) - 1:
                ax.set_xlabel('K extra holds (besides the 0 deg reference hold)', color=TEXT_2, fontsize=8)
    title = f'Error against K holds: {family} test bodies, row {ROW} (synthetic, TRACKING-ONLY)'
    add_header(fig, height, header, title, lines, levels)
    return fig


def add_header(fig, height: float, header: float, title: str, lines: list[str], levels: list[float]) -> None:
    """Title, label lines and two legends (colour = consistency level, line style = method) above the panels."""
    fig.tight_layout(rect=(0, 0, 1, 1.0 - header / height))
    inch = 1.0 / height
    fig.suptitle(title, x=0.01, y=1.0 - 0.1 * inch, ha='left', va='top', fontsize=11, color=TEXT)
    for i, line in enumerate(lines):
        fig.text(0.01, 1.0 - (0.38 + 0.17 * i) * inch, line, fontsize=7, color=TEXT_2, va='top')
    top = 0.42 + 0.17 * len(lines)
    by_level = [
        Line2D([], [], color=colour(c), lw=2.0, marker='o', markersize=4.5, label=f'consistency {c:g}') for c in levels
    ]
    by_method = [
        Line2D(
            [],
            [],
            color=TEXT_2,
            lw=1.6,
            linestyle=style,
            marker=None if face is None else 'o',
            markersize=4.5,
            markerfacecolor=TEXT_2 if face == 'full' else face,
            label=text,
        )
        for text, style, face in STYLES.values()
    ]
    for k, handles in enumerate((by_level, by_method)):
        fig.legend(
            handles=handles,
            loc='upper left',
            bbox_to_anchor=(0.01, 1.0 - (top + 0.24 * k) * inch),
            fontsize=8,
            frameon=False,
            ncol=len(handles),
            handlelength=2.4,
            columnspacing=1.6,
            borderaxespad=0.0,
        )


def write_consistency_figures(folder: str | Path) -> list[Path]:
    """error_vs_k_<family>.png for every test family of the results folder, the main family first."""
    folder = Path(folder)
    record, table = read_consistency(folder)
    written = []
    for family in record['families']:
        fig = draw(record, table, family)
        path = folder / figure_name(family)
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(path)
    return written
