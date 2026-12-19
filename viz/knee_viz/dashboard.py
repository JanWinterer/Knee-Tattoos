"""The dashboard (M14 step 5): one offline HTML page from saved results only.

Panels: summary (the STORY.md findings and the labels), the learning viewer (inlined as an iframe), error vs K for
all six DOFs and the joint centre (with the angle-space floor where it exists: flexion, varus, IE), error by
knee-angle band, coverage per K, old layout against strict placement, and the STA-off control. Every number comes
from the fold models on their own test bodies; nothing is fitted or simulated here.
"""

from __future__ import annotations

import base64
import html
import io
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from knee_viz.plots import compare
from knee_viz.style import plt
from knee_viz.viewers import learning, page

LABELS = ('SYNTHETIC', 'ASSUMED amplitudes', 'TRACKING-ONLY')
PANELS = ('summary', 'viewer', 'six_dof', 'bands', 'coverage', 'old_vs_strict', 'sta_off')
ERROR_COLUMNS = ['dataset', 'motion', 'method', 'holds', 'flexion_deg']


@dataclass
class DashboardInputs:
    """Saved result folders the page is built from."""

    learning: Path  # python -m calibrated_kabsch learning output (predictions/, mesh/)
    e0: Path  # runner folder with old and strict datasets and the oracle_angle floor (e0_strict)
    coverage: Path | None  # runner folder with predictive-sd coverage rows (e0_strict_coverage); None: panel says so
    sta_off: Path | None  # runner folder with the strict dataset and its STA-off twin (e0_strict_sta_off); None: same
    story: Path | None  # docs/plan/STORY.md; None: the summary panel says the findings are not shown (stand-in demo)
    dataset: str = 'skel_pop32_strict_c00'
    title: str = 'Knee tattoos: what does the skin tell us about the bone?'
    note: str = ''  # extra line under the labels (the stand-in demo says what it is)


def latest(folder: Path) -> Path:
    """The newest runner output <folder>/<hash>/ (by run.json time)."""
    runs = sorted(folder.glob('*/run.json'), key=lambda p: p.stat().st_mtime)
    if not runs:
        raise ValueError(
            f'{folder}: no runner output (<hash>/run.json); run python -m calibrated_kabsch.experiments run'
        )
    return runs[-1].parent


def story_points(path: Path) -> tuple[str, list[str]]:
    """The limit paragraph and the numbered findings of STORY.md, as HTML (only **bold** kept)."""
    text = path.read_text()

    def section(name: str) -> str:
        m = re.search(rf'^## {re.escape(name)}\n(.*?)(?=^## |\Z)', text, re.S | re.M)
        if not m:
            raise ValueError(f'{path}: no section "## {name}"')
        return m.group(1).strip()

    def md(s: str) -> str:
        return re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', html.escape(s))

    points = re.findall(r'^\d+\. (.+)$', section('Findings so far'), re.M)
    if not points:
        raise ValueError(f'{path}: no numbered findings')
    return md(section('The limit')), [md(p) for p in points]


def png(fig) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', dpi=110)
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode()


def optional(folder: Path | None, draw, what: str):
    """The figure of a runner folder's summary.csv, or a panel saying that this run has none."""
    if folder is None:
        return compare.empty_figure(what, f'no {what} run given', 'Source: none.')
    return draw(pd.read_csv(folder / 'summary.csv'), compare.describe(folder))


def figures(inputs: DashboardInputs) -> dict[str, tuple[str, str]]:
    """Panel id: (title, base64 PNG) for the five figure panels."""
    for folder in (inputs.e0, inputs.coverage, inputs.sta_off):
        if folder is not None:
            compare.run_record(folder)
    e0_summary = pd.read_csv(inputs.e0 / 'summary.csv')
    floor = compare.pooled(
        e0_summary[
            (e0_summary['dataset'] == inputs.dataset)
            & (e0_summary['method'] == 'oracle_angle')
            & (e0_summary['kind'] == 'band')
            & (e0_summary['band'] == 'all')
        ],
        ['dof'],
    )
    index, six = compare.six_dof_table(inputs.learning)
    if index['dataset'] != inputs.dataset:
        raise ValueError(
            f'{inputs.learning}: learning files of {index["dataset"]}, the dashboard shows {inputs.dataset}'
        )
    learning_source = f'Source: learning files {inputs.learning.name} ({index["config_hash"][:12]}), every test motion.'
    errors = pd.read_csv(inputs.e0 / 'errors.csv', usecols=ERROR_COLUMNS)
    return {
        'six_dof': (
            'Error vs K: all six DOFs and the knee joint centre (IE, translations, joint centre: diagnostic display, not a result)',
            png(
                compare.six_dof_figure(index, six, floor, f'{learning_source} Floor: {compare.describe(inputs.e0)[8:]}')
            ),
        ),
        'bands': (
            'Error by knee-angle band',
            png(compare.band_figure(e0_summary, inputs.dataset, compare.describe(inputs.e0))),
        ),
        'coverage': (
            'Coverage of the uncertainty bands per K',
            png(optional(inputs.coverage, compare.coverage_figure, 'coverage')),
        ),
        'old_vs_strict': (
            'Old layout against strict placement',
            png(compare.old_vs_strict_figure(errors, compare.describe(inputs.e0))),
        ),
        'sta_off': ('STA-off control', png(optional(inputs.sta_off, compare.sta_off_figure, 'STA-off control'))),
    }


CSS = """
body{font-family:-apple-system,Helvetica,Arial,sans-serif;margin:0;background:#fafafa;color:#191919}
header{padding:16px 24px;background:#fff;border-bottom:1px solid #e6e6e6}
h1{font-size:20px;margin:0 0 8px} h2{font-size:15px;margin:0 0 8px}
.labels span{display:inline-block;background:#191919;color:#fff;font-size:12px;font-weight:600;padding:3px 8px;
margin-right:6px;border-radius:3px}
.note{font-size:12px;color:#666;margin-top:6px}
section{background:#fff;margin:16px 24px;padding:14px 18px;border:1px solid #e6e6e6;border-radius:6px}
section img{width:100%;max-width:1320px;display:block}
iframe{width:100%;height:860px;border:1px solid #e6e6e6}
li{margin-bottom:6px;line-height:1.4} p{line-height:1.4}
"""


def dashboard_html(inputs: DashboardInputs) -> str:
    """The page text (module docstring)."""
    viewer = page.inline_page(learning.TEMPLATE, learning.VARIABLE, learning.learning_payload(inputs.learning))
    if inputs.story is None:
        summary = (
            '<p class="note">Not shown: the findings of STORY.md are results on the SKEL bodies (make demo-skel); '
            'this run does not reproduce them. Research prototype, not clinically valid.</p>'
        )
    else:
        limit, points = story_points(inputs.story)
        summary = (
            f'<p>{limit}</p><ol>{"".join(f"<li>{p}</li>" for p in points)}</ol>'
            '<p class="note">From STORY.md. Every number on this page comes from fold models on their own test bodies '
            '(4-fold split by body). Research prototype, not clinically valid.</p>'
        )
    panels = [
        f'<section id="summary"><h2>Summary</h2>{summary}</section>',
        '<section id="viewer"><h2>Learning viewer: truth, Kabsch, holds only, prior + holds</h2>'
        f'<iframe title="learning viewer" srcdoc="{html.escape(viewer, quote=True)}"></iframe></section>',
    ]
    for key, (title, data) in figures(inputs).items():
        panels.append(
            f'<section id="{key}"><h2>{html.escape(title)}</h2><img alt="{html.escape(title)}" src="data:image/png;base64,{data}"></section>'
        )
    labels = ''.join(f'<span>{label}</span>' for label in LABELS)
    note = f'<div class="note">{html.escape(inputs.note)}</div>' if inputs.note else ''
    return (
        f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(inputs.title)}</title>'
        f'<style>{CSS}</style></head><body><header><h1>{html.escape(inputs.title)}</h1>'
        f'<div class="labels">{labels}</div>'
        f'<div class="note">Dataset {html.escape(inputs.dataset)}. Simulated skin on simulated bodies; ASSUMED artefact '
        'amplitudes; oracle reference-hold calibration and simulator holds (TRACKING-ONLY).</div>'
        f'{note}</header>{"".join(panels)}</body></html>'
    )


def write_dashboard(inputs: DashboardInputs, out: str | Path) -> Path:
    """One self-contained HTML file that works offline."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(dashboard_html(inputs))
    return out
