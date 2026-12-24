"""Writing a viewer page from a template in knee_viz/templates.

A template loads its scripts and styles from knee_viz/static: vendor/ (three.js, d3), shared/ (what several pages
have in common) and explorer/ (the parts of the demo page). It gets its data as window.DATA at the
/*__INLINE_DATA__*/ mark. write_page inlines all of it into one file that works offline. write_web writes index.html,
data.json and the static files into a folder, for a web server; the page then fetches data.json.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
TEMPLATES = PACKAGE / 'templates'
STATIC = PACKAGE / 'static'
DATA_MARK = '/*__INLINE_DATA__*/'
SCRIPT = re.compile(r'<script src="((?:vendor|shared|explorer)/[\w./-]+)"></script>')
STYLE = re.compile(r'<link rel="stylesheet" href="((?:vendor|shared|explorer)/[\w./-]+)">')


def payload_text(payload: dict) -> str:
    """The data as the page gets it: compact JSON."""
    return json.dumps(payload, separators=(',', ':'))


def static_files(template: str) -> list[str]:
    """Paths under static/ that the template loads, scripts first, each in order."""
    text = (TEMPLATES / template).read_text()
    return SCRIPT.findall(text) + STYLE.findall(text)


def inline_page(template: str, payload: dict) -> str:
    """The template with its static files and window.DATA = payload inlined."""
    text = (TEMPLATES / template).read_text()
    text = SCRIPT.sub(lambda m: f'<script>{(STATIC / m[1]).read_text()}</script>', text)
    text = STYLE.sub(lambda m: f'<style>\n{(STATIC / m[1]).read_text()}</style>', text)
    return text.replace(DATA_MARK, f'window.DATA={payload_text(payload)};')


def write_page(out: str | Path, template: str, payload: dict) -> Path:
    """One self-contained HTML file that works offline."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(inline_page(template, payload))
    return out


def write_web(folder: str | Path, template: str, payload: dict) -> Path:
    """folder/index.html (fetches data.json), folder/data.json and the static files. Returns index.html."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'index.html').write_text((TEMPLATES / template).read_text())
    (folder / 'data.json').write_text(payload_text(payload))
    for name in static_files(template):
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(STATIC / name, folder / name)
    return folder / 'index.html'
