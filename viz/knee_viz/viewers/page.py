"""Writing a viewer page from a template in knee_viz/templates.

A template loads its libraries as <script src="vendor/..."></script> (knee_viz/static/vendor, three.js and
d3) and gets its data at the /*__INLINE_DATA__*/ mark. write_page inlines both into one file that works
offline. write_web writes index.html, data.json and vendor/ into a folder, for a web server; the page
fetches data.json when no data is inlined.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
TEMPLATES = PACKAGE / 'templates'
VENDOR = PACKAGE / 'static' / 'vendor'
DATA_MARK = '/*__INLINE_DATA__*/'
VENDOR_SCRIPT = re.compile(r'<script src="vendor/([\w./-]+)"></script>')


def payload_text(payload: dict) -> str:
    """The data as the page gets it: compact JSON."""
    return json.dumps(payload, separators=(',', ':'))


def vendored(template: str) -> list[str]:
    """Paths under static/vendor that the template loads, in order."""
    return VENDOR_SCRIPT.findall((TEMPLATES / template).read_text())


def inline_page(template: str, variable: str, payload: dict) -> str:
    """The template with its vendored scripts and window.<variable> = payload inlined."""
    text = VENDOR_SCRIPT.sub(
        lambda m: f'<script>{(VENDOR / m.group(1)).read_text()}</script>', (TEMPLATES / template).read_text()
    )
    return text.replace(DATA_MARK, f'window.{variable}={payload_text(payload)};')


def write_page(out: str | Path, template: str, variable: str, payload: dict) -> Path:
    """One self-contained HTML file that works offline."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(inline_page(template, variable, payload))
    return out


def write_web(folder: str | Path, template: str, payload: dict) -> Path:
    """folder/index.html (fetches data.json), folder/data.json and folder/vendor/. Returns index.html."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'index.html').write_text((TEMPLATES / template).read_text())
    (folder / 'data.json').write_text(payload_text(payload))
    for name in vendored(template):
        (folder / 'vendor' / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(VENDOR / name, folder / 'vendor' / name)
    return folder / 'index.html'
