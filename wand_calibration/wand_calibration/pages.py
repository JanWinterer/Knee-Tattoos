"""The demo page as one HTML file: its own parts from page/, the shared ones (3D view, charts, styles) from knee_viz."""

from __future__ import annotations

import json
import re
from pathlib import Path

import knee_viz

OWN = Path(__file__).resolve().parent / 'page'
SHARED = Path(knee_viz.__file__).resolve().parent / 'static'
DATA_MARK = '/*__INLINE_DATA__*/'
SCRIPT = re.compile(r'<script src="([\w./-]+)"></script>')
STYLE = re.compile(r'<link rel="stylesheet" href="([\w./-]+)">')


def part(name: str) -> str:
    """The text of a script or style: from page/, or 'shared/...', 'explorer/...', 'vendor/...' of knee_viz."""
    own = OWN / name
    return (own if own.is_file() else SHARED / name).read_text()


def script_json(value) -> str:
    """JSON that can stand inside a script element."""
    return json.dumps(value, separators=(',', ':')).replace('</', '<\\/')


def page(data: dict) -> str:
    """The calibration page with everything inlined. data: 'options' (what can be set; None for a saved run, which then
    cannot be changed) and 'result' (a payload to show at once, or None)."""
    text = (OWN / 'calibrate.html').read_text()
    text = STYLE.sub(lambda m: f'<style>\n{part(m[1])}</style>', text)
    text = SCRIPT.sub(lambda m: f'<script>{part(m[1])}</script>', text)
    return text.replace(DATA_MARK, f'window.DATA={script_json(data)};')


def shell(results: str | None) -> str:
    """The demo with its two tabs. results: address of the page with the method results, None when it is not made yet."""
    return (OWN / 'shell.html').read_text().replace(DATA_MARK, f'window.RESULTS={script_json(results)};')


def write(out: str | Path, payload: dict) -> Path:
    """One run as a file that works offline."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page({'options': None, 'result': payload}))
    return out
