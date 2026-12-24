"""Headless Chrome for page self tests: open a page with a #hash, return the DOM after the page's scripts ran.

A page's self test writes its result into an element; the tests read it from the dumped DOM. Tests that need
Chrome skip cleanly without it (CI runs without a browser). Set CHROME to the binary to choose one.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

MAC_CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
NAMES = ('google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser', 'chrome')


def chrome() -> str | None:
    """Path of a Chrome or Chromium binary, or None."""
    if os.environ.get('CHROME'):
        return os.environ['CHROME']
    for name in NAMES:
        if found := shutil.which(name):
            return found
    return MAC_CHROME if Path(MAC_CHROME).exists() else None


def open_page(
    page: Path, fragment: str, profile: Path, timeout_s: float = 120.0, virtual_ms: int = 8000
) -> tuple[str, list[str]]:
    """The DOM of file://page#fragment after load, and the page's script errors. virtual_ms: how long the page may run;
    a page with a render loop draws every frame of it in software, so keep it short for those."""
    binary = chrome()
    if binary is None:
        pytest.skip('no Chrome or Chromium (set CHROME)')
    command = [
        binary,
        '--headless=new',
        '--disable-gpu',
        '--use-angle=swiftshader',
        '--enable-unsafe-swiftshader',
        '--no-first-run',
        '--force-prefers-reduced-motion',
        '--enable-logging=stderr',
        f'--user-data-dir={profile}',
        '--window-size=800,600',
        f'--virtual-time-budget={virtual_ms}',
        '--dump-dom',
        f'{page.resolve().as_uri()}#{fragment}',
    ]
    done = subprocess.run(command, capture_output=True, text=True, timeout=timeout_s, check=True)
    return done.stdout, [line for line in done.stderr.splitlines() if 'CONSOLE' in line and 'Error' in line]


def dump_dom(page: Path, fragment: str, profile: Path, timeout_s: float = 120.0) -> str:
    """open_page without the errors."""
    return open_page(page, fragment, profile, timeout_s)[0]


def element_json(dom: str, element_id: str):
    """JSON text of <pre id=element_id> in the dumped DOM."""
    found = re.findall(rf'<pre id="{element_id}">(.*?)</pre>', dom, re.S)  # the last: scripts may name the tag
    assert found, f'no <pre id="{element_id}"> in the page (self test did not run)'
    return json.loads(found[-1].replace('&quot;', '"').replace('&amp;', '&'))
