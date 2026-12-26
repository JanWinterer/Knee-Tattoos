"""What each module may use. The calibration itself (settings, frames, correction, files) needs no simulator, so a real leg
runs through the same code; the page and the commands are on top. The reverse rule (nothing imports this package) is in
the architecture tests of calibrated_kabsch and knee_viz."""

import ast
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[1] / 'wand_calibration'
ALLOWED = {  # module -> parts of calibrated_kabsch
    'procedure.py': set(),
    'recording.py': {'core'},
    'frames.py': {'core'},
    'correction.py': {'core'},
    'sources/files.py': {'core'},
    'sources/__init__.py': set(),
    'landmarks.py': {'core'},
    'surface.py': {'sim'},
    'points.py': set(),
    'wand.py': {'core'},
    'sources/simulator.py': {'core', 'data', 'sim', 'paths'},
    'run.py': {'core', 'parallel'},
    'payload.py': {'core', 'data'},
    'pages.py': set(),
    'server.py': {'paths'},
    '__main__.py': {'parallel'},
    '__init__.py': set(),
}
MODULES = sorted(PKG.rglob('*.py'))
NAME = lambda p: str(p.relative_to(PKG))  # noqa: E731


def imports(path: Path, package: str) -> set[str]:
    """The part after 'package.' of every import, '' for the package itself."""
    out = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module == package:
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and (node.module or '').startswith(f'{package}.'):
            out.add(node.module.split('.')[1])
        elif isinstance(node, ast.Import):
            out |= {a.name.partition('.')[2].split('.')[0] for a in node.names if a.name.split('.')[0] == package}
    return out


@pytest.mark.parametrize('path', MODULES, ids=NAME)
def test_uses_only_what_it_may(path):
    assert NAME(path) in ALLOWED, 'new module: add it to ALLOWED'
    assert imports(path, 'calibrated_kabsch') <= ALLOWED[NAME(path)]
    assert imports(path, 'knee_viz') <= ({''} if NAME(path) == 'pages.py' else set())


@pytest.mark.parametrize('path', [p for p in MODULES if NAME(p) != '__main__.py'], ids=NAME)
def test_only_the_commands_print(path):
    calls = [n.lineno for n in ast.walk(ast.parse(path.read_text()))
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == 'print']  # fmt: skip
    assert not calls
