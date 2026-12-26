"""knee_viz imports only calibrated_kabsch.core, .data, .evaluation and .paths, and prints only in commands/.

So figures draw saved numbers: they cannot run the pipeline, simulate, or reach the old report package.
Two run-time couplings these import checks cannot see: `python -m knee_viz artefacts <config>` starts
`python -m calibrated_kabsch artefacts` as its own process to write the figure data (`--curves` only draws), and
`python -m knee_viz preview <dataset>` starts `python -m calibrated_kabsch preview` (`--saved` only draws).
The reverse rule (calibrated_kabsch never imports knee_viz) is in calibrated_kabsch/tests/test_architecture.py.
wand_calibration/ takes page parts from knee_viz/static, never the reverse.
"""

import ast
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[1] / 'knee_viz'
ALLOWED = {'core', 'data', 'evaluation', 'paths'}
MODULES = sorted(PKG.rglob('*.py'))


def calibrated_kabsch_parts(path: Path) -> set[str]:
    """First part after 'calibrated_kabsch.' of every import in the file ('' for the bare package)."""
    out = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module == 'calibrated_kabsch':
            out |= {a.name for a in node.names}  # from calibrated_kabsch import paths
            continue
        if isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module]
        elif isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        else:
            continue
        for name in names:
            if name == 'calibrated_kabsch':
                out.add('')
            elif name.startswith('calibrated_kabsch.'):
                out.add(name.split('.')[1])
    return out


@pytest.mark.parametrize('path', MODULES, ids=lambda p: str(p.relative_to(PKG)))
def test_imports_only_allowed_calibrated_kabsch_layers(path):
    bad = calibrated_kabsch_parts(path) - ALLOWED
    assert not bad, f'{path.relative_to(PKG)} imports calibrated_kabsch {sorted(bad)}'


@pytest.mark.parametrize('path', MODULES, ids=lambda p: str(p.relative_to(PKG)))
def test_never_imports_wand_calibration(path):
    assert 'wand_calibration' not in path.read_text()


def test_the_check_sees_forbidden_imports(tmp_path):
    module = tmp_path / 'module.py'
    module.write_text(
        'import calibrated_kabsch\n'
        'import calibrated_kabsch.report.write\n'
        'from calibrated_kabsch import pipeline, paths\n'
        'from calibrated_kabsch.sim import scenario\n'
    )
    assert calibrated_kabsch_parts(module) - ALLOWED == {'', 'report', 'pipeline', 'sim'}


LIBRARY_MODULES = [p for p in MODULES if p.relative_to(PKG).parts[0] != 'commands']


@pytest.mark.parametrize('path', LIBRARY_MODULES, ids=lambda p: str(p.relative_to(PKG)))
def test_no_print_in_library_modules(path):
    calls = [
        node.lineno
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'print'
    ]
    assert not calls, f'{path.relative_to(PKG)}: print() on lines {calls}; use logging'
