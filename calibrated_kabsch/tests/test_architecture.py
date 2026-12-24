"""Checks that each subpackage only imports what it is allowed to (table in README.md).

core/ may import nothing else from the package, so it cannot reach ground truth.
"""

import ast
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[1] / 'calibrated_kabsch'
ALLOWED = {
    'core': {'core'},
    'data': {'core', 'data', 'paths'},
    'sim': {'core', 'data', 'sim', 'paths'},
    'evaluation': {'core', 'data', 'evaluation'},
    # training side of the correction (M8): sees truth through data, never sim, pipeline or experiments.
    # paths: the preview file names knee_viz reads (M8b).
    'learning': {'core', 'data', 'learning', 'paths'},
    'pipeline': {'core', 'data', 'evaluation', 'paths'},
    # methods, configs, splits and the runner (M12): the M8c code of learning, never sim or pipeline.
    'experiments': {'core', 'data', 'evaluation', 'experiments', 'learning', 'paths'},
    'correction_run': {'core', 'data', 'paths'},  # the estimate command with the learned correction (M11)
    'paths': set(),
    # numbers only: figures are in viz/knee_viz. sim: the artefacts command (M6) and generate (M7).
    'cli': {'core', 'correction_run', 'data', 'evaluation', 'experiments', 'learning', 'pipeline', 'paths', 'sim'},
    '__main__': {'cli'},
    '__init__': set(),
}


def layer_of(path: Path) -> str:
    return path.relative_to(PKG).parts[0].removesuffix('.py')


def calibrated_kabsch_imports(path: Path) -> set[str]:
    """First package part after 'calibrated_kabsch.' of every import in the file."""
    out = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith('calibrated_kabsch'):
            parts = node.module.split('.')
            if len(parts) > 1:
                out.add(parts[1])
            else:
                out |= {a.name for a in node.names}
        elif isinstance(node, ast.Import):
            out |= {a.name.split('.')[1] for a in node.names if a.name.startswith('calibrated_kabsch.')}
    return out


MODULES = sorted(PKG.rglob('*.py'))


@pytest.mark.parametrize('path', MODULES, ids=lambda p: str(p.relative_to(PKG)))
def test_layer_imports(path):
    layer = layer_of(path)
    assert layer in ALLOWED, f'{layer}: new top-level module, add it to ALLOWED in this test'
    bad = calibrated_kabsch_imports(path) - ALLOWED[layer]
    assert not bad, f'{path.relative_to(PKG)} ({layer}) imports {sorted(bad)}'


def test_no_reference_prototypes():
    """Copy and adapt from docs/reference_prototypes, never import it (citing it in a docstring is fine)."""
    for path in MODULES:
        for node in ast.walk(ast.parse(path.read_text())):
            names = (
                [node.module or '']
                if isinstance(node, ast.ImportFrom)
                else [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else []
            )
            assert not any('reference_prototypes' in n or n.startswith('docs') for n in names), path


def imported_modules(path: Path) -> set[str]:
    """Every module name an import statement in the file names (from-imports: the module only)."""
    out = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module:
            out.add(node.module)
        elif isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
    return out


@pytest.mark.parametrize('path', MODULES, ids=lambda p: str(p.relative_to(PKG)))
def test_never_imports_knee_viz(path):
    """The dependency is one way: knee_viz (viz/) reads what calibrated_kabsch writes, never the reverse."""
    bad = sorted(m for m in imported_modules(path) if m == 'knee_viz' or m.startswith('knee_viz.'))
    assert not bad, f'{path.relative_to(PKG)} imports {bad}'


def test_correction_is_core():
    """core/correction/ (the correction applied at run time) imports only core, so it never sees truth;
    learning/ makes its training targets from truth (ALLOWED above)."""
    correction = sorted((PKG / 'core' / 'correction').rglob('*.py'))
    assert correction, 'core/correction/ is missing'
    for path in correction:
        assert calibrated_kabsch_imports(path) <= {'core'}, path


def test_core_never_mentions_truth_objects():
    for path in (PKG / 'core').rglob('*.py'):
        tree = ast.parse(path.read_text())
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        assert not names & {'Truth', 'Trial'}, path


# Entry points that may print; every other module logs (logging.getLogger(__name__)).
PRINT_ALLOWED = {'cli.py', 'learning/__main__.py', 'experiments/__main__.py'}  # CLI entry points
LIBRARY_MODULES = [p for p in MODULES if str(p.relative_to(PKG)) not in PRINT_ALLOWED]


@pytest.mark.parametrize('path', LIBRARY_MODULES, ids=lambda p: str(p.relative_to(PKG)))
def test_no_print_in_library_modules(path):
    """Bare print() calls in calibrated_kabsch only; marker_tracking prints only in its main() entry points."""
    calls = [
        node.lineno
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'print'
    ]
    assert not calls, f'{path.relative_to(PKG)}: print() on lines {calls}; use logging'
