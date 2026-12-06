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
    'report': {'core', 'data', 'evaluation', 'report', 'paths'},
    'pipeline': {'core', 'data', 'evaluation', 'paths'},
    'paths': set(),
    'cli': {'core', 'data', 'evaluation', 'report', 'pipeline', 'paths'},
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
            names = [node.module or ''] if isinstance(node, ast.ImportFrom) else \
                [a.name for a in node.names] if isinstance(node, ast.Import) else []
            assert not any('reference_prototypes' in n or n.startswith('docs') for n in names), path


def test_core_never_mentions_truth_objects():
    for path in (PKG / 'core').rglob('*.py'):
        tree = ast.parse(path.read_text())
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        assert not names & {'Truth', 'Trial'}, path
