"""scripts/family_tables.py: compact per-family tables copied from a consistency table.md."""

import subprocess
import sys

from calibrated_kabsch.paths import REPO

FAMILIES = ('linear_rigid', 'nonlinear_flexion', 'hip_driven', 'hysteresis')


def section(family: str, dof: str, base: float) -> str:
    rows = ['| method | d0 | d1 |', '|---|---|---|', '| plain Kabsch | 9 / 9 | 9 / 9 |']
    for k in range(3):
        suffix = 'reference hold only' if k == 0 else f'reference hold + {k} extra'
        for i, name in enumerate(
            ('holds only', 'residual prior, all families, tau tuned', 'residual prior, same family')
        ):
            v = base + k + i / 10
            rows.append(f'| {name}, {suffix} | {v:.2f} / 1.00 | {v + 100:.2f} / 1.00 |')
    rows.append('| oracle floor (CALIB_ORACLE, never a result) | 0.01 / 0.02 | 0.03 / 0.04 |')
    head = f'### {family}: {dof} |error| (deg), median / p95, all frames, flagged included'
    other = f'### {family}: {dof} |error| (deg), median / p95, flagged frames excluded'
    return '\n'.join([head, '', *rows, '', other, '', '| method | d0 | d1 |', '| holds only, x | 7 / 7 | 7 / 7 |', ''])


def test_copies_the_cells_per_family_k_and_row(tmp_path):
    table = tmp_path / 'table.md'
    table.write_text('\n'.join(section(f, dof, 10 * i) for i, f in enumerate(FAMILIES) for dof in ('flexion', 'varus')))
    out = tmp_path / 'tables.md'
    command = [sys.executable, 'scripts/family_tables.py', table, '--dataset', 'd1', '--max-k', '1', '--out', out]
    result = subprocess.run(list(map(str, command)), cwd=REPO, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    text = out.read_text()
    assert [line for line in text.splitlines() if line.startswith('### ')] == [f'### {f}' for f in FAMILIES]
    assert '| 1 | row A | 111.10 / 1.00 | 111.10 / 1.00 |' in text  # nonlinear_flexion (base 10), K = 1
    assert '| 0 | row B | 100.20 / 1.00 | 100.20 / 1.00 |' in text
    assert '| any | oracle floor (CALIB_ORACLE) | 0.03 / 0.04 | 0.03 / 0.04 |' in text
    assert '| 2 |' not in text and '7 / 7' not in text  # --max-k 1; the flagged-excluded tables are not read
