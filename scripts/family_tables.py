"""
Print compact per-family tables from a consistency results table.md (M8c).

One table per test family: holds only, row A, row B for K = 0 to --max-k, then the oracle floor; columns
flexion and varus for each chosen dataset, cells copied as table.md prints them (all frames, flagged
included). Reads table.md only; computes nothing.

Run from the repo root:
    python scripts/family_tables.py
    python scripts/family_tables.py output/calibrated_kabsch/consistency/table.md --dataset skel_pop32_c00 \
        --dataset skel_pop32_c09 --max-k 3 --out docs/plan/M8C_FAMILY_TABLES.md
"""

import argparse
import re
from pathlib import Path

DEFAULT_TABLE = Path('output/calibrated_kabsch/consistency/table.md')
FAMILIES = ('linear_rigid', 'nonlinear_flexion', 'hip_driven', 'hysteresis')
ROWS = {
    'holds only': 'holds only, ',
    'row A': 'residual prior, all families, ',
    'row B': 'residual prior, same family, ',
}
ORACLE = 'oracle floor'
SECTION = re.compile(r'^### (\w+): (flexion|varus) \|error\| \(deg\), (.+), all frames, flagged included$')


def read_sections(text: str) -> dict[tuple[str, str], tuple[str, dict[str, list[str]]]]:
    """(family, dof) -> (cell format, {row label: cells}) with the header row under key 'method'."""
    out, key, unit = {}, None, ''
    for line in text.splitlines():
        match = SECTION.match(line)
        if match:
            key, unit = (match[1], match[2]), match[3]
            out[key] = (unit, {})
        elif line.startswith('### ') or line.startswith('## '):
            key = None
        elif key and line.startswith('| ') and not line.startswith('|---'):
            cells = [c.strip() for c in line.strip('|').split('|')]
            out[key][1][cells[0]] = cells[1:]
    return out


def k_suffix(k: int) -> str:
    return 'reference hold only' if k == 0 else f'reference hold + {k} extra'


def find_row(rows: dict[str, list[str]], prefix: str, k: int | None) -> list[str]:
    """The row whose label starts with prefix and ends with K's suffix (any K if k is None)."""
    hits = [
        cells
        for label, cells in rows.items()
        if label.startswith(prefix) and (k is None or label.endswith(k_suffix(k)))
    ]
    if len(hits) != 1:
        raise ValueError(f'expected one row {prefix!r} at K = {k}, found {len(hits)}')
    return hits[0]


def family_table(sections: dict, family: str, datasets: list[str], max_k: int) -> list[str]:
    unit, flexion = sections[(family, 'flexion')]
    _, varus = sections[(family, 'varus')]
    columns = flexion['method']
    index = [columns.index(d) for d in datasets]
    head = ['K', 'method'] + [f'{d} {dof}' for d in datasets for dof in ('flexion', 'varus')]
    lines = [f'### {family}', '', f'|deg|, {unit}, all frames, flagged included.', '']
    lines += ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]

    def cells(prefix: str, k: int | None) -> list[str]:
        f, v = find_row(flexion, prefix, k), find_row(varus, prefix, k)
        return [c for i in index for c in (f[i], v[i])]

    for k in range(max_k + 1):
        for name, prefix in ROWS.items():
            lines.append('| ' + ' | '.join([str(k), name] + cells(prefix, k)) + ' |')
    lines.append('| ' + ' | '.join(['any', 'oracle floor (CALIB_ORACLE)'] + cells(ORACLE, None)) + ' |')
    return lines + ['']


def main() -> None:
    parser = argparse.ArgumentParser(description='Compact per-family tables from a consistency table.md.')
    parser.add_argument('table', nargs='?', type=Path, default=DEFAULT_TABLE)
    parser.add_argument('--dataset', action='append', help='dataset column (repeat); default SKEL c00 and c09')
    parser.add_argument('--max-k', type=int, default=3)
    parser.add_argument('--out', type=Path, help='write the tables here as well as printing them')
    args = parser.parse_args()
    datasets = args.dataset or ['skel_pop32_c00', 'skel_pop32_c09']
    sections = read_sections(args.table.read_text())
    lines = []
    for family in FAMILIES:
        lines += family_table(sections, family, datasets, args.max_k)
    text = '\n'.join(lines)
    print(text)
    if args.out:
        args.out.write_text(text + '\n')


if __name__ == '__main__':
    main()
