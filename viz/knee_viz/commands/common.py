"""What several commands do: let calibrated_kabsch compute in its own process, and name the written files."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path


def compute(command: str, *arguments: object) -> None:
    """python -m calibrated_kabsch <command> <arguments> as its own process: knee_viz itself never simulates or fits."""
    if subprocess.run([sys.executable, '-m', 'calibrated_kabsch', command, *map(str, arguments)]).returncode != 0:
        raise ValueError(f'python -m calibrated_kabsch {command} failed')


def print_written(paths: Iterable[Path]) -> None:
    for path in paths:
        print(f'Wrote {path}')
