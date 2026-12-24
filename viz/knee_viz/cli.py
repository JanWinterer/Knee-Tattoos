"""The figure command line: python -m knee_viz <command> [...]; <command> --help says what it reads and writes.

Every command draws saved files. Where numbers are missing, it starts python -m calibrated_kabsch in its own process.
"""

from __future__ import annotations

import argparse
import logging

from knee_viz.commands import COMMANDS


def main(argv: list[str] | None = None) -> None:
    """Run one command. A refused setting or a missing file ends with one line, not a traceback (--traceback)."""
    parser = argparse.ArgumentParser(prog='python -m knee_viz', description=__doc__)
    parser.add_argument('--traceback', action='store_true', help='show the full error of a failing command')
    sub = parser.add_subparsers(dest='command', required=True, metavar='command')
    for name, command in COMMANDS.items():
        p = sub.add_parser(name, help=command.HELP, description=command.__doc__)
        command.add_arguments(p)
    a = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')  # library warnings
    try:
        COMMANDS[a.command].run(a)
    except (ValueError, FileNotFoundError) as error:
        if a.traceback:
            raise
        raise SystemExit(f'{a.command}: {error}') from error
