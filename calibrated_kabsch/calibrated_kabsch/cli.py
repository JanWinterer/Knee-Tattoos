"""The command line: python -m calibrated_kabsch <command> [...]; <command> --help says what it reads and writes.

It computes numbers only. Every figure and page comes from python -m knee_viz.
"""

from __future__ import annotations

import argparse
import logging
import sys

from calibrated_kabsch.commands import COMMANDS

PROG = 'python -m calibrated_kabsch'


def main(argv: list[str] | None = None) -> None:
    """Run one command. A refused setting or a missing file ends with one line, not a traceback (--traceback)."""
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(prog=PROG, description=__doc__)
    parser.add_argument('--traceback', action='store_true', help='show the full error of a failing command')
    sub = parser.add_subparsers(dest='command', required=True, metavar='command')
    for name, command in COMMANDS.items():
        p = sub.add_parser(
            name,
            help=command.HELP,
            description=command.__doc__,
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        command.add_arguments(p)
    a = parser.parse_args(argv)
    a.command_line = ' '.join([PROG, *argv])
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(name)s: %(message)s')
    try:
        COMMANDS[a.command].run(a)
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as error:
        if a.traceback:
            raise
        raise SystemExit(f'{a.command}: {error}') from error


if __name__ == '__main__':
    main()
