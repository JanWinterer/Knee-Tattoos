"""CLI: python -m calibrated_kabsch.experiments run|dry-run configs/experiments/<name>.json [--out <root>].

run writes outputs/experiments/<name>/<config_hash>/ (runner.py); dry-run checks the config and lists the datasets
and folds without fitting anything (exit 1 on a problem). Synthetic, TRACKING-ONLY.
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import time

from calibrated_kabsch.experiments import config as cfg
from calibrated_kabsch.experiments import runner
from calibrated_kabsch.paths import EXPERIMENTS, REPO


def git_state() -> dict:
    def git(*args):
        return subprocess.run(['git', *args], cwd=REPO, capture_output=True, text=True).stdout.strip()

    return {'git_commit': git('rev-parse', 'HEAD') or None, 'git_dirty': bool(git('status', '--porcelain'))}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='python -m calibrated_kabsch.experiments', description=__doc__)
    parser.add_argument('command', choices=['run', 'dry-run'])
    parser.add_argument('config', help='configs/experiments/<name>.json')
    parser.add_argument('--out', default=str(EXPERIMENTS), help='output root (default %(default)s)')
    a = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(name)s: %(message)s')
    config = cfg.load(a.config)
    if a.command == 'dry-run':
        check = runner.dry_run(config)
        print('\n'.join(check['lines']))
        print('dry run ok' if check['ok'] else f'dry run: {len(check["problems"])} problem(s)')
        return 0 if check['ok'] else 1
    start = time.time()
    command = 'python -m calibrated_kabsch.experiments ' + ' '.join(argv if argv is not None else sys.argv[1:])
    out = runner.run(config, a.out, command=command, git=git_state())
    print(f'Wrote {out} ({time.time() - start:.1f} s)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
