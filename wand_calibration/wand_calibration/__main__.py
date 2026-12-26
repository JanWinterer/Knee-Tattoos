"""Command line: python -m wand_calibration <command> --help."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import webbrowser
from pathlib import Path

import pandas as pd

from calibrated_kabsch.parallel import default_workers
from wand_calibration import pages, server
from wand_calibration.payload import payload_of
from wand_calibration.procedure import Procedure, ProcedureError, procedure_from_dict, with_setting
from wand_calibration.run import DOF, Result, run, sweep
from wand_calibration.sources import files, simulator

ROWS_SHOWN = 24  # of a sweep; longer tables only as a file and as the mean over the bodies
BODIES_AT_ONCE = 3  # of a sweep: posing one body takes two processes of about 1.6 GB each
SETUP_HELP = 'JSON file of a procedure, or the name of an example in setups/ (default: all defaults)'


def value(text: str):
    """A setting from the command line: JSON where it is JSON, text otherwise."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def procedure_of(args: argparse.Namespace) -> Procedure:
    procedure = server.load_setup(args.setup) if args.setup else procedure_from_dict(server.first_procedure())
    for change in args.set or []:
        key, _, text = change.partition('=')
        procedure = with_setting(procedure, key, value(text))
    return procedure


def estimates(result: Result) -> pd.DataFrame:
    """One row per tracked frame: time, the six values of the tattoos alone, calibrated and true, and what was seen."""
    out = {'time_s': result.recording.times_s}
    for name, values in result.values.items():
        out |= {f'{name}_{d}': values[d] for d in DOF}
    out |= {f'tattoos_seen_{s.lower()}': n for s, n in result.tracked.seen.items()}
    return pd.DataFrame(out | {'outside_the_holds': result.outside, 'status': result.tracked.status})


def summary(result: Result) -> str:
    lines = [
        f'{result.procedure.name}: {result.recording.name}, {len(result.holds)} holds; ' + '; '.join(result.labels)
    ]
    for h in result.holds:
        turn, shift = (', '.join(f'{b.lower()} {v:.1f}' for b, v in e.items()) for e in (h.error_deg, h.error_mm))
        lines.append(f'  {h.name}: the tattoos alone put the bones off by {turn} deg; {shift} mm')
    for name, errors in result.rmse().items():
        lines.append(f'  rms error, {name}: ' + ', '.join(f'{d} {v:.2f}' for d, v in errors.items()))
    return '\n'.join(lines + [f'  warning: {w}' for w in result.warnings])


def cmd_run(args) -> None:
    result = run(procedure_of(args))
    print(summary(result))
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        estimates(result).to_csv(out / 'estimates.csv', index=False)
        record = {'labels': result.labels, 'warnings': result.warnings, 'rmse': result.rmse()}
        (out / 'result.json').write_text(
            json.dumps(record | {'procedure': result.procedure.to_dict()}, indent=2) + '\n'
        )
        print(f'Wrote {out.resolve()}')


def cmd_sweep(args) -> None:
    procedure, bodies = procedure_of(args), args.bodies
    if bodies == ['all']:
        bodies = simulator.bodies('standin' if str(procedure.source.get('body', '')).startswith('standin') else 'skel')
    values = [value(v) for v in args.values]
    table = pd.DataFrame(sweep(procedure, args.vary, values, bodies, args.workers, args.repeats))
    keep = [c for c in table.columns if not c.endswith('_mm') or c == args.vary]
    if len(table) <= ROWS_SHOWN:
        print(table[keep].round(2).to_string(index=False))
    if len(table) > len(values):
        good = table[table['problem'].isna()].drop(columns='problem') if 'problem' in table else table
        errors = good.drop(columns=['body', 'repeat']).groupby(args.vary, sort=False)
        mean = errors.agg(lambda v: (v**2).mean() ** 0.5)
        mean.insert(0, 'runs', errors.size())
        shown = mean[[c for c in mean if c in keep or c == 'runs']].round(2)
        print(f'\nroot mean square over all runs of a value\n{shown.to_string()}')
    if args.out:
        table.to_csv(args.out, index=False)
        print(f'Wrote {Path(args.out).resolve()}')


def cmd_export(args) -> None:
    procedure = procedure_of(args)
    print(f'Wrote {files.write(procedure, run(procedure).recording, args.out, args.format).resolve()}')


def cmd_page(args) -> None:
    out = pages.write(args.out, payload_of(run(procedure_of(args))))
    print(f'Wrote {out.resolve()}')
    if args.open:
        webbrowser.open(out.resolve().as_uri())


def cmd_demo(args) -> None:
    try:
        demo = server.serve(args.port)
    except OSError as error:
        sys.exit(f'port {args.port} is taken ({error}); is the demo already open? Otherwise: --port <another>')
    address = f'http://localhost:{demo.server_port}/'
    print(f'The demo runs at {address}  (stop with Ctrl-C)', flush=True)
    if args.open:
        webbrowser.open(address)
    try:
        demo.serve_forever()
    except KeyboardInterrupt:
        print('stopped')


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog='wand_calibration', description='Calibrate a leg with a wand, then track it.')
    commands = parser.add_subparsers(required=True, metavar='command')

    def command(name: str, function, text: str, setup: bool = True) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=text, description=text)
        sub.set_defaults(function=function)
        if setup:
            sub.add_argument('setup', nargs='?', help=SETUP_HELP)
            sub.add_argument(
                '--set', action='append', metavar='KEY=VALUE', help='change one setting, e.g. wand.miss_mm=0.5'
            )
        return sub

    command('run', cmd_run, 'one procedure: calibrate, track, print the errors').add_argument(
        '--out', help='output folder'
    )
    vary = command('sweep', cmd_sweep, 'the same procedure for several values of one setting')
    vary.add_argument(
        '--vary', required=True, metavar='KEY', help='e.g. points.femur, wand.miss_mm, holds.1.knee, holds'
    )
    vary.add_argument('--values', required=True, nargs='+', help='JSON values')
    vary.add_argument('--bodies', nargs='+', help="simulated bodies, e.g. skel_000 skel_001, or 'all'")
    vary.add_argument('--workers', type=int, default=default_workers(BODIES_AT_ONCE), help='bodies at the same time')
    vary.add_argument('--repeats', type=int, default=1, help='runs per body and value, each with other random touches')
    vary.add_argument('--out', help='CSV file')
    export = command('export', cmd_export, 'write the measurements of a run as files, the form a real leg would have')
    export.add_argument('--out', required=True, help='folder')
    export.add_argument('--format', default='csv', choices=('csv', 'tsv', 'json', 'npz'))
    page = command('page', cmd_page, 'one run as an offline page')
    page.add_argument('--out', required=True, help='HTML file')
    page.add_argument('--open', action='store_true')
    demo = command('demo', cmd_demo, 'the local demo with its two tabs', setup=False)
    demo.add_argument('--port', type=int, default=server.PORT)
    demo.add_argument('--open', action='store_true')

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format='%(levelname)s %(name)s: %(message)s')
    try:
        args.function(args)
    except ProcedureError as error:
        sys.exit(f'{error}')


if __name__ == '__main__':
    main()
