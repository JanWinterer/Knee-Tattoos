"""Re-record golden viewer payloads after a deliberate change to what a viewer sends (make golden-record).

    .venv/bin/python viz/tests/viewers/record_golden.py [demo skel robust multi_pose]

Builds the golden inputs in a temporary folder, builds the payloads with today's knee_viz viewers, and
overwrites golden/<name>.json. Check the diff of the golden file: it names every key that changed.
"""

import json
import sys
import tempfile
from pathlib import Path

import golden_inputs as gi
import golden_payloads as gp


def main(names: list[str]) -> None:
    gi.GOLDEN.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        for name in names or list(gp.BUILDERS):
            make_inputs, make_payload = gp.BUILDERS[name]
            payload = make_payload(make_inputs(Path(work) / name))
            path = gi.GOLDEN / f'{name}.json'
            path.write_text(json.dumps(gi.record(payload), indent=1) + '\n')
            print(f'Wrote {path}')


if __name__ == '__main__':
    main(sys.argv[1:])
