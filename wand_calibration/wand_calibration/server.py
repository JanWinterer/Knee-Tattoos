"""The local demo: two tabs, the calibration (every run computed here) and the page with the method results.

It listens on this machine only (127.0.0.1) and answers only requests made to that address, so no other computer and no
web page can use it.

    GET  /            the demo with its tabs
    GET  /calibrate   the calibration page
    GET  /results/... the saved pages of `make demo-skel` (or `make demo`)
    POST /api/run     a procedure (JSON) -> the payload of its run, or {"problem": ...}
    POST /api/save    a procedure -> the run as one offline file; answers with its path
"""

from __future__ import annotations

import json
import logging
import re
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import count
from pathlib import Path

from calibrated_kabsch import paths
from wand_calibration import pages
from wand_calibration.payload import landmark_list, open_part_mm, payload_of
from wand_calibration.procedure import ANGLES, TESTED_RANGE, Procedure, ProcedureError, load, procedure_from_dict
from wand_calibration.run import run
from wand_calibration.sources import simulator
from wand_calibration.wand import OPEN_DEG

HOST, PORT = '127.0.0.1', 8765
SETUPS = Path(__file__).resolve().parents[1] / 'setups'
VIZ = paths.REPO / 'outputs' / 'viz'
RESULT_PAGES = ('demo_skel.html', 'demo_skel_fitted.html', 'demo_standin.html')
MAX_BODY = 20_000_000  # bytes of a request
logger = logging.getLogger(__name__)


def has_skel() -> bool:
    """Whether the licensed body models are on this machine."""
    return (paths.REPO / 'models' / 'skel').is_dir()


def setups(folder: Path = SETUPS) -> dict[str, dict]:
    """The example procedures: file name -> its settings, as written in the file."""
    return {p.stem: json.loads(p.read_text()) for p in sorted(folder.glob('*.json'))}


def first_procedure() -> dict:
    """The settings the page opens with."""
    return {} if has_skel() else {'source': {'body': 'standin_000'}}


def options() -> dict:
    """What the page offers to set."""
    generator = 'skel' if has_skel() else 'standin'
    return {
        'source': {**simulator.SETTINGS, **first_procedure().get('source', {})},
        'bodies': simulator.bodies(generator),
        'skins': list(simulator.SKINS),
        'tattoos': list(simulator.PLACEMENTS),
        'motions': list(simulator.MOTIONS),
        'angles': list(ANGLES),
        'range': TESTED_RANGE,
        'landmarks': landmark_list(),
        'openPart': open_part_mm(),
        'openDeg': OPEN_DEG,
        'setups': setups(),
    }


def procedure_of(values: dict) -> Procedure:
    """A procedure sent by the page; file names in it are those of the example setups."""
    procedure = procedure_from_dict(values)
    if procedure.source['kind'] == 'files':
        procedure.source['folder'] = str(SETUPS)
        entries = [
            e for v in procedure.source.values() for e in (v if isinstance(v, list) else [v]) if isinstance(e, dict)
        ]
        for entry in entries:
            name = entry.get('file')
            if name and not (SETUPS / str(name)).resolve().is_relative_to(SETUPS):
                raise ProcedureError(f'{name}: from the page, only files in {SETUPS.name}/ can be read')
    return procedure


def results_page() -> str | None:
    """The address of the first page with method results that was made on this machine."""
    return next((f'/results/{name}' for name in RESULT_PAGES if (VIZ / name).is_file()), None)


class Handler(BaseHTTPRequestHandler):
    """The routes of the module docstring. One run at a time: the lock is shared by all requests."""

    lock = threading.Lock()
    save_folder = VIZ

    def log_message(self, form, *args):
        logger.debug(form, *args)

    def allowed(self) -> bool:
        """Only this machine, asked for by its own name (a web page elsewhere would come with another one)."""
        host = (self.headers.get('Host') or '').rsplit(':', 1)[0]
        origin = self.headers.get('Origin')
        return host in (HOST, 'localhost') and (
            origin is None or re.sub(r'^https?://|:\d+$', '', origin) in (HOST, 'localhost')
        )

    def answer(self, body: str | bytes, kind: str, status: int = 200) -> None:
        body = body.encode() if isinstance(body, str) else body
        self.send_response(status)
        self.send_header('Content-Type', f'{kind}; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802 (name given by the standard library)
        path = self.path.split('?')[0]
        if not self.allowed():
            return self.answer('not from this machine', 'text/plain', 403)
        if path == '/':
            return self.answer(pages.shell(results_page()), 'text/html')
        if path == '/calibrate':
            return self.answer(pages.page({'options': options(), 'result': None}), 'text/html')
        name = path.removeprefix('/results/')
        if name in RESULT_PAGES and (VIZ / name).is_file():
            return self.answer((VIZ / name).read_bytes(), 'text/html')
        return self.answer('no such page', 'text/plain', 404)

    def do_POST(self):  # noqa: N802
        actions: dict[str, Callable[[dict], dict]] = {'/api/run': self.run, '/api/save': self.save}
        length = int(self.headers.get('Content-Length') or 0)
        if not self.allowed() or not self.headers.get('Content-Type', '').startswith('application/json'):
            return self.answer('not allowed', 'text/plain', 403)
        if self.path not in actions or length > MAX_BODY:
            return self.answer('no such action', 'text/plain', 404)
        try:
            out = actions[self.path](json.loads(self.rfile.read(length)))
        except ProcedureError as error:
            out = {'problem': str(error)}
        except json.JSONDecodeError as error:
            out = {'problem': f'not valid JSON: {error}'}
        except Exception as error:  # the page has to say that something broke; the details go to the terminal
            logger.exception('run failed')
            out = {'problem': f'{type(error).__name__}: {error} (details in the terminal)'}
        return self.answer(json.dumps(out), 'application/json')

    def run(self, values: dict) -> dict:
        with self.lock:
            return payload_of(run(procedure_of(values)))

    def save(self, values: dict) -> dict:
        payload = self.run(values)
        name = re.sub(r'[^\w-]+', '_', payload['name']).strip('_') or 'run'
        out = self.save_folder / f'calibration_{name}.html'
        for i in count(2):  # an earlier run is never overwritten
            if not out.exists():
                return {'file': str(pages.write(out, payload))}
            out = self.save_folder / f'calibration_{name}_{i}.html'


def serve(port: int = PORT) -> ThreadingHTTPServer:
    """The server, not yet running; port 0 takes a free one."""
    return ThreadingHTTPServer((HOST, port), Handler)


def load_setup(name: str) -> Procedure:
    """A procedure by file path, or by the name of an example setup."""
    path = Path(name)
    return load(path if path.suffix == '.json' else SETUPS / f'{name}.json')
