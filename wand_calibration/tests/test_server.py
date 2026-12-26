"""The local server: its pages, runs and answers to mistakes, and that only this machine can use it."""

import http.client
import json
import threading

import pytest

from wand_calibration import server
from wand_calibration.run import run

SETTINGS = {'source': {'body': 'standin_000'}, 'holds': [0, 60], 'tracking': {'poses': [{}, {'knee': 50}]}}


@pytest.fixture
def ask(tmp_path, monkeypatch):
    """(method, path, body, headers) -> (status, text), of a server that saves into tmp_path."""
    monkeypatch.setattr(server.Handler, 'save_folder', tmp_path)
    running = server.serve(0)
    thread = threading.Thread(target=running.serve_forever, daemon=True)
    thread.start()

    def request(method: str, path: str, body=None, headers=None):
        connection = http.client.HTTPConnection(server.HOST, running.server_port, timeout=60)
        text = body if body is None or isinstance(body, str) else json.dumps(body)
        connection.request(method, path, text, {'Content-Type': 'application/json', **(headers or {})})
        answer = connection.getresponse()
        return answer.status, answer.read().decode()

    yield request
    running.shutdown()
    running.server_close()


def test_pages(ask, monkeypatch, tmp_path):
    monkeypatch.setattr(server, 'VIZ', tmp_path)
    status, text = ask('GET', '/')
    assert status == 200 and 'Calibrate a leg' in text and 'window.RESULTS=null' in text
    (tmp_path / 'demo_skel_fitted.html').write_text('fitted')
    assert ask('GET', '/results/demo_skel_fitted.html') == (200, 'fitted')
    (tmp_path / 'secret.html').write_text('no')
    for path in (
        '/results/secret.html',
        '/results/../secret.html',
        '/results/demo_skel.html',
        '/etc/passwd',
        '/api/run',
    ):
        assert ask('GET', path)[0] == 404, path
    status, text = ask('GET', '/calibrate')
    options = json.loads(text.split('window.DATA=', 1)[1].split(';</script>', 1)[0])['options']
    assert status == 200 and options['angles'][0] == 'knee' and 'default' in options['setups']


def test_a_run_is_the_one_of_python(ask):
    status, text = ask('POST', '/api/run', SETTINGS)
    expected = run(server.procedure_of(SETTINGS)).rmse()
    assert status == 200
    assert json.loads(text)['rmse']['calibrated']['varus_deg'] == pytest.approx(
        expected['calibrated']['varus_deg'], abs=1e-4
    )


def test_mistakes_are_answered_in_words(ask):
    for body, message in (
        ({'holds': []}, 'at least one hold'),
        ({**SETTINGS, 'points': {'femur': 2}}, 'at least 3'),
        ('{"holds": [', 'not valid JSON'),
        (
            {'source': {'kind': 'files', 'side': 'right', 'touches': {'file': '../../README.md'}}},
            'only files in setups',
        ),
        ({'source': {'kind': 'files', 'side': 'right', 'touches': [{'file': '/etc/hosts'}]}}, 'only files in setups'),
    ):
        status, text = ask('POST', '/api/run', body)
        assert status == 200 and message in json.loads(text)['problem']


def test_an_unexpected_error_is_told_too(ask, monkeypatch):
    def broken(_):
        raise RuntimeError('boom')

    monkeypatch.setattr(server, 'run', broken)
    assert 'RuntimeError: boom' in json.loads(ask('POST', '/api/run', SETTINGS)[1])['problem']


def test_only_this_machine_and_its_own_pages(ask):
    for headers in (
        {'Origin': 'https://example.org'},
        {'Origin': 'null'},
        {'Host': 'example.org'},
        {'Content-Type': 'text/plain'},
    ):
        assert ask('POST', '/api/run', SETTINGS, headers)[0] == 403, headers
    assert ask('GET', '/', headers={'Host': 'example.org:8765'})[0] == 403
    assert ask('POST', '/api/other', SETTINGS)[0] == 404


def test_saving_never_overwrites(ask, tmp_path):
    named = {**SETTINGS, 'name': '../my leg'}
    files = [json.loads(ask('POST', '/api/save', named)[1])['file'] for _ in range(3)]
    assert [f.rsplit('/', 1)[1] for f in files] == [
        'calibration_my_leg.html',
        'calibration_my_leg_2.html',
        'calibration_my_leg_3.html',
    ]
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(f.rsplit('/', 1)[1] for f in files)
