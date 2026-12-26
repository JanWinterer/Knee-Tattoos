"""The calibration page in headless Chrome, used as a person would: other holds, points and wand, a pick on the bone, a
mistake, a saved run. What it shows is compared with the same procedure run in Python. The steps are a script added to the
served page, so the page itself has no test code; it hands its notes to this test's server. Skips without Chrome."""

import json
import queue
import subprocess
import threading
from http.server import ThreadingHTTPServer

import numpy as np
import pytest
from browser import chrome, element_json, open_page  # viz/tests/viewers

from wand_calibration import pages, server
from wand_calibration.payload import payload_of
from wand_calibration.run import DOF, run

STEPS = """
<script>
(async () => {
  const out = {looks: []}, wait = ms => new Promise(r => setTimeout(r, ms));
  const ready = async () => { do await wait(50); while (busy || !R); };
  const set = (e, v) => { e.value = v; for (const type of ['input', 'change']) e.dispatchEvent(new Event(type, {bubbles: true})); };
  const all = q => [...document.querySelectorAll(q)], cells = q => all(`${q} tbody tr`).map(r => [...r.cells].map(c => c.textContent));
  const press = (box, text) => all(`${box} button`).find(b => b.textContent.startsWith(text)).click();
  const look = async name => { goTo(film.steps.at(-1).start + 0.4 * (film.total - film.steps.at(-1).start)); const frame = film.at(t).frame;
    out.looks.push({name, settings: runs.at(-1).settings, rmse: cells('#rmse'), live: cells('#live'), frame, holds: R.holds.map(h => h.name), steps: all('#steps button').map(b => b.textContent), labels: $('#labels').textContent, runs: cells('#runs').length}); };
  try {
    await ready(); await look('first');
    set(all('#holds .hold')[1].querySelector('input'), 50); $('#addHold').click();
    let last = all('#holds .hold').at(-1); last.querySelector('.head button').click(); last = all('#holds .hold').at(-1);
    set(last.querySelectorAll('input')[0], 20); last = all('#holds .hold').at(-1); set(last.querySelectorAll('input')[1], 60); last = all('#holds .hold').at(-1); set(last.querySelector('.cells input'), 3);
    out.changed = $('#runNote').textContent; $('#run').click(); await ready(); await look('other holds');
    const tick = name => all('#points .mark').find(r => r.querySelector('b').textContent === name).querySelector('input').click();
    set(all('#points input[type=number]')[0], 3); tick('Medial distal condyle'); tick('Medial metaphysis'); tick('Tibial tubercle'); out.few = $('#pickNote').textContent; set(all('#wand select')[1], 'own'); set(all('#wand input[type=range]')[0], 50); set(all('#wand input[type=range]')[3], 1.5);
    $('#run').click(); await ready(); await look('points and wand');
    out.touches = R.touches.map(list => list.length); goTo(film.steps[1].start + 0.9); out.left = cells('.touchlist').filter(c => c[2] === 'out of reach').map(c => c[1]); out.again = film.at(film.steps[1].start + 0.9).wand.tip.toArray(); goTo(film.steps[1].start + 0.9); out.wand = view.wand.position.toArray(); out.wandShown = view.wand.visible;
    const canvas = view.renderer.domElement; $('#pick').click(); goTo(0); view.look('front'); draw(); const knee = view.screen(new THREE.Vector3(0, 0, 0.05).applyMatrix4(view.solid.FEMUR.matrix)), box = canvas.getBoundingClientRect();
    out.hit = view.boneAt(box.left + knee[0], box.top + knee[1]); for (const type of ['pointerdown', 'pointerup']) canvas.dispatchEvent(new PointerEvent(type, {clientX: box.left + knee[0], clientY: box.top + knee[1], bubbles: true, pointerId: 1})); addPoint('femur', [0, 20, 300]); out.far = $('#pickNote').textContent; $('#pick').click();
    set(all('#wand input[type=range]')[3], 0); $('#run').click(); await ready(); await look('picked');
    $('#json').value = '{"holds": [0, 40], "wnd": {}}'; $('#jsonUse').click(); await ready(); out.mistake = $('#problem').textContent; out.kept = R.holds.length;
    $('#json').value = JSON.stringify(out.looks[0].settings); $('#jsonUse').click(); await ready(); await look('back'); out.problem = $('#problem').hidden;
    cells('#runs'); all('#runs tbody tr')[1].click(); await ready(); out.reopened = R.holds.map(h => h.name);
    $('#save').click(); do await wait(100); while ($('#saveNote').textContent === 'Saving …'); out.saved = $('#saveNote').textContent;
  } catch (e) { out.error = String(e.stack || e); }
  await fetch('/notes', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(out)});
})();
</script>
"""


@pytest.fixture(scope='module')
def used(tmp_path_factory):
    """(notes of the page, folder of the saved run)."""
    binary = chrome()
    if binary is None:
        pytest.skip('no Chrome or Chromium (set CHROME)')
    notes, folder = queue.Queue(), tmp_path_factory.mktemp('saved')

    class Handler(server.Handler):
        save_folder = folder

        def do_GET(self):  # noqa: N802
            if self.path != '/driven':
                return super().do_GET()
            text = pages.page({'options': server.options(), 'result': None})
            return self.answer(text.replace('</body>', f'{STEPS}</body>'), 'text/html')

        def do_POST(self):  # noqa: N802
            if self.path != '/notes':
                return super().do_POST()
            notes.put(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            return self.answer('{}', 'application/json')

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(server, 'has_skel', lambda: False)  # the stand-in body, the same test everywhere
        running = ThreadingHTTPServer((server.HOST, 0), Handler)
        threading.Thread(target=running.serve_forever, daemon=True).start()
        try:
            for attempt in range(3):  # headless Chrome sometimes hangs at its start (browser.py)
                command = [binary, '--headless=new', '--disable-gpu', '--use-angle=swiftshader', '--enable-unsafe-swiftshader',
                           '--no-first-run', '--force-prefers-reduced-motion', '--window-size=1500,950',
                           f'--user-data-dir={tmp_path_factory.mktemp("chrome")}',
                           f'http://{server.HOST}:{running.server_port}/driven']  # fmt: skip
                browser = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                try:
                    out = notes.get(timeout=60)
                    break
                except queue.Empty:
                    assert attempt < 2, 'the page never finished its steps'
                finally:
                    browser.kill()
                    browser.wait()
        finally:
            running.shutdown()
            running.server_close()
        assert 'error' not in out, out.get('error')
        yield out, folder


def value(text: str) -> float:
    return float(text.replace('−', '-').replace('°', '').replace(' mm', ''))


@pytest.mark.slow
def test_every_number_shown_is_the_one_of_python(used):
    out, _ = used
    assert [x['name'] for x in out['looks']] == ['first', 'other holds', 'points and wand', 'picked', 'back']
    for look in out['looks']:
        result = run(server.procedure_of(look['settings']))
        rmse = result.rmse()
        for row, d in zip(look['rmse'], DOF, strict=True):
            for shown, m in zip(row[1:], ('tattoos', 'calibrated'), strict=True):
                assert value(shown) == pytest.approx(rmse[m][d], abs=0.051), (look['name'], d, m)
        for row, d in zip(look['live'], DOF, strict=True):
            assert value(row[1]) == pytest.approx(result.values['truth'][d][look['frame']], abs=0.051), (
                look['name'],
                d,
            )
        assert look['holds'] == [h.name for h in result.holds]
        assert len(look['steps']) == len(result.holds) + 4 and 'SYNTHETIC' in look['labels']


@pytest.mark.slow
def test_the_form_changes_what_it_says(used):
    out, _ = used
    first, holds, points, picked, back = (x['settings'] for x in out['looks'])
    assert out['changed'].startswith('Changed')
    assert first['holds'] == [{'knee': 0}, {'knee': 30}, {'knee': 90}] == back['holds']
    assert holds['holds'] == [{'knee': 0}, {'knee': 50}, {'knee': 90}, {'knee': 20, 'hip': 60, 'varus': 3}]
    usual = {b: [m['name'] for m in marks if m['usual']] for b, marks in server.options()['landmarks'].items()}
    assert points['points'] == {'femur': [*usual['femur'], 'medial distal condyle', 3], 'tibia': usual['tibia'][:3]}
    assert 'at least three' in out['few'] and out['left'] == ['Femur: medial distal condyle']
    assert points['wand'] == {'tilt_deg': 50, 'miss_mm': 1.5}
    assert out['touches'] == [7 + 3, 8 + 3, 8 + 3, 7 + 3]  # knee 0, 50, 90 and 20: the condyle only when bent
    (own,) = (p for p in picked['points']['femur'] if isinstance(p, dict))
    assert own['at_mm'] == out['hit']['at_mm'] and out['hit']['bone'] == 'FEMUR'
    assert picked['points']['femur'] == [*usual['femur'], 'medial distal condyle', own, 3]
    assert '300 mm from the knee centre' in out['far']
    assert [x['runs'] for x in out['looks']] == [1, 2, 3, 4, 5]
    assert out['reopened'] == out['looks'][1]['holds']


@pytest.mark.slow
def test_the_wand_is_drawn_where_the_story_says(used):
    out, _ = used
    assert out['wandShown']
    np.testing.assert_allclose(out['wand'], out['again'], atol=1e-6)


@pytest.mark.slow
def test_a_mistake_is_shown_and_keeps_the_last_run(used):
    out, _ = used
    assert "unknown setting 'wnd'" in out['mistake'] and out['kept'] == 4 and out['problem'] is True


@pytest.mark.slow
def test_a_saved_run_opens_offline(used, tmp_path):
    out, folder = used
    (saved,) = folder.glob('*.html')
    assert str(saved) in out['saved']
    note = """<script>const p = document.createElement('pre'); p.id = 'note'; goTo(film.steps[2].start);
      p.textContent = JSON.stringify({rmse: [...document.querySelectorAll('#rmse tbody tr')].map(r => r.cells[2].textContent),
        settings: getComputedStyle(document.querySelector('#settings')).display, title: document.querySelector('#caption b').textContent});
      document.body.append(p);</script></body>"""
    saved.write_text(saved.read_text().replace('</body>', note))
    dom, errors = open_page(saved, '', tmp_path, virtual_ms=1500)
    seen = element_json(dom, 'note')
    expected = payload_of(run(server.procedure_of(out['looks'][1]['settings'])))['rmse']['calibrated']
    assert not errors and seen['settings'] == 'none' and seen['title'] == 'From the points to the bone'
    assert [value(v) for v in seen['rmse']] == pytest.approx([expected[d] for d in DOF], abs=0.051)
