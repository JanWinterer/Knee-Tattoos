"""The explorer page in headless Chrome, used as a person would: another body, motion, K, value and tab. What it shows is
compared with the known numbers of explorer_files.py. The steps are a script added to the built page, so the page itself
has no test code. Skips without Chrome."""

import explorer_files as ef
import numpy as np
import pytest
from browser import element_json, open_page

from knee_viz.viewers import explorer

STEPS = """
<script>
(async () => {
  const out = {steps: []};
  const cells = selector => [...document.querySelectorAll(selector)].map(tr => [...tr.children].map(td => td.textContent));
  const press = (box, text) => { const b = [...document.querySelectorAll(`${box} button`)].find(b => b.textContent.startsWith(text)); b.click(); return b; };
  const look = name => { const s = {name, body: state.body, motion: state.motion, k: state.k, clock: $('#clock').textContent, status: $('#status').textContent, info: $('#holdInfo').textContent,
    values: cells('#values tbody tr'), tracking: cells('#tracking tbody tr'), methods: cells('#values thead tr')[0].slice(2), focus: document.querySelectorAll('#focus .line').length, areas: document.querySelectorAll('#focus .area').length, meshes: leg.count().meshes, geometries: leg.count().geometries, compare: cells('#compare tbody tr'), chosen: [...document.querySelectorAll('#compare tr.sel td:first-child')].map(td => td.textContent), check: $('#fitCheck').textContent, warned: $('#fitCheck').className.includes('alert'), where: $('#placeInfo').textContent, chips: [...document.querySelectorAll('.chip')].map(b => b.getAttribute('aria-pressed')).join(' ')}; out.steps.push(s); return s; };
  try {
    await ready; look('start');
    const slow = setBody('b1'); await setBody('b0'); await slow; out.newest = state.body;   // b0 is open already, b1 is not
    $('#next').click(); $('#next').click(); out.twice = wanted; await setBody('b0');
    press('#k', '1'); setFrame(2); look('K 1, frame 2');
    setFrame(4); look('no estimate');
    await setBody('b1'); setFrame(1); look('other body');
    press('#k', '2'); look('K above its holds'); out.frozen = leg.bones.row_A.FEMUR.visible;
    press('#motion', 'Random'); press('#k', '0'); setFrame(3); look('other motion');
    press('#methods', 'Kabsch'); look('without Kabsch'); out.hidden = leg.bones.kabsch.FEMUR.visible; press('#methods', 'Kabsch');
    press('#magnify', '×10'); const at = o => new THREE.Vector3().setFromMatrixPosition(o.matrix), b = leg.bones; out.magnified = at(b.kabsch.FEMUR).distanceTo(at(b.truth.FEMUR));
    press('#magnify', '×1'); out.plain = at(b.kabsch.FEMUR).distanceTo(at(b.truth.FEMUR)); out.tag = $('#magTag').textContent;
    out.csv = csvText(motionTable()).trim().split('\\n'); out.png = leg.picture().slice(0, 22);
    await setBody('b0'); look('back');
    press('#place', 'Elsewhere'); await setBody('b1'); press('#motion', 'Exam'); press('#k', '1'); setFrame(2); look('elsewhere');
    out.placeCsv = csvText(motionTable()).trim().split('\\n').length; out.name = fileName();
    press('#thigh', '2'); look('one off'); out.grey = leg.tattoos.children.map(o => o.material === leg.dot.off);
    const ball = leg.tattoos.children[4], at2d = ball.getWorldPosition(new THREE.Vector3()).project(leg.camera), box3d = leg.renderer.domElement.getBoundingClientRect(); leg.scene.updateMatrixWorld();
    const x3d = box3d.left + (at2d.x + 1) / 2 * box3d.width, y3d = box3d.top + (1 - at2d.y) / 2 * box3d.height, there = leg.tattooAt(x3d, y3d); out.there = there;
    for (const type of ['pointerdown', 'pointerup']) leg.renderer.domElement.dispatchEvent(new PointerEvent(type, {clientX: x3d, clientY: y3d, bubbles: true, pointerId: 1})); out.offByClick = [...state.off];
    press('#quick', 'All off'); look('all off'); press('#quick', 'First 3'); look('first three');
    [...document.querySelectorAll('#compare tbody tr')].find(tr => tr.textContent.startsWith('Medium')).click(); look('medium again'); press('#motion', 'Random'); press('#k', '0'); await setBody('b0'); setFrame(3);
    $('#dof').value = 'jc_mm'; $('#dof').onchange({target: $('#dof')}); look('joint centre');
    $('#dof').value = 'varus_deg'; $('#dof').onchange({target: $('#dof')});
    out.tabs = {};
    for (const tab of $('#tabs').children) { tab.click(); const p = $('#panel'); out.tabs[tab.dataset.tab] = {titles: [...p.querySelectorAll('h3')].map(h => h.firstChild.textContent), charts: p.querySelectorAll('svg').length, drawn: [...p.querySelectorAll('svg')].filter(s => s.querySelector('.dot')).length, text: p.textContent}; }
    $('#tabs [data-tab=stress]').click(); press('#panel .tools', 'Show numbers'); out.numbers = cells('#panel table.data tbody tr').length;
    const svg = $('#focus svg'), box = svg.getBoundingClientRect(); svg.dispatchEvent(new PointerEvent('pointermove', {clientX: box.left + box.width - 14, clientY: box.top + 20})); out.tip = $('#focus .tip').textContent;
    svg.dispatchEvent(new MouseEvent('click', {clientX: box.left + 48, clientY: box.top + 20})); out.clicked = state.frame;
  } catch (e) { out.error = String(e.stack || e); }
  const pre = document.createElement('pre'); pre.id = 'selftest'; pre.textContent = JSON.stringify(out); document.body.append(pre);
})();
</script>
"""


def with_steps(html, steps: str):
    text = html.read_text()
    html.write_text(text.replace('</body>', f'{steps}</body>'))
    return html


@pytest.fixture(scope='module')
def used(tmp_path_factory) -> dict:
    root = tmp_path_factory.mktemp('explorer_browser')
    html = with_steps(explorer.write_explorer(ef.write_inputs(root), root / 'page.html'), STEPS)
    dom, errors = open_page(html, '', root / 'profile', virtual_ms=4000)
    assert not errors
    result = element_json(dom, 'selftest')
    assert 'error' not in result, result.get('error')
    return result | {s['name']: s for s in result['steps']}


def shown(step: dict, value: str) -> list[str]:
    """The cells of one row of the value table: truth, then estimate and error per method."""
    row = next(r for r in step['values'] if r[0].startswith(value))
    return [cell.replace('−', '-').replace('-0.00', '+0.00') for cell in row[1:]]


def test_page_opens_on_the_median_body_where_the_knee_bends_most(used):
    start = used['start']
    assert (start['body'], start['motion'], start['k']) == ('b0', 'exam', 2)
    assert start['clock'] == 'Frame 4 of 4, true flexion 80.0°'
    assert start['methods'] == ['Kabsch', 'Holds only', 'Prior + holds']


def test_the_values_at_a_frame_are_the_saved_ones(used):
    step = used['K 1, frame 2']
    assert shown(step, 'Flexion') == ['40.0°', '48.0 +8.00', '42.0 +2.00', '41.0 +1.00']
    assert shown(step, 'Varus') == ['2.0°', *['1.8 -0.25'] * 3]
    assert shown(step, 'Lateral shift')[0] == '0.0 mm'
    assert shown(step, 'Joint centre') == ['', *['3.00 off'] * 3]
    assert step['tracking'] == [
        ['Tattoos seen', '3 of 3', '3 of 3'],
        ['Fit residual (mm)', '1.25', '1.50'],
        ['Thinnest tissue over the bone (mm)', '14.0', '6.5'],
    ]
    assert step['status'] == 'outside the calibrated flexion range: Holds only'
    assert step['info'].startswith('Calibrated at 0°, 90° of flexion.')
    other = used['other motion']
    assert shown(other, 'Flexion') == ['80.0°', '88.0 +8.00', '86.0 +6.00', '83.0 +3.00']
    assert other['clock'] == 'Frame 3 of 3, true flexion 80.0°'


def test_a_frame_without_an_estimate_says_so(used):
    step = used['no estimate']
    assert step['status'] == 'no estimate: too few'
    assert shown(step, 'Flexion') == ['80.0°', 'none', 'none', 'none']


def test_a_k_above_the_holds_of_a_body_is_left_out(used):
    step = used['K above its holds']
    assert used['frozen'] is False  # its bones leave the 3D view
    assert step['methods'] == ['Kabsch'] and step['info'] == 'This body has only 1 extra holds, fewer than K = 2.'


def test_switching_bodies_leaves_nothing_behind(used):
    """One skin, one ball per tattoo, truth and three methods with two bones each; four shapes on the graphics card."""
    counts = [(used[s]['meshes'], used[s]['geometries']) for s in ('start', 'other body', 'back')]
    assert counts == [(1 + 6 + 8, 4), (1 + 8 + 8, 4), (1 + 6 + 8, 4)]


def test_the_body_chosen_last_is_shown(used):
    assert used['newest'] == 'b0' and used['twice'] == 'b0'  # next twice, of two bodies


def test_methods_can_be_hidden_everywhere(used):
    assert used['without Kabsch']['methods'] == ['Holds only', 'Prior + holds'] and used['hidden'] is False
    assert used['other motion']['focus'] - used['without Kabsch']['focus'] == 2  # one line less in both large charts


def test_the_band_is_drawn_for_flexion_and_varus_only(used):
    assert used['K 1, frame 2']['areas'] == 2 and used['joint centre']['areas'] == 0


def test_the_magnifier_changes_the_picture_and_says_so(used):
    assert used['magnified'] > 5 * used['plain'] > 0 and used['tag'] == ''
    assert used['png'] == 'data:image/png;base64,'


def test_csv_holds_every_value_of_the_motion(used):
    lines = [line.split(',') for line in used['csv']]
    rows = [dict(zip(lines[0], line, strict=True)) for line in lines[1:]]
    assert len(rows) == ef.FRAMES['random'] and rows[0]['status'] == 'OK'
    np.testing.assert_allclose([float(r['true_flexion_deg']) for r in rows], ef.flexion('random'), atol=1e-3)
    assert {r['row_A_error_flexion_deg'] for r in rows} == {'3'} and {r['row_A_sd_varus_deg'] for r in rows} == {'0.4'}
    assert rows[1]['tattoos_tibia'] == '3' and rows[0]['tattoos_tibia'] == '4'  # one tattoo missing in frame 1


def test_every_result_tab_shows_its_charts(used):
    tabs = used['tabs']
    assert list(tabs) == ['findings', 'vs_k', 'bands', 'coverage', 'stress', 'sta_off', 'cover', 'placements', 'layout']
    assert '<strong>' not in tabs['findings']['text'] and 'One hold helps.' in tabs['findings']['text']
    for name, tab in tabs.items():
        assert 'Not shown' not in tab['text'] and tab['charts'] == tab['drawn'], name
    assert tabs['layout']['titles'] == [f'Varus, RMSE (°): {which} layout, c00' for which in ('first', 'strict')]
    placements = tabs['placements']
    assert placements['titles'][:2] == [
        'Varus, RMSE (°) by placement at K = 0',
        'Must the prior be trained on the same placement? Prior + holds, K = 0',
    ]
    assert placements['charts'] == 2 + 7 and 'not as advice where to put tattoos' in placements['text']
    cover = tabs['cover']['titles']
    assert cover[:2] == ['Varus, RMSE (°): before, c00', 'Varus, RMSE (°): after, c00']
    assert 'bone outside the skin in 0 of 2 bodies' in cover[2]
    assert tabs['sta_off']['titles'][1].endswith('all skin artefacts off')
    assert tabs['stress']['charts'] == 12 and 'share of frames without an estimate' in tabs['stress']['text']
    assert tabs['vs_k']['charts'] == 2 + 1 + 7
    assert used['numbers'] == 4 * 2 * 3 * 7 * 6  # disturbances, levels, fits, method and K, DOFs


def test_another_placement_is_fitted_in_the_page(used):
    """Elsewhere the tattoos are fixed to the true bones, so every fit is exact."""
    step = used['elsewhere']
    assert step['where'] == (
        'Elsewhere: thigh 200 to 300 mm above the knee, shin 25 to 50 % of the way from the knee to the ankle. '
        'Outside the sites a surgeon could use: stress test only.'
    )
    assert shown(step, 'Flexion') == ['40.0°', *['40.0 +0.00'] * 3]
    assert shown(step, 'Joint centre') == ['', *['0.00 off'] * 3]
    assert step['compare'][0] == ['Medium, all on', '8.00', *step['compare'][0][2:4], '0.0 %']
    assert step['compare'][1] == ['Elsewhere, all on', '0.00', '0.00', '0.00', '0.0 %']
    assert step['chosen'] == ['Elsewhere, all on'] and not step['warned']
    assert 'repeats the saved Python results of this body' in step['check'] and used['name'] == 'b1_elsewhere_exam_K1'
    assert used['placeCsv'] == 1 + ef.FRAMES['exam']


def test_the_page_warns_when_its_fit_differs_from_the_saved_results(used):
    """The saved toy errors with holds are free numbers; the Kabsch errors are what the tattoos give."""
    start = used['start']
    assert start['warned'] and 'differs from the saved Python results by up to' in start['check']
    assert 'The estimates shown are the saved ones.' in start['check']
    assert start['chosen'] == ['Medium, all on'] and start['where'].startswith('Medium: thigh 80 to 150 mm')


def test_tattoos_switch_off_and_on(used):
    one = used['one off']
    assert one['chips'] == 'true false true true true true true true' and used['grey'] == [False, True, *[False] * 6]
    assert one['tracking'][0] == ['Tattoos seen', '3 of 3', '4 of 4']
    assert shown(one, 'Flexion') == ['40.0°', *['40.0 +0.00'] * 3]  # three are enough
    assert one['chosen'] == ['Your choice: 3 on the thigh, 4 on the shin']
    assert used['there'] >= 0 and len(used['offByClick']) == 2  # a click on a tattoo of the leg
    none = used['all off']
    assert none['status'] == 'no estimate: too few' and none['compare'][-1][1:] == ['–', '–', '–', '100.0 %']
    three = used['first three']
    assert three['chips'] == 'true true true false true true true false' and three['status'] != none['status']
    again = used['medium again']
    assert again['chosen'] == ['Medium, all on'] and 'false' not in again['chips']


def test_hovering_and_clicking_a_chart(used):
    tip = used['tip'].replace('−', '-')
    assert tip.startswith('frame 3, flexion 80.0°') and 'Truth' in tip and '95 % band' in tip
    assert used['clicked'] == 0


def test_the_address_sets_the_view_and_missing_results_are_named(tmp_path):
    lean = explorer.ExplorerInputs(ef.write_viewer_files(tmp_path / 'files'))
    steps = """<script>ready.then(() => { const pre = document.createElement('pre'); pre.id = 'selftest';
      pre.textContent = JSON.stringify({state, panel: $('#panel').textContent, tabs: [...$('#tabs').children].map(b => b.dataset.tab)}); document.body.append(pre); });</script>"""
    html = with_steps(explorer.write_explorer(lean, tmp_path / 'page.html'), steps)
    address = 'body=b1&motion=random&k=1&dof=ie_deg&frame=2&view=side&mag=5&tab=stress'
    dom, errors = open_page(html, address, tmp_path / 'profile', virtual_ms=2500)
    found = element_json(dom, 'selftest')
    assert not errors and found['panel'] == 'Not shown: this run has no saved results for this tab.'
    assert found['tabs'] == ['findings', 'vs_k', 'bands', 'coverage', 'stress', 'sta_off']  # no comparison without data
    state = {key: str(found['state'][key]) for key in ('body', 'motion', 'k', 'dof', 'frame', 'view', 'mag', 'tab')}
    assert '&'.join(f'{k}={v}' for k, v in state.items()) == address


def test_the_address_sets_the_placement_and_the_tattoos(tmp_path):
    steps = """<script>ready.then(() => { const pre = document.createElement('pre'); pre.id = 'selftest';
      pre.textContent = JSON.stringify({place: state.place, on: isOn(), status: $('#status').textContent}); document.body.append(pre); });</script>"""
    html = with_steps(explorer.write_explorer(ef.write_inputs(tmp_path), tmp_path / 'page.html'), steps)
    dom, errors = open_page(html, 'body=b1&place=elsewhere&off=F2.T4', tmp_path / 'profile', virtual_ms=2500)
    assert not errors and element_json(dom, 'selftest') == {
        'place': 'elsewhere',
        'on': [True, False, True, True, True, True, True, False],
        'status': 'estimate OK',
    }


HIP_STEPS = """<script>
(async () => {
  const out = {};
  const look = () => ({motion: state.motion, k: state.k, clock: $('#clock').textContent, info: $('#holdInfo').textContent, status: $('#status').textContent, methods: [...document.querySelectorAll('#values thead th')].slice(2).map(th => th.textContent), flexion: [...document.querySelector('#values tbody tr').children].slice(1).map(td => td.textContent), chosen: $('#compare tr.sel').textContent, check: $('#fitCheck').textContent, charts: [...document.querySelectorAll('#all h3')].map(h => h.textContent)});
  try {
    await ready; out.start = look(); out.tabs = [...$('#tabs').children].map(b => b.dataset.tab);
    await setBody('b1'); state.k = 1; $('#tabs [data-tab=hip]').click();
    out.tab = {titles: [...document.querySelectorAll('#panel h3')].map(h => h.firstChild.textContent), text: $('#panel').textContent, drawn: [...document.querySelectorAll('#panel svg')].filter(s => s.querySelector('.dot')).length, legend: $('#panel .legend').children.length};
    $('#panel .tools button').click(); setFrame(2); out.shown = look(); out.visible = leg.bones.prior_hip.FEMUR.visible;
    setPlace('elsewhere'); setFrame(2); out.elsewhere = look(); out.csv = csvText(motionTable()).trim().split('\\n').at(-1).split(',').at(-1);
    $('#tabs [data-tab=coverage]').click(); out.coverage = $('#panel .legend').textContent;
    await new Promise(r => setTimeout(r, 400)); out.address = location.hash;
  } catch (e) { out.error = String(e.stack || e); }
  const pre = document.createElement('pre'); pre.id = 'selftest'; pre.textContent = JSON.stringify(out); document.body.append(pre);
})();
</script>"""


def test_the_hip_has_its_motion_its_methods_and_its_tab(tmp_path):
    html = with_steps(explorer.write_explorer(ef.write_inputs(tmp_path, hip=True), tmp_path / 'page.html'), HIP_STEPS)
    dom, errors = open_page(html, '', tmp_path / 'profile', virtual_ms=4000)
    used = element_json(dom, 'selftest')
    assert not errors and 'error' not in used, used.get('error')
    assert used['start']['methods'] == ['Kabsch', 'Holds only', 'Prior + holds']  # the new ones are off at first
    assert 'hip' in used['tabs'] and 'other holds' not in used['start']['info']
    tab = used['tab']
    assert tab['drawn'] == len(tab['titles']) == 4 and tab['legend'] == 5
    assert tab['titles'][0] == 'Flexion, RMSE (°), motion knee and hip: both bend on their own, by placement at K = 1'
    assert '0/0, 90/45' in tab['text'] and 'ASSUMED' in tab['text']
    shown = used['shown']
    assert (shown['motion'], shown['methods']) == (
        'knee_hip',
        ['Prior + holds', 'Holds only, hip', 'Prior + holds, hip'],
    )
    assert shown['flexion'] == ['80.0°', '81.0 +1.00', '81.5 +1.50', '80.3 +0.25'] and used['visible']
    assert shown['clock'] == 'Frame 2 of 2, true flexion 80.0°, hip 80.0°'
    assert shown['info'].endswith('The methods with the hip use other holds, knee/hip: 0/0, 90/45.')
    assert 'True angles (°), knee solid, hip faint' in shown['charts']
    elsewhere = used['elsewhere']  # fitted in the page: the tattoos are fixed to the bones, so every error is 0
    assert [cell[-5:] for cell in elsewhere['flexion'][1:]] == ['+0.00'] * 3
    assert 'Motion: Knee and hip' in elsewhere['check'] and 'repeats the saved Python results' in elsewhere['check']
    assert float(used['csv']) == pytest.approx(80, abs=0.01)
    assert 'hip' not in used['coverage'] and 'methods=row_A.holds_hip.prior_hip' in used['address']


SKIN_STEPS = """<script>
(async () => {
  const out = {};
  try {
    await ready;
    out.skin = DATA.skins.current; out.title = document.title; out.address = Object.fromEntries(new URLSearchParams(location.hash.slice(1)));
    out.pressed = [...document.querySelectorAll('#skin button')].filter(b => b.getAttribute('aria-pressed') === 'true').map(b => b.textContent);
    out.label = $('#labels .skin').textContent; out.info = $('#bodyInfo').textContent; out.colour = getComputedStyle(document.querySelector('header')).backgroundColor;
    out.state = {body: state.body, motion: state.motion, k: state.k, frame: state.frame, place: state.place, tab: state.tab, off: [...state.off], kabsch: state.show.kabsch};
    out.flexion = document.querySelector('#values tbody tr').textContent; out.name = fileName();
    $('#tabs [data-tab=skins]').click(); const p = $('#panel');
    out.tab = {text: p.textContent, titles: [...p.querySelectorAll('h3')].map(h => h.firstChild.textContent), drawn: [...p.querySelectorAll('svg')].filter(s => s.querySelector('.dot')).length};
    if (!H.has('y')) {   // the page that was opened: change everything, then the other skin model
      await setBody('b1'); state.motion = 'exam'; [...document.querySelectorAll('#k button')].find(b => b.textContent.startsWith('1')).click(); setFrame(2);
      [...document.querySelectorAll('#quick button')].find(b => b.textContent.startsWith('First 3')).click();
      [...document.querySelectorAll('#methods button')].find(b => b.textContent.startsWith('Kabsch')).click();
      [...document.querySelectorAll('#skin button')].find(b => b.getAttribute('aria-pressed') === 'false').click(); return;
    }
  } catch (e) { out.error = String(e.stack || e); }
  const pre = document.createElement('pre'); pre.id = 'selftest'; pre.textContent = JSON.stringify(out); document.body.append(pre);
})();
</script>"""


@pytest.mark.slow
@pytest.mark.parametrize(('opened', 'reached'), [(0, 'fitted'), (1, 'original')])
def test_the_skin_switch_opens_the_other_page_with_the_same_view(tmp_path, opened, reached):
    written = [with_steps(p, SKIN_STEPS) for p in explorer.write_skin_models(ef.skin_pages(tmp_path))]
    dom, errors = open_page(written[opened], '', tmp_path / 'profile', virtual_ms=6000)
    assert not errors
    found = element_json(dom, 'selftest')
    assert 'error' not in found, found.get('error')
    assert found['skin'] == reached and found['pressed'] == [reached.capitalize()]
    assert found['label'] == f'SKIN MODEL: {reached.upper()}' and found['title'].startswith(f'Skin model {reached}:')
    assert found['info'].startswith(f'b1: skin model {reached}, skin slide linear rigid')
    kept = {'body': 'b1', 'motion': 'exam', 'k': 1, 'frame': 2, 'place': 'medium', 'tab': 'skins', 'kabsch': False}
    assert {key: found['state'][key] for key in kept} == kept and len(found['state']['off']) == 2
    assert found['name'].startswith(f'b1_{reached}_skin_medium_without_')
    tab = found['tab']
    assert (
        all(any(title.startswith(name) for title in tab['titles']) for name in ('Original', 'Fitted'))
        and tab['drawn'] >= 4
    )
    assert sum('(this page)' in title for title in tab['titles']) == 2
