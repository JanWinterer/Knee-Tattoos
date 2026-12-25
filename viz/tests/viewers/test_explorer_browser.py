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
    values: cells('#values tbody tr'), tracking: cells('#tracking tbody tr'), methods: cells('#values thead tr')[0].slice(2), focus: document.querySelectorAll('#focus .line').length, areas: document.querySelectorAll('#focus .area').length, meshes: leg.count().meshes, geometries: leg.count().geometries}; out.steps.push(s); return s; };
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
    return [cell.replace('−', '-') for cell in row[1:]]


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
        ['Tattoos seen', '2 of 2', '2 of 2'],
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
    assert step['status'] == 'no estimate: too few markers'
    assert shown(step, 'Flexion') == ['80.0°', 'none', 'none', 'none']


def test_a_k_above_the_holds_of_a_body_is_left_out(used):
    step = used['K above its holds']
    assert used['frozen'] is False  # its bones leave the 3D view
    assert step['methods'] == ['Kabsch'] and step['info'] == 'This body has only 1 extra holds, fewer than K = 2.'


def test_switching_bodies_leaves_nothing_behind(used):
    """One skin, one ball per tattoo, truth and three methods with two bones each; four shapes on the graphics card."""
    counts = [(used[s]['meshes'], used[s]['geometries']) for s in ('start', 'other body', 'back')]
    assert counts == [(1 + 4 + 8, 4), (1 + 6 + 8, 4), (1 + 4 + 8, 4)]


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
    assert rows[1]['tattoos_femur'] == '2' and rows[0]['tattoos_femur'] == '3'  # one tattoo missing in frame 1


def test_every_result_tab_shows_its_charts(used):
    tabs = used['tabs']
    assert list(tabs) == ['findings', 'vs_k', 'bands', 'coverage', 'stress', 'sta_off', 'cover', 'layout']
    assert '<strong>' not in tabs['findings']['text'] and 'One hold helps.' in tabs['findings']['text']
    for name, tab in tabs.items():
        assert 'Not shown' not in tab['text'] and tab['charts'] == tab['drawn'], name
    assert tabs['layout']['titles'] == [f'Varus, RMSE (°): {which} layout, c00' for which in ('first', 'strict')]
    cover = tabs['cover']['titles']
    assert cover[:2] == ['Varus, RMSE (°): before, c00', 'Varus, RMSE (°): after, c00']
    assert 'bone outside the skin in 0 of 2 bodies' in cover[2]
    assert tabs['sta_off']['titles'][1].endswith('all skin artefacts off')
    assert tabs['stress']['charts'] == 12 and 'share of frames without an estimate' in tabs['stress']['text']
    assert tabs['vs_k']['charts'] == 2 + 1 + 7
    assert used['numbers'] == 4 * 2 * 3 * 7 * 6  # disturbances, levels, fits, method and K, DOFs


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
