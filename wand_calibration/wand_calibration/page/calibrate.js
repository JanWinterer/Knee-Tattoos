/* The calibration page: runs a procedure on the local server, plays it, and shows its values. A saved page (no options) has
   one run and nothing to set. */
'use strict';
const DOFS = {flexion_deg: 'Knee flexion', varus_deg: 'Varus', ie_deg: 'Internal rotation', ml_mm: 'Lateral shift', ap_mm: 'Anterior drawer', pd_mm: 'Distraction'};
const INK = {truth: '--truth', tattoos: '--kabsch', calibrated: '--holds'}, CALLED = {truth: 'True', tattoos: 'Tattoos alone', calibrated: 'Calibrated'};
const saved = !DATA.options, view = new WandScene($('#scene')), runs = [];
let R = null, film = null, t = 0, playing = false, speed = 1, dof = 'flexion_deg', current = null, dirty = false, busy = false, lastPanel = '', plots = [];
const still = matchMedia('(prefers-reduced-motion: reduce)').matches, show = {skin: true, tattoos: true, points: true};
const deg = v => fin(v) ? `${minus(v.toFixed(1))}°` : '–', val = (v, d) => fin(v) ? minus(v.toFixed(d.endsWith('_deg') ? 1 : 1)) + (d.endsWith('_deg') ? '°' : ' mm') : '–';
const capital = s => s[0].toUpperCase() + s.slice(1);

/* ---- the panel beside the picture ---- */
function table(head, rows, attrs = {}) {
  const e = el('table', attrs), h = el('tr'), b = el('tbody'); head.forEach(x => { const th = el('th'); th.append(x); h.append(th); });
  rows.forEach(({cells, cls = '', id, act}) => { const r = el('tr', cls ? {class: cls} : {}); if (id) r.dataset.id = id; cells.forEach(c => { const td = el('td'); td.append(c ?? '–'); r.append(td); }); if (act) r.addEventListener('click', act); b.append(r); });
  if (head.length) { const th = el('thead'); th.append(h); e.append(th); } e.append(b); return e;
}
const keyed = (m, text = CALLED[m]) => { const s = el('span'), k = el('i', {class: 'key'}); k.style.background = `var(${INK[m]})`; s.append(k, text); return s; };
const para = text => el('p', {}, text);

const PANELS = {
  leg() {
    const s = R.scene.segments, n = b => s.filter(x => x === b).length, at = b => { const c = R.touches.map(list => list.filter(x => x.bone === b).length), [a, z] = [Math.min(...c), Math.max(...c)]; return a === z ? String(a) : `${a} to ${z}`; };
    return [el('h3', {}, 'What will happen'), table([], [
      {cells: ['Leg', `${R.body.replace('_', ' ')}, ${R.side}`]}, {cells: ['Tattoos', `${n('FEMUR')} thigh, ${n('TIBIA')} shank`]}, {cells: ['Holds', String(R.holds.length)]},
      {cells: ['Points per hold', `${at('FEMUR')} femur, ${at('TIBIA')} tibia`]}, {cells: ['Tracked frames', String(R.tracking.times.length)]}]),
      para('Play the whole procedure, or click a step below the picture.')];
  },
  touch(now) {
    const list = R.touches[now.hold], out = R.points.filter(x => !x.holds.includes(now.hold));
    return [el('h3', {}, now.hold ? `Hold ${now.hold + 1}: touch the points again` : 'Reference hold: touch the points'),
      table(['', 'Point', 'Off'], [...list.map((x, i) => ({cells: ['○', `${capital(boneName[x.bone])}: ${x.point}`, `${x.off_mm.toFixed(1)} mm`], id: i})), ...out.map(x => ({cells: ['×', `${capital(boneName[x.bone])}: ${x.point}`, 'out of reach'], cls: 'left'}))], {class: 'touchlist'}),
      para(R.scanned ? 'Off: distance between the touch and the same landmark on the scan, once the scan is laid onto all of them.' : 'Off: distance between this touch and the first one, once the bone is laid onto all of them.'), ...(out.length ? [para('A straight probe does not get to every place at this knee angle. These are left out here and used at the holds where they are open.')] : [])];
  },
  fit(now) {
    const h = R.holds[now.hold], list = el('ol', {class: 'how'}), n = s => R.touches[now.hold].filter(x => x.bone === s).length;
    list.append(...(R.scanned ? ['The scan shows the whole bone, with the landmarks marked on it.', 'It is moved until its marks are closest to the touched points (least squares).', 'A hand can slip along the bone but not off it. So the bone is also moved until the touched points lie on its surface.']
      : ['At the reference hold the touched points stand for the bone.', 'At every other hold the same points are matched to them (least squares). That gives the motion of the bone.']).map(x => el('li', {}, x)));
    return [el('h3', {}, now.hold ? `Hold ${now.hold + 1}: where the bones are` : 'How the points place the bone'), list,
      table(['', 'Points', 'Off (rms)'], SEGMENTS.map(s => ({cells: [capital(boneName[s]), String(n(s)), `${h.fit_mm[s].toFixed(1)} mm`]}))),
      table(['', 'At this hold'], ['knee', 'varus', 'rotation'].map(a => ({cells: [{knee: 'Knee flexion', varus: 'Varus', rotation: 'Internal rotation'}[a], deg(h.measured[a])]}))),
      ...(now.hold ? [] : [para(R.scanned ? 'Only the knee end is touched. The long axes come with the scan, so hip and ankle are not needed.' : 'Without a scan the long axes are unknown, so all angles count from this hold.')]), ...truthLine(h)];
  },
  compare(now) {
    const h = R.holds[now.hold], names = {knee: 'Knee flexion', varus: 'Varus', rotation: 'Internal rotation', hip: 'Hip flexion'};
    return [el('h3', {}, `The skin error at ${h.name}`),
      table(['', 'Touched', keyed('tattoos'), 'Error'], Object.keys(names).map(a => ({cells: [names[a], deg(h.measured[a]), deg(h.shown[a]), deg(h.shown[a] - h.measured[a])]}))),
      table(['Tattoos put the bone off by', 'Turned', 'Shifted'], SEGMENTS.map(s => ({cells: [capital(boneName[s]), deg(h.error_deg[s]), `${h.error_mm[s].toFixed(1)} mm`]}))),
      para('Errors of both bones can cancel in one knee angle and add up in another.'), ...truthLine(h)];
  },
  correction() {
    const c = R.correction, [first, second] = c.angles, chart = el('div', {class: 'plot'}), chart2 = el('div', {class: 'plot'}), names = {knee: 'Knee', hip: 'Hip', varus: 'Varus', rotation: 'Rotation'};
    const xs = [...new Set([...c.grid, ...c.holds.map(h => h.x)])].sort((a, b) => a - b), at = (line, x) => { const g = c.grid, j = g.findIndex(v => v >= x); if (j <= 0) return line[j ? line.length - 1 : 0]; const f = (x - g[j - 1]) / (g[j] - g[j - 1]); return line[j - 1] * (1 - f) + line[j] * f; };
    const inks = {FEMUR: '--femur', TIBIA: '--tibia'}, dashes = ['none', '6 4', '2 4'], called = a => names[a] ?? capital(a.replaceAll('_', ' ')), step = xs[xs.length - 1] - xs[0] > 60 ? 30 : 10;
    const ticks = []; for (let v = Math.ceil(xs[0] / step) * step; v <= xs[xs.length - 1]; v += step) ticks.push([v, minus(String(v))]);
    const spec = unit => ({x: xs, xTicks: ticks, xName: `${called(first)} angle shown by the tattoos (°)`, unit: unit === 'deg' ? '°' : ' mm', digits: 1, title: i => `${called(first)} ${minus(xs[i].toFixed(0))}°`,
      series: SEGMENTS.flatMap(s => [...c.lines.map((l, k) => ({name: `${boneName[s]}${second ? ` at ${called(second).toLowerCase()} ${minus(String(l.level))}°` : ''}`, color: inks[s], dash: dashes[k % 3], y: xs.map(x => at(l[s][unit], x))})), {name: `${boneName[s]} at a hold`, color: inks[s], points: 5, y: xs.map(x => c.holds.find(h => h.x === x)?.[s][unit] ?? NaN)}])});
    for (const box of [chart, chart2]) box.addEventListener('pointermove', () => box.querySelectorAll('.tip-row').forEach(r => { if (r.children[1].textContent === 'none') r.remove(); }));   // no hold at this angle
    const legend = el('div', {class: 'legend'}); for (const s of SEGMENTS) { const i = el('span'), k = el('i'); k.style.background = `var(${inks[s]})`; i.append(k, capital(boneName[s])); legend.append(i); }
    queueMicrotask(() => { plots = [plot(chart, spec('deg')), plot(chart2, spec('mm'))]; });
    return [el('h3', {}, 'The correction'), para(`How far the tattoos put each bone off, by ${c.angles.map(a => called(a).toLowerCase()).join(' and ')} angle. Dots are the holds${second ? `. Lines: ${c.lines.map((l, k) => `${['solid', 'dashed', 'dotted'][k % 3]} at ${called(second).toLowerCase()} ${minus(String(l.level))}°`).join(', ')}` : ''}.`), legend, el('b', {}, 'Turned (°)'), chart, el('b', {}, 'Shifted (mm)'), chart2];
  },
  tracking() {
    const truth = !!R.tracking.values.truth, box = el('div', {id: 'live'});
    const rms = (d, name) => `${name} ${val(R.rmse.tattoos[d], d)} → ${val(R.rmse.calibrated[d], d)}`;
    return [el('h3', {}, 'Tracking'), box, ...(truth ? [para('Small: the error at this moment. Click a row to plot it below.'), el('b', {}, 'Over the whole motion'), para(`Root mean square error, tattoos alone → calibrated: ${rms('flexion_deg', 'flexion')}, ${rms('varus_deg', 'varus')}, ${rms('ie_deg', 'rotation')}.`)] : [para('No truth is known for this leg, so there are no errors to show.')])];
  },
};
const truthLine = h => h.truth_deg ? [para(`Against the true bone: femur ${h.truth_deg.FEMUR.toFixed(2)}° and ${h.truth_mm.FEMUR.toFixed(2)} mm, tibia ${h.truth_deg.TIBIA.toFixed(2)}° and ${h.truth_mm.TIBIA.toFixed(2)} mm off.`)] : [];

function live(frame) {
  const box = $('#live'); if (!box) return; const V = R.tracking.values, E = R.tracking.errors, truth = !!V.truth;
  const cell = (m, d) => { const s = el('span', {}, val(V[m][d][frame], d)); if (truth) s.append(el('small', {}, fin(E[m][d][frame]) ? fmtS(E[m][d][frame], 1) : '–')); return s; };
  box.replaceChildren(table(['', ...(truth ? ['True'] : []), keyed('tattoos', 'Tattoos'), keyed('calibrated')], R.dofs.map(d => ({cells: [DOFS[d], ...(truth ? [val(V.truth[d][frame], d)] : []), cell('tattoos', d), cell('calibrated', d)], cls: d === dof ? 'sel' : '', act: () => pickDof(d)})), {class: 'pickrow'}),
    el('p', {class: 'sub'}, `${R.tracking.times[frame].toFixed(1)} s · tattoos seen: ${R.tracking.seen.FEMUR[frame]} thigh, ${R.tracking.seen.TIBIA[frame]} shank${R.tracking.outside[frame] ? ' · outside the range of the holds' : ''}`));
}

/* ---- one moment ---- */
function draw() {
  if (!film) return;
  const now = film.at(t); view.draw({...now, show});
  $('#caption b').textContent = now.title; $('#caption span').textContent = now.text;
  const key = `${now.panel}${['touch', 'fit', 'compare'].includes(now.panel) ? now.hold : ''}`;
  if (key !== lastPanel) { lastPanel = key; plots = []; $('#now').replaceChildren(...PANELS[now.panel](now)); $('#now').scrollTop = 0; }
  if (now.panel === 'touch') document.querySelectorAll('.touchlist tbody tr').forEach((r, i) => { if (r.className === 'left') return; r.className = `${i < now.touched ? 'done' : ''}${i === now.at ? ' at' : ''}`; r.cells[0].textContent = i < now.touched ? '●' : '○'; });
  if (now.panel === 'tracking') { live(now.frame); outcome.cursors?.forEach(p => p.cursor(now.frame)); }
  [...$('#steps').querySelectorAll('button')].forEach((b, i) => { b.setAttribute('aria-pressed', i === now.step); b.classList.toggle('done', film.steps[i].end <= t + 1e-6); });
  const name = $('#pointName'), touch = now.at === null || now.at === undefined ? null : R.touches[now.hold][now.at], at = touch && view.screen(new THREE.Vector3(...touch.tip));
  name.hidden = !at; if (at) { name.textContent = touch.point; name.style.left = `${Math.min(at[0], $('#scene').clientWidth - 190)}px`; name.style.top = `${at[1]}px`; const handle = view.screen(new THREE.Vector3(...touch.tip).addScaledVector(new THREE.Vector3(...touch.direction), 0.05)); name.classList.toggle('left', !!handle && handle[0] > at[0] && at[0] > 200); }
  $('#seek').value = Math.round(1000 * t / film.total); if (!saved) markHold(now.panel === 'leg' || now.panel === 'tracking' || now.panel === 'correction' ? -1 : now.hold);
  legend(now);
}
let legendNow = '';
function legend(now) {
  const bone = now.panel === 'tracking' ? (R.tracking.solid === 'truth' ? 'True bone' : 'Calibrated') : now.panel === 'compare' ? 'Touched bone' : 'Bone';
  const items = [['--bone', bone, false], ...(now.ghosts.scan ? [['--touch', 'Scan', false]] : []), ...(now.ghosts.tattoos ? [['--kabsch', 'Tattoos alone', false]] : []), ...(now.ghosts.calibrated ? [['--holds', 'Calibrated', false]] : []), ['--touch', 'Touched point', true]], key = JSON.stringify(items);
  if (key === legendNow) return; legendNow = key;
  $('#legend').replaceChildren(...items.map(([c, text, dotted]) => { const s = el('span'), i = el('i', dotted ? {class: 'dotted'} : {}); i.style.background = `var(${c})`; s.append(i, text); return s; }));
}
function setPlay(on) { playing = on; $('#play').textContent = on ? 'Pause' : 'Play'; $('#play').setAttribute('aria-pressed', on); if (on) $('#playAll').hidden = true; }
function goTo(time, play = false) { t = Math.max(0, Math.min(film.total, time)); $('#playAll').hidden = true; setPlay(play); draw(); }
const goStep = by => { const i = film.at(t).step, s = film.steps; goTo(by < 0 && t > s[i].start + 0.4 ? s[i].start : s[Math.max(0, Math.min(s.length - 1, i + by))].start, playing); };
let last = performance.now();
requestAnimationFrame(function loop(time) { const dt = Math.min(0.1, (time - last) / 1000); last = time; if (playing && film) { t += dt * speed; if (t >= film.total) { t = film.total; setPlay(false); } draw(); } requestAnimationFrame(loop); });

/* ---- the result ---- */
function outcome() {
  $('#outcome').hidden = false; const E = R.rmse, truth = !!E.calibrated, rows = R.dofs.map(d => ({cells: [DOFS[d], ...(truth ? [val(E.tattoos[d], d), val(E.calibrated[d], d)] : ['–', '–'])], cls: d === dof ? 'sel' : '', act: () => pickDof(d)}));
  $('#rmse').replaceWith(Object.assign(table(['', keyed('tattoos'), keyed('calibrated')], rows, {class: 'pickrow'}), {id: 'rmse'}));
  $('#outcomeNote').textContent = truth ? `${R.body.replace('_', ' ')}, ${R.holds.length} hold${R.holds.length > 1 ? 's' : ''}, ${R.tracking.times.length} tracked frames of one motion. One leg and one motion: compare several bodies before drawing conclusions.` : 'This recording has no truth, so there is no error to show.';
  $('#warnings').replaceChildren(...R.warnings.map(w => el('li', {}, capital(w))));
  const x = R.tracking.times, V = R.tracking.values, unit = dof.endsWith('_deg') ? '°' : ' mm', spec = {x, xName: 'Time (s)', unit, digits: 1, title: i => `${x[i].toFixed(1)} s`, pick: i => goTo(trackStart() + i / Math.max(1, x.length - 1) * (film.total - trackStart()))};
  $('#valueLegend').replaceChildren(...['truth', 'tattoos', 'calibrated'].filter(m => V[m]).map(m => { const s = el('span'), k = el('i'); k.style.background = `var(${INK[m]})`; s.append(k, CALLED[m]); return s; }));
  $('#valueTitle').textContent = `${DOFS[dof]} (${unit.trim()})`; $('#errorTitle').textContent = `${DOFS[dof]}, error (${unit.trim()})`; $('#errorPlot').closest('.card').hidden = !truth;
  const lines = (values, names) => names.filter(m => values[m]).map(m => ({name: CALLED[m], color: INK[m], width: m === 'truth' ? 3 : 2, y: values[m][dof].map(v => v ?? NaN)}));
  outcome.cursors = [plot($('#valuePlot'), {...spec, label: `${DOFS[dof]} over time`, series: lines(V, ['truth', 'tattoos', 'calibrated'])}), ...(truth ? [plot($('#errorPlot'), {...spec, label: `Error of ${DOFS[dof]} over time`, series: lines(R.tracking.errors, ['tattoos', 'calibrated'])})] : [])];
}
const trackStart = () => film.steps[film.steps.length - 1].start;
function pickDof(d) { dof = d; outcome(); draw(); }

function showRun(result, start = 0) {
  R = result; view.load(R); $('#show-skin').hidden = !R.scene.skin; film = story(R); lastPanel = legendNow = ''; t = Math.min(start, film.total);
  $('#labels').replaceChildren(...R.labels.map(x => el('span', {}, x))); $('#problem').hidden = true;
  $('#steps').replaceChildren(...film.steps.map((s, i) => { const li = el('li'); li.append(button(`${i + 1} ${s.title}`, {title: s.text}, () => goTo(s.start, !still))); return li; }));
  $('#foot').replaceChildren(para(R.label), para('A research prototype, not a medical device. Shifts count from the reference hold. ' + (R.scanned ? 'The bone axes are those of the scan, the same as under “Method results”.' : 'Without a scan the angles count from the reference hold too.')));
  outcome(); draw();
}

/* ---- runs on the server ---- */
async function post(address, body) {
  try { const answer = await fetch(address, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)}); return answer.ok ? await answer.json() : {problem: `The server refused this (${answer.status}).`}; }
  catch { return {problem: 'The local server does not answer. Start it again with: make demo-wand'}; }
}
function setBusy(on, text = '') { busy = on; $('#busy').hidden = !on; $('#busy span').textContent = text; $('#run').disabled = on; }
function note() { $('#runNote').textContent = busy ? '' : dirty ? 'Changed. Calculate to see the effect.' : runs.length ? 'Up to date.' : ''; }
async function calculate() {
  if (busy) return; const wanted = structuredClone(S), first = !runs.length; setPlay(false);
  setBusy(true, 'Posing the leg and touching the points. New holds take a few seconds.'); note();
  const result = await post('/api/run', wanted); setBusy(false);
  if (result.problem) { $('#problem').textContent = result.problem; $('#problem').hidden = false; $('#playAll').hidden = !film; note(); return; }
  runs.push({id: runs.length + 1, settings: wanted, result}); current = runs.length; for (const r of runs.slice(0, -8)) r.result = null;   // the pictures of the last eight stay in memory
  dirty = JSON.stringify(S) !== JSON.stringify(wanted); showRun(result); $('#playAll').hidden = false; if (!first) $('#playAll').textContent = 'Play everything'; runTable(); note(); renderPoints(); renderWand();
}
function runRows() { return runs.map(r => { const e = r.errors ??= r.result.rmse, five = m => ['flexion_deg', 'varus_deg', 'ie_deg'].map(d => e[m]?.[d] ?? null); return {r, body: (r.body ??= r.result.body), what: describe(r.settings), numbers: [...five('calibrated'), ...five('tattoos')]}; }); }
function runTable() {
  const rows = runRows();
  const e = table(['Run', 'Leg', 'Settings', keyed('calibrated', 'Calibrated: flexion'), 'varus', 'rotation', keyed('tattoos', 'Tattoos alone: flexion'), 'varus', 'rotation'], rows.map(x => ({cells: [`${x.r.id}`, x.body.replace('_', ' '), x.what, ...x.numbers.map(v => fin(v) ? v.toFixed(2) : '–')], cls: x.r.id === current ? 'sel' : '', act: () => again(x.r)})), {class: 'pickrow'});
  e.id = 'runs'; $('#runs').replaceWith(e);
}
async function again(run) {
  if (busy) return; setSettings(run.settings); dirty = false;
  if (!run.result) { setBusy(true, 'Calculating this run again.'); run.result = await post('/api/run', run.settings); setBusy(false); }
  current = run.id; showRun(run.result, t); setPlay(false); runTable(); note();
}

/* ---- start ---- */
$('#views').append(...Object.entries(CAMERA).map(([id, name]) => button(name, {}, () => { view.look(id); auto.setAttribute('aria-pressed', false); draw(); })));
const auto = button('Follow', {'aria-pressed': true, title: 'The camera moves with the procedure. Drag the picture to look from elsewhere.'}, () => { view.automatic = !view.automatic; auto.setAttribute('aria-pressed', view.automatic); draw(); }); $('#views').prepend(auto); view.onManual = () => auto.setAttribute('aria-pressed', false);
for (const [id, name] of [['skin', 'Skin'], ['tattoos', 'Tattoos'], ['points', 'Points']]) { const b = button(name, {'aria-pressed': true}, () => { show[id] = !show[id]; b.setAttribute('aria-pressed', show[id]); draw(); }); b.id = `show-${id}`; $('#visible').append(b); }
$('#play').addEventListener('click', () => { if (!film) return; if (!playing && t >= film.total - 1e-6) t = 0; setPlay(!playing); draw(); });
$('#playAll').addEventListener('click', () => goTo(0, true));
$('#toResult').addEventListener('click', () => $('#outcome').scrollIntoView({behavior: still ? 'auto' : 'smooth'}));
$('#back').addEventListener('click', () => film && goStep(-1)); $('#next').addEventListener('click', () => film && goStep(1));
$('#seek').addEventListener('input', e => film && goTo(film.total * e.target.value / 1000)); $('#speed').addEventListener('change', e => { speed = +e.target.value; });
document.addEventListener('keydown', e => { if (!film || /INPUT|SELECT|TEXTAREA|BUTTON|SUMMARY/.test(e.target.tagName)) return; if (e.key === ' ') { $('#play').click(); e.preventDefault(); } else if (e.key === 'ArrowRight') goStep(1); else if (e.key === 'ArrowLeft') goStep(-1); });
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { view.theme(); draw(); });
new ResizeObserver(() => draw()).observe($('#scene'));

if (saved) { document.body.classList.add('saved'); showRun(DATA.result); }
else {
  changed = () => { delete S.name; delete S.note; $('#setupNote').textContent = $('#setup').value = ''; stale(); };   // by hand: no longer the example it began as
  const stale = () => { dirty = true; $('#json').value = JSON.stringify(S, null, 1); note(); };
  const examples = Object.entries(O.setups); $('#setup').append(new Option('Choose …', ''), ...examples.map(([id, s]) => new Option(s.name ?? id, id)));
  $('#setup').addEventListener('change', e => { const s = O.setups[e.target.value]; if (!s) return; setSettings(s); stale(); calculate(); });
  $('#addHold').addEventListener('click', () => { const top = Math.max(...S.holds.map(h => h.knee || 0)); S.holds.push({knee: top + 20 <= 110 ? top + 20 : 60}); renderHolds(); changed(); });
  $('#settings').addEventListener('submit', e => { e.preventDefault(); calculate(); });
  const useText = text => { let s; try { s = JSON.parse(text); } catch (error) { $('#problem').textContent = `Not valid JSON: ${error.message}`; $('#problem').hidden = false; return; } setSettings(s); $('#setup').value = ''; stale(); calculate(); };
  $('#jsonUse').addEventListener('click', () => useText($('#json').value)); $('#jsonSave').addEventListener('click', () => download(`${(S.name ?? 'procedure').replace(/[^\w-]+/g, '_')}.json`, JSON.stringify(S, null, 1), 'application/json'));
  $('#jsonOpen').addEventListener('change', async e => { const f = e.target.files[0]; if (f) useText(await f.text()); e.target.value = ''; });
  const pick = on => { $('#pick').setAttribute('aria-pressed', on); $('#pick').textContent = on ? 'Click on a bone … (press again to stop)' : 'Add points by clicking on the bone'; $('#scene').classList.toggle('pick', on); if (on) { setPlay(false); $('#playAll').hidden = true; } else $('#pickNote').textContent = ''; };
  $('#pick').addEventListener('click', () => pick($('#pick').getAttribute('aria-pressed') !== 'true'));
  let down = null; view.renderer.domElement.addEventListener('pointerdown', e => { down = [e.clientX, e.clientY]; });
  view.renderer.domElement.addEventListener('pointerup', e => { if (!down || $('#pick').getAttribute('aria-pressed') !== 'true' || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4) return; const hit = view.boneAt(e.clientX, e.clientY); if (hit) addPoint(boneName[hit.bone], hit.at_mm); });
  $('#runsCsv').addEventListener('click', () => download('runs.csv', csvText({columns: ['run', 'leg', 'settings', 'flexion_calibrated_deg', 'varus_calibrated_deg', 'rotation_calibrated_deg', 'flexion_tattoos_deg', 'varus_tattoos_deg', 'rotation_tattoos_deg'], rows: runRows().map(x => [x.r.id, x.body, x.what, ...x.numbers])})));
  $('#save').addEventListener('click', async () => { const run = runs.find(r => r.id === current); if (!run || busy) return; $('#saveNote').textContent = 'Saving …'; const a = await post('/api/save', run.settings); $('#saveNote').textContent = a.problem ?? `Saved: ${a.file}`; });
  setSettings({source: O.source.body === 'skel_000' ? {} : {body: O.source.body}}); calculate();
}
