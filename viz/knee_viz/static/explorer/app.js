/* The explorer page: the selectors (state), the body in 3D, its tattoos, its values at the current frame and over time. The
   result tabs are in results.js. With the page's own dataset and every tattoo on, the estimates are the saved ones; with
   another placement or a tattoo switched off they are fitted here (fit.js).
   With two skin models (DATA.skins) each has its own page; the switch opens the other page at the same address.
   Address: #body=skel_001&motion=exam&k=1&dof=varus_deg&frame=60&view=close&mag=5&tab=stress&place=high&off=F3.T5&methods=kabsch.row_A */
'use strict';
const VALUES = DATA.dofs.map(d => d.id), SIX = VALUES.slice(0, 6), JC = 'jc_mm', BAND_Z = 1.959964, NEAR_HOLD_DEG = 2;
const COLORS_3D = {truth: '--bone', ...COLOR};
const state = {body: DATA.median, motion: null, k: DATA.ks.includes(2) ? 2 : DATA.ks[0], dof: 'flexion_deg', frame: null /* null: where the knee bends most */, place: DATA.placements.find(p => p.saved).id, off: new Set() /* 'F3': the third femur tattoo */, view: 'oblique', mag: 1, tab: 'findings', fit: 'plain', metric: 'rmse', table: false,
  show: {truth: true, skin: true, tattoos: true, ...Object.fromEntries(DATA.methods.map(m => [m.id, !m.hip]))}};
const SKIN = Object.fromEntries((DATA.skins?.models ?? []).map(s => [s.id, s])), skin = SKIN[DATA.skins?.current];   // the skin models with a page, and the one of this page
const opened = new Map();   // the last bodies looked at
let leg, meta, get, cursors = [], playing = false;

/* the tattoos of the body shown, in the placement shown */
const PLACE = Object.fromEntries(DATA.placements.map(p => [p.id, p]));
const segments = (place = state.place) => meta.tattoos[place].segments;
const tattooNames = () => { const count = {FEMUR: 0, TIBIA: 0}; return segments().map(s => s[0] + ++count[s]); };   // F1 .. F8, T1 .. T8
const isOn = () => tattooNames().map(name => !state.off.has(name));
const fitted = () => !PLACE[state.place].saved || isOn().includes(false);   // the estimates come from fit.js
const fits = new Map();   // the last fits of the body shown
function fitOf(place, on) {
  const key = `${state.body} ${place} ${on.map(Number).join('')}`; if (!fits.has(key)) { if (fits.size > 12) fits.delete(fits.keys().next().value); fits.set(key, new TattooFit(get, meta, PLACE[place], on)); }
  return fits.get(key);
}
const allOn = place => segments(place).map(() => true);
/* the motion with the hip moved on its own has its own RMSE; the others count together */
const together = () => meta.extra.includes(state.motion) ? meta.extra : Object.keys(meta.frames).filter(m => !meta.extra.includes(m));
const savedRmse = place => meta.extra.includes(state.motion) ? meta.tattoos[place].extra : meta.tattoos[place];

/* the arrays of the motion shown: those made here, else the saved ones */
let made = {};
const arr = name => made[name] ?? get(`${state.motion}/${name}`);
function makeArrays() {
  const P0 = meta.tattoos[state.place].P0_mm, at = get(`tattoos/${state.place}/${state.motion}`), [R, t] = [get(`${state.motion}/true_R`), get(`${state.motion}/true_t`)], world = {shape: at.shape, P: at.P, data: new Float32Array(at.data.length)};
  segments().forEach((seg, n) => { const s = seg === 'TIBIA' ? 1 : 0; for (let p = 0; p < at.P; p++) for (let i = 0; i < 3; i++) world.data[(3 * n + i) * at.P + p] = [0, 1, 2].reduce((sum, j) => sum + R.data[(9 * s + 3 * i + j) * at.P + p] * (P0[n][j] / 1000 + at.data[(3 * n + j) * at.P + p]), t.data[(3 * s + i) * at.P + p]); });
  made = {...(fitted() ? fitOf(state.place, isOn()).motion(state.motion) : {}), markers: world};
}
const frames = () => meta.frames[state.motion];
const run = (m, k = state.k) => meta.runs.findIndex(([id, holds]) => id === m && holds === runK(m, k));
const activeRuns = () => Object.fromEntries(DATA.methods.map(m => [m.id, run(m.id)]).filter(([, r]) => r >= 0));
function errorOf(r, dof) {   // estimate minus truth per frame; the joint centre as a distance
  const e = arr('error'); if (dof !== JC) return row(e, 9 * r + SIX.indexOf(dof));
  const [x, y, z] = [6, 7, 8].map(c => row(e, 9 * r + c)); return x.map((v, p) => Math.hypot(v, y[p], z[p]));
}
const truthOf = dof => dof === JC ? null : row(arr('truth'), SIX.indexOf(dof));
function sdOf(r, dof) { const i = ['flexion_deg', 'varus_deg'].indexOf(dof); if (i < 0) return null; const sd = row(arr('sd'), 2 * r + i); return sd.some(Number.isFinite) ? sd : null; }
const seen = seg => { const m = arr('markers'), on = isOn(); return Array.from({length: frames()}, (_, p) => segments().reduce((n, s, i) => n + (s === seg && on[i] && Number.isFinite(m.data[3 * i * m.P + p])), 0)); };
const hipOf = () => { const thigh = meta.hip_holds && get(`thigh/${state.motion}`); return thigh && Array.from({length: frames()}, (_, p) => TattooFit.hipFlexion(thigh, p)); };   // true hip flexion per frame, if saved
const hasTissue = () => arr('tissue').data.some(Number.isFinite);   // older mesh files have none
const placed = seg => segments().filter((s, i) => s === seg && isOn()[i]).length;

/* selectors */
function buttons(box, options, current, choose, cls) {
  const all = options.map(([value, text, color]) => { const b = el('button', {type: 'button', class: cls || ''}); if (color) { const key = el('i', {class: 'key'}); key.style.background = `var(${color})`; b.append(key); } b.append(text); b.onclick = () => choose(value); box.append(b); return [value, b]; });
  return () => { for (const [value, b] of all) b.setAttribute('aria-pressed', current(value)); };
}
const nice = s => s.replaceAll('_', ' ');
const capital = s => s.replace(/^./, c => c.toUpperCase());
const motionName = m => m.startsWith('screw_home') ? 'Screw-home' : m === 'knee_hip' ? 'Knee and hip' : capital(nice(m));
const byRank = Object.keys(DATA.bodies).sort((a, b) => DATA.bodies[a].rank - DATA.bodies[b].rank), names = Object.keys(DATA.bodies);
for (const b of names) { const B = DATA.bodies[b], tag = b === DATA.median ? ', median' : b === DATA.worst ? ', least helped' : ''; $('#body').append(el('option', {value: b}, `${b} · ${nice(B.family)} · rank ${B.rank}${tag}`)); }
for (const d of DATA.dofs) $('#dof').append(el('option', {value: d.id}, `${d.name} (${d.unit})`));
const motions = [...new Set(Object.values(DATA.bodies).flatMap(b => Object.keys(b.frames)))]; state.motion = motions[0];
const marks = [
  buttons($('#motion'), motions.map(m => [m, motionName(m)]), v => v === state.motion, setMotion),
  buttons($('#place'), DATA.placements.map(p => [p.id, p.name]), v => v === state.place, setPlace),
  buttons($('#k'), DATA.ks.map(k => [k, String(k)]), v => v === state.k, k => { state.k = k; refresh(); }),
  buttons($('#methods'), DATA.methods.map(m => [m.id, m.name, COLOR[m.id]]), v => state.show[v], toggle, 'method'),
  buttons($('#views'), Object.entries(VIEWS), v => v === state.view, v => { state.view = v; leg.setView(v, state.frame); mark(); draw3d(); keepAddress(); }),
  buttons($('#layers'), [['truth', 'True bones'], ['skin', 'Skin'], ['tattoos', 'Tattoos']], v => state.show[v], toggle),
  buttons($('#magnify'), [1, 5, 10].map(m => [m, `×${m}`]), v => v === state.mag, m => { state.mag = m; mark(); draw3d(); keepAddress(); }),
];
if (DATA.skins) buttons($('#skin'), DATA.skins.models.map(s => [s.id, s.name, `--skin-${s.id}`]), v => v === DATA.skins.current, v => { if (v !== DATA.skins.current) location.href = `${SKIN[v].page}#${address({y: Math.round(scrollY)})}`; })();
else $('#skin').parentElement.remove();
function mark() {
  marks.forEach(f => f()); $('#dof').value = state.dof; $('#body').value = state.body;
  $('#magTag').textContent = state.mag === 1 ? '' : `Error drawn ×${state.mag}`;
}
function toggle(what) { state.show[what] = !state.show[what]; refresh(what in METHOD); }
$('#body').onchange = e => setBody(e.target.value); $('#dof').onchange = e => { state.dof = e.target.value; refresh(); };
const step = by => setBody(names[(names.indexOf(wanted) + by + names.length) % names.length]);
$('#prev').onclick = () => step(-1); $('#next').onclick = () => step(1);

/* tattoos: another placement, or some of them switched off */
if (DATA.placements.length < 2) $('#place').parentElement.remove();
function setPlace(id) { state.place = id; setMotion(state.motion); }
function setTattoos(off) { state.off = new Set(off); makeArrays(); refresh(); }
const flip = name => setTattoos(state.off.has(name) ? [...state.off].filter(n => n !== name) : [...state.off, name]);
const firstOnly = count => tattooNames().filter(name => Number(name.slice(1)) > count);
function drawTattoos() {
  const names = tattooNames(), here = PLACE[state.place], total = names.length, on = isOn(), left = on.filter(Boolean).length;
  $('#placeInfo').replaceChildren(capital(`${here.name === 'As recorded' ? '' : `${here.name}: `}${here.about}.${here.stress_only ? ' ' : ''}`), ...(here.stress_only ? [el('span', {class: 'alert'}, 'Outside the sites a surgeon could use: stress test only.')] : []));
  for (const [seg, box] of [['FEMUR', $('#thigh')], ['TIBIA', $('#shin')]]) box.replaceChildren(...names.flatMap((name, i) => { if (segments()[i] !== seg) return []; const b = el('button', {type: 'button', class: `chip ${seg}`, 'aria-pressed': on[i], title: `${seg === 'FEMUR' ? 'Thigh' : 'Shin'} tattoo ${name.slice(1)}: ${on[i] ? 'on' : 'off'}`}, name.slice(1)); b.onclick = () => flip(name); return [b]; }));
  const quick = [['All on', []], ...[6, 4, 3].map(n => [`First ${n} per bone`, firstOnly(n)]).filter(([, off]) => off.length), ['All off', names]];
  $('#quick').replaceChildren(...quick.map(([text, off]) => { const b = el('button', {type: 'button', 'aria-pressed': off.length === total - left && off.every(n => state.off.has(n))}, text); b.onclick = () => setTattoos(off); return b; }));
  /* the error of this body: every placement with all tattoos on (saved), then the choice made here */
  const d = DATA.dofs.findIndex(q => q.id === state.dof), runs = Object.entries(activeRuns()).filter(([m]) => state.show[m]), head = el('tr'), rows = [];
  head.append(el('th', {}, `${DOF[state.dof].name}, RMSE (${DOF[state.dof].unit})`)); for (const [m] of runs) { const th = el('th'), key = el('i', {class: 'key'}); key.style.background = `var(${COLOR[m]})`; th.append(key, METHOD[m].name); head.append(th); } head.append(el('th', {title: 'Frames without an estimate'}, 'No estimate'));
  const line = (name, rmse, missing, cls, open) => { const tr = el('tr', {class: cls}); tr.append(el('td', {}, name), ...runs.map(([, r]) => el('td', {}, fmt(rmse[r]?.[d]))), el('td', {}, missing)); if (open) tr.onclick = open; rows.push(tr); };
  const part = fitted() ? fitOf(state.place, on).summary(together()) : null, share = v => fin(v) ? `${fmt(100 * v, 1)} %` : '';
  for (const p of DATA.placements) line(p.name + (DATA.placements.length > 1 ? ', all on' : ''), savedRmse(p.id).rmse, share(savedRmse(p.id).missing[0]), p.id === state.place && left === total ? 'sel' : '', () => { state.off = new Set(); setPlace(p.id); });
  if (left < total) line(`Your choice: ${on.filter((v, i) => v && segments()[i] === 'FEMUR').length} on the thigh, ${on.filter((v, i) => v && segments()[i] === 'TIBIA').length} on the shin`, part.rmse, share(part.missing[0]), 'sel');
  $('#compare thead').replaceChildren(head); $('#compare tbody').replaceChildren(...rows);
  const gap = checkFit(state.place), good = gap < FIT_CHECK, note = $('#fitCheck'), all = together(); note.className = good ? 'sub' : 'sub alert';
  note.textContent = `${all.length > 1 ? `${all.length} motions together (${all.map(motionName).join(', ')})` : `Motion: ${motionName(all[0])}`}, K = ${state.k}. ${fitted() ? 'The estimates shown are fitted in this page.' : 'The estimates shown are the saved ones.'} ${good ? `Check: with every tattoo on, the fit in this page repeats the saved Python results of this body (largest difference ${gap.toFixed(4)}).` : `Warning: with every tattoo on, the fit in this page differs from the saved Python results by up to ${gap.toFixed(3)}. Do not trust it.`} The prior was trained with every tattoo on, in the same placement.`;
}
/* largest difference between the RMSE fitted here and saved, over methods, K and values (deg, mm), every tattoo on */
const FIT_CHECK = 0.01;
function checkFit(place) { const mine = fitOf(place, allOn(place)).summary(together()).rmse; return Math.max(...savedRmse(place).rmse.flatMap((row, r) => row.map((v, d) => v === null && mine[r][d] === null ? 0 : Math.abs(v - (mine[r][d] ?? Infinity))))); }

/* one body */
let wanted = null;   // the body asked for last: unpacking takes a moment, and a newer choice must win
async function setBody(id) {
  wanted = id; const target = DATA.bodies[id]; if (!opened.has(id)) opened.set(id, await openBody(target.pack)); else { const g = opened.get(id); opened.delete(id); opened.set(id, g); }
  if (opened.size > 4) opened.delete(opened.keys().next().value);
  if (wanted !== id) return;
  state.body = id; meta = target; get = opened.get(id); if (!(state.motion in meta.frames)) state.motion = Object.keys(meta.frames)[0];
  setMotion(state.motion);
}
function setMotion(motion) {
  state.motion = motion; makeArrays(); state.frame = state.frame === null ? argmax(frames(), p => truthOf('flexion_deg')[p])[0] : Math.min(state.frame, frames() - 1); leg.setMotion(get, arr, meta.side, segments()); leg.setView(state.view, state.frame);
  $('#seek').max = frames() - 1; refresh();
}
function refresh(results = true) { mark(); drawInfo(); drawTattoos(); drawTime(); setFrame(state.frame); if (results) drawTab(); }

function drawInfo() {
  const n = names.length, holds = meta.holds.slice(0, state.k + 1).map(([deg]) => `${deg}°`).join(', ');
  $('#bodyInfo').textContent = `${state.body}: ${skin ? `skin model ${skin.name.toLowerCase()}, ` : ''}skin slide ${nice(meta.family)}, ${meta.side} leg, held out in fold ${meta.fold} (its prior never saw it). Rank ${meta.rank} of ${n} by how much the prior improves on holds only at K = ${DATA.rank_holds}.`;
  $('#holdInfo').textContent = run(MAIN) < 0 ? `This body has only ${meta.holds.length - 1} extra holds, fewer than K = ${state.k}.` : `Calibrated at ${holds} of flexion. The hold at 0° is always used and does not count in K.`;
  if (meta.hip_holds && DATA.methods.some(m => m.hip && state.show[m.id])) $('#holdInfo').textContent += run('prior_hip') < 0 ? ` The methods with the hip have only ${meta.hip_holds.length - 1} extra holds, so they are not shown at K = ${state.k}.` : ` The methods with the hip use other holds, knee/hip: ${meta.hip_holds.slice(0, state.k + 1).map(h => h.join('/')).join(', ')}.`;
}

/* the values at one frame */
const num = v => minus(fmt(v, 1));
function drawValues(p) {
  const runs = Object.entries(activeRuns()).filter(([m]) => state.show[m]), head = el('tr'), body = [];
  head.append(el('th', {}, 'Value'), el('th', {}, 'True')); for (const [m] of runs) { const th = el('th', {title: METHOD[m].about}), key = el('i', {class: 'key'}); key.style.background = `var(${COLOR[m]})`; th.append(key, METHOD[m].name); head.append(th); }
  for (const d of DATA.dofs) {
    const tr = el('tr', {class: d.id === state.dof ? 'sel' : ''}), name = el('td', {}, d.name), truth = truthOf(d.id); name.append(badgeOf(d.id)); tr.append(name, el('td', {}, truth ? num(truth[p]) + d.unit.replace('mm', ' mm') : ''));
    for (const [, r] of runs) { const e = errorOf(r, d.id)[p], td = el('td'); if (truth) td.append(fin(e) ? num(truth[p] + e) + ' ' : '', el('span', {class: 'err'}, fin(e) ? fmtS(e, 2) : 'none')); else td.append(fin(e) ? `${fmt(e, 2)} off` : 'none'); tr.append(td); }
    tr.onclick = () => { state.dof = d.id; refresh(); }; body.push(tr);
  }
  $('#values thead').replaceChildren(head); $('#values tbody').replaceChildren(...body);
  const rms = arr('rms'), rows = [['Tattoos seen', ...['FEMUR', 'TIBIA'].map(s => `${tracks[s][p]} of ${placed(s)}`)], ['Fit residual (mm)', fmt(row(rms, 0)[p], 2), fmt(row(rms, 1)[p], 2)]];
  if (hasTissue()) rows.push(['Thinnest tissue over the bone (mm)', ...[0, 1].map(s => num(row(arr('tissue'), s)[p]))]);
  $('#tracking tbody').replaceChildren(...rows.map(r => { const tr = el('tr'); r.forEach(v => tr.append(el('td', {}, v))); return tr; }));
  const code = meta.statuses[arr('status').data[p]], out = runs.filter(([, r]) => row(arr('flag'), r)[p]).map(([m]) => METHOD[m].name), s = $('#status');
  s.className = code === 'OK' && !out.length ? '' : 'alert';
  s.textContent = code !== 'OK' ? `no estimate: ${nice(code.toLowerCase())}` : out.length ? `outside the calibrated flexion range: ${out.join(', ')}` : 'estimate OK';
  $('#clock').textContent = `Frame ${p} of ${frames() - 1}, true flexion ${num(truthOf('flexion_deg')[p])}°${hips ? `, hip ${num(hips[p])}°` : ''}`;
}
let tracks = {FEMUR: [], TIBIA: []}, hips = null;

/* over time */
function ranges(flags) { const out = []; flags.forEach((on, i) => { if (on) (i && flags[i - 1]) ? out[out.length - 1][1] = i : out.push([i, i]); }); return out; }   // [first, last] of every run of true
function drawTime() {
  const P = frames(), x = Array.from({length: P}, (_, i) => i), runs = Object.entries(activeRuns()).filter(([m]) => state.show[m]), d = state.dof, unit = unitOf(d), truth = truthOf(d), flexion = truthOf('flexion_deg');
  tracks = {FEMUR: seen('FEMUR'), TIBIA: seen('TIBIA')}; hips = hipOf(); cursors = [];
  const used = meta.holds.slice(0, state.k + 1).map(h => h[1]), near = ranges(x.map(p => used.some(h => Math.abs(flexion[p] - h) <= NEAR_HOLD_DEG)));
  const base = {x, xName: 'frame', spans: near, title: i => `frame ${i}, flexion ${fmt(flexion[i], 1)}°`, pick: i => { setPlay(false); setFrame(i); }};
  const card = (parent, title, spec, badge) => { const c = el('div', {class: 'card'}), h = el('h3', {}, title), box = el('div'); if (badge) h.append(badgeOf(badge)); c.append(h, box); parent.append(c); toDraw.push(() => cursors.push(plot(box, {...base, label: title, ...spec}))); return c; };
  const errors = dof => runs.map(([m, r]) => ({name: METHOD[m].name, color: COLOR[m], y: Array.from(errorOf(r, dof))}));
  const focus = $('#focus'), all = $('#all'); focus.replaceChildren(); all.replaceChildren();
  const r = run(MAIN), sd = r >= 0 && state.show[MAIN] ? sdOf(r, d) : null, name = DOF[d].name, u = DOF[d].unit;
  if (truth) {
    const est = runs.map(([m, r]) => ({name: METHOD[m].name, color: COLOR[m], y: Array.from(errorOf(r, d), (e, p) => e + truth[p])})), mine = sd && est[runs.findIndex(([m]) => m === MAIN)].y;
    card(focus, `${name} (${u}): truth and estimates`, {series: [{name: 'Truth', color: '--truth', width: 3, opacity: 0.55, y: Array.from(truth)}, ...est], areas: sd ? [{name: '95 % band', color: COLOR[MAIN], lo: mine.map((v, p) => v - BAND_Z * sd[p]), hi: mine.map((v, p) => v + BAND_Z * sd[p])}] : [], unit}, d);
  }
  card(focus, d === JC ? `${name} (${u})` : `${name} error (${u}), estimate minus truth`, {series: errors(d), areas: sd ? [{name: '95 % band', color: COLOR[MAIN], lo: Array.from(sd, v => -BAND_Z * v), hi: Array.from(sd, v => BAND_Z * v)}] : [], unit}, d);
  $('#seriesNote').textContent = `${sd ? `Shaded: 95 % band of ${METHOD[MAIN].name}; in the error chart the error should stay inside it. ` : d === 'flexion_deg' || d === 'varus_deg' ? '' : 'No band: the method gives one for flexion and varus only. '}Grey bar on the frame axis: within ${NEAR_HOLD_DEG}° of a calibration hold. Click a chart to go to that frame.`;
  for (const q of DATA.dofs) { const c = card(all, `${q.name}${q.id === JC ? '' : ' error'} (${q.unit})`, {series: errors(q.id), unit: unitOf(q.id), xName: ''}, q.id); c.classList.add('pickable'); if (q.id === d) c.classList.add('sel'); c.querySelector('h3').onclick = () => { state.dof = q.id; refresh(); }; }
  card(all, 'Fit residual (mm), femur solid, tibia faint', {series: ['FEMUR', 'TIBIA'].map((s, i) => ({name: s === 'FEMUR' ? 'Femur' : 'Tibia', color: '--truth', opacity: i ? 0.45 : 1, y: Array.from(row(arr('rms'), i))})), unit: ' mm', xName: ''});
  card(all, 'Tattoos seen, femur solid, tibia faint', {series: ['FEMUR', 'TIBIA'].map((s, i) => ({name: s === 'FEMUR' ? 'Femur' : 'Tibia', color: '--truth', opacity: i ? 0.45 : 1, y: tracks[s]})), digits: 0, xName: ''});
  if (hips) card(all, 'True angles (°), knee solid, hip faint', {series: [['Knee', flexion, 1], ['Hip', hips, 0.45]].map(([name, y, opacity]) => ({name, color: '--truth', opacity, y: Array.from(y)})), unit: '°', digits: 1, xName: ''});
  if (hasTissue()) card(all, 'Thinnest tissue over the bone (mm), femur solid, tibia faint. Below 0: bone outside the skin', {series: ['FEMUR', 'TIBIA'].map((s, i) => ({name: s === 'FEMUR' ? 'Femur' : 'Tibia', color: '--truth', opacity: i ? 0.45 : 1, y: Array.from(row(arr('tissue'), i))})), unit: ' mm', digits: 1, xName: ''});
  drawAll();
}

/* the view in the address, so that a reload or a saved link opens it again */
let addressTimer = 0;
function address(more = {}) { return new URLSearchParams({...Object.fromEntries([...['body', 'motion', 'k', 'dof', 'frame', 'view', 'mag', 'tab', 'place'].map(key => [key, state[key]]), ...(state.off.size ? [['off', [...state.off].join('.')]] : []), ...(DATA.methods.some(m => state.show[m.id] === (m.hip === true)) ? [['methods', LINES.filter(m => state.show[m]).join('.')]] : [])]), ...more}); }
function keepAddress() { clearTimeout(addressTimer); addressTimer = setTimeout(() => { if (!playing) history.replaceState(null, '', '#' + address()); }, 300); }

function draw3d() { leg.setFrame(state.frame, activeRuns(), state.show, state.mag, isOn()); leg.render(); }
function setFrame(p) { state.frame = p; $('#seek').value = p; cursors.forEach(c => c.cursor(p)); drawValues(p); draw3d(); keepAddress(); }

function motionTable() {   // every value of the motion shown, for the CSV download
  const runs = Object.entries(activeRuns()), columns = ['frame', 'status', 'tattoos_femur', 'tattoos_tibia', 'residual_femur_mm', 'residual_tibia_mm', 'tissue_femur_mm', 'tissue_tibia_mm', ...SIX.map(d => `true_${d}`)], get_ = [], round = v => fin(v) ? +v.toFixed(3) : null;
  for (const [m, r] of runs) { for (const d of VALUES) { columns.push(`${m}_error_${d}`); const e = errorOf(r, d); get_.push(p => round(e[p])); } for (const d of ['flexion_deg', 'varus_deg']) { const sd = sdOf(r, d); if (sd) { columns.push(`${m}_sd_${d}`); get_.push(p => round(sd[p])); } } }
  if (hips) { columns.push('true_hip_flexion_deg'); get_.push(p => round(hips[p])); }
  return {columns, rows: Array.from({length: frames()}, (_, p) => [p, meta.statuses[arr('status').data[p]], tracks.FEMUR[p], tracks.TIBIA[p], round(row(arr('rms'), 0)[p]), round(row(arr('rms'), 1)[p]), round(row(arr('tissue'), 0)[p]), round(row(arr('tissue'), 1)[p]), ...SIX.map(d => round(truthOf(d)[p])), ...get_.map(f => f(p))])};
}
const fileName = () => [state.body, ...(skin ? [`${DATA.skins.current}_skin`] : []), ...(DATA.placements.length > 1 ? [state.place] : []), ...(state.off.size ? [`without_${[...state.off].join('_')}`] : []), state.motion, `K${state.k}`].join('_');
$('#csv').onclick = () => download(`${fileName()}.csv`, csvText(motionTable()));
$('#picture').onclick = () => { const a = el('a', {download: `${fileName()}_frame${state.frame}.png`}); a.href = leg.picture(); a.click(); };

/* playback at 30 frames per second */
function setPlay(on) { playing = on; $('#play').textContent = on ? 'Pause' : 'Play'; $('#play').setAttribute('aria-pressed', on); if (on) { last = null; requestAnimationFrame(tick); } }
let last = null, late = 0;
function tick(now) { if (!playing) return; if (last !== null) late += (now - last) / 1000 * 30 * Number($('#speed').value); last = now; const n = Math.floor(late); if (n) { late -= n; setFrame((state.frame + n) % frames()); } requestAnimationFrame(tick); }
$('#play').onclick = () => setPlay(!playing); $('#seek').oninput = e => { setPlay(false); setFrame(Number(e.target.value)); };
document.addEventListener('keydown', e => { if (e.target.closest('input,select,button,svg,[tabindex]')) return; const by = {ArrowLeft: -1, ArrowRight: 1}[e.key]; if (by) { setPlay(false); setFrame(Math.max(0, Math.min(frames() - 1, state.frame + by))); e.preventDefault(); } });

/* texts and start */
if (skin) { document.documentElement.dataset.skin = DATA.skins.current; $('#labels').append(el('span', {class: 'skin'}, `SKIN MODEL: ${skin.name.toUpperCase()}`)); }
document.title = skin ? `Skin model ${skin.name.toLowerCase()}: ${DATA.title}` : DATA.title; $('#title').textContent = DATA.title; DATA.labels.forEach(t => $('#labels').append(el('span', {}, t)));
$('#lede').textContent = `${DATA.note ? DATA.note + ' ' : ''}Simulated skin on simulated bodies, dataset ${DATA.dataset}. ${skin ? `Skin model: ${skin.about}. ` : ''}Artefact sizes are assumed, not measured${DATA.skins?.current === 'fitted' ? ' on these legs' : ''}. The calibration uses the true bone poses of the simulator, so only the error of the tracking method is shown.`;
$('#foot').append(el('p', {}, `${DATA.label}. Config ${DATA.config_hash.slice(0, 12)}. Every estimate comes from a model that never saw the body it is tested on.`), el('p', {}, 'Joint centre distance: how far the estimated femur puts the knee centre from where the true femur has it. Rotation, translations and the joint centre are a diagnostic display, not a result; hover a badge for its reporting rule.'));
const compared = ['skins', 'placements', 'hip'].filter(t => TABLES[t]).map(t => `"${TABS[t].name}"`);   // the tabs with every placement
$('#resultsNote').textContent = `Saved results of every test body, with every tattoo on${DATA.placements.length > 1 ? `. ${compared.length > 1 ? `The tabs ${compared.slice(0, -1).join(', ')} and ${compared.at(-1)} compare` : `The tab ${compared[0]} compares`} the placements; all other tabs use ${DATA.placements.find(p => p.saved).name.toLowerCase()}` : ''}.`;
for (const id in TABS) { if (TABS[id].optional && TABS[id].tables.some(t => !TABLES[t])) continue; const b = el('button', {type: 'button', role: 'tab', 'data-tab': id}, TABS[id].name); b.onclick = () => { state.tab = id; drawTab(); keepAddress(); }; $('#tabs').append(b); }
const H = new URLSearchParams(location.hash.slice(1)), number = (key, ok) => { const v = Number(H.get(key)); if (H.has(key) && ok(v)) state[key] = v; };
if (H.get('body') in DATA.bodies) state.body = H.get('body'); if (motions.includes(H.get('motion'))) state.motion = H.get('motion'); if (H.get('dof') in DOF) state.dof = H.get('dof');
if (H.get('place') in PLACE) state.place = H.get('place'); if (H.get('off')) state.off = new Set(H.get('off').split('.').filter(n => /^[FT]\d+$/.test(n)));
if (H.has('methods')) for (const m of LINES) state.show[m] = H.get('methods').split('.').includes(m);
if (H.get('view') in VIEWS) state.view = H.get('view'); if (H.get('tab') in TABS) state.tab = H.get('tab'); if (H.has('fit')) state.fit = H.get('fit');
number('k', v => DATA.ks.includes(v)); number('mag', v => [1, 5, 10].includes(v)); number('frame', v => Number.isInteger(v) && v >= 0);
leg = new LegScene($('#scene'), COLORS_3D); leg.controls.addEventListener('change', () => leg.render());
{   // a click on a tattoo switches it; a drag turns the leg
  let from = null; const box = leg.renderer.domElement;
  box.addEventListener('pointerdown', e => { from = [e.clientX, e.clientY]; });
  box.addEventListener('pointerup', e => { if (!from || Math.hypot(e.clientX - from[0], e.clientY - from[1]) > 4) return; const n = leg.tattooAt(e.clientX, e.clientY); if (n >= 0) flip(tattooNames()[n]); });
  box.addEventListener('pointermove', e => { if (!e.buttons) box.style.cursor = leg.tattooAt(e.clientX, e.clientY) >= 0 ? 'pointer' : ''; });
}
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { leg.theme(); draw3d(); });
const ready = setBody(state.body).then(() => { if (H.has('y')) scrollTo(0, Number(H.get('y')) || 0); document.body.dataset.ready = 'yes'; });
