/* The settings of a procedure as a form. S holds only what the user has set; the defaults are the server's, so S is also the
   JSON file (procedure.py explains every key). changed() is called after every change by hand. */
'use strict';
const O = DATA.options, BONES = ['femur', 'tibia'];
const FIELD = {knee: ['Knee', '°'], hip: ['Hip', '°'], varus: ['Varus', '°'], rotation: ['Int. rotation', '°'], lateral_mm: ['Lateral', 'mm'], anterior_mm: ['Anterior', 'mm'], distraction_mm: ['Distraction', 'mm'], hip_side: ['Hip sideways', '°'], hip_rotation: ['Hip rotation', '°']};
const HIP_PER_KNEE = 0.5;
let S = {}, changed = () => {}, holdNow = -1;
const opened = new Set();   // holds with all their values shown

const field = (name, input, title = '') => { const l = el('label', title ? {title} : {}); l.append(el('span', {}, name), input); return l; };
function numberInput(value, use, {min, max, step = 'any', hint = '', label} = {}) {
  const i = el('input', {type: 'number', step, ...(min !== undefined && {min}), ...(max !== undefined && {max}), ...(label && {'aria-label': label})}); i.value = value ?? ''; i.placeholder = hint;
  i.addEventListener('change', () => { if (i.checkValidity()) { use(i.value === '' ? undefined : +i.value); changed(); } else i.reportValidity(); }); return i;
}
function choice(values, value, use, label) {   // values: names, or [value, name]
  const s = el('select', {'aria-label': label}); for (const v of values) { const [id, name] = Array.isArray(v) ? v : [v, v.replaceAll('_', ' ')]; s.append(new Option(name, id, false, id === value)); }
  s.addEventListener('change', () => { use(s.value); changed(); }); return s;
}
function slider(name, value, {min, max, step, unit, title = ''}, use) {
  const l = el('label', {class: 'slider', title}), i = el('input', {type: 'range', min, max, step}), o = el('output', {}, `${minus(String(value))} ${unit}`); i.value = value;
  i.addEventListener('input', () => { o.textContent = `${minus(i.value)} ${unit}`; }); i.addEventListener('change', () => { use(+i.value); changed(); }); l.append(el('span', {}, name), o, i); return l;
}
const put = (place, key, value) => { if (value === undefined || value === '') delete place[key]; else place[key] = value; };
const button = (text, attrs, act) => { const b = el('button', {type: 'button', ...attrs}, text); b.addEventListener('click', act); return b; };

function normal(settings) {   // any valid short form -> the form the fields edit
  const s = structuredClone(settings);
  s.holds = (s.holds ?? [{knee: 0}, {knee: 30}, {knee: 90}]).map(h => typeof h === 'number' ? {knee: h} : h);
  for (const key of ['source', 'points', 'wand', 'correction', 'tracking']) s[key] ??= {};
  return s;
}
function setSettings(settings) { S = normal(settings); opened.clear(); wandPoint = ''; $('#pickNote').textContent = ''; renderSettings(); }

function renderHolds() {
  $('#holdCount').textContent = `(${S.holds.length})`;
  $('#holds').replaceChildren(...S.holds.map((h, k) => {
    const box = el('div', {class: `hold${k === holdNow ? ' at' : ''}`}), head = el('div', {class: 'head'}), all = opened.has(k), inputs = {}, extra = O.angles.filter(a => a !== 'knee' && a !== 'hip');
    const input = a => { const [low, high] = O.range[a]; return numberInput(h[a], v => { put(h, a, v); renderHolds(); }, {label: `${FIELD[a][0]} of hold ${k + 1}`, min: -180, max: 180, hint: a === 'hip' ? String(HIP_PER_KNEE * (h.knee || 0)) : '0'}); };
    const named = a => field(`${FIELD[a][0]} ${FIELD[a][1]}`, inputs[a] = input(a), `Tested from ${O.range[a][0]} to ${O.range[a][1]}`);
    const set = extra.filter(a => h[a]).length;
    head.append(el('b', {title: k ? '' : 'The reference hold: the bone frames are defined here'}, k ? String(k + 1) : 'Ref'), named('knee'), named('hip'),
      button(all ? 'Less' : set ? `+${set}` : 'More', {'aria-expanded': all, 'aria-label': `More values of hold ${k + 1}`}, () => { all ? opened.delete(k) : opened.add(k); renderHolds(); }),
      button('×', {class: 'x', 'aria-label': `Remove hold ${k + 1}`, ...(S.holds.length < 2 && {disabled: ''})}, () => { S.holds.splice(k, 1); opened.clear(); renderHolds(); changed(); }));
    box.append(head); if (all) { const cells = el('div', {class: 'cells'}); cells.append(...extra.map(named)); box.append(cells); }
    return box;
  }));
}

const usual = bone => O.landmarks[bone].filter(l => l.usual).map(l => l.name);
/* the points of a bone as a list: landmark names, own points, and a number of points spread over the bone */
function pointList(bone, points = S.points) {
  const p = points[bone]; if (Array.isArray(p)) return p; const all = usual(bone), n = p ?? all.length;
  return [...all.slice(0, n), ...(n > all.length ? [n - all.length] : [])];
}
const countOf = list => list.reduce((n, p) => n + (typeof p === 'number' ? p : 1), 0), pointCount = (bone, points) => countOf(pointList(bone, points));
function setPoints(bone, list) {
  const more = list.find(p => typeof p === 'number') ?? 0, kept = [...list.filter(p => typeof p !== 'number'), ...(more ? [more] : [])]; if (countOf(kept) < 3) { $('#pickNote').textContent = 'A bone position needs at least three points.'; renderPoints(); return; }
  if (JSON.stringify(kept) === JSON.stringify(usual(bone))) delete S.points[bone]; else S.points[bone] = kept;
  $('#pickNote').textContent = ''; renderPoints(); renderWand(); changed();
}
function addPoint(bone, at_mm) {
  const limit = O.openPart[bone], far = bone === 'femur' ? at_mm[2] : -at_mm[2];
  if (far > limit) { $('#pickNote').textContent = `That place is ${Math.round(far)} mm from the knee centre. An opened knee shows only about ${limit} mm of the ${bone}.`; return; }
  const list = pointList(bone), names = new Set(list.map(p => p.name ?? p)); let i = 1; while (names.has(`my point ${i}`)) i++;
  setPoints(bone, [...list, {name: `my point ${i}`, at_mm}]);
}
function renderPoints() {
  $('#pointCount').textContent = `(${pointCount('femur')} femur, ${pointCount('tibia')} tibia)`;
  $('#points').replaceChildren(...BONES.map(bone => {
    const box = el('fieldset', {class: 'bonepoints'}), list = pointList(bone), spread = list.find(p => typeof p === 'number') ?? 0, own = list.filter(p => typeof p === 'object'), known = O.landmarks[bone].map(l => l.name);
    box.append(el('legend', {}, bone[0].toUpperCase() + bone.slice(1)));
    for (const l of O.landmarks[bone]) {
      const row = el('label', {class: 'mark'}), tick = el('input', {type: 'checkbox', 'aria-label': `${l.name} of the ${bone}`}), text = el('span'); tick.checked = list.includes(l.name);
      tick.addEventListener('change', () => { const named = new Set(list.filter(p => typeof p === 'string')); tick.checked ? named.add(l.name) : named.delete(l.name); setPoints(bone, [...known.filter(n => named.has(n)), ...own, spread]); });
      text.append(el('b', {}, l.name[0].toUpperCase() + l.name.slice(1)), ...(l.joint ? [el('i', {title: `On a joint surface: open only from about ${O.openDeg}° of knee bend. At other holds it is left out.`}, 'bent knee only')] : []), el('small', {}, l.use)); row.append(tick, text); box.append(row);
    }
    if (own.length) {
      const chips = el('div', {class: 'chips'});
      own.forEach(q => { const c = el('span', {title: q.at_mm.join(', ') + ' mm'}, q.name ?? 'own point'); c.append(button('×', {class: 'chipx', 'aria-label': `Remove ${q.name ?? 'own point'}`}, () => setPoints(bone, list.filter(p => p !== q)))); chips.append(c); });
      box.append(chips);
    }
    const more = el('div', {class: 'row'}), n = numberInput(spread, v => setPoints(bone, [...list.filter(p => typeof p !== 'number'), v ?? 0]), {min: 0, max: 36, step: 1, label: `Further points on the surface of the ${bone}`}); more.append(el('span', {title: 'Robots take about 40 points per bone. They average out the slips of the hand.'}, 'Further points on the surface'), n); box.append(more);
    return box;
  }));
}

let wandPoint = '';   // '' : the angle of all points
function renderWand() {
  const w = S.wand, own = wandPoint ? (w.per_point?.[wandPoint] ?? {}) : w, tilt = own.tilt_deg ?? (wandPoint ? w.tilt_deg : undefined), turn = own.turn_deg ?? w.turn_deg ?? 0;
  const place = () => { if (!wandPoint) return w; w.per_point ??= {}; return w.per_point[wandPoint] ??= {}; };
  const names = BONES.flatMap(b => pointList(b).filter(p => typeof p !== 'number').map(p => `${b}/${p.name ?? p}`));
  const parts = [field('Angle for', choice([['', 'all points'], ...names.map(n => [n, n.replace('/', ': ')])], wandPoint, v => { wandPoint = v; renderWand(); }, 'Point the angle is for')),
    field('Direction', choice([['auto', 'straight in, clear of bone'], ['own', 'at an angle I set']], tilt === undefined || tilt === null ? 'auto' : 'own', v => { if (v === 'auto') { delete place().tilt_deg; delete place().turn_deg; } else place().tilt_deg = 30; renderWand(); }, 'Direction of the wand'))];
  if (tilt !== undefined && tilt !== null) parts.push(slider('Tilt away from straight in', tilt, {min: 0, max: 85, step: 5, unit: '°'}, v => { place().tilt_deg = v; }), slider('Tilted towards (0 = up the leg)', turn, {min: 0, max: 350, step: 10, unit: '°'}, v => { place().turn_deg = v; }));
  parts.push(slider('Hand: angle varies by', w.hand_deg ?? 8, {min: 0, max: 45, step: 1, unit: '°', title: 'Standard deviation from touch to touch'}, v => { w.hand_deg = v; }),
    slider('Error: tip rests beside the point by', w.miss_mm ?? 0, {min: 0, max: 5, step: 0.1, unit: 'mm', title: 'Standard deviation per direction along the bone; 0 = exact'}, v => { w.miss_mm = v; }),
    slider('Error: tip length wrong by', w.tip_mm ?? 0, {min: -10, max: 10, step: 0.5, unit: 'mm', title: 'Along the wand; matters only when its angle varies'}, v => { w.tip_mm = v; }),
    el('p', {class: 'hint'}, 'With both errors at 0 the wand is exact, and its angle changes the picture but not the result. Drawn to scale: the OptiTrack digitizing probe, 27 cm long.'));
  $('#wand').replaceChildren(...parts);
}

function renderLeg() {
  const s = S.source, files = s.kind === 'files';
  if (files) { $('#legNow').textContent = '(from files)'; $('#legFields').replaceChildren(el('p', {class: 'hint'}, `Measured leg (${s.side}), read from files. Its holds and points come from the recording.`)); return; }
  const v = {...O.source, ...s}; $('#legNow').textContent = `(${v.body.replace('_', ' ')}, ${v.skin} skin, ${v.tattoos} tattoos)`; const pair = el('div', {class: 'pair'});
  pair.append(field('Skin model', choice(O.skins, v.skin, x => { s.skin = x; renderLeg(); }, 'Skin model')), field('Tattoos', choice(O.tattoos, v.tattoos, x => { s.tattoos = x; renderLeg(); }, 'Tattoo placement')));
  const noise = el('label', {class: 'row'}), box = el('input', {type: 'checkbox'}); box.checked = v.camera_noise; box.addEventListener('change', () => { s.camera_noise = box.checked; changed(); }); noise.append(el('span', {}, 'Camera noise on the tattoos'), box);
  const own = O.bodies[0].startsWith('standin') ? [] : [pair];
  $('#legFields').replaceChildren(field('Body', choice(O.bodies.map(b => [b, b.replace('_', ' ')]), v.body, x => { s.body = x; renderLeg(); }, 'Body')), ...own, noise);
}
function renderMore() {
  const t = S.tracking, c = S.correction, simulated = S.source.kind !== 'files', parts = [];
  if (simulated) parts.push(field('Motion tracked after the calibration', choice([...O.motions.map(m => [m, m.replaceAll('_', ' ')]), ['own', 'my own poses (in the JSON below)']], t.poses ? 'own' : t.motion ?? 'random', v => { if (v === 'own') t.poses ??= [{}, {knee: 90}, {knee: 20, hip: 60}, {}]; else { delete t.poses; t.motion = v; } }, 'Motion tracked')));
  const angles = c.angles === undefined || c.angles === 'auto' ? 'auto' : [].concat(c.angles).join(' ');
  const known = ['auto', 'knee', 'knee hip', 'knee varus', 'knee rotation', 'knee hip varus rotation'];
  parts.push(field('The skin error depends on', choice([...new Set([...known, angles])].map(a => [a, a === 'auto' ? 'automatic: knee, and hip if it varies' : a.replaceAll(' ', ' + ')]), angles, v => { if (v === 'auto') delete c.angles; else c.angles = v.split(' '); }, 'Angles the skin error depends on')),
    field('Between the holds', choice([['auto', 'automatic'], ['through holds', 'straight lines, any holds'], ['surface', 'surface over knee and hip, 2 to 5 holds']], c.method ?? 'auto', v => { if (v === 'auto') delete c.method; else c.method = v; }, 'Interpolation between holds')));
  if (simulated) parts.unshift(field('The bones are known from', choice([['scan', 'a scan (CT), laid onto the points'], ['landmarks', 'the points alone, no scan']], S.frames ?? 'scan', v => { if (v === 'scan') delete S.frames; else S.frames = v; }, 'What the bones are known from')));
  $('#more').replaceChildren(...parts);
}
function renderSettings() {
  const simulated = S.source.kind !== 'files';
  for (const id of ['holds', 'points', 'wand']) $(`#${id}`).closest('details').hidden = !simulated;
  $('#setupNote').textContent = S.note ?? '';
  renderLeg(); renderHolds(); renderPoints(); renderWand(); renderMore(); $('#json').value = JSON.stringify(S, null, 1);
}
function markHold(k) { if (k === holdNow) return; holdNow = k; [...$('#holds').children].forEach((e, i) => e.classList.toggle('at', i === k)); }

/* what a run was, in a few words */
function describe(s) {
  const n = normal(s), parts = n.name ? [n.name] : [];
  if (n.source.kind === 'files') return parts[0] ?? 'from files';
  parts.push(`holds ${n.holds.map(h => { const more = O.angles.filter(a => a !== 'knee' && h[a] !== undefined && h[a] !== null && h[a] !== (a === 'hip' ? HIP_PER_KNEE * (h.knee || 0) : 0)); return `${h.knee || 0}°${more.length ? ` (${more.map(a => `${FIELD[a][0].toLowerCase()} ${h[a]}`).join(', ')})` : ''}`; }).join(', ')}`);
  parts.push(`${pointCount('femur', n.points)} + ${pointCount('tibia', n.points)} points`); if (n.frames === 'landmarks') parts.push('no scan');
  if (n.wand.miss_mm) parts.push(`tip beside the point by ${n.wand.miss_mm} mm`); if (n.wand.tip_mm) parts.push(`tip length off by ${n.wand.tip_mm} mm`); if (n.wand.tilt_deg) parts.push(`wand tilted ${n.wand.tilt_deg}°`);
  if (n.source.skin && n.source.skin !== O.source.skin) parts.push(`${n.source.skin} skin`); if (n.source.tattoos && n.source.tattoos !== O.source.tattoos) parts.push(`tattoos ${n.source.tattoos}`); if (n.source.camera_noise === false) parts.push('no camera noise');
  parts.push(n.tracking.poses ? 'own motion' : `${(n.tracking.motion ?? 'random').replaceAll('_', ' ')} motion`); if (n.correction.angles && n.correction.angles !== 'auto') parts.push(`depends on ${[].concat(n.correction.angles).join(' + ')}`);
  return parts.join(' · ');
}
