/* The result tabs over all test bodies. Each tab reads one saved table (viewers/explorer.py, result_tables), follows the
   selectors of the page (state) and offers the numbers as a table and as CSV. Needs base.js and plot.js. */
'use strict';
const DATA = window.DATA, METHOD = Object.fromEntries(DATA.methods.map(m => [m.id, m])), DOF = Object.fromEntries(DATA.dofs.map(d => [d.id, d]));
const COLOR = Object.fromEntries(DATA.methods.map(m => [m.id, m.color])), LINES = DATA.methods.map(m => m.id), MAIN = DATA.main;
const runK = (method, k) => method === 'kabsch' ? 0 : k;   // Kabsch takes no holds: one run, shown at every K
const TABLES = DATA.results;

/* rows of a table as objects; where: {column: value} */
const cache = {};
const records = name => cache[name] || (cache[name] = TABLES[name].rows.map(r => Object.fromEntries(TABLES[name].columns.map((c, i) => [c, r[i]]))));
const pick = (name, where) => records(name).filter(r => Object.entries(where).every(([k, v]) => r[k] === v));
const unique = (name, column) => [...new Set(records(name).map(r => r[column]))];

function legend(ids, extra = []) {
  const box = el('div', {class: 'legend'});
  for (const id of ids) { const s = el('span'), key = el('i'); key.style.background = `var(${COLOR[id]})`; s.append(key, METHOD[id].name); box.append(s); }
  for (const text of extra) { const s = el('span'); s.append(el('i', {class: 'ref'}), text); box.append(s); }
  return box;
}
/* a chart takes the size of its card, so all are drawn once every card is on the page */
const toDraw = [], drawAll = () => toDraw.splice(0).forEach(draw => draw());
/* the plotted numbers, one row per series */
function matrix(columns, series) {
  const t = el('table', {class: 'matrix'}), head = el('tr'); head.append(el('th'), ...columns.map(c => el('th', {}, c))); t.append(head);
  for (const s of series) { const tr = el('tr'), th = el('td'), key = el('i', {class: 'key'}); key.style.background = `var(${s.color})`; th.append(key, s.name); tr.append(th, ...s.y.map(v => el('td', {}, fin(v) ? v.toFixed(2) : '–'))); t.append(tr); }
  return t;
}
function chartCard(title, spec, size = '', badge = null) {
  const card = el('div', {class: 'card'}), h = el('h3', {}, title), box = el('div', {class: size}); if (badge) h.append(badgeOf(badge)); card.append(h, box);
  toDraw.push(() => plot(box, {label: title, ...spec})); return card;
}
const BADGE = {REPORT: 'absolute errors may be reported', QUALIFY: 'absolute errors with a qualifier, and changes at matched flexion', CHANGE_ONLY: 'only changes at matched flexion may be reported', WITHHOLD: 'diagnostic display, not a result'};
const badgeOf = dof => { const p = DOF[dof].policy; return el('span', {class: `badge ${p}`, title: `Reporting rule: ${BADGE[p]}`}, p.replace('_', ' ').toLowerCase()); };
/* the methods switched on that the table of the open tab has */
const shown = () => { const {tables} = TABS[state.tab], have = tables ? unique(tables[0], 'method') : LINES; return LINES.filter(m => state.show[m] && have.includes(m)); };
const max = list => extent(list, 0, 0)[1] * 1.06;
/* the selected value if the table has it, else flexion, with a note */
function dofFor(name, note) {
  const have = unique(name, 'dof'); if (have.includes(state.dof)) return state.dof;
  note.push(`This table has ${have.map(d => DOF[d].name.toLowerCase()).join(', ')} only, so flexion is shown.`); return 'flexion_deg';
}
/* error over K: Kabsch is one value, drawn at every K */
function kLines(find, ks, methods = shown()) {
  return methods.map(m => ({name: METHOD[m].name, color: COLOR[m], points: 4, y: ks.map(k => { return find(m, runK(m, k))?.rmse ?? null; })}));
}
const unitOf = d => DOF[d].unit === '°' ? '°' : ' mm';
const kAxis = ks => ({x: ks, xTicks: ks.map(k => [k, String(k)]), xName: 'extra holds K', title: i => `K = ${ks[i]}`});

/* optional: a before/after comparison, a tab only when the run has both datasets */
const TABS = {
  findings: {name: 'Findings', build(out) {
    if (!DATA.story) { out.append(el('p', {class: 'empty'}, 'Not shown: the written findings are about the SKEL bodies (make demo-skel), and this run does not reproduce them.')); return null; }
    const box = el('div', {class: 'findings'}); box.innerHTML = `<p>${DATA.story.limit}</p><ol>${DATA.story.findings.map(f => `<li>${f}</li>`).join('')}</ol>`; const from = el('p', {class: 'sub'}); from.innerHTML = `From ${DATA.story.source}. ${DATA.story.note}`; box.append(from); out.append(box); return null;
  }},
  skins: {name: 'Skin models', tables: ['skins'], optional: true, build(out) {
    const d = state.dof, k = state.k, u = unitOf(d), models = DATA.skins.models, motions = meta.extra.includes(state.motion) ? 'extra' : 'usual', rows = pick('skins', {dof: d, motions}), ids = DATA.placements.map(p => p.id), names = DATA.placements.map(p => p.name);
    const at = (list, skin, m, k, place) => list.find(r => r.skin === skin && r.method === m && r.holds === runK(m, k) && r.placement === place)?.rmse ?? null;
    out.append(el('p', {class: 'sub'}, `The same bodies, bones, motions and tattoo spots; only the way the skin moves on the bone differs, and each prior is trained on its own skin model. ${models.map(s => `${s.name}: ${s.about}.`).join(' ')} A smaller error does not make a skin model better: how well it repeats measured skin does, and that is in docs/SKIN_MODELS.md. ${motions === 'extra' ? `Motion: ${motionName(state.motion)}.` : `Motions: ${together().map(motionName).join(', ')}.`}`), legend(shown()));
    const grid = el('div', {class: 'grid two'}), add = (title, axis, columns, get) => {
      const all = models.map(s => shown().map(m => ({name: METHOD[m].name, color: COLOR[m], points: 5, ...(axis.dots ? {onlyPoints: true} : {}), y: axis.x.map(x => get(s.id, m, x))}))), top = max(all.flat().flatMap(s => s.y).filter(fin));
      models.forEach((s, i) => { const card = chartCard(`${s.name} skin${s.id === DATA.skins.current ? ' (this page)' : ''}: ${DOF[d].name.toLowerCase()}, RMSE (${DOF[d].unit}), ${title}`, {...axis, series: all[i], yRange: [0, top], unit: u}, '', d); card.style.borderTop = `4px solid var(--skin-${s.id})`; card.append(matrix(columns, all[i])); grid.append(card); });
    };
    add(`tattoos ${PLACE[state.place].name.toLowerCase()}`, kAxis(DATA.ks), DATA.ks.map(k => `K = ${k}`), (skin, m, k) => at(rows, skin, m, k, state.place));
    if (ids.length > 1) add(`by placement at K = ${k}`, {x: ids.map((_, i) => i), dots: true, xTicks: names.map((n, i) => [i, n]), title: i => names[i], pick: i => setPlace(ids[i])}, names, (skin, m, i) => at(rows, skin, m, k, ids[i]));
    const key = el('div', {class: 'legend'}); for (const s of models) { const span = el('span'), i = el('i'); i.style.background = `var(--skin-${s.id})`; span.append(i, `${s.name} skin`); key.append(span); }
    out.append(grid, el('p', {class: 'rowname'}, `Every value, ${METHOD[MAIN].name}, tattoos ${PLACE[state.place].name.toLowerCase()}:`), key);
    const small = el('div', {class: 'grid four small'}); small.style.marginTop = '10px';
    for (const q of DATA.dofs) { const list = pick('skins', {dof: q.id, motions}); small.append(chartCard(`${q.name}, RMSE (${q.unit})`, {...kAxis(DATA.ks), xName: '', series: models.map(s => ({name: `${s.name} skin`, color: `--skin-${s.id}`, points: 4, y: DATA.ks.map(k => at(list, s.id, MAIN, k, state.place))})), unit: unitOf(q.id)}, '', q.id)); }
    out.append(small); if (TABLES.tissue) out.append(tissueCard()); return 'skins';
  }},
  vs_k: {name: 'Error and holds', tables: ['vs_k'], build(out) {
    const ks = DATA.ks, d = state.dof, u = unitOf(d), k = state.k, floor = id => { const r = TABLES.floor && records('floor').find(f => f.dof === id); return r ? [{name: 'angle-space floor', y: r.rmse}] : []; };
    out.append(legend(shown(), TABLES.floor ? ['angle-space floor: best curve over flexion, fitted with the truth (a reference, never a result)'] : []));
    const table = body => { const rows = pick('vs_k', {body, dof: d}); return (m, k) => rows.find(r => r.method === m && r.holds === k); };
    const all = kLines(table('all'), ks), one = kLines(table(state.body), ks), top = max([...all, ...one].flatMap(s => s.y).concat(floor(d).map(r => r.y)));
    const top2 = el('div', {class: 'grid two'});
    for (const [who, series, refs] of [[`all ${Object.keys(DATA.bodies).length} bodies`, all, floor(d)], [`body ${state.body}`, one, []]]) {
      const card = chartCard(`${DOF[d].name}, RMSE (${DOF[d].unit}), ${who}`, {...kAxis(ks), series, refs, yRange: [0, top], unit: u}, '', d); card.append(matrix(ks.map(k => `K = ${k}`), series)); top2.append(card);
    }
    const order = Object.keys(DATA.bodies).sort((a, b) => DATA.bodies[a].rank - DATA.bodies[b].rank), rows = pick('vs_k', {dof: d});
    const each = chartCard(`${DOF[d].name}, RMSE (${DOF[d].unit}) of every body at K = ${k}. Click a body to open it`, {x: order.map((_, i) => i), xTicks: order.map((b, i) => [i, b.split('_').pop()]), xName: `bodies, by how much the prior helps at K = ${DATA.rank_holds} (left: most)`,
      series: shown().map(m => ({name: METHOD[m].name, color: COLOR[m], points: 5, onlyPoints: true, y: order.map(b => rows.find(r => r.body === b && r.method === m && r.holds === runK(m, k))?.rmse ?? null)})),
      title: i => order[i], note: i => DATA.bodies[order[i]].family.replaceAll('_', ' '), pick: i => setBody(order[i]), unit: u}, 'wide');
    each.style.gridColumn = '1/-1'; top2.append(each); out.append(top2);
    out.append(el('p', {class: 'rowname'}, 'Every value, all bodies:'));
    const grid = el('div', {class: 'grid four small'}); grid.style.marginTop = '10px';
    for (const q of DATA.dofs) { const rows = pick('vs_k', {body: 'all', dof: q.id}); grid.append(chartCard(`${q.name}, RMSE (${q.unit})`, {...kAxis(ks), xName: '', series: kLines((m, k) => rows.find(r => r.method === m && r.holds === k), ks), refs: floor(q.id), unit: unitOf(q.id)}, '', q.id)); }
    out.append(grid); return 'vs_k';
  }},
  bands: {name: 'Knee angle', tables: ['bands'], build(out) {
    const names = unique('bands', 'band'), angles = b => minus(b.replace('..', ' to ')) + '°', grid = el('div', {class: 'grid two'});
    out.append(legend(shown(), ['angle-space floor (a reference, never a result)']));
    for (const d of unique('bands', 'dof')) {
      const rows = pick('bands', {dof: d}), at = (m, k) => names.map(b => rows.find(r => r.method === m && r.holds === k && r.band === b)?.rmse ?? null);
      const series = shown().map(m => ({name: METHOD[m].name, color: COLOR[m], points: 4, y: at(m, runK(m, state.k))}));
      if (rows.some(r => r.method === 'oracle_angle')) series.push({name: 'angle-space floor', color: '--ink2', width: 1.5, dash: '6 4', y: at('oracle_angle', 0)});
      grid.append(chartCard(`${DOF[d].name}, RMSE (°) at K = ${state.k}`, {x: names.map((_, i) => i), xTicks: names.map((b, i) => [i, angles(b)]), xName: 'true knee flexion', series, title: i => `${angles(names[i])} of flexion`, unit: '°'}, '', d));
    }
    out.append(grid); return 'bands';
  }},
  coverage: {name: 'Uncertainty bands', tables: ['coverage'], build(out) {
    out.append(el('p', {class: 'sub'}, 'How often the true value lies inside the band the method gives. A band is honest when the share is close to its name (dashed). Too low: the method is more certain than it should be. Too high: its band is wider than needed. The number after c is the ASSUMED share of the skin slide that all bodies have in common (c00: none, c09: 90 %).'), legend(shown().filter(m => m !== 'kabsch')));
    const ks = unique('coverage', 'holds').sort(), grid = el('div', {class: 'grid four'});
    for (const set of unique('coverage', 'dataset')) {
      grid.append(el('p', {class: 'rowname'}, set));
      for (const d of ['flexion_deg', 'varus_deg']) for (const level of [95, 68]) {
        const rows = pick('coverage', {dataset: set, dof: d}), lines = shown().filter(m => m !== 'kabsch').map(m => ({name: METHOD[m].name, color: COLOR[m], points: 4, y: ks.map(k => { const v = rows.find(r => r.method === m && r.holds === k)?.[`coverage_${level}`]; return fin(v) ? 100 * v : null; })}));
        grid.append(chartCard(`${DOF[d].name}, inside the ${level} % band`, {...kAxis(ks), series: lines, refs: [{name: 'target', y: level}], yRange: [40, 102], unit: ' %', digits: 1}));
      }
    }
    out.append(grid); return 'coverage';
  }},
  stress: {name: 'Bad tracking', tables: ['stress'], build(out) {
    const note = [], d = dofFor('stress', note), ks = unique('stress', 'holds'), k = Math.min(state.k, Math.max(...ks)); if (k !== state.k) note.push(`This test ran K up to ${k}; K = ${k} is shown.`);
    out.append(el('p', {class: 'sub'}, `The tracking of the test bodies is made worse on purpose; the prior never saw such data. The levels are test settings, not measurements of a camera. Read the error together with the share of frames without an estimate: frames that fail are not in the error.${unique('stress', 'fit').includes('plain_line_3mm') ? ' With few tattoos, one lost tattoo can leave the others almost on a line, and the plain fit can then be far off without a warning; the stricter line check refuses such a frame (tattoos less than 3 mm across).' : ''} ${note.join(' ')}`));
    const tools = el('div', {class: 'tools'}), choose = (label, key, options) => { const f = el('div', {class: 'field'}), g = el('div', {class: 'group'}); f.append(el('span', {}, label), g); for (const [v, text] of options) { const b = el('button', {type: 'button', 'aria-pressed': state[key] === v}, text); b.onclick = () => { state[key] = v; drawTab(); }; g.append(b); } tools.append(f); };
    const FIT = {plain: 'Plain fit', robust: 'Robust fit', plain_line_3mm: 'Plain fit, stricter line check'}; const fits = unique('stress', 'fit'); if (!fits.includes(state.fit)) state.fit = fits[0];
    choose('Fit', 'fit', fits.map(f => [f, FIT[f] || f])); choose('Error', 'metric', [['median', 'Median'], ['p95', '95th percentile'], ['rmse', 'RMSE']]); out.append(tools, legend(shown()));
    const NAMES = {camera_noise: ['Extra camera noise', 'mm (sd per axis)'], missing_tattoos: ['Missing tattoos', '% of sightings'], outliers: ['Tattoos 20 mm off', '% of frames'], tattoos_per_segment: ['Fewer tattoos', 'tattoos per segment']};
    const grid = el('div', {class: 'grid four'}), tests = unique('stress', 'stress'); for (const t of tests) NAMES[t] ??= [t.replaceAll('_', ' '), 'level'];   // a new disturbance shows up without a change here
    const all = pick('stress', {dof: d}).filter(r => r.holds === runK(r.method, k) && state.show[r.method]);
    const top = max(all.map(r => r[state.metric])), last = max(all.map(r => 100 * r.no_estimate_share));   // the same scale for every fit
    const cell = (test, title, value, options) => { const rows = all.filter(r => r.stress === test && r.fit === state.fit), levels = [...new Set(rows.map(r => r.level))];
      return chartCard(title, {x: levels.map((_, i) => i), xTicks: levels.map((v, i) => [i, String(v)]), xName: NAMES[test][1], title: i => `${NAMES[test][0]}: ${levels[i]} ${NAMES[test][1]}`, series: value(rows, levels), ...options}); };
    const byMethod = get => (rows, levels) => shown().map(m => ({name: METHOD[m].name, color: COLOR[m], points: 4, y: levels.map(v => { const r = rows.find(r => r.method === m && r.level === v); return r && fin(get(r)) ? get(r) : null; })})).filter(s => s.y.some(fin));
    const label = {median: 'median |error|', p95: '95th percentile of |error|', rmse: 'RMSE'}[state.metric];
    grid.append(el('p', {class: 'rowname'}, `${DOF[d].name}, ${label} (${DOF[d].unit}) at K = ${k}`)); for (const t of tests) grid.append(cell(t, NAMES[t][0], byMethod(r => r[state.metric]), {yRange: [0, top], unit: unitOf(d)}));
    const share = r => 100 * r.no_estimate_share, shares = {}; for (const r of all) (shares[`${r.fit} ${r.stress} ${r.level}`] ??= new Set()).add(r.no_estimate_share);
    const same = Object.values(shares).every(s => s.size === 1);   // not when a method lost a calibration hold
    grid.append(el('p', {class: 'rowname'}, `Frames without an estimate (%)${same ? ', the same for every method' : ''}`));
    for (const t of tests) grid.append(cell(t, NAMES[t][0], !same ? byMethod(share) : (rows, levels) => [{name: 'no estimate', color: '--truth', points: 4, y: levels.map(v => 100 * (rows.find(r => r.level === v)?.no_estimate_share ?? NaN))}], {yRange: [0, Math.max(last, 5)], unit: ' %', digits: 1}));
    if (['flexion_deg', 'varus_deg'].includes(d)) { grid.append(el('p', {class: 'rowname'}, 'True value inside the 95 % band (%)')); for (const t of tests) grid.append(cell(t, NAMES[t][0], byMethod(r => fin(r.coverage_95) ? 100 * r.coverage_95 : null), {yRange: [0, 102], refs: [{name: 'target', y: 95}], unit: ' %', digits: 1})); }
    out.append(grid); return 'stress';
  }},
  sta_off: {name: 'No skin artefacts', tables: ['sta_off'], build(out) {
    const note = [], d = dofFor('sta_off', note); out.append(el('p', {class: 'sub'}, `A control: every skin-slide model switched off. The error that is left comes from the skin deformation of the SKEL body model${DATA.skins?.current === 'fitted' ? ', as far as this skin model keeps it' : ''}, which all simulated bodies share. Whether real legs share such a pattern is not tested. ${note.join(' ')}`), legend(shown(), ['angle-space floor (a reference, never a result)']));
    pairs(out, 'sta_off', d, unique('sta_off', 'dataset').sort((a, b) => a.includes('sta_off') - b.includes('sta_off')), s => s.includes('sta_off') ? 'all skin artefacts off' : 'all skin artefacts on', 'two'); return 'sta_off';
  }},
  cover: {name: 'Bone under the skin', tables: ['cover'], optional: true, build(out) {
    const note = [], d = dofFor('cover', note), after = s => s.includes('_covered_'), sets = unique('cover', 'dataset').sort(), all = [...sets.filter(s => !after(s)), ...sets.filter(after)];
    out.append(el('p', {class: 'sub'}, `On the simulated leg as it was, the true bone came through the skin. The repair moves only the skin: some tissue over the bone at rest, slides that follow the skin and have a limit, a small push where too little is left. Bones, true motion and tattoo spots are the same before and after, so the difference is the skin. The minimum thickness is ASSUMED. c00, c05, c09: ASSUMED share of the skin slide that all bodies have in common (0, 0.5, 0.9). ${note.join(' ')}`), legend(shown(), ['angle-space floor (a reference, never a result)']));
    pairs(out, 'cover', d, all, s => (after(s) ? 'after, ' : 'before, ') + s.split('_').pop(), sets.length === 6 ? 'three' : 'two');
    if (TABLES.tissue) out.append(tissueCard());
    return 'cover';
  }},
  placements: {name: 'Tattoo placement', tables: ['placements'], optional: true, build(out) {
    const d = state.dof, k = state.k, u = unitOf(d), ids = DATA.placements.map(p => p.id), names = DATA.placements.map(p => p.name), axis = {x: ids.map((_, i) => i), xTicks: names.map((n, i) => [i, n]), title: i => names[i], note: i => DATA.placements[i].about, pick: i => setPlace(ids[i]), unit: u};
    out.append(el('p', {class: 'sub'}, 'The same bodies and motions with the tattoos somewhere else, every tattoo on. The assumed skin slide of the thigh grows from the knee towards the hip, while the skin of the body model itself moves most near the knee. Neither is measured on real legs at these places. So read this as a test of the method, not as advice where to put tattoos. Only the medium placement keeps to the sites a surgeon could use. Click a chart to see a placement on the leg.'), legend(shown()));
    const find = (dof, prior) => { const rows = pick('placements', {dof, prior}); return (m, id) => rows.find(r => r.method === m && r.holds === runK(m, k) && r.placement === id)?.rmse ?? null; };
    const by = (dof, get = find(dof, 'own')) => shown().map(m => ({name: METHOD[m].name, color: COLOR[m], points: 5, onlyPoints: true, y: ids.map(id => get(m, id))}));
    const grid = el('div', {class: 'grid two'}), main = chartCard(`${DOF[d].name}, RMSE (${DOF[d].unit}) by placement at K = ${k}`, {...axis, series: by(d)}, '', d); main.append(matrix(names, by(d))); grid.append(main);
    if (pick('placements', {prior: 'standard', dof: d}).length) {
      const other = find(d, 'standard'), own = find(d, 'own'), standard = DATA.placements.find(p => p.saved), series = [{name: 'trained on the same placement', color: COLOR[MAIN], points: 5, onlyPoints: true, y: ids.map(id => own(MAIN, id))}, {name: `trained on ${standard.name.toLowerCase()}`, color: '--truth', points: 5, onlyPoints: true, y: ids.map(id => id === standard.id ? own(MAIN, id) : other(MAIN, id))}];
      const card = chartCard(`Must the prior be trained on the same placement? ${METHOD[MAIN].name}, K = ${k}`, {...axis, series}, '', d); card.append(matrix(names, series)); grid.append(card);
    } else grid.append(el('div', {class: 'card'}, `Whether the prior must be trained on the same placement was ${pick('placements', {prior: 'standard'}).length ? 'tested for flexion, varus and internal rotation. Choose one of them.' : 'not tested for this page.'}`));
    out.append(grid, el('p', {class: 'rowname'}, 'Every value:')); const all = el('div', {class: 'grid three small'}); all.style.marginTop = '10px';
    for (const q of DATA.dofs) all.append(chartCard(`${q.name}, RMSE (${q.unit})`, {...axis, series: by(q.id), unit: unitOf(q.id)}, '', q.id));
    out.append(all); return 'placements';
  }},
  hip: {name: 'Hip angle', tables: ['hip'], optional: true, build(out) {
    const d = state.dof, u = unitOf(d), most = Math.max(...pick('hip', {method: 'prior_hip'}).map(r => r.holds)), k = Math.min(state.k, most), moving = meta.extra[0], usual = unique('hip', 'motion').filter(m => m !== moving), ids = DATA.placements.map(p => p.id), names = DATA.placements.map(p => p.name);
    const all = pick('hip', {dof: d}), at = (motions, m, k, place) => { const r = all.filter(r => motions.includes(r.motion) && r.method === m && r.holds === runK(m, k) && r.placement === place), n = r.reduce((a, b) => a + b.n, 0); return n ? Math.sqrt(r.reduce((a, b) => a + b.rmse ** 2 * b.n, 0) / n) : null; };
    const poses = list => list.map(([knee, hip]) => `${knee}/${hip}`).join(', ');
    out.append(el('p', {class: 'sub'}, `The skin of the thigh also moves when the hip bends. The three usual methods know only the knee angle, and in their holds the hip bends half as much as the knee (heel on the table). The two methods with the hip use other holds, knee/hip in degrees: ${poses(meta.hip_holds)}. K counts the holds after the first, so K = ${most} is all of them. Their correction follows both angles, and their prior was also trained on motions in which the hip bends on its own. Every method is shown here, also those switched off above.${k === state.k ? '' : ` There are no more than ${most} such holds, so K = ${k} is shown.`}`), legend(LINES));
    const tools = el('div', {class: 'tools'}), show = el('button', {type: 'button'}, `Show ${motionName(moving).toLowerCase()} on the leg`); show.onclick = () => { for (const m of DATA.methods) state.show[m.id] = m.hip === true || m.id === MAIN; state.k = k; setMotion(moving); $('#h-leg').scrollIntoView({behavior: 'smooth'}); }; tools.append(show); out.append(tools);
    const by = motions => LINES.map(m => ({name: METHOD[m].name, color: COLOR[m], points: 5, onlyPoints: true, y: ids.map(id => at(motions, m, k, id))})), over = motions => kLines((m, k) => ({rmse: at(motions, m, k, state.place)}), DATA.ks, LINES);
    const cards = [[`motion ${motionName(moving).toLowerCase()}: both bend on their own`, [moving]], [`usual motions (${usual.map(motionName).join(', ').toLowerCase()})`, usual]], grid = el('div', {class: 'grid two'});
    for (const [series, title, axis, columns] of [
      [by, `by placement at K = ${k}`, {x: ids.map((_, i) => i), xTicks: names.map((n, i) => [i, n]), title: i => names[i], pick: i => setPlace(ids[i])}, names],
      [over, `placement ${PLACE[state.place].name.toLowerCase()}`, kAxis(DATA.ks), DATA.ks.map(k => `K = ${k}`)]]) {
      if (series === by && ids.length < 2) continue;
      const pair = cards.map(([, motions]) => series(motions)), top = max(pair.flat().flatMap(s => s.y).filter(fin));
      cards.forEach(([name], i) => { const card = chartCard(`${DOF[d].name}, RMSE (${DOF[d].unit}), ${name}, ${title}`, {...axis, series: pair[i], yRange: [0, top], unit: u}, '', d); card.append(matrix(columns, pair[i])); grid.append(card); });
    }
    out.append(grid, el('p', {class: 'sub'}, 'Left and right have the same scale. Simulated legs, ASSUMED slides: the hip part of the skin slide is one of the assumptions, so this shows what the method can correct, not how large the effect is on a real leg.')); return 'hip';
  }},
  layout: {name: 'First and strict layout', tables: ['layout'], optional: true, build(out) {
    const note = [], d = dofFor('layout', note); out.append(el('p', {class: 'sub'}, `The first layout against the strict one, which keeps to the sites a surgeon could use. Exam and random motions only, because the third motion differs. c00, c05, c09: ASSUMED share of the skin slide that all bodies have in common (0, 0.5, 0.9). ${note.join(' ')}`), legend(shown(), ['angle-space floor (a reference, never a result)']));
    const sets = unique('layout', 'dataset').sort(), isStrict = s => s.includes('_strict_'), old = sets.filter(s => !isStrict(s)), strict = sets.filter(isStrict); pairs(out, 'layout', d, [...old, ...strict], s => (isStrict(s) ? 'strict layout, ' : 'first layout, ') + s.split('_').pop(), old.length === 3 ? 'three' : 'two'); return 'layout';
  }},
};
/* the thinnest tissue over the bone of every body of the page, over all its motions */
function tissueCard() {
  const rows = records('tissue'), ids = Object.keys(DATA.bodies), of = b => rows.filter(r => r.body === b), least = b => of(b).reduce((a, r) => r.thinnest_mm < a.thinnest_mm ? r : a);
  const outside = ids.filter(b => least(b).thinnest_mm < 0).length, title = `Thinnest tissue over the bone (mm), ${DATA.dataset}: bone outside the skin in ${outside} of ${ids.length} bodies. Click a body to open it`;
  const card = chartCard(title, {x: ids.map((_, i) => i), xTicks: ids.map((b, i) => [i, b.split('_').pop()]), xName: 'bodies', series: [{name: 'thinnest tissue', color: '--truth', points: 5, onlyPoints: true, y: ids.map(b => least(b).thinnest_mm)}],
    title: i => ids[i], note: i => { const r = least(ids[i]); return `${r.bone.toLowerCase()}, ${r.motion.replaceAll('_', ' ')}`; }, pick: i => setBody(ids[i]), unit: ' mm', digits: 1}, 'wide');
  card.style.marginTop = '14px'; return card;
}
/* one chart over K per dataset, all with the same scale */
function pairs(out, name, d, sets, title, columns) {
  const ks = unique(name, 'holds').sort(), rows = pick(name, {dof: d}), top = max(rows.map(r => r.rmse)), grid = el('div', {class: `grid ${columns}`});
  for (const set of sets) { const mine = rows.filter(r => r.dataset === set), floor = mine.find(r => r.method === 'oracle_angle');
    grid.append(chartCard(`${DOF[d].name}, RMSE (${DOF[d].unit}): ${title(set)}`, {...kAxis(ks), series: kLines((m, k) => mine.find(r => r.method === m && r.holds === k), ks), refs: floor ? [{name: 'floor', y: floor.rmse}] : [], yRange: [0, top], unit: unitOf(d)}, '', d)); }
  out.append(grid);
}

function drawTab() {
  for (const b of $('#tabs').children) b.setAttribute('aria-selected', b.dataset.tab === state.tab);
  const out = $('#panel'), tab = TABS[state.tab], missing = (tab.tables || []).filter(t => !TABLES[t]); out.replaceChildren();
  if (missing.length) { out.append(el('p', {class: 'empty'}, 'Not shown: this run has no saved results for this tab.')); return; }
  const name = tab.build(out); drawAll(); if (!name) return;
  const table = TABLES[name], tools = el('div', {class: 'tools'}), show = el('button', {type: 'button', 'aria-pressed': state.table}, 'Show numbers'), csv = el('button', {type: 'button'}, 'Download (CSV)'), view = el('div', {class: 'table'});
  const fill = () => { show.setAttribute('aria-pressed', state.table); view.replaceChildren(...(state.table ? [tableView(table)] : [])); };
  show.onclick = () => { state.table = !state.table; fill(); }; csv.onclick = () => download(`${DATA.dataset}_${name}.csv`, csvText(table));
  tools.append(show, csv, el('span', {class: 'sub'}, `Source: ${table.source}`)); out.append(tools, view); fill();
}
