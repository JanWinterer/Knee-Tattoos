/* The one-leg pages (skel, demo): readout table, line charts, summary bars and playback around frame i. Needs base.js and
   three.js. The page defines
     xAxis(width)         the charts' x axis: {x: value per frame, max, ticks: [[value, text]], shade: [[from, to]]}
     frameTitle(j)        first line of a chart's tooltip
     seek(j), drawCharts()   show frame j; draw the charts of the selected DOF, sel */
'use strict';
const DOF = ['flexion_deg','varus_deg','ie_deg','ml_mm','ap_mm','pd_mm'];
const NAME = {flexion_deg:'Flexion',varus_deg:'Varus / valgus',ie_deg:'Int. / ext. rotation',ml_mm:'Lateral shift',ap_mm:'Anterior drawer',pd_mm:'Distraction'};
const SRC = [['estimation','Estimation (skin drift)','--blue'],['tracking','Tracking (camera)','--orange'],['total','Total','--aqua']];
const unit = k => UNIT(k) === '°' ? '°' : ' mm';
let D, i = 0, playing = !matchMedia('(prefers-reduced-motion: reduce)').matches, sel = 'flexion_deg', speed = 1;

async function getData() {   // inlined, or data.json next to the page
  if (window.DATA) return window.DATA;
  const res = await fetch('data.json');
  const reader = res.body.getReader(); const parts = []; let got = 0;
  for (;;) { const {done, value} = await reader.read(); if (done) break; parts.push(value); got += value.length; $('#load').textContent = `Loading… ${(got/1048576).toFixed(1)} MB`; }
  return JSON.parse(new TextDecoder().decode(await new Blob(parts).arrayBuffer()));
}

/* 3D: renderer R, scene S, camera C, orbit control ctl, the page's meshes G */
let R, S, C, ctl, G = {};
function resize3d() { const b = $('#scene'); R.setSize(b.clientWidth, b.clientHeight, false); C.aspect = b.clientWidth / Math.max(1, b.clientHeight); C.updateProjectionMatrix(); }

/* readouts */
function buildRows() {
  $('#rows').innerHTML = DOF.map(k => `<tr data-k="${k}"><td>${NAME[k]}</td><td id="r_${k}_t"></td><td id="r_${k}_e"></td><td id="r_${k}_x"></td></tr>`).join('');
  $('#rows').addEventListener('click', e => { const tr = e.target.closest('tr'); if (tr) selectDof(tr.dataset.k); });
  $('#dofs').innerHTML = DOF.map(k => `<button type="button" data-k="${k}" aria-pressed="false">${NAME[k]}</button>`).join('');
  $('#dofs').addEventListener('click', e => { const b = e.target.closest('button'); if (b) selectDof(b.dataset.k); });
}
function showRows(truth, estimate) {   // the table at frame i
  for (const k of DOF) {
    const e = D.err.total[k][i];
    $(`#r_${k}_t`).textContent = fmt(truth[k][i], 1) + unit(k); $(`#r_${k}_e`).textContent = fmt(estimate[k][i], 1) + unit(k);
    $(`#r_${k}_x`).textContent = fmtS(e, 1) + (fin(e) ? unit(k) : '');
  }
  $('#nF').textContent = D.n_used.FEMUR[i]; $('#nT').textContent = D.n_used.TIBIA[i];
}
function selectDof(k) { sel = k; document.querySelectorAll('#rows tr').forEach(r => r.classList.toggle('sel', r.dataset.k === k)); document.querySelectorAll('#dofs button').forEach(b => b.setAttribute('aria-pressed', b.dataset.k === k)); drawCharts(); }

/* line charts: truth against estimate, and the error by cause */
const M = {l: 46, r: 10, t: 10, b: 26};
function nice(lo, hi) { const span = hi - lo || 1, step = Math.pow(10, Math.floor(Math.log10(span / 4))), m = [1,2,5,10].find(m => span / (step*m) <= 5); const s = step * m; return {lo: Math.floor(lo / s) * s, hi: Math.ceil(hi / s) * s, s}; }
const charts = {};
/* series: [{v: value per frame, c: colour variable, n: name, w: width, dash, o: opacity}]; tipRows(j): own tooltip rows */
function chart(id, series, tipRows) {
  const svg = $('#' + id), W = svg.clientWidth, H = svg.clientHeight, A = xAxis(W);
  let lo = 0, hi = 0; series.forEach(s => s.v.forEach(v => { if (v != null) { lo = Math.min(lo, v); hi = Math.max(hi, v); } }));
  const n = nice(lo, hi), X = v => M.l + (v / A.max) * (W - M.l - M.r), Y = y => M.t + (1 - (y - n.lo) / (n.hi - n.lo)) * (H - M.t - M.b);
  let h = A.shade.map(([a, b]) => `<rect x="${X(a)}" y="${M.t}" width="${X(b) - X(a)}" height="${H - M.t - M.b}" fill="var(--shade)"/>`).join('');
  for (let y = n.lo; y <= n.hi + 1e-9; y += n.s) h += `<line x1="${M.l}" x2="${W - M.r}" y1="${Y(y)}" y2="${Y(y)}" stroke="var(--line)"/><text x="${M.l - 6}" y="${Y(y) + 4}" text-anchor="end">${+y.toFixed(2)}</text>`;
  h += A.ticks.map(([v, text]) => `<text x="${X(v)}" y="${H - 6}" text-anchor="middle">${text}</text>`).join('');
  h += `<line x1="${M.l}" x2="${W - M.r}" y1="${Y(0)}" y2="${Y(0)}" stroke="var(--ink2)" stroke-opacity=".5"/>`;
  series.forEach(s => { let d = '', pen = false; s.v.forEach((v, j) => { if (v == null) { pen = false; return; } d += (pen ? 'L' : 'M') + X(A.x[j]).toFixed(1) + ' ' + Y(v).toFixed(1); pen = true; }); h += `<path d="${d}" fill="none" stroke="var(${s.c})" stroke-width="${s.w || 2}" stroke-linejoin="round"${s.dash ? ' stroke-dasharray="5 4"' : ''}${s.o ? ` stroke-opacity="${s.o}"` : ''}/>`; });
  h += `<line class="head" y1="${M.t}" y2="${H - M.b}" stroke="var(--ink)" stroke-width="1.5"/><line class="hover" y1="${M.t}" y2="${H - M.b}" stroke="var(--ink2)" stroke-dasharray="3 3" visibility="hidden"/>`;
  svg.innerHTML = h; charts[id] = {X, W, A, series, tipRows};
}
function drawDofCharts(estimate) {
  const u = UNIT(sel);
  $('#cAt').textContent = `${NAME[sel]} (${u})`; $('#cBt').textContent = `${NAME[sel]} error (${u})`;
  chart('cA', [{v: D.truth[sel], c: '--truth', w: 3.5, n: 'Truth'}, {v: estimate[sel], c: '--aqua', w: 1.6, n: 'Estimate'}]);
  chart('cB', SRC.map(([s, n, c]) => ({v: D.err[s][sel], c, w: s === 'total' ? 1.3 : 2, n})));
}
function drawHeads() { for (const id in charts) { const h = $(`#${id} .head`), x = charts[id].X(charts[id].A.x[i]); h.setAttribute('x1', x); h.setAttribute('x2', x); } }
function hoverable(id, tip) {
  const svg = $('#' + id), el = $('#' + tip);
  const at = e => { const c = charts[id], px = e.clientX - svg.getBoundingClientRect().left, v = (px - M.l) / (c.W - M.l - M.r) * c.A.max;
    let j = 0; c.A.x.forEach((x, k) => { if (Math.abs(x - v) < Math.abs(c.A.x[j] - v)) j = k; }); return {j, px}; };
  svg.addEventListener('pointermove', e => { const {j, px} = at(e), c = charts[id]; const hv = svg.querySelector('.hover'); hv.setAttribute('x1', c.X(c.A.x[j])); hv.setAttribute('x2', c.X(c.A.x[j])); hv.setAttribute('visibility', 'visible');
    el.textContent = ''; const head = document.createElement('div'); head.textContent = frameTitle(j); head.style.color = 'var(--ink2)'; el.append(head);
    const rows = c.tipRows ? c.tipRows(j) : c.series.map(s => [s.c, s.n + ': ' + (s.v[j] == null ? '–' : s.v[j].toFixed(2) + unit(sel))]);
    rows.forEach(([col, text]) => { const row = document.createElement('div'); row.innerHTML = `<i class="sw" style="background:var(${col})"></i> `; row.append(text); el.append(row); });
    el.style.display = 'block'; el.style.left = Math.max(0, Math.min(px + 12, svg.clientWidth - el.offsetWidth)) + 'px'; el.style.top = '8px'; });
  svg.addEventListener('pointerleave', () => { el.style.display = 'none'; const hv = svg.querySelector('.hover'); if (hv) hv.setAttribute('visibility', 'hidden'); });
  svg.addEventListener('click', e => { setPlay(false); seek(at(e).j); });
}

/* summary bars: median, with a tick at the 95th percentile; value(source, dof) -> {median, p95} */
const inSummary = (s, k) => D.summary[s][k];
function bars(el, keys, sources = SRC, value = inSummary) {
  const max = Math.max(...keys.flatMap(k => sources.map(s => value(s[0], k).p95)));
  $(el).innerHTML = keys.map(k => `<div class="dofname">${NAME[k]}</div>` + sources.map(([s, n, c]) => { const v = value(s, k); return `<div class="brow"><span>${n}</span><div class="track"><div class="b" style="width:${v.median / max * 100}%;background:var(${c})"></div><div class="p95" style="left:${v.p95 / max * 100}%;background:var(${c})"></div></div><span class="v">${v.median.toFixed(1)}${unit(k)}</span></div>`; }).join('')).join('');
}
const worstDof = keys => keys.reduce((a, k) => inSummary('total', k).median > inSummary('total', a).median ? k : a);
const footer = lines => { $('#foot').innerHTML = ''; lines.forEach(t => { const p = document.createElement('p'); p.textContent = t; $('#foot').append(p); }); };

/* playback and start */
function setPlay(p) { playing = p; $('#play').textContent = p ? 'Pause' : 'Play'; }
/* advance(dt): the page's step while playing; toggles: checkboxes that redraw the 3D view */
function startPage(advance, toggles) {
  $('#play').addEventListener('click', () => setPlay(!playing));
  $('#seek').addEventListener('input', e => { setPlay(false); seek(+e.target.value); });
  $('#speed').addEventListener('change', e => { speed = +e.target.value; });
  toggles.forEach(id => $('#' + id).addEventListener('change', pose3d));
  new ResizeObserver(drawCharts).observe($('#cA'));
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { applyTheme(); drawCharts(); });
  let last = performance.now();
  requestAnimationFrame(function loop(now) {
    const dt = Math.min(0.1, (now - last) / 1000); last = now;
    if (playing) advance(dt);
    ctl.update(); R.render(S, C); requestAnimationFrame(loop);
  });
}
