/* The test-bench pages (robust, multi_pose): charts, tooltip and 3D leg that all follow one frame, S.t. Needs base.js, d3
   and three.js. The page defines
     S {t, mag, playing, focus}   its state
     nFrames(), phases(), flexionOf(t)
     enabled()                    the variants to draw; lineColor(k), isDashed(k): how
     add3D()                      its own 3D parts, called by init3D: G.tat, one mesh per tattoo, and more
     dataChanged(), frameChanged()   redraw everything / move everything to frame S.t */
'use strict';
const D = window.DATA, K = D.tattoos.ids.length, FPS = 10;
const DOF = D.dof;
const DOF_LABEL = {flexion_deg: 'Flexion', varus_deg: 'Varus (+) / valgus', ie_deg: 'Internal (+) / external rot.',
  ml_mm: 'Lateral (+) shift', ap_mm: 'Anterior (+) drawer', pd_mm: 'Distraction (+)'};
const SEG_NAME = {FEMUR: 'thigh', TIBIA: 'shank'};
const RAMP = d3.interpolateRgbBasis(['#eef3fb', '#9cc0ee', '#257de0', '#0c3d86']);

/* -------------------------------------------------------------- playback -------------------------------------------------------------- */
const clampFrame = t => Math.max(0, Math.min(nFrames() - 1, t));
function setFrame(t) { S.t = t; frameChanged(); }
function togglePlay() {
  if (S.playing) { clearInterval(S.playing); S.playing = null; $('#play').textContent = '▶'; return; }
  $('#play').textContent = '❚❚';
  S.playing = setInterval(() => setFrame((S.t + 1) % nFrames()), 1000 / FPS);
}

/* --------------------------------------------------------------- tooltip -------------------------------------------------------------- */
const tip = $('#tip');
function showTip(e, html) {
  tip.innerHTML = html; tip.style.display = 'block';
  const w = tip.offsetWidth, h = tip.offsetHeight;
  let x = e.clientX + 14, y = e.clientY + 14;
  if (x + w > innerWidth - 8) x = e.clientX - w - 14;
  if (y + h > innerHeight - 8) y = e.clientY - h - 14;
  tip.style.left = x + 'px'; tip.style.top = y + 'px';
}
const hideTip = () => tip.style.display = 'none';

/* ------------------------------------------------------------- chart parts ------------------------------------------------------------ */
const tSec = t => t / FPS;
function phaseOf(t) { return phases().find(p => t >= p.start && t < p.end); }
function phaseLine(t) { const p = phaseOf(t); return `<b>${tSec(t).toFixed(1)} s</b> · frame ${t} · flexion ${fmt(flexionOf(t), 1)}°${p ? ' · ' + p.name : ''}`; }
function shadePhases(g, x, y0, y1) {
  g.selectAll('rect.phase').data(phases().filter(p => p.stress || p.shade)).join('rect').attr('class', 'phase')
    .attr('x', p => x(p.start - .5)).attr('width', p => x(p.end - .5) - x(p.start - .5)).attr('y', y0).attr('height', y1 - y0)
    .attr('fill', css('--shade'));
}
const cursors = [];   // {l, pos}: vertical lines moved on every frame change; pos(t) gives the x pixel
function addCursor(g, pos, y0, y1) { const l = g.append('line').attr('class', 'cursor').attr('y1', y0).attr('y2', y1); cursors.push({l, pos}); }
function moveCursors() { cursors.forEach(c => c.l.attr('x1', c.pos(S.t)).attr('x2', c.pos(S.t))); }
function frameAxis(g, x, h, label) {
  g.append('g').attr('class', 'axis').attr('transform', `translate(0,${h})`)
    .call(d3.axisBottom(x).ticks(8).tickFormat(t => tSec(t) + ' s').tickSizeOuter(0));
  if (label) g.append('text').attr('x', x.range()[1]).attr('y', h + 28).attr('text-anchor', 'end').text('time (10 frames per second)');
}
function hoverLayer(g, x, w, h, html, pick) {
  // pick(px, py) -> frame; default: the frame under the pointer on a time axis
  const at = pick || (px => clampFrame(Math.round(x.invert(px))));
  const rule = g.append('line').attr('class', 'hover').attr('y1', 0).attr('y2', h).style('display', 'none');
  g.append('rect').attr('width', w).attr('height', h).attr('fill', 'transparent').style('cursor', 'crosshair')
    .on('mousemove', e => { const [px, py] = d3.pointer(e), t = at(px, py); if (t < 0) return;
      rule.style('display', pick ? 'none' : null).attr('x1', x(t)).attr('x2', x(t)); showTip(e, html(t)); })
    .on('mouseleave', () => { rule.style('display', 'none'); hideTip(); })
    .on('click', e => { const [px, py] = d3.pointer(e), t = at(px, py); if (t >= 0) setFrame(t); });
}
const swatch = k => `<span class="swl" style="border-color:${lineColor(k)}${isDashed(k) ? ';border-top-style:dashed' : ''}"></span>`;
function variantRows(t, value, unit) {
  return '<table>' + enabled().map(k => `<tr><td>${swatch(k)} ${k}</td><td>${value(k, t)}${unit}</td></tr>`).join('') + '</table>';
}
function drawLine(g, k, vals, xf, y, width) {
  g.append('path').datum(vals).attr('fill', 'none').attr('stroke', lineColor(k)).attr('stroke-width', width)
    .attr('stroke-dasharray', isDashed(k) ? '6 4' : null).attr('stroke-linejoin', 'round')
    .attr('d', d3.line().defined(fin).x((v, t) => xf(t)).y(v => y(v)));
}
const focusLast = keys => [...keys.filter(k => k !== S.focus), ...keys.filter(k => k === S.focus)];   // drawn on top

/* Six charts, estimate minus truth per DOF, one line per enabled variant. errorOf(k): its {dof: values per frame}.
   flexAxis {flexion, marks}: draw against the flexion of each frame, with dashed lines at marks, instead of against time. */
function drawErrorCharts(errorOf, height, flexAxis = null) {
  const el = $('#errors'), W = el.clientWidth, cols = W > 900 ? 3 : W > 560 ? 2 : 1, n = nFrames();
  const pw = W / cols, m = {l: 46, r: 12, t: 24, b: 30}, ph = height;
  const svg = d3.select(el).html('').append('svg').attr('width', W).attr('height', Math.ceil(DOF.length / cols) * (ph + m.t + m.b));
  const keys = enabled();
  DOF.forEach((dof, i) => {
    const g = svg.append('g').attr('transform', `translate(${(i % cols) * pw + m.l},${Math.floor(i / cols) * (ph + m.t + m.b) + m.t})`);
    const w = pw - m.l - m.r, deg = UNIT(dof) === '°';
    const x = flexAxis ? d3.scaleLinear(d3.extent([...flexAxis.flexion, ...flexAxis.marks]), [0, w]).nice() : d3.scaleLinear([0, n - 1], [0, w]);
    const xf = flexAxis ? t => x(flexAxis.flexion[t]) : t => x(t);
    const ext = d3.extent([0, ...keys.flatMap(k => errorOf(k)[dof].filter(fin))]), pad = (ext[1] - ext[0]) * .08 || 1;
    const y = d3.scaleLinear([ext[0] - pad, ext[1] + pad], [ph, 0]).nice();
    if (!flexAxis) shadePhases(g, x, 0, ph);
    g.append('g').attr('class', 'axis gridl').call(d3.axisLeft(y).ticks(4).tickSize(-w).tickFormat(v => v + (deg ? '°' : ''))).select('.domain').remove();
    g.append('line').attr('x1', 0).attr('x2', w).attr('y1', y(0)).attr('y2', y(0)).attr('stroke', '#9b9b9b');
    if (flexAxis) {
      flexAxis.marks.forEach(f => g.append('line').attr('x1', x(f)).attr('x2', x(f)).attr('y1', 0).attr('y2', ph).attr('stroke', css('--ink2')).attr('stroke-dasharray', '2 3').attr('opacity', .7));
      g.append('g').attr('class', 'axis').attr('transform', `translate(0,${ph})`).call(d3.axisBottom(x).ticks(6).tickFormat(v => v + '°').tickSizeOuter(0));
    } else frameAxis(g, x, ph);
    g.append('text').attr('class', 'title').attr('x', 0).attr('y', -8).text(`${DOF_LABEL[dof]} error (${deg ? 'deg' : 'mm'})`);
    focusLast(keys).forEach(k => drawLine(g, k, errorOf(k)[dof], xf, y, k === S.focus ? 2.4 : 1.3));
    addCursor(g, xf, 0, ph);
    const html = t => phaseLine(t) + `<div style="margin-top:4px">${DOF_LABEL[dof]} error</div>` +
      variantRows(t, (k, t) => fmtS(errorOf(k)[dof][t]), deg ? '°' : ' mm');
    // against flexion a vertical line meets many frames: pick the focus variant's point nearest the pointer
    const pick = flexAxis ? (px, py) => { const e = errorOf(S.focus)[dof]; let best = -1, bd = Infinity;
      for (let t = 0; t < n; t++) { if (!fin(e[t])) continue; const d = (xf(t) - px) ** 2 + (y(e[t]) - py) ** 2; if (d < bd) { bd = d; best = t; } } return best; } : null;
    hoverLayer(g, x, w, ph, html, pick);
  });
}

/* ----------------------------------------------------------------- 3D ----------------------------------------------------------------- */
const G = {};
function ghostTibia(color) {   // a see-through copy of the tibia, placed by an estimate
  const m = new THREE.Mesh(G.bones.find(x => x.b.seg === 'TIBIA').g,
    new THREE.MeshStandardMaterial({color: css(color), transparent: true, opacity: 0.45, depthWrite: false, emissive: css(color), emissiveIntensity: 0.25}));
  m.matrixAutoUpdate = false; m.renderOrder = 1; G.scene.add(m); return m;
}
function init3D() {
  const box = $('#scene');
  const R = G.renderer = new THREE.WebGLRenderer({antialias: true, alpha: true});
  R.setPixelRatio(Math.min(devicePixelRatio, 2)); box.prepend(R.domElement);
  const S3 = G.scene = new THREE.Scene();
  const k0 = new THREE.Vector3(...D.knee0); G.k0 = k0;
  G.cam = new THREE.PerspectiveCamera(32, 1, 0.01, 20);
  G.ctl = new THREE.OrbitControls(G.cam, R.domElement); G.ctl.enableDamping = true;
  setView('lateral');
  S3.add(new THREE.HemisphereLight(0xffffff, 0x8a8f8c, 0.85));
  const sun = new THREE.DirectionalLight(0xffffff, 0.65); sun.position.set(k0.x - 0.8, k0.y + 1.5, k0.z + 1.0); S3.add(sun);
  // skin: its vertices change every frame (update3D of the page)
  const sg = new THREE.BufferGeometry(); sg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(D.skin.nv * 3), 3));
  sg.setIndex(new THREE.BufferAttribute(dec(D.skin.faces, Uint32Array), 1));
  G.skin = new THREE.Mesh(sg, new THREE.MeshStandardMaterial({color: 0xd9a688, transparent: true, opacity: 0.22, depthWrite: false, roughness: 0.85, side: THREE.DoubleSide}));
  G.skin.renderOrder = 2; G.skin.frustumCulled = false; S3.add(G.skin);
  // bones (true) and the estimated tibia (ghost)
  const boneM = new THREE.MeshStandardMaterial({color: 0xefe6d2, roughness: 0.6});
  G.bones = D.bones.map(b => { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(dec(b.pos, Float32Array), 3));
    g.setIndex(new THREE.BufferAttribute(dec(b.faces, Uint32Array), 1)); g.computeVertexNormals();
    const m = new THREE.Mesh(g, boneM); m.matrixAutoUpdate = false; S3.add(m); return {b, m, g}; });
  G.ghost = ghostTibia('--ghost');
  G.axes = ['F', 'T', 'E'].map(() => { const a = new THREE.AxesHelper(0.09); a.matrixAutoUpdate = false; S3.add(a); return a; });
  add3D();
  // two lines per tattoo: to where the true bone would carry it, and to where the fit puts it
  G.lines = ['--motion', '--resid'].map(v => { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(K * 6), 3));
    const l = new THREE.LineSegments(g, new THREE.LineBasicMaterial({color: css(v), transparent: true, opacity: .95, depthTest: false})); l.renderOrder = 4; l.frustumCulled = false; S3.add(l); return l; });
  G.ends = ['--motion', '--resid'].map(v => { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(K * 3), 3));
    const p = new THREE.Points(g, new THREE.PointsMaterial({color: css(v), size: 5, sizeAttenuation: false, depthTest: false})); p.renderOrder = 4; p.frustumCulled = false; S3.add(p); return p; });
  new ResizeObserver(resize3D).observe(box); resize3D();
  box.querySelectorAll('[data-view]').forEach(b => b.onclick = () => setView(b.dataset.view));
  $('#load').remove();
  (function loop() { requestAnimationFrame(loop); G.ctl.update(); R.render(S3, G.cam); })();
}
function setView(v) {
  const k0 = G.k0, side = D.side === 'right' ? -1 : 1;   // SKEL world: x = subject left, z = forward, y = up
  const off = {front: [0.1 * side, 0.25, 1.6], lateral: [1.55 * side, 0.25, 0.45], medial: [-1.55 * side, 0.25, 0.45]}[v];
  G.cam.position.set(k0.x + off[0], k0.y + off[1], k0.z + off[2]);
  G.ctl.target.copy(k0).add(new THREE.Vector3(0, 0.05, 0.1)); G.cam.lookAt(G.ctl.target);
}
function resize3D() { const b = $('#scene'); G.renderer.setSize(b.clientWidth, b.clientHeight, false); G.cam.aspect = b.clientWidth / b.clientHeight; G.cam.updateProjectionMatrix(); }
function showSkin(vertices) {   // the skin vertices of this frame, 3 per vertex
  const pa = G.skin.geometry.attributes.position; pa.array.set(vertices); pa.needsUpdate = true;
  G.skin.geometry.computeVertexNormals(); G.skin.visible = $('#tSkin').checked;
}
/* Tattoos and their lines at frame t. Q: seen positions, frames x K x 3, NaN when not seen; targets(j, o, q): the end points of
   the two lines of tattoo j at offset o; the lines are drawn S.mag times their true length. */
function showTattoos(t, Q, targets) {
  const pos = [...G.lines, ...G.ends].map(x => x.geometry.attributes.position.array);
  for (let j = 0; j < K; j++) {
    const o = (t * K + j) * 3, q = [Q[o], Q[o + 1], Q[o + 2]], seen = q.every(Number.isFinite);
    G.tat[j].visible = seen; if (seen) G.tat[j].position.set(...q);
    const from = seen ? q : [G.k0.x, G.k0.y, G.k0.z], to = seen ? targets(j, o, q) : [from, from];
    to.forEach((p, s) => { const end = from.map((v, i) => v + S.mag * (p[i] - v)); pos[s].set([...from, ...end], j * 6); pos[s + 2].set(end, j * 3); });
  }
  [...G.lines, ...G.ends].forEach((x, i) => { x.geometry.attributes.position.needsUpdate = true; x.visible = $(['#tMotion', '#tResid'][i % 2]).checked; });
}

/* -------------------------------------------------------------- page start ------------------------------------------------------------ */
function startPage(about, madeBy) {
  $('#label').textContent = D.label;
  $('#footer').innerHTML = [about, ...D.notes, madeBy].map(s => `<p>${s}</p>`).join('');
  let resizeTimer = null;
  addEventListener('resize', () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(dataChanged, 160); });
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { legend3D(); dataChanged(); });
  document.addEventListener('keydown', e => {
    if (e.target.tagName === 'SELECT') return;   // the arrows change its choice
    if (e.key === 'ArrowRight') { setFrame(clampFrame(S.t + 1)); e.preventDefault(); }
    if (e.key === 'ArrowLeft') { setFrame(clampFrame(S.t - 1)); e.preventDefault(); }
  });
  buildControls();
  try { init3D(); legend3D(); } catch (err) { $('#load').textContent = '3D view unavailable: ' + err.message; }
  buildTours();
  dataChanged();
}
