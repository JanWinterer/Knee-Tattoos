/* One line chart as SVG with a crosshair and tooltip, a table view and a CSV download. Needs base.js. */
'use strict';
const SVG = 'http://www.w3.org/2000/svg';
const el = (tag, attrs = {}, text) => { const e = document.createElement(tag); for (const k in attrs) k === 'class' ? e.className = attrs[k] : e.setAttribute(k, attrs[k]); if (text !== undefined) e.textContent = text; return e; };
const svgEl = (tag, attrs, text) => { const e = document.createElementNS(SVG, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (text !== undefined) e.textContent = text; return e; };

const minus = text => text.replace('-', '−').replace(/^−(0\.?0*)$/, '$1');   // a true minus sign, and no minus zero

function niceTicks(lo, hi, count = 4) {
  const span = hi - lo || 1, raw = span / count, base = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = base * [1, 2, 5, 10].find(m => raw <= base * m * 1.0001);
  const ticks = []; for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-6; v += step) ticks.push(+v.toPrecision(10));
  return {ticks, step};
}
function extent(list, lo = Infinity, hi = -Infinity) { for (const v of list) if (fin(v)) { if (v < lo) lo = v; if (v > hi) hi = v; } return [lo, hi]; }

/* spec: x (numbers, ascending), xTicks [[x, text]] or none for numbers, xName, unit, digits,
     series [{name, color, y, points, onlyPoints, dash, width, opacity}], areas [{name, color, lo, hi}], refs [{name, y}],
     yRange [lo, hi] (default: data with 0), spans [[i, j]] (index ranges marked on the axis), title(i) of the tooltip, note(i) extra line,
     pick(i) on click. Returns {cursor(i)}. */
function plot(box, spec) {
  box.replaceChildren(); box.classList.add('plot');
  const svg = svgEl('svg', {role: 'img', tabindex: 0, 'aria-label': spec.label || ''}), tip = el('div', {class: 'tip', role: 'status'});
  box.append(svg, tip);
  const n = spec.x.length, digits = spec.digits ?? 2, unit = spec.unit || '';
  let X, W, H, at = null, cross, now, hover = null;
  const m = {l: 46, r: 12, t: 10, b: 30};

  function range() {
    if (spec.yRange) return spec.yRange;
    let [lo, hi] = [0, 0];
    for (const s of spec.series) [lo, hi] = extent(s.y, lo, hi);
    for (const a of spec.areas || []) { [lo, hi] = extent(a.lo, lo, hi); [lo, hi] = extent(a.hi, lo, hi); }
    for (const r of spec.refs || []) [lo, hi] = extent([r.y], lo, hi);
    const pad = (hi - lo || 1) * 0.06; return [lo < 0 ? lo - pad : 0, hi + pad];
  }
  const path = (xs, ys, Y) => { let d = '', pen = false; ys.forEach((v, i) => { if (!fin(v)) { pen = false; return; } d += `${pen ? 'L' : 'M'}${X(xs[i]).toFixed(1)} ${Y(v).toFixed(1)}`; pen = true; }); return d; };

  function draw() {
    W = box.clientWidth; H = box.clientHeight; if (!W || !H) return;
    const [lo, hi] = range(), [x0, x1] = [spec.x[0], spec.x[n - 1]], pad = spec.xTicks ? 14 : 0;
    X = v => m.l + pad + (W - m.l - m.r - 2 * pad) * (x1 > x0 ? (v - x0) / (x1 - x0) : 0.5);
    const Y = v => m.t + (H - m.t - m.b) * (1 - (v - lo) / (hi - lo || 1));
    svg.replaceChildren(); svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    const {ticks, step} = niceTicks(lo, hi, H < 150 ? 3 : 4), dec_ = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
    for (const t of ticks) {
      svg.append(svgEl('line', {x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), class: Math.abs(t) < 1e-9 ? 'zero' : 'grid'}));
      svg.append(svgEl('text', {x: m.l - 6, y: Y(t) + 4, 'text-anchor': 'end'}, minus(t.toFixed(Math.min(dec_, 3)))));
    }
    const xt = spec.xTicks || niceTicks(x0, x1, W < 340 ? 3 : 6).ticks.map(t => [t, String(t)]);
    let edge = -Infinity;
    for (const [v, text] of xt) { const x = X(v), half = text.length * 3.4; if (x - half < edge) continue; svg.append(svgEl('text', {x, y: H - 15, 'text-anchor': 'middle'}, text)); edge = x + half + 4; }
    if (spec.xName) svg.append(svgEl('text', {x: (m.l + W - m.r) / 2, y: H - 2, 'text-anchor': 'middle', class: 'axis'}, spec.xName));
    for (const [i, j] of spec.spans || []) svg.append(svgEl('line', {x1: X(spec.x[i]) - 1, x2: X(spec.x[j]) + 1, y1: H - m.b + 2, y2: H - m.b + 2, class: 'span'}));
    for (const a of spec.areas || []) {
      const ok = a.lo.map((v, i) => fin(v) && fin(a.hi[i])); let run = [];
      const flush = () => { if (run.length > 1) svg.append(svgEl('path', {d: 'M' + run.map(i => `${X(spec.x[i]).toFixed(1)} ${Y(a.hi[i]).toFixed(1)}`).join('L') + 'L' + run.slice().reverse().map(i => `${X(spec.x[i]).toFixed(1)} ${Y(a.lo[i]).toFixed(1)}`).join('L') + 'Z', fill: `var(${a.color})`, class: 'area'})); run = []; };
      ok.forEach((good, i) => good ? run.push(i) : flush()); flush();
    }
    for (const r of spec.refs || []) {
      svg.append(svgEl('line', {x1: m.l, x2: W - m.r, y1: Y(r.y), y2: Y(r.y), class: 'ref'}));
      const under = Y(lo) - Y(r.y) > 16 && spec.series.some(s => { const gap = Y(r.y) - Y(s.y[n - 1]); return gap >= 0 && gap < 18; });   // a line right above: the label goes below
      svg.append(svgEl('text', {x: W - m.r, y: Y(r.y) + (under ? 13 : -5), 'text-anchor': 'end', class: 'halo'}, `${r.name} ${r.y.toFixed(digits)}`));
    }
    spec.series.forEach((s, j) => {
      const aside = s.onlyPoints ? 7 * (j - (spec.series.length - 1) / 2) : 0;   // points of several series side by side
      const style = {stroke: `var(${s.color})`, 'stroke-width': s.width || 2, 'stroke-dasharray': s.dash || 'none', class: 'line', opacity: s.opacity ?? 1};
      if (!s.onlyPoints) svg.append(svgEl('path', {d: path(spec.x, s.y, Y), ...style}));
      if (s.points) s.y.forEach((v, i) => { if (fin(v)) svg.append(svgEl('circle', {cx: X(spec.x[i]) + aside, cy: Y(v), r: s.points, fill: `var(${s.color})`, class: 'dot'})); });
    });
    cross = svgEl('line', {y1: m.t, y2: H - m.b, class: 'cross', visibility: 'hidden'}); now = svgEl('line', {y1: m.t, y2: H - m.b, class: 'now', visibility: 'hidden'});
    svg.append(now, cross); if (at !== null) cursor(at);
  }
  function cursor(i) { at = i; if (!now) return; const x = X(spec.x[i]); now.setAttribute('x1', x); now.setAttribute('x2', x); now.setAttribute('visibility', 'visible'); }
  const nearest = e => { const x = e.clientX - svg.getBoundingClientRect().left; let best = 0; for (let i = 1; i < n; i++) if (Math.abs(X(spec.x[i]) - x) < Math.abs(X(spec.x[best]) - x)) best = i; return best; };
  function show(i) {
    hover = i; const x = X(spec.x[i]); cross.setAttribute('x1', x); cross.setAttribute('x2', x); cross.setAttribute('visibility', 'visible');
    tip.replaceChildren(el('div', {class: 'tip-title'}, spec.title ? spec.title(i) : `${spec.xName || ''} ${spec.x[i]}`));
    const line = (color, value, name) => { const r = el('div', {class: 'tip-row'}), key = el('i'); key.style.background = color ? `var(${color})` : 'transparent'; r.append(key, el('b', {}, value), el('span', {}, name)); tip.append(r); };
    for (const s of spec.series) line(s.color, fin(s.y[i]) ? minus(s.y[i].toFixed(digits)) + unit : 'none', s.name);
    for (const a of spec.areas || []) if (fin(a.hi[i])) line(a.color, `${minus(a.lo[i].toFixed(digits))} to ${minus(a.hi[i].toFixed(digits))}${unit}`, a.name);
    for (const r of spec.refs || []) line('', r.y.toFixed(digits) + unit, r.name);
    if (spec.note && spec.note(i)) tip.append(el('div', {class: 'tip-title'}, spec.note(i)));
    tip.style.display = 'block'; const w = tip.offsetWidth; tip.style.left = `${Math.max(0, x + 12 + w > W ? x - 12 - w : x + 12)}px`; tip.style.top = `${m.t}px`;
  }
  const hide = () => { hover = null; tip.style.display = 'none'; if (cross) cross.setAttribute('visibility', 'hidden'); };
  svg.addEventListener('pointermove', e => show(nearest(e))); svg.addEventListener('pointerleave', hide); svg.addEventListener('blur', hide);
  svg.addEventListener('click', e => { if (spec.pick) spec.pick(nearest(e)); });
  svg.addEventListener('keydown', e => {
    const move = {ArrowLeft: -1, ArrowRight: 1}[e.key];
    if (move) { show(Math.max(0, Math.min(n - 1, (hover ?? (at ?? 0) - move) + move))); e.preventDefault(); e.stopPropagation(); }
    else if (e.key === 'Enter' && spec.pick && hover !== null) spec.pick(hover);
  });
  if (spec.pick) svg.style.cursor = 'pointer';
  draw(); observer.observe(box); box.redraw = draw;
  return {cursor, draw};
}
const observer = new ResizeObserver(list => { for (const e of list) if (e.target.redraw) e.target.redraw(); });

/* tables and CSV; table: {columns, rows} */
function tableView({columns, rows}) {
  const t = el('table', {class: 'data'}), head = el('tr'), body = el('tbody');
  columns.forEach(c => head.append(el('th', {}, c.replaceAll('_', ' '))));
  for (const r of rows) { const tr = el('tr'); r.forEach(v => tr.append(el('td', typeof v === 'number' ? {class: 'num'} : {}, v === null || Number.isNaN(v) ? '–' : typeof v === 'number' ? String(+v.toPrecision(5)) : String(v)))); body.append(tr); }
  const thead = el('thead'); thead.append(head); t.append(thead, body); const wrap = el('div', {class: 'scroll', tabindex: 0}); wrap.append(t); return wrap;
}
function csvText({columns, rows}) {
  const cell = v => v === null || Number.isNaN(v) ? '' : /[",\n]/.test(String(v)) ? `"${String(v).replaceAll('"', '""')}"` : String(v);
  return [columns, ...rows].map(r => r.map(cell).join(',')).join('\n') + '\n';
}
function download(name, text, type = 'text/csv') { const a = el('a', {download: name}); a.href = URL.createObjectURL(new Blob([text], {type})); a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000); }
