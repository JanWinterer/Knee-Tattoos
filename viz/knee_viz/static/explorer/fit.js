/* Fits the tattoos that are switched on, in the page: Kabsch per bone, the lines through the calibration holds, and the
   prior updated by the holds. The same steps as in Python, and the names of its files: core/segment_fit.py,
   core/correction/{piecewise,hip,basis,posterior,residual,band,noise,se3}.py, dof_sd of core/correction/calibration.py. The
   prior was trained in Python with every tattoo on (viewers/placements.py); nothing is trained here. Needs unpack.js.

   An angle x is the knee flexion, or [knee, hip] for a correction that knows the hip; a band is a list of [low, high], or
   {knee, hip} of two such lists.

   Everything is written in the true frame of each bone: a tattoo p is where it sits on the true bone, so a fit E is the
   estimated bone seen from the true one (identity: no error), the target of the correction is log(inv(E)), and the
   estimated knee is inv(E_femur) * true knee * E_tibia.
   A transform is 12 numbers, the top three rows of the 4x4 matrix. Metres and radians; DOF values in deg and mm. */
'use strict';
const TattooFit = (() => {
const DEG = Math.PI / 180, BONES = ['FEMUR', 'TIBIA'];

/* rigid transforms */
const at_ = (T, x, y, z) => [T[0] * x + T[1] * y + T[2] * z + T[3], T[4] * x + T[5] * y + T[6] * z + T[7], T[8] * x + T[9] * y + T[10] * z + T[11]];
function mul(A, B) {
  const C = new Array(12);
  for (let i = 0; i < 12; i += 4) for (let j = 0; j < 4; j++) C[i + j] = A[i] * B[j] + A[i + 1] * B[4 + j] + A[i + 2] * B[8 + j] + (j === 3 ? A[i + 3] : 0);
  return C;
}
function inv(T) {
  const [x, y, z] = [T[3], T[7], T[11]];
  return [T[0], T[4], T[8], -(T[0] * x + T[4] * y + T[8] * z), T[1], T[5], T[9], -(T[1] * x + T[5] * y + T[9] * z), T[2], T[6], T[10], -(T[2] * x + T[6] * y + T[10] * z)];
}
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
function exp(xi) {   // twist (rotation vector, translation part) -> transform
  const w = xi.slice(0, 3), r = xi.slice(3), th2 = w[0] ** 2 + w[1] ** 2 + w[2] ** 2, th = Math.sqrt(th2), small = th < 1e-4;
  const a = small ? 1 - th2 / 6 : Math.sin(th) / th, b = small ? 0.5 - th2 / 24 : 2 * Math.sin(th / 2) ** 2 / th2, c = small ? 1 / 6 - th2 / 120 : (th - Math.sin(th)) / (th2 * th);
  const wr = cross(w, r), wwr = cross(w, wr), t = r.map((v, i) => v + b * wr[i] + c * wwr[i]), [x, y, z] = w;
  return [1 - b * (y * y + z * z), b * x * y - a * z, b * x * z + a * y, t[0], b * x * y + a * z, 1 - b * (x * x + z * z), b * y * z - a * x, t[1], b * x * z - a * y, b * y * z + a * x, 1 - b * (x * x + y * y), t[2]];
}
function log(T) {
  const v = [(T[9] - T[6]) / 2, (T[2] - T[8]) / 2, (T[4] - T[1]) / 2], s = Math.hypot(...v), th = Math.atan2(s, (T[0] + T[5] + T[10] - 1) / 2), k = th < 1e-6 ? 1 : th / s, w = v.map(x => x * k), t = [T[3], T[7], T[11]];
  const d = th < 1e-4 ? 1 / 12 + th * th / 720 : (1 - th / 2 / Math.tan(th / 2)) / (th * th), wt = cross(w, t), wwt = cross(w, wt);
  return [...w, ...t.map((x, i) => x - wt[i] / 2 + d * wwt[i])];
}

/* knee pose <-> the six DOF values, core/knee_angles.py; s: +1 for a right knee, -1 for a left one */
function kneeValues(T, s) {
  const [ex, ey, ez] = [T[2], T[6], T[10]], n = Math.hypot(ey, ez), q2 = (T[7] * ez - T[11] * ey) / n, q3 = (T[7] * ey + T[11] * ez) / (n * n);
  return [Math.atan2(T[6], T[10]) / DEG, s * Math.asin(Math.max(-1, Math.min(1, T[2]))) / DEG, s * Math.atan2(-T[1], T[0]) / DEG, s * (T[3] - q3 * ex) * 1000, q2 * 1000, -q3 * 1000];
}
function kneePose([flexion, varus, ie, ml, ap, pd], s) {
  const [a, b, c] = [-flexion, s * varus, s * ie].map(x => x * DEG), [ca, sa, cb, sb, cc, sc] = [Math.cos(a), Math.sin(a), Math.cos(b), Math.sin(b), Math.cos(c), Math.sin(c)];
  const [ey, ez] = [-sa * cb, ca * cb], n = Math.hypot(ey, ez), [q1, q2, q3] = [s * ml / 1000, ap / 1000, -pd / 1000];
  return [cb * cc, -cb * sc, sb, q1 + q3 * sb, ca * sc + sa * sb * cc, ca * cc - sa * sb * sc, ey, q2 * ez / n + q3 * ey, sa * sc - ca * sb * cc, sa * cc + ca * sb * sc, ez, -q2 * ey / n + q3 * ez];
}

/* hip flexion at frame p, hip_flexion of core/correction/hip.py: the thigh's own direction in the axes of the reference
   femur; thigh: the true femur's rotation since the reference hold, E: the estimated femur seen from the true one */
function hipFlexion(thigh, p, E = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]) {
  const [y, z] = [1, 2].map(i => [0, 1, 2].reduce((sum, j) => sum + thigh.data[(3 * i + j) * thigh.P + p] * E[4 * j + 2], 0));
  return Math.atan2(-y, z) / DEG;
}

/* eigenvalues and eigenvectors (columns of V) of a small symmetric matrix, by Jacobi rotations */
function eigen(A) {
  const n = A.length, V = A.map((_, i) => A.map((_, j) => +(i === j))); A = A.map(r => r.slice());
  for (let sweep = 0; sweep < 30; sweep++) {
    let off = 0, all = 0; for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { all += A[i][j] ** 2; if (i !== j) off += A[i][j] ** 2; }
    if (off <= 1e-30 * all) break;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      if (A[p][q] === 0) continue;
      const h = (A[q][q] - A[p][p]) / (2 * A[p][q]), t = (h < 0 ? -1 : 1) / (Math.abs(h) + Math.sqrt(h * h + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < n; k++) { const x = A[k][p], y = A[k][q]; A[k][p] = c * x - s * y; A[k][q] = s * x + c * y; }
      for (let k = 0; k < n; k++) { const x = A[p][k], y = A[q][k]; A[p][k] = c * x - s * y; A[q][k] = s * x + c * y; }
      for (let k = 0; k < n; k++) { const x = V[k][p], y = V[k][q]; V[k][p] = c * x - s * y; V[k][q] = s * x + c * y; }
    }
  }
  return {values: A.map((r, i) => r[i]), V};
}
const mean3 = X => [0, 1, 2].map(c => X.reduce((sum, x) => sum + x[c], 0) / X.length);
/* the rigid transform that carries the points P onto Q in the least-squares sense (as core kabsch; here by quaternions) */
function rigidFit(P, Q) {
  const p = mean3(P), q = mean3(Q), S = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  P.forEach((x, n) => { for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) S[i][j] += (x[i] - p[i]) * (Q[n][j] - q[j]); });
  const [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = S;
  const {values, V} = eigen([[xx + yy + zz, yz - zy, zx - xz, xy - yx], [yz - zy, xx - yy - zz, xy + yx, zx + xz], [zx - xz, xy + yx, yy - xx - zz, yz + zy], [xy - yx, zx + xz, yz + zy, zz - xx - yy]]);
  const best = values.indexOf(Math.max(...values)), [w, x, y, z] = V.map(r => r[best]);
  const R = [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)];
  const t = [0, 1, 2].map(i => q[i] - R[3 * i] * p[0] - R[3 * i + 1] * p[1] - R[3 * i + 2] * p[2]);
  return [R[0], R[1], R[2], t[0], R[3], R[4], R[5], t[1], R[6], R[7], R[8], t[2]];
}
function middleSpread(P) {   // rms spread along the second principal direction: near 0 when the points lie on a line
  const c = mean3(P), S = [0, 1, 2].map(i => [0, 1, 2].map(j => P.reduce((sum, x) => sum + (x[i] - c[i]) * (x[j] - c[j]), 0) / P.length));
  return Math.sqrt(Math.max(0, eigen(S).values.sort((a, b) => b - a)[1]));
}

/* bands */
const inBand = (band, x) => Array.isArray(x) ? inBand(band.knee, x[0]) && inBand(band.hip, x[1]) : band.some(([lo, hi]) => x >= lo && x <= hi);
const rangeOf = list => [[Math.min(...list), Math.max(...list)]];
const bandOf = xs => Array.isArray(xs[0]) ? {knee: rangeOf(xs.map(x => x[0])), hip: rangeOf(xs.map(x => x[1]))} : rangeOf(xs);
const union = (a, b) => b.knee ? {knee: union(a.knee, b.knee), hip: union(a.hip, b.hip)} : joined([...a, ...b].map(i => i.slice()));
const joined = band => band.sort((a, b) => a[0] - b[0]).reduce((out, [lo, hi]) => { const last = out[out.length - 1]; if (last && lo <= last[1]) last[1] = Math.max(last[1], hi); else out.push([lo, hi]); return out; }, []);
const nearest = (band, x) => Array.isArray(x) ? [nearest(band.knee, x[0]), nearest(band.hip, x[1])] : band.map(([lo, hi]) => Math.min(Math.max(x, lo), hi)).reduce((a, b) => Math.abs(b - x) < Math.abs(a - x) ? b : a);

/* the clamped B-spline basis at a flexion, core/correction/basis.py; at [knee, hip]: the same times 1 and times the hip */
function basisAt(x) {
  if (Array.isArray(x)) { const phi = basisAt(x[0]); return [...phi, ...phi.map(v => v * x[1] / DATA.fit.hip_full_deg)]; }
  const {knots_deg: knots, degree} = DATA.fit, last = knots[knots.length - 1], u = [...Array(degree).fill(knots[0]), ...knots, ...Array(degree).fill(last)];
  x = Math.min(Math.max(x, knots[0]), last);
  let N = u.slice(1).map((_, i) => +(x >= u[i] && (x < u[i + 1] || (x === last && u[i] < last && u[i + 1] === last))));
  for (let d = 1; d <= degree; d++) N = N.slice(1).map((_, i) => (u[i + d] > u[i] ? (x - u[i]) / (u[i + d] - u[i]) * N[i] : 0) + (u[i + d + 1] > u[i + 1] ? (u[i + d + 1] - x) / (u[i + d + 1] - u[i + 1]) * N[i + 1] : 0));
  return N;
}

/* X of S X = B for a symmetric positive definite S (rows as arrays), by Cholesky */
function solve(S, B) {
  const n = S.length, L = S.map(() => new Float64Array(n)), X = B.map(r => Float64Array.from(r));
  for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) { let v = S[i][j]; for (let k = 0; k < j; k++) v -= L[i][k] * L[j][k]; L[i][j] = i === j ? Math.sqrt(v) : v / L[j][j]; }
  for (let c = 0; c < B[0].length; c++) {
    for (let i = 0; i < n; i++) { let v = X[i][c]; for (let k = 0; k < i; k++) v -= L[i][k] * X[k][c]; X[i][c] = v / L[i][i]; }
    for (let i = n - 1; i >= 0; i--) { let v = X[i][c]; for (let k = i + 1; k < n; k++) v -= L[k][i] * X[k][c]; X[i][c] = v / L[i][i]; }
  }
  return X;
}

/* holds only: the twist per bone at an angle, through holds {x, y: twist per bone}, the edge value outside them */
function throughLine(holds) {   // core/correction/piecewise.py
  const line = holds.slice().sort((a, b) => a.x - b.x), last = line.length - 1;
  return x => {
    let i = line.findIndex(h => h.x >= x); if (i < 0) i = last;
    const a = line[Math.max(i - 1, 0)], b = line[i], f = i === 0 || x >= b.x ? 1 : (x - a.x) / (b.x - a.x);
    return [0, 1].map(s => b.y[s].map((v, d) => f === 1 ? v : a.y[s][d] + f * (v - a.y[s][d])));
  };
}
function throughSurface(holds, band) {   // HoldSurface of core/correction/hip.py: one term per hold
  const terms = ([knee, hip]) => { const [k, h] = [knee / DATA.fit.hip_full_deg, hip / DATA.fit.hip_full_deg]; return [1, k, h, k * h, 1 - Math.abs(2 * k - 1)].slice(0, holds.length); };
  const A = holds.map(h => terms(h.x)), index = holds.map((_, i) => i), AtA = index.map(i => index.map(j => A.reduce((sum, a) => sum + a[i] * a[j], 0)));
  const weights = [0, 1].map(s => solve(AtA, index.map(i => [0, 1, 2, 3, 4, 5].map(d => A.reduce((sum, a, h) => sum + a[i] * holds[h].y[s][d], 0)))));
  return x => { const at = terms(nearest(band, x)); return weights.map(w => [0, 1, 2, 3, 4, 5].map(d => at.reduce((sum, v, i) => sum + v * w[i][d], 0))); };
}

const priorNumbers = {};   // placement id -> its numbers, decoded once
/* mean, cov and noise of one bone in the prior of a fold and K (viewers/placements.py, priors_payload) */
function priorOf(placement, fold, k, hip) {
  const {folds, data} = placement.priors, entry = folds[fold][hip ? `hip_${k}` : k], all = priorNumbers[placement.id] ??= dec(data, Float32Array), n = 6 * basisAt(hip ? [0, 0] : 0).length, half = n * (n + 1) / 2;
  const square = lower => { const out = new Float32Array(n * n); for (let i = 0, at = 0; i < n; i++) for (let j = 0; j <= i; j++, at++) out[i * n + j] = out[j * n + i] = lower[at]; return out; };
  const bone = s => { const at = entry.start + s * (n + half + 36); return {mean: all.subarray(at, at + n), cov: square(all.subarray(at + n, at + n + half)), noise: all.subarray(at + n + half, at + n + half + 36)}; };
  return {band: entry.band, noise: entry.noise_var, bones: entry.band && [bone(0), bone(1)]};
}
/* The residual prior after holds at the angles x, where the residual is 0 by construction (posterior.fine_tune). The
   design row of component i at hold h is the basis at x[h] in block i. */
function posterior({mean, cov, noise}, x) {
  const phi = x.map(basisAt), p = phi[0].length, n = 6 * p, rows = x.flatMap((_, h) => [0, 1, 2, 3, 4, 5].map(i => [h, i]));
  const PC = rows.map(([h, i]) => Float64Array.from({length: n}, (_, c) => phi[h].reduce((sum, f, a) => sum + f * cov[(i * p + a) * n + c], 0)));
  const S = rows.map(([h, i], r) => rows.map(([g, j]) => phi[g].reduce((sum, f, b) => sum + f * PC[r][j * p + b], 0) + (h === g ? noise[6 * i + j] : 0)));
  const X = solve(S, PC), at = rows.map(([h, i]) => phi[h].reduce((sum, f, a) => sum + f * mean[i * p + a], 0)), m = Float64Array.from(mean), C = Float64Array.from(cov);
  for (let c = 0; c < n; c++) { rows.forEach((_, r) => { m[c] -= X[r][c] * at[r]; }); for (let d = 0; d < n; d++) rows.forEach((_, r) => { C[c * n + d] -= X[r][c] * PC[r][d]; }); }
  return {mean: m, cov: C};
}

/* The tattoos of one body in one placement, those of on (one boolean per tattoo) taking part. get: arrays of the body
   (openBody), meta: its record, placement: an entry of DATA.placements. */
return class {
  static hipFlexion = hipFlexion;
  constructor(get, meta, placement, on) {
    this.get = get; this.meta = meta; this.placement = placement; this.on = on; this.mine = meta.tattoos[placement.id];
    this.sign = meta.side === 'left' ? -1 : 1; this.P0 = this.mine.P0_mm.map(p => p.map(v => v === null ? NaN : v / 1000)); this.spreads = new Map(); this.done = {}; this.totals = {};
    const shards = new Set([...meta.hold_frames, ...(meta.hip_hold_frames || [])].map(([shard]) => shard));
    this.corrections = this.calibrate(Object.fromEntries([...shards].map(shard => [shard, this.kabsch(shard)])));
  }
  /* the fit of one bone at frame p of a motion: {E or null, rms (mm), status}; moved: how far each tattoo is from P0 */
  bone(seg, moved, p) {
    const ids = this.mine.segments.flatMap((s, n) => s === seg && this.on[n] && Number.isFinite(this.P0[n][0]) && Number.isFinite(moved.data[3 * n * moved.P + p]) ? [n] : []);
    if (ids.length < DATA.fit.min_markers) return {E: null, rms: NaN, status: 'TOO_FEW'};
    const P = ids.map(n => this.P0[n]), Q = ids.map(n => [0, 1, 2].map(c => this.P0[n][c] + moved.data[(3 * n + c) * moved.P + p])), key = ids.join();
    if (!this.spreads.has(key)) this.spreads.set(key, middleSpread(P));
    if (this.spreads.get(key) < DATA.fit.min_spread_m) return {E: null, rms: NaN, status: 'COLLINEAR'};
    const E = rigidFit(P, Q), sq = P.reduce((sum, x, i) => { const y = at_(E, ...x); return sum + (y[0] - Q[i][0]) ** 2 + (y[1] - Q[i][1]) ** 2 + (y[2] - Q[i][2]) ** 2; }, 0);
    return {E, rms: 1000 * Math.sqrt(sq / ids.length), status: 'OK'};
  }
  /* every frame of a motion or holds shard without correction. A frame needs both bones. */
  kabsch(motion) {
    const moved = this.get(`tattoos/${this.placement.id}/${motion}`), truth = this.get(`${motion}/truth`), thigh = this.meta.hip_holds && this.get(`thigh/${motion}`);
    return Array.from({length: truth.P}, (_, p) => {
      const fits = BONES.map(seg => this.bone(seg, moved, p)), T = kneePose([0, 1, 2, 3, 4, 5].map(i => truth.data[i * truth.P + p]), this.sign), bad = fits.find(f => f.status !== 'OK');
      const E = bad ? null : fits.map(f => f.E), knee = E && mul(mul(inv(E[0]), T), E[1]);
      return {T, E, knee, flexion: E ? kneeValues(knee, this.sign)[0] : NaN, hip: E && thigh ? hipFlexion(thigh, p, E[0]) : NaN, rms: fits.map(f => f.rms), status: bad ? bad.status : 'OK'};
    });
  }
  /* per run of the body: the correction from its holds, null for Kabsch, undefined when one of its holds has no usable frame;
     frames: holds shard -> its frames */
  calibrate(frames) {
    const observed = hip => ([shard, rows]) => {
      const used = rows.map(r => frames[shard][r]).filter(f => f.E); if (!used.length) return null;
      const mean = list => list.reduce((a, b) => a + b, 0) / list.length, logs = used.map(f => f.E.map(E => log(inv(E)))), knee = mean(used.map(f => f.flexion));
      return {x: hip ? [knee, mean(used.map(f => f.hip))] : knee, y: [0, 1].map(s => [0, 1, 2, 3, 4, 5].map(i => mean(logs.map(l => l[s][i]))))};
    };
    const holds = this.meta.hold_frames.map(observed(false)), varied = (this.meta.hip_hold_frames || []).map(observed(true));
    return this.meta.runs.map(([method, k]) => {
      if (method === 'kabsch') return null;
      const hip = METHOD[method].hip === true, mine = (hip ? varied : holds).slice(0, k + 1); if (mine.length < k + 1 || mine.includes(null)) return undefined;
      const prior = priorOf(this.placement, this.meta.fold, k, hip), x = mine.map(h => h.x), range = bandOf(x), with_ = !method.startsWith('holds') && prior.bones;
      return {hip, through: hip ? throughSurface(mine, range) : throughLine(mine), band: with_ ? union(range, prior.band) : range, noise: prior.noise[method], residual: with_ ? prior.bones.map(b => posterior(b, x)) : null};
    });
  }
  /* the twist of a correction at an angle, per bone; phi: the basis there (null: no residual) */
  twist(c, x, phi) {
    return c.through(x).map((y, s) => y.map((v, d) => v + (phi ? phi.reduce((sum, w, j) => sum + w * c.residual[s].mean[d * phi.length + j], 0) : 0)));
  }
  /* posterior variance (deg^2) of flexion and varus: the residual's covariance through the knee pose (dof_sd) */
  variance(c, knee, twist, phi) {
    const p = phi.length, n = 6 * p, h = DATA.fit.step, J = [new Float64Array(2 * n), new Float64Array(2 * n)];
    for (let s = 0; s < 2; s++) for (let d = 0; d < 6; d++) {
      const [up, down] = [h, -h].map(e => { const t = twist.map(v => v.slice()); t[s][d] += e; return kneeValues(mul(mul(inv(exp(t[0])), knee), exp(t[1])), this.sign); });
      for (const q of [0, 1]) for (let a = 0; a < p; a++) J[q][s * n + d * p + a] = (up[q] - down[q]) / (2 * h) * phi[a];
    }
    return J.map(j => { let sum = 0; for (let s = 0; s < 2; s++) { const C = c.residual[s].cov; for (let a = 0; a < n; a++) { const v = j[s * n + a]; if (v) for (let b = 0; b < n; b++) sum += v * j[s * n + b] * C[a * n + b]; } } return Math.max(sum, 0); });
  }
  /* the arrays of a motion as the saved ones (viewers/explorer.py): error, sd, flag, status, rms, R, t */
  motion(name) {
    if (this.done[name]) return this.done[name];
    const {meta, sign} = this, truth = this.get(`${name}/truth`), P = truth.P, N = meta.runs.length, frames = this.kabsch(name);
    const array = (...shape) => ({shape: [...shape, P], P, data: new Float32Array(shape.reduce((a, b) => a * b, P)).fill(NaN)});
    const out = {error: array(N, 9), sd: array(N, 2), flag: array(N), status: array(), rms: array(2), R: array(N, 2, 9), t: array(N, 2, 3)}, set = (a, r, p, v) => { a.data[r * P + p] = v; };
    out.flag.data.fill(0); const [R0, t0] = [this.get(`${name}/true_R`), this.get(`${name}/true_t`)], edges = DATA.fit.noise_edges_deg;
    frames.forEach((f, p) => {
      set(out.status, 0, p, meta.statuses.indexOf(f.status)); f.rms.forEach((v, s) => set(out.rms, s, p, v)); if (!f.E) return;
      const values = [0, 1, 2, 3, 4, 5].map(i => truth.data[i * P + p]), world = [0, 1].map(s => [0, 1, 2].flatMap(i => [...[0, 1, 2].map(j => R0.data[(9 * s + 3 * i + j) * P + p]), t0.data[(3 * s + i) * P + p]]));
      const band = Math.min(Math.max(edges.filter(e => e <= f.flexion).length - 1, 0), edges.length - 2);
      this.corrections.forEach((c, r) => {
        if (c === undefined) return;
        const x = c && c.hip ? [f.flexion, f.hip] : f.flexion, phi = c && c.residual ? basisAt(nearest(c.band, x)) : null, twist = c && this.twist(c, x, phi), E = c ? f.E.map((T, s) => mul(T, exp(twist[s]))) : f.E;
        kneeValues(mul(mul(inv(E[0]), f.T), E[1]), sign).forEach((v, i) => set(out.error, 9 * r + i, p, v - values[i]));
        [3, 7, 11].forEach((i, a) => set(out.error, 9 * r + 6 + a, p, 1000 * E[0][i]));
        E.forEach((T, s) => { const W = mul(world[s], T); for (let i = 0; i < 3; i++) { for (let j = 0; j < 3; j++) set(out.R, 9 * (2 * r + s) + 3 * i + j, p, W[4 * i + j]); set(out.t, 3 * (2 * r + s) + i, p, W[4 * i + 3]); } });
        if (!c) return;
        const own = phi ? this.variance(c, f.knee, twist, phi) : [0, 0];
        ['flexion_deg', 'varus_deg'].forEach((dof, i) => set(out.sd, 2 * r + i, p, Math.sqrt(own[i] + c.noise[dof][band])));
        set(out.flag, r, p, +!inBand(c.band, x));
      });
    });
    return this.done[name] = out;
  }
  /* over these motions of the body: RMSE per run of the six DOFs and the joint centre distance, and the share of frames without an estimate */
  summary(motions) {
    if (this.totals[motions]) return this.totals[motions];
    const sums = this.meta.runs.map(() => new Array(7).fill(0)), n = this.meta.runs.map(() => 0); let all = 0;
    for (const name of motions) {
      const {data, P} = this.motion(name).error; all += P;
      sums.forEach((sum, r) => { for (let p = 0; p < P; p++) { const e = i => data[(9 * r + i) * P + p]; if (!Number.isFinite(e(0))) continue; n[r]++; for (let i = 0; i < 6; i++) sum[i] += e(i) ** 2; sum[6] += e(6) ** 2 + e(7) ** 2 + e(8) ** 2; } });
    }
    return this.totals[motions] = {rmse: sums.map((sum, r) => sum.map(v => n[r] ? Math.sqrt(v / n[r]) : null)), missing: n.map(v => 1 - v / all)};
  }
};
})();
