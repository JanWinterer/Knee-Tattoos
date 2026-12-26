/* The procedure as a film: clips one after the other, each a function of its own time (0 to 1) that says what the 3D view and
   the panel show. Steps are the chapters. The same moment always looks the same, whether played, stepped to or dragged to. */
'use strict';
const ease = u => u <= 0 ? 0 : u >= 1 ? 1 : u * u * (3 - 2 * u);
const boneName = {FEMUR: 'femur', TIBIA: 'tibia'};
const APPROACH_M = 0.11, SECONDS = {leg: 3, touch: 1.5, move: 1.8, fit: 6, fitAgain: 2.6, compare: 4.5, correction: 5, trackMin: 8};
/* where the scan waits before it is laid onto the points: beside the leg and turned */
function waiting(T, side) { const at = new THREE.Vector3().setFromMatrixPosition(T), turn = new THREE.Matrix4().makeRotationAxis(new THREE.Vector3(0.3, 1, 0.2).normalize(), -0.55 * side), back = at.clone().negate(); return new THREE.Matrix4().makeTranslation(at.x + 0.13 * side, at.y + 0.02, at.z + 0.1).multiply(turn).multiply(new THREE.Matrix4().makeTranslation(back.x, back.y, back.z)).multiply(T); }
function between(A, B, u) { const [p, q, s, p1, q1, s1] = [new THREE.Vector3(), new THREE.Quaternion(), new THREE.Vector3(), new THREE.Vector3(), new THREE.Quaternion(), new THREE.Vector3()]; A.decompose(p, q, s); B.decompose(p1, q1, s1); return new THREE.Matrix4().compose(p.lerp(p1, u), q.slerp(q1, u), new THREE.Vector3(1, 1, 1)); }

function story(result) {
  const S = result.scene, holds = result.holds, touches = result.touches, clips = [], steps = [], side = result.side === 'left' ? 1 : -1;
  const none = new THREE.Vector3(), home = {az: 0.7 * side, up: 0.14, dist: 1.4, leg: 0.8, look: none}, vec = a => new THREE.Vector3(...a);
  const poses = f4(S.poses), kneeAt = p => new THREE.Vector3().setFromMatrixPosition(poseAt(poses, 1, p));
  let camera = home, time = 0;
  const mix = (a, b, u) => ({az: a.az + (b.az - a.az) * u, up: a.up + (b.up - a.up) * u, dist: a.dist + (b.dist - a.dist) * u, leg: a.leg + (b.leg - a.leg) * u, look: a.look.clone().lerp(b.look, u)});
  const step = (title, text) => steps.push({title, text, start: time});
  const clip = (seconds, to, make) => { const from = camera; camera = to; clips.push({step: steps.length - 1, start: time, seconds, at: u => ({camera: mix(from, to, ease(u / 0.5)), at: null, wand: null, axes: false, ghosts: {}, ...make(u)})}); time += seconds; };

  const seen = {FEMUR: S.segments.filter(s => s === 'FEMUR').length, TIBIA: S.segments.filter(s => s === 'TIBIA').length};
  step('Leg', 'The leg');
  clip(SECONDS.leg, home, () => ({p: S.holdFrames[0][0], hold: 0, touched: 0, title: 'The leg and its tattoos', panel: 'leg',
    text: `${seen.FEMUR} tattoos on the thigh, ${seen.TIBIA} on the shank. Later the system sees only these.`}));

  holds.forEach((hold, k) => {
    const p = S.holdFrames[k][0], name = k ? hold.name : 'Reference hold', close = {az: 0.55 * side, up: 0.15, dist: 0.95, leg: 0, look: new THREE.Vector3(0.03 * side, 0.01, 0)}, found = hold.measuredPose.map(mat4), beside = found.map(T => waiting(T, side));
    step(k ? `Hold ${k + 1}: ${hold.name.replace(/, .*/, m => m.length > 14 ? ' …' : m)}` : 'Reference hold', name);
    if (k) clip(SECONDS.move, home, u => ({p: S.holdFrames[k - 1][1] + ease(u) * (p - S.holdFrames[k - 1][1]), hold: k, touched: 0, title: `Hold ${k + 1}: ${name}`, panel: 'touch', text: 'The leg is moved to the next hold and kept still.'}));
    const each = Math.min(SECONDS.touch, Math.max(0.45, 14 / touches[k].length)) * (k ? 0.8 : 1), knee = kneeAt(p);
    let last = null;
    touches[k].forEach((t, i) => {
      const tip = vec(t.measured), dir = vec(t.direction).normalize(), away = tip.clone().addScaledVector(dir, APPROACH_M), from = last || {tip: away.clone().addScaledVector(dir, 0.08), dir};
      // looks from the front, turned to the side the wand comes from, so the leg never hides it
      const cam = {az: Math.max(-1.15, Math.min(1.15, Math.atan2(dir.x, Math.max(0.35, dir.z)))) * 0.95 + (Math.abs(dir.x) < 0.3 ? 0.45 * side : 0), up: 0.16, dist: 0.8, leg: 0, look: new THREE.Vector3(0, 0.015, 0)};
      const what = {p, hold: k, title: k ? `Hold ${k + 1}: ${name}` : name, panel: 'touch'};
      last = {tip: away, dir};
      clip(each, cam, u => {
        const travel = ease(u / 0.4), down = ease((u - 0.35) / 0.25), up = ease((u - 0.82) / 0.18), at = from.tip.clone().lerp(away, travel).lerp(tip, down - up), d = from.dir.clone().lerp(dir, travel).normalize();
        return {...what, touched: i + (u > 0.6 ? 1 : 0), at: i, wand: {tip: at, dir: d, resting: u > 0.6 && u < 0.82}, text: `${k ? 'The same landmarks again' : 'The wand goes through the skin and touches the bone'}. ${boneName[t.bone][0].toUpperCase() + boneName[t.bone].slice(1)}: ${t.point}.${t.blocked ? ' From this angle the wand passes through bone.' : ''}`};
      });
    });
    const all = touches[k].length;
    const lay = u => ({scan: result.scanned ? found.map((T, i) => between(beside[i], T, ease((u - 0.15) / 0.5))) : null});
    if (!k) step('Bone position', 'From the points to the bone');
    clip(k ? SECONDS.fitAgain : SECONDS.fit, close, u => ({p, hold: k, touched: all, axes: !result.scanned || u > 0.7, ghosts: lay(u), title: k ? `Hold ${k + 1}: the bones` : 'From the points to the bone', panel: 'fit',
      text: !result.scanned ? 'No scan: the touched points themselves stand for the bone, and the angles count from this hold.' : u < 0.7 ? 'The scanned bones, with the same landmarks marked on them, are moved until the marks meet the touched points.' : 'Now the whole of each bone is placed, also what no wand can reach. Red points to the right, green to the front, blue up the bone.'}));
    if (k) {
      const shown = hold.tattooPose.map(mat4);
      clip(SECONDS.compare, {...home, dist: 1.2, leg: 0.5}, u => ({p, hold: k, touched: all, axes: false, ghosts: {tattoos: u > 0.12 ? shown : null}, title: `Hold ${k + 1}: the skin error`, panel: 'compare',
        text: 'The tattoos alone would put the bones where the orange ones are. The difference is the skin error at this pose.'}));
    }
  });

  const rest = S.holdFrames[holds.length - 1][1], K = holds.length - 1, count = touches[K].length;
  step('Correction', 'The correction');
  clip(SECONDS.correction, home, () => ({p: rest, hold: K, touched: count, ghosts: {tattoos: K ? holds[K].tattooPose.map(mat4) : null}, title: 'The correction', panel: 'correction', text: `${holds.length} hold${holds.length > 1 ? 's' : ''} give the skin error at ${holds.length > 1 ? 'these poses; in between it is interpolated' : 'one pose'}. The wand is no longer needed.`}));
  const n = result.tracking.times.length, seconds = Math.max(SECONDS.trackMin, result.tracking.times[n - 1] - result.tracking.times[0]), e = {tattoos: f4(result.tracking.poses.tattoos), calibrated: f4(result.tracking.poses.calibrated)};
  step('Tracking', 'Tracking');
  clip(seconds, home, u => {
    const q = u * (n - 1), of = a => [poseAt(a, 0, q), poseAt(a, 1, q)];
    return {p: S.firstTracked + q, hold: K, touched: count, frame: Math.round(q), ghosts: {tattoos: of(e.tattoos), calibrated: of(e.calibrated)}, title: 'Tracking from the tattoos alone', panel: 'tracking',
      text: result.tracking.solid === 'truth' ? 'Orange: tattoos without calibration. Blue: with the calibration. The solid bone is where it really is.' : 'Orange: tattoos without calibration. Blue: with the calibration.'};
  });
  steps.forEach((s, i) => { s.end = steps[i + 1]?.start ?? time; });
  return {clips, steps, total: time, at(t) { const c = clips.findLast(c => c.start <= t) || clips[0]; return {step: c.step, ...c.at(Math.min(1, (t - c.start) / c.seconds))}; }};
}
