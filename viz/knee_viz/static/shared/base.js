/* Helpers of every viewer page: elements, theme colours, number formats, decoding, tooltip, 3D matrices.
   A page gets its data as window.DATA (knee_viz/viewers/page.py). */
'use strict';
const $ = s => document.querySelector(s);
// a custom property holding light-dark(...) is only resolved when used as a colour, so read it through a probe element
const probe = document.createElement('span'); probe.style.display = 'none'; document.body.appendChild(probe);
const css = name => { probe.style.color = `var(${name})`; return getComputedStyle(probe).color; };

const UNIT = k => k.endsWith('_deg') ? '°' : 'mm';
const fin = v => v !== null && v !== undefined && Number.isFinite(v);
const fmt = (v, d = 2) => fin(v) ? v.toFixed(d) : '–';
const fmtS = (v, d = 2) => fin(v) ? (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(d) : '–';

// base64 of a little-endian array -> typed array T
function dec(s, T) { const bin = atob(s), u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return new T(u.buffer); }
function argmax(n, f) { let best = -1, bv = -Infinity; for (let i = 0; i < n; i++) { const v = f(i); if (Number.isFinite(v) && v > bv) { bv = v; best = i; } } return [best, bv]; }

function mat4(p) { const m = new THREE.Matrix4(); m.set(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11], 0, 0, 0, 1); return m; }   // 3x4 or 4x4, row by row
function mat4f(a, t) { const o = t * 12; return mat4(Array.from(a.subarray(o, o + 12))); }
function apply12(a, t, p) { const o = t * 12;   // rotation @ p + translation, from a 3x4 matrix stored row by row
  return [a[o] * p[0] + a[o + 1] * p[1] + a[o + 2] * p[2] + a[o + 3], a[o + 4] * p[0] + a[o + 5] * p[1] + a[o + 6] * p[2] + a[o + 7],
          a[o + 8] * p[0] + a[o + 9] * p[1] + a[o + 10] * p[2] + a[o + 11]]; }
function exaggerated(Ttrue, Test, k) {
  // E = inv(Ttrue) Test is the knee pose error; show Ttrue E^k (rotation angle and translation times k)
  const E = new THREE.Matrix4().copy(Ttrue).invert().multiply(Test);
  const pos = new THREE.Vector3(), q = new THREE.Quaternion(), scl = new THREE.Vector3(); E.decompose(pos, q, scl);
  if (q.w < 0) { q.x = -q.x; q.y = -q.y; q.z = -q.z; q.w = -q.w; }
  const angle = 2 * Math.acos(Math.min(1, q.w)), s = Math.sqrt(Math.max(0, 1 - q.w * q.w));
  const qk = new THREE.Quaternion(); if (angle > 1e-9 && s > 1e-12) qk.setFromAxisAngle(new THREE.Vector3(q.x / s, q.y / s, q.z / s), angle * k);
  return new THREE.Matrix4().copy(Ttrue).multiply(new THREE.Matrix4().compose(pos.multiplyScalar(k), qk, new THREE.Vector3(1, 1, 1)));
}

