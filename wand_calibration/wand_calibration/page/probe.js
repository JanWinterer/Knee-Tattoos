/* The OptiTrack digitizing probe (MSP0001) as a 3D model, in metres: tip at the origin, along +y, its four balls on the +z
   side. OptiTrack publishes no drawing; the sizes come from fitting one model to four of its pictures at the length of
   270 mm given in a paper (README, "The wand"). */
'use strict';
const PROBE = {   // mm
  balls: [[0, 128.1], [0, 176.9], [-29.6, 225.1], [31.7, 263]], ballRadius: 6.35, ballHeight: 16.3,   // [x, y] of the centres, height over the needle's axis
  joint: [0, 229], halfWidth: 4.8, top: 7.7, thickness: 8.5,                                          // the flat Y-shaped frame
  grip: {from: 85.5, to: 126, end: 133, bottom: -9},                                                  // the deeper part one holds
  needle: [[0, 0], [0.35, 1.5], [0.9, 9], [1.25, 9.3], [1.6, 26.5]], collar: [[1.6, 26.5], [3.4, 31], [3.4, 43], [0, 43]], rod: [3, 43, 81], ferrule: [3.4, 81, 85.5],
};

/* the outline of the frame: three arms from the joint, rounded where they meet and at their ends */
function frameShape() {
  const V = (x, y) => new THREE.Vector2(x, y), [jx, jy] = PROBE.joint, J = V(jx, jy), w = PROBE.halfWidth, round = 2.6;
  const ends = [V(0, PROBE.grip.from + w), V(...PROBE.balls[3]), V(...PROBE.balls[2])], shape = new THREE.Shape();   // against the clock
  const arms = ends.map(e => { const d = e.clone().sub(J).normalize(); return {d, side: V(-d.y, d.x), end: e.clone().addScaledVector(d, w)}; });
  const inner = arms.map((a, i) => {   // where the left edge of an arm meets the right edge of the next
    const b = arms[(i + 1) % 3], cross = a.d.x * b.d.y - a.d.y * b.d.x, p = a.side.clone().multiplyScalar(w), q = b.side.clone().multiplyScalar(-w), k = ((q.x - p.x) * b.d.y - (q.y - p.y) * b.d.x) / cross;
    return J.clone().add(p).addScaledVector(a.d, k);
  });
  arms.forEach((a, i) => {
    const before = inner[(i + 2) % 3], after = inner[i], at = (s, back) => a.end.clone().addScaledVector(a.side, s * w).addScaledVector(a.d, -back), near = p => p.clone().addScaledVector(a.d, 5);
    const start = near(before); i ? shape.quadraticCurveTo(before.x, before.y, start.x, start.y) : shape.moveTo(start.x, start.y);
    const corner = (s, first) => { const p = at(s, first ? round : 0), c = at(s, 0), q = at(s, first ? 0 : round); if (first) { p.copy(at(s, round)); q.copy(c).addScaledVector(a.side, -s * round); } else p.copy(c).addScaledVector(a.side, -s * round); shape.lineTo(p.x, p.y); shape.quadraticCurveTo(c.x, c.y, q.x, q.y); };
    corner(-1, true); corner(1, false); const stop = near(after); shape.lineTo(stop.x, stop.y);
    if (i === 2) { const first = inner[2].clone().addScaledVector(arms[0].d, 5); shape.quadraticCurveTo(after.x, after.y, first.x, first.y); }
  });
  return shape;
}

function makeProbe() {
  const g = new THREE.Group(), body = new THREE.Group(), paint = more => new THREE.MeshStandardMaterial(more), P = PROBE, bevel = 0.5;
  const black = paint({color: 0x34383c, roughness: 0.45, metalness: 0.25}), steel = paint({color: 0xc3c9cd, roughness: 0.28, metalness: 0.45}), grey = paint({color: 0xe9ebea, roughness: 0.95});
  const add = (geometry, m) => { const o = new THREE.Mesh(geometry, m); body.add(o); return o; }, smooth = {bevelEnabled: true, bevelThickness: bevel, bevelSize: bevel, bevelOffset: -bevel, bevelSegments: 2, curveSegments: 8};
  add(new THREE.ExtrudeGeometry(frameShape(), {depth: P.thickness - 2 * bevel, ...smooth}), black).position.z = P.top - P.thickness + bevel;
  const side = new THREE.Shape(), {from, to, end, bottom} = P.grip, top = P.top - P.thickness + 1;   // seen from the side: x along the probe, y its height
  side.moveTo(from, top); side.lineTo(from, bottom + 2); side.quadraticCurveTo(from, bottom, from + 2, bottom); side.lineTo(to, bottom); side.lineTo(end, top);
  const grip = add(new THREE.ExtrudeGeometry(side, {depth: 2 * (P.halfWidth - bevel), ...smooth}), black); grip.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, 1), new THREE.Vector3(1, 0, 0))); grip.position.x = -P.halfWidth + bevel;
  const turned = (profile, m) => add(new THREE.LatheGeometry(profile.map(p => new THREE.Vector2(...p)), 28), m), tube = ([r, a, b], m) => turned([[0, a], [r, a], [r, b], [0, b]], m);
  turned(P.needle, steel); turned(P.collar, steel); tube(P.rod, black); tube(P.ferrule, steel);
  for (const [x, y] of P.balls) {
    add(new THREE.SphereGeometry(P.ballRadius, 28, 20), grey).position.set(x, y, P.ballHeight);
    const stem = add(new THREE.CylinderGeometry(1.9, 2.4, P.ballHeight - P.top, 16), black); stem.rotation.x = Math.PI / 2; stem.position.set(x, y, (P.ballHeight + P.top) / 2);
  }
  body.scale.setScalar(0.001); g.add(body); return g;
}
/* how the probe is held: along dir, its balls towards the cameras, which stand in front of the leg and above it */
function probeTurn(dir) {
  const y = dir.clone().normalize(), z = new THREE.Vector3(0, 0.6, 1); z.addScaledVector(y, -z.dot(y)); if (z.lengthSq() < 1e-4) z.set(1, 0, 0).addScaledVector(y, -y.x); z.normalize();
  return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(new THREE.Vector3().crossVectors(y, z), y, z));
}
