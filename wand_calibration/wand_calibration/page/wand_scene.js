/* The 3D view of the procedure: the leg, the wand, the points on the bones, their frames, the scan that is laid onto the
   points, and the bones as the tattoos show them. Needs base.js, three.js, explorer/scene.js (camera, lights) and probe.js. World: metres, y up, x to the subject's
   left, z forward. Everything is drawn for one state (draw), so any moment of the procedure can be shown at any time. */
'use strict';
const f4 = a => a && {shape: a.shape, data: dec(a.data, Float32Array)}, u4 = a => a && {shape: a.shape, data: dec(a.data, Uint32Array)};
const SEGMENTS = ['FEMUR', 'TIBIA'];
const CAMERA = {knee: 'Knee', leg: 'Whole leg', front: 'Front', side: 'Side'};

/* the pose at a fractional frame p of a (..., P, 12) array, starting at row `lead`; null where one of its frames has none */
function poseAt(a, lead, p) {
  const P = a.shape[a.shape.length - 2], i = Math.min(P - 1, Math.floor(p)), j = Math.min(P - 1, i + 1), f = p - i;
  const one = k => mat4(a.data.subarray((lead * P + k) * 12, (lead * P + k) * 12 + 12));
  if (!Number.isFinite(a.data[(lead * P + i) * 12])) return null;
  if (f < 1e-3 || !Number.isFinite(a.data[(lead * P + j) * 12])) return one(i);
  const [t0, q0, s0, t1, q1, s1] = [new THREE.Vector3(), new THREE.Quaternion(), new THREE.Vector3(), new THREE.Vector3(), new THREE.Quaternion(), new THREE.Vector3()];
  one(i).decompose(t0, q0, s0); one(j).decompose(t1, q1, s1);
  return new THREE.Matrix4().compose(t0.lerp(t1, f), q0.slerp(q1, f), new THREE.Vector3(1, 1, 1));
}

class WandScene extends LegScene {
  constructor(box) {
    super(box, {});
    this.automatic = true; this.knee = null;
    this.controls.addEventListener('start', () => { this.automatic = false; if (this.onManual) this.onManual(); });
    this.controls.addEventListener('change', () => this.render());
    this.controls.enableDamping = false;
  }
  theme() {
    this.renderer.setClearColor(new THREE.Color(css('--scene')));
    if (!this.paint) return;
    for (const [name, m] of Object.entries(this.paint)) if (this.inks[name]) m.color.set(css(this.inks[name]));
    this.render();
  }
  load(result) {
    this.clear(); this.result = result; this.root = new THREE.Group(); this.scene.add(this.root);
    const S = result.scene, tracking = result.tracking;
    this.poses = f4(S.poses); this.dots = f4(S.tattoos); this.skinVerts = f4(S.skin);
    this.estimates = {tattoos: f4(tracking.poses.tattoos), calibrated: f4(tracking.poses.calibrated)};
    this.inks = {bone: '--bone', scan: '--touch', tattoos: '--kabsch', calibrated: '--holds', point: '--touch', waiting: '--ink2'};
    const plain = (more = {}) => new THREE.MeshStandardMaterial({roughness: 0.55, ...more}), ghost = () => plain({transparent: true, opacity: 0.5, depthWrite: false});
    this.paint = {bone: plain(), scan: ghost(), tattoos: ghost(), calibrated: ghost(), point: plain({roughness: 0.35}), waiting: plain({transparent: true, opacity: 0.55})};
    const shape = (positions, faces) => { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(positions, 3)); g.setIndex(new THREE.BufferAttribute(faces, 1)); g.computeVertexNormals(); return g; };
    const still = o => { o.matrixAutoUpdate = false; this.root.add(o); return o; };

    this.solid = {}; this.ghosts = {scan: {}, tattoos: {}, calibrated: {}}; this.marks = {};
    for (const s of SEGMENTS) {
      const g = shape(f4(S.bones[s].verts).data, u4(S.bones[s].faces).data), group = still(new THREE.Group()), bone = new THREE.Mesh(g, this.paint.bone);
      bone.userData.bone = s; group.add(bone); this.solid[s] = group;
      for (const m in this.ghosts) this.ghosts[m][s] = still(new THREE.Mesh(g, this.paint[m]));
    }
    // half way between the middles of the two bones: what a picture of the whole leg looks at
    this.middle = {}; for (const s of SEGMENTS) { const g = this.solid[s].children[0].geometry; g.computeBoundingBox(); this.middle[s] = g.boundingBox.getCenter(new THREE.Vector3()); }
    this.skin = null;
    if (this.skinVerts) {   // the far side first, then the near side; in one go their order changes from triangle to triangle
      const g = shape(new Float32Array(3 * this.skinVerts.shape[1]), u4(S.skinFaces).data); this.skin = new THREE.Group(); this.skin.userData.geometry = g;
      for (const [side, order] of [[THREE.BackSide, -1], [THREE.FrontSide, 1]]) { const o = new THREE.Mesh(g, new THREE.MeshStandardMaterial({color: 0xd9b8a0, roughness: 0.85, transparent: true, opacity: 0.24, depthWrite: false, side})); o.renderOrder = order; o.frustumCulled = false; this.skin.add(o); }
      this.root.add(this.skin);
    }
    const ball = new THREE.SphereGeometry(0.0055, 14, 10), ink = {FEMUR: plain({color: 0x1b6e6a, roughness: 0.4}), TIBIA: plain({color: 0x6a2c91, roughness: 0.4})};
    this.tattoos = new THREE.Group(); this.root.add(this.tattoos); S.segments.forEach(s => this.tattoos.add(new THREE.Mesh(ball, ink[s])));

    // the marked points sit on their bone and move with it; the same marks on the scan, as rings
    const dot = new THREE.SphereGeometry(0.0035, 16, 12); this.points = {};
    for (const t of result.points) {
      const o = new THREE.Mesh(dot, this.paint.waiting), mark = new THREE.Mesh(dot, this.paint.point); for (const x of [o, mark]) x.position.set(...t.at_mm.map(v => v / 1000));
      this.solid[t.bone].add(o); this.points[`${t.bone}/${t.point}`] = o; this.ghosts.scan[t.bone].add(mark);
    }
    // the frame of each bone, fixed to it; the two are drawn a little apart, since both start at the knee centre
    this.axes = {};
    SEGMENTS.forEach((s, i) => {
      const hold = result.holds[0], local = mat4(hold.measuredPose[i]).invert().multiply(mat4(hold.axes[i])), group = new THREE.Group(); group.matrixAutoUpdate = false;
      group.matrix.copy(local.multiply(new THREE.Matrix4().makeTranslation(0, 0, s === 'FEMUR' ? 0.035 : -0.045)));
      [[0xd64545, [0, 0, -Math.PI / 2]], [0x3f9b4f, [0, 0, 0]], [0x3d6fd6, [Math.PI / 2, 0, 0]]].forEach(([color, turn]) => {
        const arm = new THREE.Group(), m = plain({color, emissive: color, emissiveIntensity: 0.25}); m.depthTest = false;
        const rod = new THREE.Mesh(new THREE.CylinderGeometry(0.0016, 0.0016, 0.06, 10), m), tip = new THREE.Mesh(new THREE.ConeGeometry(0.0045, 0.012, 14), m);
        rod.position.y = 0.03; tip.position.y = 0.066; rod.renderOrder = tip.renderOrder = 5; arm.add(rod, tip); arm.rotation.set(...turn); group.add(arm);
      });
      this.solid[s].add(group); this.axes[s] = group;
    });
    this.wand = makeProbe(); this.wand.visible = false; this.root.add(this.wand);
    this.off = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]), new THREE.LineBasicMaterial({color: 0xd64545, depthTest: false})); this.off.frustumCulled = false; this.root.add(this.off);
    this.theme();
  }
  pose(r, s, p) { return poseAt(this.poses, s, p); }   // of the solid bones, for the parts of LegScene that ask

  /* state: p (fractional frame of the leg), hold, touched (how many touches of this hold are done), at (index of the point
     being touched, or null), wand {tip, dir, resting} or null, axes, ghosts {scan, tattoos, calibrated: poses [2] or null}, camera
     {az, up, dist, leg, look} for the automatic camera, show {skin, tattoos, points} */
  draw(state) {
    if (!this.root) return;
    const p = state.p;
    SEGMENTS.forEach((s, i) => { this.solid[s].matrix.copy(this.pose(null, i, p)); this.axes[s].visible = state.axes; });
    for (const m in this.ghosts) SEGMENTS.forEach((s, i) => { const T = state.ghosts[m]?.[i], o = this.ghosts[m][s]; o.visible = !!T; if (T) o.matrix.copy(T); });
    if (this.skin) {
      const V = this.skinVerts.shape[1], P = this.skinVerts.shape[0], i = Math.min(P - 1, Math.floor(p)), j = Math.min(P - 1, i + 1), f = p - i, d = this.skinVerts.data, g = this.skin.userData.geometry, xyz = g.attributes.position;
      for (let k = 0; k < 3 * V; k++) xyz.array[k] = d[i * 3 * V + k] * (1 - f) + d[j * 3 * V + k] * f;
      xyz.needsUpdate = true; g.computeVertexNormals(); this.skin.visible = state.show.skin;
    }
    const N = this.dots.shape[1], P = this.dots.shape[0], i = Math.min(P - 1, Math.floor(p)), j = Math.min(P - 1, i + 1), f = p - i;
    this.tattoos.children.forEach((o, n) => { const at = c => { const a = this.dots.data[3 * (i * N + n) + c], b = this.dots.data[3 * (j * N + n) + c]; return Number.isFinite(b) ? a * (1 - f) + b * f : a; }; o.visible = state.show.tattoos && Number.isFinite(at(0)); if (o.visible) o.position.set(at(0), at(1), at(2)); });

    const touches = this.result.touches[state.hold], done = new Set(touches.slice(0, state.touched).map(t => `${t.bone}/${t.point}`)), here = state.at === null ? null : touches[state.at];
    for (const key in this.points) {
      const o = this.points[key], now = here && key === `${here.bone}/${here.point}`;
      o.material = done.has(key) ? this.paint.point : this.paint.waiting; o.scale.setScalar(now ? 1.5 : 1); o.visible = state.show.points;
    }
    this.wand.visible = !!state.wand; this.off.visible = false;
    if (state.wand) {
      this.wand.position.copy(state.wand.tip); this.wand.quaternion.copy(probeTurn(state.wand.dir));
      if (here && state.wand.resting) { const a = new THREE.Vector3(...here.tip), b = new THREE.Vector3(...here.measured); this.off.visible = a.distanceTo(b) > 2e-4; this.off.geometry.setFromPoints([a, b]); }
    }
    this.aim(state.camera, p); this.render();
  }
  kneeAt(p) { return new THREE.Vector3().setFromMatrixPosition(this.pose(null, 1, p)); }
  legAt(p) { const [a, b] = SEGMENTS.map((s, i) => this.middle[s].clone().applyMatrix4(this.pose(null, i, p))); return a.add(b).multiplyScalar(0.5); }
  /* the camera follows the knee; while it is automatic it also turns and closes in as the step asks. leg: from 0 (looks at
     the knee) to 1 (at the middle of the leg); look: an offset to that */
  aim(want, p) {
    const knee = this.kneeAt(p);
    if (this.automatic || !this.knee) {
      const look = knee.clone().lerp(this.legAt(p), want.leg).add(want.look), a = want.az, up = want.up;
      this.controls.target.copy(look); this.camera.position.set(look.x + want.dist * Math.sin(a) * Math.cos(up), look.y + want.dist * Math.sin(up), look.z + want.dist * Math.cos(a) * Math.cos(up)); this.camera.lookAt(look);
    } else { const by = knee.clone().sub(this.knee); this.controls.target.add(by); this.camera.position.add(by); }
    this.knee = knee; this.p = p;
  }
  look(name) {   // a fixed view; the outer side of a right leg is at -x
    this.automatic = false; const out = this.result.side === 'left' ? 1 : -1, o = {knee: [0.5 * out, 0.12, 0.62], leg: [1.15 * out, 0.2, 1.3], front: [0, 0.05, 1.4], side: [1.4 * out, 0.05, 0]}[name], at = name === 'knee' ? this.knee : this.legAt(this.p);
    this.controls.target.copy(at); this.camera.position.set(at.x + o[0], at.y + o[1], at.z + o[2]); this.controls.update(); this.render();
  }
  /* pixel position of a world point in the box, null behind the camera */
  screen(v) { const q = v.clone().project(this.camera); return q.z > 1 ? null : [(q.x + 1) / 2 * this.box.clientWidth, (1 - q.y) / 2 * this.box.clientHeight]; }
  /* {bone, at_mm} of the bone under a point of the window, in the bone's own frame; null when there is none */
  boneAt(x, y) {
    const box = this.renderer.domElement.getBoundingClientRect(), ray = new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2(2 * (x - box.left) / box.width - 1, 1 - 2 * (y - box.top) / box.height), this.camera);
    this.root.updateMatrixWorld(true);
    const hit = ray.intersectObjects(SEGMENTS.map(s => this.solid[s].children[0]))[0]; if (!hit) return null;
    const at = hit.object.parent.matrix.clone().invert(); return {bone: hit.object.userData.bone, at_mm: hit.point.clone().applyMatrix4(at).toArray().map(v => Math.round(10000 * v) / 10)};
  }
}
