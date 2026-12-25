/* The 3D leg: true and estimated femur and tibia, skin and tattoos of one body and motion. Needs base.js, three.js and
   unpack.js. Coordinates: SKEL world, metres, y up, x to the subject's left. */
'use strict';
const VIEWS = {oblique: 'Oblique', front: 'Front', side: 'Side', close: 'Close-up'};

class LegScene {
  constructor(box, colors) {
    this.box = box; this.colors = colors;   // colors: 'truth' and method id -> CSS variable
    this.renderer = new THREE.WebGLRenderer({antialias: true, preserveDrawingBuffer: true});   // the buffer stays readable for Save picture
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2)); box.prepend(this.renderer.domElement);
    this.scene = new THREE.Scene(); this.camera = new THREE.PerspectiveCamera(32, 1, 0.01, 20);
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x3a4846, 0.55), this.camera);
    for (const [x, y, z, k] of [[1.2, 2.2, 2.0, 0.85], [-1.6, 0.6, 1.2, 0.35], [0, 1, -2, 0.3]]) { const light = new THREE.DirectionalLight(0xffffff, k); light.position.set(x, y, z); this.camera.add(light); }   // lights move with the camera
    this.controls = new THREE.OrbitControls(this.camera, this.renderer.domElement);
    new ResizeObserver(() => this.resize()).observe(box); this.theme(); this.resize();
  }
  theme() { this.renderer.setClearColor(new THREE.Color(css('--scene'))); if (this.bones) for (const key in this.bones) this.bones[key].FEMUR.material.color.set(css(this.colors[key])); }
  resize() { const w = this.box.clientWidth, h = this.box.clientHeight; if (!w || !h) return; this.renderer.setSize(w, h, false); this.camera.aspect = w / h; this.camera.updateProjectionMatrix(); this.render(); }
  render() { this.renderer.render(this.scene, this.camera); }

  clear() {   // everything of a body hangs under root, so a switch leaves nothing behind
    if (!this.root) return;
    this.scene.remove(this.root); const seen = new Set();
    this.root.traverse(o => { for (const thing of [o.geometry, o.material]) if (thing && !seen.has(thing)) { seen.add(thing); thing.dispose(); } });
    this.root = null;
  }
  /* get: arrays of the body (openBody); arr: arrays of the motion shown; side: of the leg; segments: the bone of each tattoo */
  setMotion(get, arr, side, segments) {
    this.clear(); this.side = side; this.m = arr; this.root = new THREE.Group(); this.scene.add(this.root);
    const shape = (positions, faces) => { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(positions, 3)); g.setIndex(new THREE.BufferAttribute(faces, 1)); g.computeVertexNormals(); return g; };
    const mesh = (geometry, material) => { const o = new THREE.Mesh(geometry, material); this.root.add(o); return o; };
    const triples = (a, T) => { const N = a.P, out = new T(3 * N); for (let i = 0; i < N; i++) for (let c = 0; c < 3; c++) out[3 * i + c] = a.data[c * N + i]; return out; };   // (3, N) -> x y z x y z
    const V = this.m('skin').shape[0];
    this.skin = mesh(shape(new Float32Array(3 * V), triples(get('skin_faces'), Uint32Array)), new THREE.MeshStandardMaterial({color: 0xd9b8a0, roughness: 0.85, transparent: true, opacity: 0.28, depthWrite: false, side: THREE.DoubleSide}));
    this.skin.frustumCulled = false;   // its vertices move, so the bounds three.js keeps from the first frame are wrong
    this.tattoos = new THREE.Group(); this.root.add(this.tattoos); const ball = new THREE.SphereGeometry(0.006, 12, 10);
    this.dot = {FEMUR: new THREE.MeshStandardMaterial({color: 0x1b6e6a, roughness: 0.4}), TIBIA: new THREE.MeshStandardMaterial({color: 0x6a2c91, roughness: 0.4}), off: new THREE.MeshStandardMaterial({color: 0x8a8f8d, roughness: 0.8, transparent: true, opacity: 0.45})};
    segments.forEach(seg => { const o = new THREE.Mesh(ball, this.dot[seg]); o.userData.seg = seg; this.tattoos.add(o); });
    this.bones = {}; const bone = {};   // one shape per bone, shared by the truth and every method
    for (const [seg, part] of [['FEMUR', 'femur'], ['TIBIA', 'tibia']]) bone[seg] = shape(triples(get(part), Float32Array), triples(get(`${part}_faces`), Uint32Array));
    for (const key in this.colors) {
      const solid = key === 'truth', material = new THREE.MeshStandardMaterial({color: new THREE.Color(css(this.colors[key])), roughness: 0.55, transparent: !solid, opacity: solid ? 1 : 0.5, depthWrite: solid});
      this.bones[key] = {};
      for (const seg in bone) { const o = mesh(bone[seg], material); o.matrixAutoUpdate = false; this.bones[key][seg] = o; }
    }
  }
  /* transform s (0 femur, 1 tibia) of run r at frame p; r null: the truth; null where there is no estimate */
  pose(r, s, p) {
    const [R, t] = r === null ? [this.m('true_R'), this.m('true_t')] : [this.m('R'), this.m('t')], P = R.P, lead = (r === null ? 0 : 2 * r) + s;
    const rot = k => R.data[(9 * lead + k) * P + p], pos = k => t.data[(3 * lead + k) * P + p];
    return Number.isFinite(rot(0)) ? mat4([rot(0), rot(1), rot(2), pos(0), rot(3), rot(4), rot(5), pos(1), rot(6), rot(7), rot(8), pos(2)]) : null;
  }
  /* runs: method id -> run index, a method without an estimate at this K is left out and not drawn; shown: what is visible; factor: error magnifier (1: as estimated); on: which tattoos take part */
  setFrame(p, runs, shown, factor, on) {
    const skin = this.m('skin'), V = skin.shape[0], xyz = this.skin.geometry.attributes.position;
    this.skin.visible = shown.skin; this.tattoos.visible = shown.tattoos;
    if (shown.skin) { for (let v = 0; v < V; v++) for (let c = 0; c < 3; c++) xyz.array[3 * v + c] = skin.data[(3 * v + c) * skin.P + p]; xyz.needsUpdate = true; this.skin.geometry.computeVertexNormals(); }
    const dots = this.m('markers');
    this.tattoos.children.forEach((o, n) => { const at = c => dots.data[(3 * n + c) * dots.P + p]; o.visible = Number.isFinite(at(0)); o.material = this.dot[on[n] ? o.userData.seg : 'off']; if (o.visible) o.position.set(at(0), at(1), at(2)); });
    ['FEMUR', 'TIBIA'].forEach((seg, s) => {
      const truth = this.pose(null, s, p), t = this.bones.truth[seg]; t.visible = shown.truth; t.matrix.copy(truth);
      for (const id in this.bones) { if (id === 'truth') continue; const o = this.bones[id][seg], T = id in runs ? this.pose(runs[id], s, p) : null; o.visible = shown[id] && T !== null; if (T) o.matrix.copy(factor === 1 ? T : exaggerated(truth, T, factor)); }
    });
  }
  setView(name, p) {   // around the true knee at frame p; lateral is -x for a right leg
    const knee = new THREE.Vector3().setFromMatrixPosition(this.pose(null, 1, p)), side = this.side === 'left' ? 1 : -1;
    const off = {oblique: [1.1 * side, 0.15, 1.1], front: [0, 0.1, 1.55], side: [1.55 * side, 0.1, 0], close: [0.33 * side, 0.08, 0.48]}[name];
    if (name !== 'close') knee.y += 0.05;
    this.controls.target.copy(knee); this.camera.position.set(knee.x + off[0], knee.y + off[1], knee.z + off[2]); this.controls.update();
  }
  /* index of the tattoo under a point of the window, -1 if there is none */
  tattooAt(x, y) {
    const box = this.renderer.domElement.getBoundingClientRect(), ray = new THREE.Raycaster(); if (!this.tattoos.visible) return -1;
    ray.setFromCamera(new THREE.Vector2(2 * (x - box.left) / box.width - 1, 1 - 2 * (y - box.top) / box.height), this.camera);
    const hit = ray.intersectObjects(this.tattoos.children.filter(o => o.visible))[0]; return hit ? this.tattoos.children.indexOf(hit.object) : -1;
  }
  picture() { this.render(); return this.renderer.domElement.toDataURL('image/png'); }
  count() { let meshes = 0; this.scene.traverse(o => { if (o.isMesh) meshes++; }); return {meshes, geometries: this.renderer.info.memory.geometries}; }
}
