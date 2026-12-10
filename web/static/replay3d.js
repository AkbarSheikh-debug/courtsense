// Interactive 3D replay (Three.js, bloom): neon padel enclosure, players (3D skeletons or bodies), the ball with a
// fading comet trail, its height shadow and uncertainty halo, the current shot's full 3D arc (flown part solid, the
// rest dashed) with a landing target, and bounce ripples — synced to the video clock.
import * as THREE from "three";
import { OrbitControls } from "three/addons/OrbitControls.js";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import { ps } from "./names.js";

const W2T = (x, y, z) => new THREE.Vector3(x, z, -y); // court (x, y, z-up) -> three (x, y-up, z)
const TEAM = { A: 0x4f8bff, B: 0xff5470 };
const BALL = 0xd9ff3d;
const BONES = [[5, 7], [7, 9], [6, 8], [8, 10], [5, 6], [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [0, 5], [0, 6]];
const TRAIL = 36;
const LIMB = new THREE.CylinderGeometry(0.045, 0.045, 1, 10);
const UP = new THREE.Vector3(0, 1, 0);

export class Replay3D {
  constructor(el, match, opts = {}) {
    this.el = el; this.m = match; this.opts = opts;
    const C = match.court, hw = C.width / 2, hl = C.length / 2;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(2, window.devicePixelRatio));
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    el.append(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x050813);
    this.scene.fog = new THREE.Fog(0x050813, 22, 48);
    this.camera = new THREE.PerspectiveCamera(42, 1, 0.1, 200);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.target.set(0, 0.8, 0);
    this.scene.add(new THREE.HemisphereLight(0x9fb4ff, 0x0a0f22, 1.1));
    const sun = new THREE.DirectionalLight(0xffffff, 1.0); sun.position.set(4, 14, 6); this.scene.add(sun);

    // floor: apron + court with a subtle radial sheen
    const apron = new THREE.Mesh(new THREE.PlaneGeometry(C.width + 10, C.length + 8), new THREE.MeshStandardMaterial({ color: 0x0a1230, roughness: 0.9 }));
    apron.rotation.x = -Math.PI / 2; apron.position.y = -0.01; this.scene.add(apron);
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(C.width, C.length), new THREE.MeshStandardMaterial({ color: 0x15357a, roughness: 0.65, metalness: 0.05 }));
    floor.rotation.x = -Math.PI / 2; this.scene.add(floor);
    const grid = new THREE.GridHelper(Math.max(C.width, C.length) + 10, 30, 0x1c2a5a, 0x111a3a); grid.position.y = -0.005; this.scene.add(grid);
    // court lines as glowing strips
    const lineMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    const strip = (a, b, w = 0.05, y = 0.006, mat = lineMat) => {
      const A = W2T(...a), B = W2T(...b), len = A.distanceTo(B);
      const m = new THREE.Mesh(new THREE.PlaneGeometry(len, w), mat);
      m.rotation.x = -Math.PI / 2; m.rotation.z = -Math.atan2(B.z - A.z, B.x - A.x);
      m.position.set((A.x + B.x) / 2, y, (A.z + B.z) / 2); this.scene.add(m);
    };
    const s = C.service_line;
    strip([-hw, -hl, 0], [hw, -hl, 0]); strip([-hw, hl, 0], [hw, hl, 0]); strip([-hw, -hl, 0], [-hw, hl, 0]); strip([hw, -hl, 0], [hw, hl, 0]);
    strip([-hw, -s, 0], [hw, -s, 0]); strip([-hw, s, 0], [hw, s, 0]); strip([0, -s, 0], [0, s, 0]);
    // net: translucent mesh + glowing tape
    const net = new THREE.Mesh(new THREE.PlaneGeometry(C.width, C.net.posts), new THREE.MeshStandardMaterial({ color: 0xbfd0ff, transparent: true, opacity: 0.18, side: THREE.DoubleSide, depthWrite: false }));
    net.position.set(0, C.net.posts / 2, 0); this.scene.add(net);
    const tape = new THREE.Mesh(new THREE.BoxGeometry(C.width + 0.2, 0.05, 0.03), new THREE.MeshBasicMaterial({ color: 0xeaf0ff }));
    tape.position.set(0, C.net.posts, 0); this.scene.add(tape);
    // glass + mesh walls, glowing edges
    const glass = new THREE.MeshPhysicalMaterial({ color: 0x8fc4ff, transparent: true, opacity: 0.07, roughness: 0.05, side: THREE.DoubleSide, depthWrite: false });
    const meshMat = new THREE.MeshStandardMaterial({ color: 0x6a7aa8, transparent: true, opacity: 0.04, side: THREE.DoubleSide, depthWrite: false });
    const panel = (w, h, pos, rotY, mat) => { const p = new THREE.Mesh(new THREE.PlaneGeometry(w, h), mat); p.position.copy(pos); p.rotation.y = rotY; this.scene.add(p); };
    const bw = C.back_wall, sw = C.side_wall;
    for (const sy of [-1, 1]) {
      panel(C.width, bw.glass, W2T(0, sy * hl, bw.glass / 2), 0, glass);
      panel(C.width, bw.total - bw.glass, W2T(0, sy * hl, (bw.glass + bw.total) / 2), 0, meshMat);
      for (const sx of [-1, 1]) {
        panel(sw.step_from_back, sw.glass_h, W2T(sx * hw, sy * (hl - sw.step_from_back / 2), sw.glass_h / 2), Math.PI / 2, glass);
        const l2 = sw.glass_len - sw.step_from_back;
        panel(l2, sw.step_h, W2T(sx * hw, sy * (hl - sw.step_from_back - l2 / 2), sw.step_h / 2), Math.PI / 2, glass);
      }
    }
    for (const sx of [-1, 1]) panel(C.length - 2 * sw.glass_len, sw.mesh_top, W2T(sx * hw, 0, sw.mesh_top / 2), Math.PI / 2, meshMat);
    const edge = new THREE.LineBasicMaterial({ color: 0x5f86ff, transparent: true, opacity: 0.75 });
    const seg = (a, b, mat) => this.scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([W2T(...a), W2T(...b)]), mat));
    for (const [a, b] of C.wireframe) if (a[2] > 0 || b[2] > 0) seg(a, b, edge);

    // ball, halo, shadow, drop line, comet trail
    this.ball = new THREE.Mesh(new THREE.SphereGeometry(0.07, 24, 16), new THREE.MeshBasicMaterial({ color: BALL }));
    this.ballLight = new THREE.PointLight(BALL, 1.5, 3); this.ball.add(this.ballLight);
    this.halo = new THREE.Mesh(new THREE.SphereGeometry(1, 16, 10), new THREE.MeshBasicMaterial({ color: BALL, transparent: true, opacity: 0.08, depthWrite: false }));
    this.shadow = new THREE.Mesh(new THREE.CircleGeometry(0.08, 20), new THREE.MeshBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.55 }));
    this.shadow.rotation.x = -Math.PI / 2;
    this.drop = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]), new THREE.LineDashedMaterial({ color: 0x9fb800, dashSize: 0.08, gapSize: 0.06 }));
    const tg = new THREE.BufferGeometry();
    tg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(TRAIL * 3), 3));
    tg.setAttribute("color", new THREE.BufferAttribute(new Float32Array(TRAIL * 3), 3));
    this.trail = new THREE.Line(tg, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.95 }));
    this.scene.add(this.ball, this.halo, this.shadow, this.drop, this.trail);
    // current shot arc (flown: solid, to come: dashed) + landing target
    this.arcPast = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0xfff7a0, transparent: true, opacity: 0.9 }));
    this.arcNext = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineDashedMaterial({ color: BALL, dashSize: 0.18, gapSize: 0.12, transparent: true, opacity: 0.55 }));
    this.arcShadow = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.35 }));
    this.target = new THREE.Group();
    for (const [r0, r1, op] of [[0.1, 0.16, 1], [0.32, 0.36, 0.7], [0.55, 0.58, 0.4]]) {
      const ring = new THREE.Mesh(new THREE.RingGeometry(r0, r1, 40), new THREE.MeshBasicMaterial({ color: BALL, transparent: true, opacity: op, side: THREE.DoubleSide, depthWrite: false }));
      ring.rotation.x = -Math.PI / 2; this.target.add(ring);
    }
    this.target.position.y = 0.012;
    this.scene.add(this.arcPast, this.arcNext, this.arcShadow, this.target);
    this.hits = match.events.filter((e) => e.type === "hit").sort((a, b) => a.frame - b.frame);
    this.contacts = match.events.filter((e) => e.type !== "hit" && e.x != null).sort((a, b) => a.frame - b.frame);
    this.arcKey = null;
    // bounce ripples
    this.bounces = new THREE.Group(); this.scene.add(this.bounces);
    for (const e of match.events.filter((e) => e.type === "floor_bounce" && e.x != null)) {
      const r = new THREE.Mesh(new THREE.RingGeometry(0.85, 1, 32), new THREE.MeshBasicMaterial({ color: BALL, side: THREE.DoubleSide, transparent: true, opacity: 0, depthWrite: false }));
      r.rotation.x = -Math.PI / 2; r.position.copy(W2T(e.x, e.y, 0.011)); r.userData.frame = e.frame; this.bounces.add(r);
    }
    // players
    this.players = {};
    for (const pid of match.players) {
      const col = TEAM[pid[0]] || 0xcccccc, grp = new THREE.Group();
      const disc = new THREE.Mesh(new THREE.RingGeometry(0.36, 0.44, 40), new THREE.MeshBasicMaterial({ color: col, side: THREE.DoubleSide, transparent: true, opacity: 0.95 }));
      disc.rotation.x = -Math.PI / 2; disc.position.y = 0.012;
      const glow = new THREE.Mesh(new THREE.CircleGeometry(0.7, 40), new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.12, depthWrite: false }));
      glow.rotation.x = -Math.PI / 2; glow.position.y = 0.008;
      const limbMat = new THREE.MeshStandardMaterial({ color: col, emissive: col, emissiveIntensity: 0.45, roughness: 0.4 });
      const bones = new THREE.Group();
      for (let i = 0; i < BONES.length; i++) bones.add(new THREE.Mesh(LIMB, limbMat));
      const head = new THREE.Mesh(new THREE.SphereGeometry(0.11, 16, 12), new THREE.MeshStandardMaterial({ color: col, emissive: col, emissiveIntensity: 0.35 }));
      const body = new THREE.Mesh(new THREE.CapsuleGeometry(0.2, 1.1, 4, 12), new THREE.MeshStandardMaterial({ color: col, emissive: col, emissiveIntensity: 0.25, transparent: true, opacity: 0.5 }));
      body.position.y = 0.95;
      const label = makeLabel(ps(pid), col);
      grp.add(disc, glow, bones, head, body, label);
      this.scene.add(grp);
      this.players[pid] = { grp, disc, glow, bones, head, body, label };
    }
    // post-processing: bloom on the bright parts (lines, ball, rings)
    this.composer = new EffectComposer(this.renderer);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.bloom = new UnrealBloomPass(new THREE.Vector2(256, 256), 0.65, 0.45, 0.82);
    this.composer.addPass(this.bloom);
    this.composer.addPass(new OutputPass());
    this.setView(opts.view || "broadcast");
    this.resize = () => { const w = el.clientWidth || 300, h = el.clientHeight || 200; this.renderer.setSize(w, h); this.composer.setSize(w, h);
      this.camera.aspect = w / h; this.camera.updateProjectionMatrix(); };
    this.resize(); window.addEventListener("resize", this.resize);
    this.ro = new ResizeObserver(this.resize); this.ro.observe(el);
    this.running = true;
    this.paused = false;
    const loop = () => { if (!this.running) return; if (!this.paused) { this.controls.update(); this.composer.render(); } requestAnimationFrame(loop); };
    loop();
  }
  pause() { this.paused = true; }
  resume() { this.paused = false; this.resize(); }
  orbit(speed = 0) { this.controls.autoRotate = !!speed; this.controls.autoRotateSpeed = speed; }   // cinematic slow orbit
  setView(v) {
    const c = this.m.camera.center;
    if (v === "broadcast" && c) this.camera.position.copy(W2T(c[0], c[1], c[2]).lerp(new THREE.Vector3(0, 0.8, 0), 0.35));
    else if (v === "top") this.camera.position.set(0, 26, 0.01);
    else if (v === "side") this.camera.position.set(16, 5, 0);
    else if (v === "far") this.camera.position.copy(W2T(0, 16, 6));
    else if (v === "corner") this.camera.position.copy(W2T(9, -14, 7));
    this.controls.target.set(0, 0.8, 0); this.controls.update();
  }
  update(frame, getFrame) {
    const d = getFrame(frame) || {}, fps = this.m.fps, t = performance.now() / 1000;
    for (const [pid, P] of Object.entries(this.players)) {
      const w = d.w?.[pid], j = d.j?.[pid];
      P.grp.visible = !!w;
      if (!w) continue;
      P.disc.position.x = P.glow.position.x = w[0]; P.disc.position.z = P.glow.position.z = -w[1];
      P.glow.material.opacity = 0.1 + 0.05 * Math.sin(t * 3 + pid.charCodeAt(1));
      P.label.position.set(w[0], 2.4, -w[1]);
      if (j && j.length === 51) {
        BONES.forEach(([a, b], i) => {
          const A = j.slice(3 * a, 3 * a + 3), B = j.slice(3 * b, 3 * b + 3), mesh = P.bones.children[i];
          if (A.some((v) => v == null) || B.some((v) => v == null)) { mesh.visible = false; return; }
          const pa = W2T(...A), pb = W2T(...B), dir = pb.clone().sub(pa), len = dir.length();
          if (len < 1e-3) { mesh.visible = false; return; }
          mesh.visible = true; mesh.position.copy(pa).add(pb).multiplyScalar(0.5); mesh.scale.set(1, len, 1);
          mesh.quaternion.setFromUnitVectors(UP, dir.divideScalar(len));
        });
        const hd = j.slice(0, 3);
        if (hd.every((v) => v != null)) { P.head.visible = true; P.head.position.copy(W2T(...hd)); } else P.head.visible = false;
        P.body.visible = false; P.bones.visible = true;
      } else {
        P.bones.visible = false; P.head.visible = true; P.body.visible = true;
        P.body.position.set(w[0], 0.95, -w[1]); P.head.position.set(w[0], 1.75, -w[1]);
      }
    }
    const b = d.b3;
    this.ball.visible = this.shadow.visible = this.drop.visible = this.halo.visible = !!b;
    if (b) {
      const p = W2T(b[0], b[1], b[2]);
      this.ball.position.copy(p); this.shadow.position.set(p.x, 0.013, p.z);
      this.halo.position.copy(p); this.halo.scale.setScalar(Math.min(1.0, Math.max(0.09, b[3] || 0)));
      this.drop.geometry.setFromPoints([p, new THREE.Vector3(p.x, 0.01, p.z)]); this.drop.computeLineDistances();
    }
    // comet trail with fading vertex colours
    const pos = this.trail.geometry.attributes.position, col = this.trail.geometry.attributes.color;
    let n = 0;
    for (let k = frame - TRAIL + 1; k <= frame; k++) {
      const q = getFrame(k)?.b3; if (!q) continue;
      const v = W2T(q[0], q[1], q[2]), a = (k - frame + TRAIL) / TRAIL;
      pos.setXYZ(n, v.x, v.y, v.z); col.setXYZ(n, 0.85 * a * a, 1.0 * a * a, 0.24 * a * a); n++;
    }
    this.trail.geometry.setDrawRange(0, n); pos.needsUpdate = col.needsUpdate = true; this.trail.visible = n > 1;
    this.updateArc(frame, getFrame, t);
    for (const r of this.bounces.children) { const age = (frame - r.userData.frame) / fps;
      const on = age >= 0 && age < 1.2; r.visible = on; if (on) { const k = age / 1.2; r.scale.setScalar(0.08 + 0.55 * k); r.material.opacity = 1 - k; } }
  }
  updateArc(frame, getFrame, t) {
    const fps = this.m.fps;
    let H = null;
    for (const e of this.hits) { if (e.frame > frame) break; H = e; }
    if (!H || frame - H.frame > 3.5 * fps) { this.arcPast.visible = this.arcNext.visible = this.arcShadow.visible = this.target.visible = false; this.arcKey = null; return; }
    const N = this.hits.find((e) => e.frame > H.frame);
    const end = Math.min(N ? N.frame : H.frame + 3 * fps, H.frame + 3 * fps);
    const key = `${H.frame}:${end}`;
    if (key !== this.arcKey || (this.arcFrames && this.arcFrames.length < end - H.frame && frame % 10 === 0)) {
      this.arcFrames = []; this.arcPts = [];
      for (let k = H.frame; k <= end; k++) { const q = getFrame(k)?.b3; if (q) { this.arcFrames.push(k); this.arcPts.push(W2T(q[0], q[1], q[2])); } }
      // fresh geometries: three's setFromPoints reuses the old buffer and breaks when the new arc has fewer points
      const regeo = (L, pts) => { L.geometry.dispose(); L.geometry = new THREE.BufferGeometry().setFromPoints(pts); };
      for (const L of [this.arcPast, this.arcNext]) regeo(L, this.arcPts);
      this.arcNext.computeLineDistances();
      regeo(this.arcShadow, this.arcPts.map((p) => new THREE.Vector3(p.x, 0.014, p.z)));
      this.arcKey = key;
      const land = this.contacts.find((e) => e.type === "floor_bounce" && e.frame > H.frame && e.frame <= end);
      this.land = land || null;
    }
    const i = this.arcFrames.findIndex((k) => k > frame);
    const split = i < 0 ? this.arcPts.length : Math.max(1, i);
    this.arcPast.geometry.setDrawRange(0, split);
    this.arcNext.geometry.setDrawRange(Math.max(0, split - 1), this.arcPts.length);
    this.arcPast.visible = this.arcNext.visible = this.arcShadow.visible = this.arcPts.length > 1;
    if (this.land && frame <= this.land.frame + 0.6 * fps) {
      this.target.visible = true; this.target.position.x = this.land.x; this.target.position.z = -this.land.y;
      this.target.scale.setScalar(1 + 0.08 * Math.sin(t * 6));
    } else this.target.visible = false;
  }
  dispose() { this.running = false; window.removeEventListener("resize", this.resize); this.ro?.disconnect(); this.renderer.dispose(); this.el.innerHTML = ""; }
}

function makeLabel(text, col) {
  const c = document.createElement("canvas"); c.width = 160; c.height = 64;
  const g = c.getContext("2d"), hex = "#" + col.toString(16).padStart(6, "0");
  g.fillStyle = "rgba(8,12,26,.92)"; g.beginPath(); g.roundRect ? g.roundRect(8, 8, 144, 48, 24) : g.rect(8, 8, 144, 48); g.fill();
  g.strokeStyle = hex; g.lineWidth = 4; g.stroke();
  let fs = 32; g.font = `900 ${fs}px Segoe UI`; while (g.measureText(text).width > 128 && fs > 14) g.font = `900 ${--fs}px Segoe UI`;
  g.fillStyle = hex; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(text, 80, 33);
  const tex = new THREE.CanvasTexture(c); tex.colorSpace = THREE.SRGBColorSpace;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthTest: false, toneMapped: false }));
  s.scale.set(1.0, 0.4, 1); return s;
}
