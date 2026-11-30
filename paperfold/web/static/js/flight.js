import * as THREE from "three";
import { initDesignFromURL, api, getDesign, chart, fmt, toast, seqmap } from "./common.js";
import { makeViewer, Recorder, saveBlob, screenshot } from "./viewer.js";
await initDesignFromURL();

const $ = id => document.getElementById(id);
const el = $("viewer");
const v = makeViewer(el, { background: 0x9cc7ea, grid: false, up: "y" });
v.scene.fog = new THREE.Fog(0x9cc7ea, 25, 90);
v.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
const rec = new Recorder(v.renderer.domElement);

// ---------------------------------------------------------------- world (display frame: X forward, Y up, Z right)
const sky = new THREE.Mesh(new THREE.SphereGeometry(200, 32, 16), new THREE.ShaderMaterial({
  side: THREE.BackSide, depthWrite: false,
  uniforms: {}, vertexShader: "varying vec3 p; void main(){ p = position; gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.0);} ",
  fragmentShader: "varying vec3 p; void main(){ float h = normalize(p).y; vec3 top = vec3(0.30,0.55,0.86); vec3 hor = vec3(0.80,0.90,0.97); gl_FragColor = vec4(mix(hor, top, clamp(h*1.6,0.0,1.0)),1.0);} ",
}));
v.scene.add(sky);
const groundTex = (() => {
  const c = document.createElement("canvas"); c.width = c.height = 512; const g = c.getContext("2d");
  g.fillStyle = "#5f8f4e"; g.fillRect(0, 0, 512, 512);
  for (let i = 0; i < 2500; i++) { g.fillStyle = `rgba(${40 + Math.random() * 40},${90 + Math.random() * 50},${30 + Math.random() * 30},0.35)`; g.fillRect(Math.random() * 512, Math.random() * 512, 3, 3); }
  g.strokeStyle = "rgba(255,255,255,0.35)"; g.lineWidth = 3; g.strokeRect(0, 0, 512, 512);
  const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(100, 100); t.anisotropy = 8; t.colorSpace = THREE.SRGBColorSpace; return t;
})();
const ground = new THREE.Mesh(new THREE.PlaneGeometry(200, 200), new THREE.MeshStandardMaterial({ map: groundTex, roughness: 1 }));
ground.rotation.x = -Math.PI / 2; ground.receiveShadow = true; v.scene.add(ground);
// distance markers every metre along the launch line
const markers = new THREE.Group(); v.scene.add(markers);
function label(text, size = 0.35) {
  const c = document.createElement("canvas"); c.width = 256; c.height = 128; const g = c.getContext("2d");
  g.fillStyle = "white"; g.font = "bold 72px Segoe UI"; g.textAlign = "center"; g.fillText(text, 128, 90);
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), transparent: true, depthWrite: false }));
  s.scale.set(size * 2, size, 1); return s;
}
for (let i = 0; i <= 30; i++) {
  const line = new THREE.Mesh(new THREE.PlaneGeometry(0.04, 3), new THREE.MeshBasicMaterial({ color: i % 5 ? 0xe8f0e0 : 0xffd166 }));
  line.rotation.x = -Math.PI / 2; line.position.set(i, 0.002, 0); markers.add(line);
  if (i % 2 === 0) { const l = label(`${i} m`); l.position.set(i, 0.25, -1.8); markers.add(l); }
}
// thrower post
const post = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.05, 1, 12), new THREE.MeshStandardMaterial({ color: 0x445566 }));
v.scene.add(post);
v.sun.position.set(-8, 20, 10); v.sun.castShadow = true; v.sun.shadow.mapSize.set(2048, 2048);
Object.assign(v.sun.shadow.camera, { left: -6, right: 6, top: 6, bottom: -6, near: 1, far: 60 });
v.scene.add(v.sun.target);

// ---------------------------------------------------------------- plane
let F = null, planeGrp = null, planeGeom = null, V0 = null, trail = null, playT = 0, playing = false, lastNow = 0, cam = "chase";
const B = new THREE.Matrix4(), Dm = new THREE.Matrix4().set(1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1);

function buildPlane(data) {
  if (planeGrp) v.scene.remove(planeGrp);
  V0 = new Float32Array(data.mesh.V.flat());
  planeGeom = new THREE.BufferGeometry();
  planeGeom.setAttribute("position", new THREE.BufferAttribute(V0.slice(), 3));
  planeGeom.setIndex(data.mesh.F.flat());
  planeGeom.computeVertexNormals();
  const front = new THREE.MeshStandardMaterial({ color: 0xfbf8ef, roughness: 0.8, side: THREE.DoubleSide, flatShading: true });
  const m = new THREE.Mesh(planeGeom, front); m.castShadow = true;
  planeGrp = new THREE.Group(); planeGrp.add(m); planeGrp.matrixAutoUpdate = false;
  v.scene.add(planeGrp);
  // geometry frame -> body about CG: r_b = G2B (r_g - cg)
  const cg = data.cg;
  B.set(-1, 0, 0, cg[0], 0, 1, 0, -cg[1], 0, 0, -1, cg[2], 0, 0, 0, 1);
}

function poseAt(t) {
  const T = F.traj, n = T.t.length;
  let i = Math.max(0, Math.min(n - 2, binsearch(T.t, t)));
  const f = Math.max(0, Math.min(1, (t - T.t[i]) / Math.max(1e-9, T.t[i + 1] - T.t[i])));
  const lerp = k => T[k][i] + (T[k][i + 1] - T[k][i]) * f;
  const q1 = new THREE.Quaternion(T.qx[i], T.qy[i], T.qz[i], T.qw[i]), q2 = new THREE.Quaternion(T.qx[i + 1], T.qy[i + 1], T.qz[i + 1], T.qw[i + 1]);
  const q = q1.slerp(q2, f);
  return { i, f, x: lerp("x"), y: lerp("y"), h: lerp("h"), q, V: lerp("V"), alpha: lerp("alpha"), beta: lerp("beta"), pitch: lerp("pitch"), roll: lerp("roll"), CL: lerp("CL"), CD: lerp("CD") };
}
function binsearch(a, x) { let lo = 0, hi = a.length - 1; while (hi - lo > 1) { const m = (lo + hi) >> 1; if (a[m] <= x) lo = m; else hi = m; } return lo; }

function place(t) {
  if (!F) return;
  const p = poseAt(t);
  const E = new THREE.Matrix4().compose(new THREE.Vector3(p.x, p.y, -p.h), p.q, new THREE.Vector3(1, 1, 1));
  planeGrp.matrix.copy(Dm).multiply(E).multiply(B);
  planeGrp.matrixWorldNeedsUpdate = true;
  // aeroelastic flex
  const flex = +$("flex").value;
  const pos = planeGeom.attributes.position.array, Phi = F.Phi, eta = F.eta[p.i] || [];
  if (flex > 0 && eta.length) {
    for (let k = 0, n = Phi.length; k < n; k++) {
      const ph = Phi[k];
      for (let c = 0; c < 3; c++) { let s = 0; const r = ph[c]; for (let m = 0; m < eta.length; m++) s += r[m] * eta[m]; pos[3 * k + c] = V0[3 * k + c] + flex * s; }
    }
  } else pos.set(V0);
  planeGeom.attributes.position.needsUpdate = true; planeGeom.computeVertexNormals();
  const P = new THREE.Vector3(p.x, p.h, p.y);
  const dist = Math.hypot(p.x, p.y);
  $("hud").innerHTML = `t <b>${p.f !== undefined ? t.toFixed(2) : ""}</b> s · alt <b>${p.h.toFixed(2)}</b> m · dist <b>${dist.toFixed(2)}</b> m<br>V <b>${p.V.toFixed(2)}</b> m/s · α <b>${p.alpha.toFixed(1)}</b>° · β ${p.beta.toFixed(1)}° · pitch ${p.pitch.toFixed(1)}° · roll ${p.roll.toFixed(1)}°<br>CL ${p.CL.toFixed(3)} · CD ${p.CD.toFixed(3)} · L/D <b>${(p.CL / p.CD).toFixed(2)}</b>`;
  camera(P, p);
  v.sun.target.position.copy(P); v.sun.position.set(P.x - 8, 20, P.z + 10);
}

const camPos = new THREE.Vector3(-1, 2, 2);
function camera(P, p) {
  if (cam === "orbit") { v.controls.enabled = true; return; }
  v.controls.enabled = false;
  let want, look = P;
  const T = F.traj, n = T.t.length;
  if (cam === "chase") { const yaw = Math.atan2(T.y[p.i + 1] - T.y[p.i], T.x[p.i + 1] - T.x[p.i]) || 0; want = new THREE.Vector3(P.x - 0.9 * Math.cos(yaw), P.y + 0.28, P.z - 0.9 * Math.sin(yaw)); }
  else if (cam === "side") want = new THREE.Vector3(P.x - 0.2, Math.max(0.4, P.y + 0.1), P.z + 2.2);
  else if (cam === "launcher") { want = new THREE.Vector3(-1.2, 1.7, 0.6); }
  else if (cam === "top") want = new THREE.Vector3(P.x, P.y + 3.5, P.z + 0.01);
  else if (cam === "wide") { const xm = T.x[n - 1] / 2; want = new THREE.Vector3(xm, 2.2, Math.max(5, T.x[n - 1] * 0.8)); look = new THREE.Vector3(xm, 1, 0); }
  camPos.lerp(want, cam === "chase" ? 0.15 : 0.3);
  v.camera.position.copy(camPos);
  v.camera.lookAt(look);
  v.controls.target.copy(look);
}

const CAMS = ["chase", "side", "launcher", "top", "wide", "orbit"];
$("cams").innerHTML = CAMS.map(c => `<button data-c="${c}" class="${c === cam ? "on" : ""}">${c}</button>`).join("");
$("cams").querySelectorAll("button").forEach(b => b.onclick = () => { cam = b.dataset.c; $("cams").querySelectorAll("button").forEach(x => x.classList.toggle("on", x === b)); if (F) place(playT); });

v.onFrame.push((now) => {
  if (!F) return;
  const dt = lastNow ? (now - lastNow) / 1000 : 0; lastNow = now;
  const T = F.traj.t, tEnd = T[T.length - 1];
  if (playing) {
    playT += dt * (+$("rate").value);
    if (playT >= tEnd + 1.2) { playT = 0; if (rec.active) stopRec(); }
    $("scrub").value = Math.min(1, playT / tEnd);
  }
  place(Math.min(playT, tEnd));
});
$("scrub").oninput = () => { playing = false; playT = +$("scrub").value * F.traj.t.at(-1); };
$("btnPlay").onclick = () => { playing = !playing; };

// ---------------------------------------------------------------- run
for (const id of ["speed", "pitch", "gamma", "height", "bank", "wind", "wdir", "wvert", "gust"]) {
  const f = () => $("v_" + id).textContent = $(id).value; f(); $(id).addEventListener("input", f);
}
function req() {
  const d = getDesign();
  return { params: d.params, name: d.name, surrogate: $("surr").checked, rans: $("rans").checked,
    launch: { speed: +$("speed").value, pitch: +$("pitch").value, gamma: +$("gamma").value, height: +$("height").value, bank: +$("bank").value },
    wind: { speed: +$("wind").value, direction: +$("wdir").value, vertical: +$("wvert").value, gust_sigma: +$("gust").value, seed: 1 } };
}
async function fly() {
  $("ovl").textContent = "building aero tables (first flight of a design takes ~15 s) and integrating…";
  $("btnFly").disabled = true;
  try { F = await api("/api/flight/run", req()); } finally { $("btnFly").disabled = false; }
  buildPlane(F);
  post.position.set(0, (F.traj.h[0] - 0.15) / 2, 0); post.scale.y = Math.max(0.1, F.traj.h[0] - 0.15);
  if (trail) v.scene.remove(trail);
  const T = F.traj, n = T.t.length, pos = [], col = [], vmax = Math.max(...T.V);
  for (let i = 0; i < n; i++) { pos.push(T.x[i], T.h[i], T.y[i]); col.push(...seqmap(T.V[i] / vmax)); }
  const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute("color", new THREE.Float32BufferAttribute(col, 3));
  trail = new THREE.Line(g, new THREE.LineBasicMaterial({ vertexColors: true })); v.scene.add(trail);
  const s = F.stats;
  $("stats").innerHTML = [["flight time", `${fmt(s.flight_time, 2)} s`], ["distance", `${fmt(s.distance, 2)} m`], ["max altitude", `${fmt(s.max_altitude, 2)} m`],
    ["max speed", `${fmt(s.max_speed, 2)} m/s`], ["mean speed", `${fmt(s.mean_speed, 2)} m/s`], ["glide ratio", fmt(s.glide_ratio_overall, 2)],
    ["late glide ratio", fmt(s.glide_ratio_late, 2)], ["α range", `${fmt(s.min_alpha, 1)} … ${fmt(s.max_alpha, 1)}°`], ["lateral drift", `${fmt(s.lateral_drift, 2)} m`],
    ["loops", s.loops], ["trim (5 m/s)", s.trim ? `α ${fmt(s.trim.alpha, 1)}°, L/D ${fmt(s.trim.LD, 2)}, V ${fmt(s.trim.V_glide, 2)} m/s` : "no stable trim"],
    ["aero model", s.model], ["sim time", `${fmt(s.sim_seconds, 2)} s`]].map(([k, x]) => `<div>${k}</div><div>${x}</div>`).join("");
  chart($("cProf"), [{ x: T.x, y: T.h, label: "altitude vs distance [m]", color: "#ffb547" }], { xlabel: "x [m]", ylabel: "h [m]" });
  chart($("cV"), [{ x: T.t, y: T.V, label: "airspeed [m/s]" }, { x: T.t, y: T.Vg, label: "ground speed", color: "#4cd39b" }], { xlabel: "t [s]" });
  chart($("cA"), [{ x: T.t, y: T.alpha, label: "α [°]", color: "#ff6b6b" }, { x: T.t, y: T.pitch, label: "pitch [°]", color: "#c792ea" }, { x: T.t, y: T.roll, label: "roll [°]", color: "#7fdbca" }], { xlabel: "t [s]" });
  $("ovl").textContent = `${getDesign().name} · ${s.model}`;
  playT = 0; playing = true; camPos.set(-1.5, 2.2, 1.5);
}
$("btnFly").onclick = fly;
// RANS data of this exact design in the CFD database? -> enables "fly on RANS data"
api("/api/design/rans", { params: getDesign().params }).then(r => {
  $("rans").disabled = !r;
  $("ransInfo").textContent = r ? `design ${r.design_id} · ${r.alphas.length} RANS points (${r.alphas[0]}–${r.alphas.at(-1)}°)` : "no RANS sweep of this design";
}).catch(() => {});

async function stopRec() {
  const b = await rec.stop(); const btn = $("btnRec"); btn.classList.remove("on"); btn.textContent = "● rec";
  const p = await saveBlob(b, `paperfold_flight_${getDesign().name}_${cam}_${Date.now()}.webm`);
  toast(p ? `video saved to ${p}` : "video downloaded", false, 7000);
}
$("btnRec").onclick = async () => {
  if (rec.active) return stopRec();
  playT = 0; playing = true; rec.start(60);
  $("btnRec").classList.add("on"); $("btnRec").textContent = "■ stop";
  toast("recording from launch – stops automatically after landing");
};
$("btnShot").onclick = async () => { const p = await saveBlob(await screenshot(v), `paperfold_flight_${Date.now()}.png`); toast(p ? `saved ${p}` : "downloaded"); };
$("btnMp4").onclick = async () => { const r = await api("/api/promo/render", req()); toast(`MP4 render job #${r.job} started (see Workflow page); output goes to the promo folder`, false, 7000); };

fly();
