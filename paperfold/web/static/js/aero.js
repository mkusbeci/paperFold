import * as THREE from "three";
import { initDesignFromURL, api, getDesign, chart, colormap, fmt, toast } from "./common.js";
import { makeViewer, frame, sphere, arrow, polyline, meshGeometry, Recorder, saveBlob, screenshot } from "./viewer.js";
await initDesignFromURL();

const v = makeViewer(document.getElementById("viewer"));
const group = new THREE.Group(); v.scene.add(group);
const $ = id => document.getElementById(id);
const rec = new Recorder(v.renderer.domElement);
let first = true, sweepKey = "";

for (const [id, lab] of [["alpha", "vA"], ["beta", "vB"], ["V", "vV"], ["exag", "vX"]]) {
  const f = () => $(lab).textContent = $(id).value; f(); $(id).addEventListener("input", f);
  $(id).addEventListener("change", () => update());
}
["elastic", "stream", "surr"].forEach(id => $(id).addEventListener("change", () => update(id === "surr")));
$("btnRun").onclick = () => update(true);

(() => { const c = $("cbar").getContext("2d"); for (let i = 0; i < 160; i++) { const [r, g, b] = colormap(i / 80 - 1); c.fillStyle = `rgb(${r * 255},${g * 255},${b * 255})`; c.fillRect(i, 0, 1, 10); } })();

async function update(forceSweep = false) {
  const d = getDesign();
  const body = { params: d.params, alpha: +$("alpha").value, beta: +$("beta").value, V: +$("V").value,
    elastic: $("elastic").checked, streamlines: $("stream").checked, exaggerate: +$("exag").value };
  $("ovl").textContent = "solving vortex lattice + aeroelastic modes…";
  const f = await api("/api/aero/field", body);
  draw(f);
  const c = f.coeffs;
  $("coef").innerHTML = [["CL", c.CL], ["CD", c.CD], ["L/D", c.LD], ["CDi (induced)", c.CDi], ["CDf (friction)", c.CDf],
    ["CL vortex (Polhamus)", c.CL_vortex], ["Cm (about CG)", c.Cm], ["CY", c.CY], ["Cl", c.Cl], ["Cn", c.Cn],
    ["x CG / CP / NP", `${fmt(f.cg[0] * 1e3, 1)} / ${fmt(f.x_cp * 1e3, 1)} / ${fmt(f.x_np * 1e3, 1)} mm`],
    ["max deflection", `${fmt(f.max_deflection * 1e3, 2)} mm`], ["lift", `${fmt(f.F[2] * 1e3, 1)} mN`]]
    .map(([k, x]) => `<div>${k}</div><div>${typeof x === "number" ? fmt(x, 4) : x}</div>`).join("");
  $("ovl").textContent = `${d.name} · α=${body.alpha}° β=${body.beta}° V=${body.V} m/s · ${f.panels.length} panels`;
  const key = JSON.stringify([d.params, body.V, body.beta, $("surr").checked]);
  if (key !== sweepKey || forceSweep) { sweepKey = key; sweep(body); }
}

function draw(f) {
  group.clear();
  // pressure-coloured lattice panels
  const P = f.panels, n = P.length;
  const pos = new Float32Array(n * 6 * 3), col = new Float32Array(n * 6 * 3);
  const lim = Math.max(0.15, quant(f.dCp.map(Math.abs), 0.75));
  $("cmin").textContent = (-lim).toFixed(2); $("cmax").textContent = lim.toFixed(2);
  P.forEach((q, i) => {
    const c = colormap(f.dCp[i] / lim);
    [0, 1, 2, 0, 2, 3].forEach((k, j) => { pos.set(q[k], (6 * i + j) * 3); col.set(c, (6 * i + j) * 3); });
  });
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setAttribute("color", new THREE.BufferAttribute(col, 3));
  g.computeVertexNormals();
  group.add(new THREE.Mesh(g, new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1 })));
  const wire = new THREE.LineSegments(new THREE.WireframeGeometry(g), new THREE.LineBasicMaterial({ color: 0x223344, transparent: true, opacity: 0.25 }));
  group.add(wire);
  // deformed paper (all layers) as a faint ghost
  const m = new THREE.Mesh(meshGeometry(f.mesh.V, f.mesh.F), new THREE.MeshStandardMaterial({ color: 0xffffff, transparent: true, opacity: 0.12, side: THREE.DoubleSide, depthWrite: false }));
  group.add(m);
  group.add(sphere(f.cg, 0.004, 0xff3355));
  if (f.x_cp !== null) group.add(sphere([f.x_cp, 0, f.cg[2]], 0.0035, 0xffd166));
  if (f.x_np !== null) group.add(sphere([f.x_np, 0, f.cg[2] - 0.004], 0.0035, 0x4cd39b));
  // force vector (scaled) and freestream
  const Fs = 1.5 / Math.max(1e-6, Math.hypot(...f.F)) * 0.08;
  group.add(arrow(f.cg, f.F, Math.hypot(...f.F) * Fs, 0xffb547));
  group.add(arrow([-0.12, 0, f.cg[2]], f.U_dir, 0.08, 0x4fb3ff));
  if (f.streamlines) for (const l of f.streamlines) group.add(polyline(l, 0x7fdbca, 0.75));
  if (first) { frame(v, m, [-0.9, -1.2, 0.8], 1.3); first = false; }
}

async function sweep(body) {
  $("polarInfo").textContent = "computing…";
  const s = await api("/api/aero/sweep", { params: getDesign().params, V: body.V, beta: body.beta, surrogate: $("surr").checked });
  const a = s.alpha, R = s.rigid, E = s.elastic, S = s.surrogate;
  const ser = (arr, k) => arr.map(x => x[k]);
  const cfd = s.cfd || [];
  const mk = (k, lab) => {
    const out = [{ x: a, y: ser(R, k), label: "rigid VLM", dash: [5, 4], color: "#8b9bab" },
                 { x: a, y: ser(E, k), label: "elastic VLM", color: "#4fb3ff" }];
    if (S) out.push({ x: a, y: ser(S, k), label: "surrogate", color: "#ffb547", err: k === "CL" ? ser(S, "sCL").map(x => 2 * x) : (k === "Cm" ? ser(S, "sCm").map(x => 2 * x) : null) });
    if (cfd.length) out.push({ x: cfd.map(p => p.alpha), y: cfd.map(p => p[k]), points: true, label: "RANS", color: "#ff6b6b", r: 4 });
    return out;
  };
  chart($("cCL"), mk("CL"), { xlabel: "α [deg]", ylabel: "CL", marker: body.alpha });
  chart($("cCm"), mk("Cm"), { xlabel: "α [deg]", ylabel: "Cm (CG)", marker: body.alpha });
  const ld = arr => arr.map(x => x.CL / x.CD);
  const ldS = [{ x: a, y: ld(R), label: "rigid", dash: [5, 4], color: "#8b9bab" }, { x: a, y: ld(E), label: "elastic", color: "#4fb3ff" }];
  if (S) ldS.push({ x: a, y: ld(S), label: "surrogate", color: "#ffb547" });
  if (cfd.length) ldS.push({ x: cfd.map(p => p.alpha), y: cfd.map(p => p.CL / p.CD), points: true, label: "RANS", color: "#ff6b6b", r: 4 });
  chart($("cLD"), ldS, { xlabel: "α [deg]", ylabel: "L/D", marker: body.alpha });
  $("polarInfo").textContent = `V=${s.V} m/s β=${s.beta}°` + (s.model ? ` · model #${s.model.id} (${s.model.kind}, n=${s.model.n})` : " · no surrogate yet");
  const defl = E.map(x => x.defl);
  $("stab").innerHTML = `static margin (elastic, −dCm/dCL): <b>${fmt(100 * s.static_margin, 1)} %</b> of mean chord · max deflection over sweep ${fmt(1e3 * Math.max(...defl), 1)} mm`;
}

function quant(arr, q) { const s = [...arr].sort((a, b) => a - b); return s[Math.floor(q * (s.length - 1))] || 1; }

$("btnShot").onclick = async () => { const p = await saveBlob(await screenshot(v), `paperfold_aero_${Date.now()}.png`); toast(p ? `saved ${p}` : "downloaded"); };
$("btnRec").onclick = async () => {
  const b = $("btnRec");
  if (rec.active) { const blob = await rec.stop(); b.classList.remove("on"); b.textContent = "● rec"; const p = await saveBlob(blob, `paperfold_aero_${Date.now()}.webm`); toast(p ? `saved ${p}` : "downloaded"); return; }
  rec.start(60); b.classList.add("on"); b.textContent = "■ stop"; toast("recording – orbit the view, change α…");
};
update(true);
