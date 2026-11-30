import * as THREE from "three";
import { initDesignFromURL, api, getDesign, setDesign, meta, paramForm, fmt, toast } from "./common.js";
import { makeViewer, frame, Recorder, saveBlob, screenshot, sphere } from "./viewer.js";
import { transforms, animAngles, finalAngles, mat4, PaperMesh, creaseSVG, stepSVG } from "./fold.js";
await initDesignFromURL();

const v = makeViewer(document.getElementById("viewer"));
let D = null, paper = null, mode = "final", playing = false, getVals = null, cgMarker = null;
const tl = document.getElementById("timeline"), stepLbl = document.getElementById("stepLbl");
const rec = new Recorder(v.renderer.domElement);

async function init() {
  const m = await meta();
  const sel = document.getElementById("preset");
  sel.innerHTML = `<option value="">— custom —</option>` + Object.keys(m.presets).map(k => `<option>${k}</option>`).join("");
  const cur = getDesign();
  document.getElementById("dname").value = cur.name || "dart";
  const params = cur.params || m.presets[cur.name] || m.presets.dart;
  if (m.presets[cur.name] && !cur.params) sel.value = cur.name;
  sel.onchange = async () => {
    if (!sel.value) return;
    document.getElementById("dname").value = sel.value;
    const name = sel.value;
    getVals = await paramForm(document.getElementById("params"), m.presets[name], onParams);
    await build(getVals());
    sel.value = name;                 // onParams (slider edits) resets it to "custom"
  };
  getVals = await paramForm(document.getElementById("params"), params, onParams);
  await build(params);
}

async function onParams(p) {
  document.getElementById("preset").value = "";
  await build(p);
}

async function build(params) {
  document.getElementById("ovl").textContent = "folding…";
  const t0 = performance.now();
  D = await api("/api/design/build", { params });
  setDesign(document.getElementById("dname").value || "custom", D.params);
  if (paper) { v.scene.remove(paper.group); v.scene.remove(paper.edges); }
  paper = new PaperMesh(D);
  v.scene.add(paper.group);
  if (cgMarker) v.scene.remove(cgMarker);
  cgMarker = sphere(D.cg, 0.003, 0xff3355);
  v.scene.add(cgMarker);
  const nF = D.steps.filter(s => s.kind === "fold").length;
  tl.max = nF + 1;
  setMode(mode, true);
  frame(v, paper.group);
  document.getElementById("ovl").textContent = `${D.summary.n_facets} facets · ${D.summary.n_creases} creases · ${D.summary.n_cuts} cuts · built in ${(D.seconds).toFixed(1)} s`;
  props();
  document.getElementById("pattern").innerHTML = creaseSVG(D);
  steps();
}

function setMode(m, keepT = false) {
  mode = m;
  document.getElementById("mFinal").classList.toggle("on", m === "final");
  document.getElementById("mFold").classList.toggle("on", m === "fold");
  if (m === "final") { tl.value = tl.max; } else if (!keepT) { tl.value = 0; }
  render();
}

function render() {
  if (!D) return;
  const p = Number(tl.value), nF = Number(tl.max) - 1;
  let T, model = null;
  if (mode === "final") {
    T = transforms(D.kin, finalAngles(D.steps));
    model = mat4(D.kin.align);
    stepLbl.textContent = "folded airplane (geometry frame)";
    cgMarker.visible = true;
  } else {
    T = transforms(D.kin, animAngles(D.steps, p), true);
    // during the last phase blend from the table frame to the flight frame
    if (p > nF) {
      const A = mat4(D.kin.align), f = Math.min(1, p - nF);
      const pa = new THREE.Vector3(), qa = new THREE.Quaternion(), sa = new THREE.Vector3();
      A.decompose(pa, qa, sa);
      const q = new THREE.Quaternion().slerp(qa, f);
      model = new THREE.Matrix4().compose(pa.multiplyScalar(f), q, new THREE.Vector3(1, 1, 1));
    }
    const folds = D.steps.filter(s => s.kind === "fold");
    const k = Math.min(Math.floor(p), folds.length - 1);
    stepLbl.textContent = p > nF ? "shape the airplane (open wings, dihedral, winglets, elevators)" : `${k + 1}/${folds.length}: ${folds[k].name}`;
    cgMarker.visible = p >= nF + 1;
    highlightStep(p > nF ? -1 : folds[k].index);
  }
  paper.update(T, model);
}

function highlightStep(i) {
  document.querySelectorAll(".step").forEach(el => el.classList.toggle("cur", Number(el.dataset.i) === i));
}

function props() {
  const ex = D.extents;
  const rows = [
    ["mass", `${fmt(D.mass * 1e3, 2)} g`], ["paper", `${fmt(D.params.gsm, 0)} g/m² · t=${fmt(D.thickness * 1e3, 3)} mm`],
    ["length × span", `${fmt(ex.length * 1e3, 0)} × ${fmt(ex.span * 1e3, 0)} mm`], ["height", `${fmt(ex.height * 1e3, 0)} mm`],
    ["wing area S", `${fmt(D.S * 1e4, 1)} cm²`], ["aspect ratio", fmt(D.AR, 2)], ["mean chord", `${fmt(D.c * 1e3, 0)} mm`],
    ["CG (x aft, z up)", `${fmt(D.cg[0] * 1e3, 1)}, ${fmt(D.cg[2] * 1e3, 1)} mm`], ["CG / length", `${fmt(100 * D.cg[0] / ex.length, 1)} %`],
    ["Ixx Iyy Izz", `${(D.inertia[0][0] * 1e6).toFixed(2)} ${(D.inertia[1][1] * 1e6).toFixed(2)} ${(D.inertia[2][2] * 1e6).toFixed(2)} g·cm²`.replace(/g·cm²/, "×1e-6 kg m²")],
    ["max layers", D.summary.max_layers], ["cuts", `${D.summary.n_cuts} / 3`],
    ["bending stiffness D", `${fmt(D.material.D * 1e3, 3)} mN·m`],
    ["wing modes", D.modes_hz.slice(0, 4).map(x => x.toFixed(1)).join(", ") + " Hz"],
    ["divergence speed", D.divergence_V ? `${fmt(D.divergence_V, 1)} m/s` : "none"],
    ["lifting surfaces", D.surfaces.length],
  ];
  if (D.summary.warnings.length) rows.push(["warnings", D.summary.warnings.join("; ")]);
  document.getElementById("props").innerHTML = rows.map(([k, x]) => `<div>${k}</div><div>${x}</div>`).join("");
}

function steps() {
  const el = document.getElementById("steps");
  let n = 0;
  el.innerHTML = D.steps.map(st => {
    n++;
    const ang = st.kind === "fold" && Math.abs(st.angle) !== 180 ? ` · final ${Math.abs(st.angle).toFixed(0)}°` : "";
    return `<div class="step" data-i="${st.index}" data-o="${st.fold_order ?? -1}">${stepSVG(D, st)}
      <div class="t"><b>${n}.</b> ${st.name || st.kind} <span class="muted small">${st.kind === "fold" ? st.fold_type : st.kind}${ang}</span></div>
      <div class="d">${st.description || ""}</div></div>`;
  }).join("") + `<div class="step"><div class="t"><b>${n + 1}.</b> Shape it</div><div class="d">Open the wings to ${(90 - D.params.dihedral).toFixed(0)}° from the keel (dihedral ${D.params.dihedral.toFixed(0)}°)${D.params.winglet > 0 ? ", raise the winglets" : ""}${Math.abs(D.params.elevator) > 0.5 ? `, set the elevators to ${D.params.elevator.toFixed(0)}°` : ""}. Pinch the keel and launch level.</div></div>`;
  el.querySelectorAll(".step").forEach(s => s.onclick = () => {
    const o = Number(s.dataset.o);
    if (o >= 0) { setMode("fold"); tl.value = o + 1; render(); }
  });
}

tl.oninput = () => { if (mode === "final") setMode("fold", true); render(); };
document.getElementById("mFinal").onclick = () => setMode("final");
document.getElementById("mFold").onclick = () => setMode("fold");
document.getElementById("btnPlay").onclick = () => {
  if (playing) { playing = false; return; }
  setMode("fold"); playing = true;
  const t0 = performance.now(), dur = 1400 * Number(tl.max);
  const tick = () => {
    if (!playing) return;
    const f = (performance.now() - t0) / dur;
    tl.value = Math.min(1, f) * Number(tl.max);
    render();
    if (f < 1) requestAnimationFrame(tick); else { playing = false; if (rec.active) stopRec(); }
  };
  requestAnimationFrame(tick);
};
document.getElementById("btnSave").onclick = async () => {
  const name = document.getElementById("dname").value || "custom";
  await api("/api/design/save", { name, params: D.params });
  setDesign(name, D.params);
  toast(`saved design “${name}”`);
};
document.getElementById("btnPrint").onclick = () => {
  const w = window.open("", "_blank");
  w.document.write(`<html><head><title>paperFold template</title><style>@page{size:A4;margin:0}body{margin:0}</style></head><body>${creaseSVG(D, true)}</body></html>`);
  w.document.close(); setTimeout(() => w.print(), 300);
};
document.getElementById("btnShot").onclick = async () => {
  const b = await screenshot(v);
  const p = await saveBlob(b, `paperfold_${(getDesign().name || "design")}_${Date.now()}.png`);
  toast(p ? `saved ${p}` : "downloaded");
};
const recBtn = document.getElementById("btnRec");
async function stopRec() {
  const b = await rec.stop(); recBtn.classList.remove("on"); recBtn.textContent = "● rec";
  const p = await saveBlob(b, `paperfold_fold_${getDesign().name || "design"}_${Date.now()}.webm`);
  toast(p ? `video saved to ${p}` : "video downloaded");
}
recBtn.onclick = async () => {
  if (rec.active) return stopRec();
  rec.start(60); recBtn.classList.add("on"); recBtn.textContent = "■ stop";
  toast("recording… press play for the fold animation (stops automatically at the end)");
};

document.getElementById("btnMp4").onclick = async () => {
  const r = await api("/api/promo/fold", { params: D.params, name: document.getElementById("dname").value });
  toast(`fold video job #${r.job} started – the MP4 lands in the promo folder (see Workflow → jobs)`, false, 7000);
};

init();
