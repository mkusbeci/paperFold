// Shared helpers: API calls, the current design (shared between pages via localStorage), toasts, charts.

export async function api(url, body = null, opts = {}) {
  const r = await fetch(url, body === null ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), ...opts,
  });
  const j = await r.json().catch(() => ({ ok: false, error: `HTTP ${r.status}` }));
  if (!j.ok) { toast(j.error || "error", true); throw new Error(j.error); }
  return j.data;
}

export function toast(msg, err = false, ms = 4000) {
  const t = document.getElementById("toast");
  if (!t) return;
  t.textContent = msg; t.classList.toggle("err", err); t.classList.remove("hidden");
  clearTimeout(t._h); t._h = setTimeout(() => t.classList.add("hidden"), ms);
}

const KEY = "paperfold.design";
export function getDesign() {
  try { return JSON.parse(localStorage.getItem(KEY)) || { name: "dart", params: null }; }
  catch { return { name: "dart", params: null }; }
}
export function setDesign(name, params) {
  localStorage.setItem(KEY, JSON.stringify({ name, params }));
  showCurrentDesign();
}
export function showCurrentDesign() {
  const el = document.getElementById("currentDesign");
  if (el) { const d = getDesign(); el.textContent = `design: ${d.name || "custom"}`; }
}

let _meta = null;
export async function meta() { if (!_meta) _meta = await api("/api/meta"); return _meta; }

export const fmt = (x, n = 3) => (x === null || x === undefined || Number.isNaN(x)) ? "–" : Number(x).toFixed(n);

// ------------------------------------------------------------------ parameter form
export async function paramForm(container, params, onChange) {
  const m = await meta();
  container.innerHTML = "";
  const family = (params && params.family) || "classic";
  const space = (m.families && m.families[family]) || m.param_space;
  const vals = { ...Object.fromEntries(Object.entries(space).map(([k, v]) => [k, v.default])), ...(params || {}), family };
  if (m.families) {            // fold family: classic (dart / arrow), lock (Nakamura lock), wide (straight wing)
    const div = document.createElement("div");
    div.className = "param";
    div.innerHTML = `<div class="lbl" title="fold family: how the nose / leading edge is made"><span>family</span></div>
      <select>${Object.keys(m.families).map(f => `<option ${f === family ? "selected" : ""}>${f}</option>`).join("")}</select>`;
    div.querySelector("select").addEventListener("change", async (ev) => {
      const f = ev.target.value;
      const defaults = Object.fromEntries(Object.entries(m.families[f]).map(([k, v]) => [k, v.default]));
      const get = await paramForm(container, { ...defaults, family: f }, onChange);
      onChange && onChange(get());
    });
    container.appendChild(div);
  }
  for (const [k, s] of Object.entries(space)) {
    const div = document.createElement("div");
    div.className = "param";
    const scale = s.unit === "m" ? 1000 : 1;
    const unit = s.unit === "m" ? "mm" : s.unit;
    const step = (s.max - s.min) / 200;
    div.innerHTML = `<div class="lbl" title="${s.desc}"><span>${k.replaceAll("_", " ")}</span><b><span class="v"></span> ${unit}</b></div>
      <input type="range" min="${s.min}" max="${s.max}" step="${step}" value="${vals[k]}">`;
    const inp = div.querySelector("input"), v = div.querySelector(".v");
    const show = () => v.textContent = (Number(inp.value) * scale).toFixed(s.unit === "m" ? 1 : 1);
    show();
    inp.addEventListener("input", () => { vals[k] = Number(inp.value); show(); });
    inp.addEventListener("change", () => onChange && onChange({ ...vals }));
    container.appendChild(div);
  }
  container._get = () => ({ ...vals });          // the family selector re-renders the form: always the latest values
  return () => container._get();
}

// ------------------------------------------------------------------ tiny chart library (canvas)
const PAL = ["#4fb3ff", "#ffb547", "#4cd39b", "#ff6b6b", "#c792ea", "#7fdbca", "#f78c6c"];
export function chart(canvas, series, o = {}) {
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth, H = canvas.clientHeight;
  canvas.width = W * dpr; canvas.height = H * dpr;
  const g = canvas.getContext("2d"); g.scale(dpr, dpr);
  g.clearRect(0, 0, W, H);
  const pad = { l: 46, r: 10, t: 18, b: 28 };
  let xs = [], ys = [];
  for (const s of series) for (let i = 0; i < s.x.length; i++) {
    if (Number.isFinite(s.x[i]) && Number.isFinite(s.y[i])) { xs.push(s.x[i]); ys.push(s.y[i]); }
    if (s.err) { ys.push(s.y[i] + s.err[i]); ys.push(s.y[i] - s.err[i]); }
  }
  if (!xs.length) return;
  let [x0, x1] = o.xrange || [Math.min(...xs), Math.max(...xs)];
  let [y0, y1] = o.yrange || [Math.min(...ys), Math.max(...ys)];
  if (o.square) { x0 = y0 = Math.min(x0, y0); x1 = y1 = Math.max(x1, y1); }
  if (x1 === x0) x1 = x0 + 1; if (y1 === y0) { y1 += 0.5; y0 -= 0.5; }
  const py = (y1 - y0) * 0.06; y0 -= py; y1 += py;
  const X = x => pad.l + (x - x0) / (x1 - x0) * (W - pad.l - pad.r);
  const Y = y => H - pad.b - (y - y0) / (y1 - y0) * (H - pad.t - pad.b);
  g.strokeStyle = "#2a3644"; g.fillStyle = "#8b9bab"; g.font = "10px Segoe UI"; g.lineWidth = 1;
  const ticks = (a, b, n) => { const st = Math.pow(10, Math.floor(Math.log10((b - a) / n))); const m = [1, 2, 5, 10].find(m => (b - a) / (st * m) <= n) * st; const r = []; for (let k = Math.ceil(a / m); k * m <= b + 1e-12; k++) r.push(k * m); return r; };
  for (const t of ticks(x0, x1, 6)) { g.beginPath(); g.moveTo(X(t), pad.t); g.lineTo(X(t), H - pad.b); g.stroke(); g.fillText(+t.toPrecision(4), X(t) - 8, H - pad.b + 12); }
  for (const t of ticks(y0, y1, 5)) { g.beginPath(); g.moveTo(pad.l, Y(t)); g.lineTo(W - pad.r, Y(t)); g.stroke(); g.fillText(+t.toPrecision(3), 4, Y(t) + 3); }
  if (y0 < 0 && y1 > 0) { g.strokeStyle = "#4a5a6c"; g.beginPath(); g.moveTo(pad.l, Y(0)); g.lineTo(W - pad.r, Y(0)); g.stroke(); }
  if (o.square) { g.strokeStyle = "#4a5a6c"; g.setLineDash([4, 4]); g.beginPath(); g.moveTo(X(x0), Y(x0)); g.lineTo(X(x1), Y(x1)); g.stroke(); g.setLineDash([]); }
  if (o.xlabel) g.fillText(o.xlabel, W - pad.r - g.measureText(o.xlabel).width, H - 2);
  if (o.ylabel) g.fillText(o.ylabel, 4, 11);
  let lx = pad.l + 6;
  series.forEach((s, k) => {
    const c = s.color || PAL[k % PAL.length];
    g.strokeStyle = c; g.fillStyle = c; g.lineWidth = s.width || 1.6;
    if (s.dash) g.setLineDash(s.dash);
    if (s.err) { g.globalAlpha = 0.18; g.beginPath(); s.x.forEach((x, i) => g.lineTo(X(x), Y(s.y[i] + s.err[i]))); for (let i = s.x.length - 1; i >= 0; i--) g.lineTo(X(s.x[i]), Y(s.y[i] - s.err[i])); g.fill(); g.globalAlpha = 1; }
    if (s.points) { s.x.forEach((x, i) => { if (Number.isFinite(s.y[i])) { g.beginPath(); g.arc(X(x), Y(s.y[i]), s.r || 3, 0, 7); g.fill(); } }); }
    else { g.beginPath(); let first = true; s.x.forEach((x, i) => { if (!Number.isFinite(s.y[i])) { first = true; return; } first ? g.moveTo(X(x), Y(s.y[i])) : g.lineTo(X(x), Y(s.y[i])); first = false; }); g.stroke(); }
    g.setLineDash([]);
    if (s.label) { g.fillText(s.label, lx, pad.t - 5); lx += g.measureText(s.label).width + 14; }
  });
  if (o.marker !== undefined) { g.strokeStyle = "#ffffff88"; g.beginPath(); g.moveTo(X(o.marker), pad.t); g.lineTo(X(o.marker), H - pad.b); g.stroke(); }
}

export function colormap(t) {   // diverging blue-white-red, t in [-1, 1]
  t = Math.max(-1, Math.min(1, t));
  if (t < 0) { const a = -t; return [1 - 0.75 * a, 1 - 0.45 * a, 1]; }
  return [1, 1 - 0.6 * t, 1 - 0.75 * t];
}
export function seqmap(t) {     // sequential (viridis-like)
  t = Math.max(0, Math.min(1, t));
  const c = [[0.267, 0.005, 0.329], [0.229, 0.322, 0.546], [0.128, 0.567, 0.551], [0.369, 0.789, 0.383], [0.993, 0.906, 0.144]];
  const s = t * 4, i = Math.min(3, Math.floor(s)), f = s - i;
  return c[i].map((v, k) => v + (c[i + 1][k] - v) * f);
}

// ?preset=<name> in the URL selects a preset as the current design (handy for links / headless captures)
export async function initDesignFromURL() {
  const name = new URLSearchParams(location.search).get("preset");
  if (!name) return;
  const m = await meta();
  if (m.presets[name]) setDesign(name, m.presets[name]);
}
