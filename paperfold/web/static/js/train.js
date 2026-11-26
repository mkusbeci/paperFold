import { api, chart, fmt, toast } from "./common.js";
const $ = id => document.getElementById(id);
const TARGETS = ["CX", "CY", "CZ", "Cl", "Cm", "Cn"];
let target = "CZ", model = null;

$("qPresets").onclick = async () => { const r = await api("/api/train/queue", { kind: "presets" }); toast(`queued ${r.queued} runs`); refresh(); };
$("qLhs").onclick = async () => { const r = await api("/api/train/queue", { kind: "lhs", n: +$("nLhs").value, per: +$("perLhs").value }); toast(`queued ${r.queued} runs`); refresh(); };
$("qAl").onclick = async () => { const r = await api("/api/train/queue", { kind: "active", n: +$("nAl").value }); toast(`active learning queued ${r.queued} runs`); refresh(); };
$("runQ").onclick = async () => { const r = await api("/api/train/run", { parallel: +$("par").value, procs: +$("procs").value, iters: +$("iters").value }); toast(`job #${r.job} started`); refresh(); };
$("retry").onclick = async () => { await api("/api/train/clear_failed", {}); refresh(); };
$("fit").onclick = async () => { const r = await api("/api/train/fit", { model: $("kind").value }); toast(`training job #${r.job}`); refresh(); };

$("tTabs").innerHTML = TARGETS.map(t => `<button data-t="${t}" class="${t === target ? "on" : ""}">${t}</button>`).join("");
$("tTabs").querySelectorAll("button").forEach(b => b.onclick = () => { target = b.dataset.t; $("tTabs").querySelectorAll("button").forEach(x => x.classList.toggle("on", x === b)); drawModel(); });

function drawModel() {
  if (!model || !model.metrics || !model.metrics.cv_true) { $("mInfo").textContent = "no model yet"; return; }
  const j = TARGETS.indexOf(target), m = model.metrics;
  const T = m.cv_true.map(r => r[j]), P = m.cv_pred.map(r => r[j]), S = m.cv_std.map(r => r[j]);
  chart($("parity"), [{ x: T, y: P, points: true, label: `5-fold CV: Δ${target} predicted vs RANS−VLM`, color: "#ffb547", r: 3.5 }], { square: true, xlabel: "true", ylabel: "pred" });
  $("mInfo").textContent = `#${model.id} ${model.kind} · n=${model.n_train} · ${new Date(model.created * 1000).toLocaleString()}`;
  $("cvTable").innerHTML = `<table><tr><th class="l">target</th>${TARGETS.map(t => `<th>${t}</th>`).join("")}</tr>
    <tr><td class="l">RMSE</td>${TARGETS.map(t => `<td>${fmt(m.cv[t].rmse, 4)}</td>`).join("")}</tr>
    <tr><td class="l">R²</td>${TARGETS.map(t => `<td>${fmt(m.cv[t].r2, 2)}</td>`).join("")}</tr>
    <tr><td class="l">|err|&lt;2σ</td>${TARGETS.map(t => `<td>${fmt(100 * m.cv[t].cover2s, 0)}%</td>`).join("")}</tr></table>` +
    (m.relevance ? `<div class="muted" style="margin-top:4px">most relevant inputs for Δ${target}: ${Object.entries(m.relevance[target]).sort((a, b) => b[1] - a[1]).slice(0, 5).map(([k, v]) => `${k} (${v.toFixed(2)})`).join(", ")}</div>` : "");
}

async function refresh() {
  const [runs, models, jobs] = await Promise.all([api("/api/train/runs"), api("/api/train/models"), api("/api/jobs")]);
  model = models[0] || null; drawModel();
  const cnt = {}; runs.forEach(r => cnt[r.status] = (cnt[r.status] || 0) + 1);
  $("rInfo").textContent = Object.entries(cnt).map(([k, v]) => `${k}: ${v}`).join(" · ");
  $("runs").innerHTML = `<table><tr><th>id</th><th class="l">design</th><th>α</th><th>β</th><th>V</th><th class="l">status</th><th class="l">src</th><th>cells</th><th>s</th>
     <th>CL vlm</th><th>CL rans</th><th>CD vlm</th><th>CD rans</th><th>Cm vlm</th><th>Cm rans</th><th>defl mm</th></tr>` +
    runs.slice().reverse().map(r => `<tr data-id="${r.id}" data-s="${r.status}" style="cursor:${r.status === 'done' ? 'pointer' : 'default'}"><td>${r.id}</td><td class="l">${r.design}</td><td>${fmt(r.alpha, 1)}</td><td>${fmt(r.beta, 1)}</td><td>${fmt(r.V, 1)}</td>
      <td class="l"><span class="badge ${r.status}">${r.status}</span></td><td class="l">${r.source}</td><td>${r.cells ? (r.cells / 1000).toFixed(0) + "k" : "–"}</td><td>${fmt(r.seconds, 0)}</td>
      <td>${fmt(r.lofi?.CL, 3)}</td><td>${fmt(r.cfd?.CL, 3)}</td><td>${fmt(r.lofi?.CD, 4)}</td><td>${fmt(r.cfd?.CD, 4)}</td><td>${fmt(r.lofi?.Cm, 4)}</td><td>${fmt(r.cfd?.Cm, 4)}</td><td>${fmt(1e3 * (r.lofi?.max_deflection ?? NaN), 1)}</td></tr>`).join("") + "</table>";
  $("runs").querySelectorAll("tr[data-id]").forEach(tr => tr.onclick = () => {
    if (tr.dataset.s !== "done") return;
    const img = $("cfdImg"); img.style.display = "block"; img.src = `/api/cfd/${tr.dataset.id}/render.png?t=${Date.now()}`;
  });
  const col = { done: "#4cd39b", failed: "#ff6b6b", queued: "#8b9bab", running: "#ffd166", prepared: "#ffd166" };
  const series = Object.keys(col).map(s => ({ x: runs.filter(r => r.status === s).map(r => r.alpha), y: runs.filter(r => r.status === s).map(r => r.V), points: true, color: col[s], label: s, r: 3.5 })).filter(s => s.x.length);
  if (series.length) chart($("cover"), series, { xlabel: "α [deg]", ylabel: "V [m/s]" });
  $("jobs").innerHTML = jobs.slice(0, 6).map(j => `<div class="row"><span>#${j.id} ${j.kind}</span><span class="badge ${j.status === 'done' ? 'done' : j.status === 'failed' ? 'failed' : 'running'}">${j.status}</span>
    <div class="progress" style="width:70px"><div style="width:${100 * j.progress}%"></div></div><span class="muted">${(j.message || "").slice(0, 40)}</span></div>`).join("");
}
refresh(); setInterval(refresh, 10000);
