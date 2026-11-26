// Client-side rigid-origami kinematics (mirror of paperfold/geometry/kinematics.py)
import * as THREE from "three";

export function rotAxis(a, b, ang) {
  const axis = new THREE.Vector3(b[0] - a[0], b[1] - a[1], 0).normalize();
  const R = new THREE.Matrix4().makeRotationAxis(axis, ang);
  const T1 = new THREE.Matrix4().makeTranslation(a[0], a[1], 0);
  const T2 = new THREE.Matrix4().makeTranslation(-a[0], -a[1], 0);
  return T1.multiply(R).multiply(T2);
}

export function mat4(rows) {   // python row-major 4x4 -> Matrix4
  const m = new THREE.Matrix4();
  m.set(...rows.flat());
  return m;
}

// stepAngle: {stepIndex: deg}; animating: flat-open creases follow their step angle too
export function transforms(kin, stepAngle, animating = false) {
  const T = {};
  T[kin.root] = mat4(kin.T0);
  for (const e of kin.tree) {
    const deg = (e.flat_open && !animating) ? 0 : (stepAngle[e.step] ?? 180);
    const phi = e.s * deg * Math.PI / 180;
    const R = rotAxis(e.a, e.b, e.child_is_left ? phi : -phi);
    T[e.child] = T[e.parent].clone().multiply(R);
  }
  return T;
}

// Fold animation: progress p in [0, nFolds + 1]
export function animAngles(steps, p) {
  const folds = steps.filter(s => s.kind === "fold");
  const n = folds.length;
  const ang = {};
  for (const s of folds) {
    const k = s.fold_order;
    if (p <= n) ang[s.index] = k < Math.floor(p) ? 180 : (k === Math.floor(p) ? 180 * (p - k) : 0);
    else { const f = Math.min(1, p - n); ang[s.index] = 180 + (s.angle - 180) * f; }
  }
  return ang;
}

export function finalAngles(steps) {
  const ang = {};
  for (const s of steps) if (s.kind === "fold") ang[s.index] = s.angle;
  return ang;
}

// Paper mesh: non-indexed triangles (per facet), positions updated from facet transforms.
export class PaperMesh {
  constructor(design, gap = 0.00025) {
    this.d = design;
    const sheet = design.tris.sheet, fac = design.tris.facet;
    const n = fac.length;
    this.n = n;
    this.uv = sheet;                  // (3n, 2)
    this.vf = new Int32Array(3 * n);
    this.zoff = new Float32Array(3 * n);
    for (let t = 0; t < n; t++) for (let k = 0; k < 3; k++) {
      const f = fac[t], fd = design.kin.facets[f];
      this.vf[3 * t + k] = f;
      this.zoff[3 * t + k] = (fd.flipped ? -1 : 1) * fd.layer * gap;
    }
    this.geom = new THREE.BufferGeometry();
    this.pos = new Float32Array(9 * n);
    this.geom.setAttribute("position", new THREE.BufferAttribute(this.pos, 3));
    const front = new THREE.MeshStandardMaterial({ color: 0xf2efe6, roughness: 0.85, side: THREE.FrontSide, flatShading: true });
    const back = new THREE.MeshStandardMaterial({ color: 0x9fc6e8, roughness: 0.85, side: THREE.BackSide, flatShading: true });
    this.group = new THREE.Group();
    this.group.add(new THREE.Mesh(this.geom, front), new THREE.Mesh(this.geom, back));
    const eg = new THREE.EdgesGeometry(this.geom, 25);
    this.edges = new THREE.LineSegments(eg, new THREE.LineBasicMaterial({ color: 0x55606c, transparent: true, opacity: 0.5 }));
  }
  update(T, model = null) {
    const v = new THREE.Vector3();
    const M = {};
    for (const k in T) M[k] = model ? model.clone().multiply(T[k]) : T[k];
    for (let i = 0; i < 3 * this.n; i++) {
      const m = M[this.vf[i]];
      if (!m) { this.pos[3 * i] = this.pos[3 * i + 1] = this.pos[3 * i + 2] = NaN; continue; }
      v.set(this.uv[i][0], this.uv[i][1], this.zoff[i]).applyMatrix4(m);
      this.pos[3 * i] = v.x; this.pos[3 * i + 1] = v.y; this.pos[3 * i + 2] = v.z;
    }
    this.geom.attributes.position.needsUpdate = true;
    this.geom.computeVertexNormals();
    this.geom.computeBoundingSphere();
  }
}

// ------------------------------------------------------------------ SVG drawings
const MM = 1000;
export function creaseSVG(d, forPrint = false) {
  const W = d.sheet.w * MM, H = d.sheet.h * MM;
  const y = v => H - v * MM, x = u => u * MM;
  let s = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="-2 -2 ${W + 4} ${H + 4}" ${forPrint ? `width="${W}mm" height="${H}mm"` : ""}>`;
  s += `<rect x="0" y="0" width="${W}" height="${H}" fill="#fbfaf5" stroke="#999" stroke-width="0.4"/>`;
  for (const pg of d.discarded || []) s += `<polygon points="${pg.map(p => `${x(p[0])},${y(p[1])}`).join(" ")}" fill="#ccc" stroke="none"/>`;
  for (const c of d.creases) {
    if (c.mv === "flat") continue;
    const col = c.mv === "valley" ? "#1f77d0" : "#d0342c";
    const dash = c.mv === "valley" ? "4 3" : "6 2 1.5 2";
    s += `<line x1="${x(c.a[0])}" y1="${y(c.a[1])}" x2="${x(c.b[0])}" y2="${y(c.b[1])}" stroke="${col}" stroke-width="0.7" stroke-dasharray="${dash}"/>`;
  }
  for (const c of d.cuts) s += `<line x1="${x(c.a[0])}" y1="${y(c.a[1])}" x2="${x(c.b[0])}" y2="${y(c.b[1])}" stroke="#000" stroke-width="1.1"/>`;
  s += `<text x="${W / 2}" y="10" font-size="6" text-anchor="middle" fill="#888">▲ UP (nose) · paperFold · ${d.params ? "" : ""}</text>`;
  s += `<text x="4" y="${H - 4}" font-size="4" fill="#999">blue dashed = valley, red dash-dot = mountain (seen from this side), black = cut</text>`;
  return s + "</svg>";
}

export function stepSVG(d, st) {
  const polys = st.outline || [];
  let pts = polys.flat();
  if (st.p) pts = pts.concat([st.p, st.q]);
  if (!pts.length) return "";
  const xs = polys.flat().map(p => p[0]), ys = polys.flat().map(p => p[1]);
  let x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const pad = 0.12 * Math.max(x1 - x0, y1 - y0);
  x0 -= pad; x1 += pad; y0 -= pad; y1 += pad;
  const W = x1 - x0, H = y1 - y0;
  const X = u => (u - x0) * MM, Y = v => (y1 - v) * MM;
  let s = `<svg viewBox="0 0 ${W * MM} ${H * MM}" preserveAspectRatio="xMidYMid meet">`;
  for (const pg of polys) s += `<polygon points="${pg.map(p => `${X(p[0])},${Y(p[1])}`).join(" ")}" fill="#fffdf6" stroke="#555" stroke-width="${0.006 * W * MM}"/>`;
  if (st.kind === "fold" || st.kind === "cut") {
    // clip the line to the view box
    const p = st.p, q = st.q, dx = q[0] - p[0], dy = q[1] - p[1];
    const L = Math.hypot(dx, dy), ux = dx / L, uy = dy / L, big = 2 * (W + H);
    const a = st.kind === "cut" ? p : [p[0] - ux * big, p[1] - uy * big], b = st.kind === "cut" ? q : [p[0] + ux * big, p[1] + uy * big];
    const col = st.kind === "cut" ? "#000" : (st.fold_type === "valley" ? "#1f77d0" : "#d0342c");
    const dash = st.kind === "cut" ? "" : `stroke-dasharray="${0.02 * W * MM} ${0.012 * W * MM}"`;
    s += `<line x1="${X(a[0])}" y1="${Y(a[1])}" x2="${X(b[0])}" y2="${Y(b[1])}" stroke="${col}" stroke-width="${0.012 * W * MM}" ${dash}/>`;
    if (st.kind === "fold" && st.moving_point) {
      const m = st.moving_point;
      // mirror of the moving point across the line
      const t = (m[0] - p[0]) * ux + (m[1] - p[1]) * uy;
      const f = [p[0] + ux * t, p[1] + uy * t];
      const r = [2 * f[0] - m[0], 2 * f[1] - m[1]];
      const cx = f[0] + (uy) * 0.25 * Math.hypot(m[0] - f[0], m[1] - f[1]), cy = f[1] - ux * 0.25 * Math.hypot(m[0] - f[0], m[1] - f[1]);
      s += `<path d="M ${X(m[0])} ${Y(m[1])} Q ${X(cx)} ${Y(cy)} ${X(r[0])} ${Y(r[1])}" fill="none" stroke="#e08a00" stroke-width="${0.01 * W * MM}" marker-end="url(#ah)"/>`;
      s += `<defs><marker id="ah" markerWidth="6" markerHeight="6" refX="3" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 z" fill="#e08a00"/></marker></defs>`;
    }
  }
  if (st.kind === "flip") s += `<text x="${W * MM / 2}" y="${H * MM / 2}" font-size="${0.1 * W * MM}" text-anchor="middle">⟲</text>`;
  return s + "</svg>";
}
