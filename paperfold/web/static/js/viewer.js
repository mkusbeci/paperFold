// three.js viewer helpers + canvas recorder (WebM via MediaRecorder).
import * as THREE from "three";
import { OrbitControls } from "three/addons/OrbitControls.js";

export function makeViewer(el, { background = 0x0a0e12, grid = true, up = "z" } = {}) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(el.clientWidth, el.clientHeight);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.shadowMap.enabled = true;
  el.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(background);
  const camera = new THREE.PerspectiveCamera(40, el.clientWidth / el.clientHeight, 0.002, 500);
  if (up === "z") camera.up.set(0, 0, 1);
  camera.position.set(-0.25, -0.35, 0.25);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  scene.add(new THREE.HemisphereLight(0xdfefff, 0x334455, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 1.8);
  sun.position.set(-1, -2, 3);
  scene.add(sun);
  let gridObj = null;
  if (grid) {
    gridObj = new THREE.GridHelper(1, 20, 0x30404f, 0x1d2731);
    if (up === "z") gridObj.rotation.x = Math.PI / 2;
    gridObj.position.z = -0.02;
    scene.add(gridObj);
  }
  const v = { renderer, scene, camera, controls, el, sun, grid: gridObj, onFrame: [] };
  const resize = () => {
    renderer.setSize(el.clientWidth, el.clientHeight);
    camera.aspect = el.clientWidth / el.clientHeight;
    camera.updateProjectionMatrix();
  };
  new ResizeObserver(resize).observe(el);
  const loop = (t) => {
    requestAnimationFrame(loop);
    for (const f of v.onFrame) f(t);
    controls.update();
    renderer.render(scene, camera);
  };
  requestAnimationFrame(loop);
  return v;
}

export function frame(v, obj, dir = [-1, -1.3, 0.9], k = 1.6) {
  const box = new THREE.Box3().setFromObject(obj);
  const c = box.getCenter(new THREE.Vector3());
  const r = box.getSize(new THREE.Vector3()).length() * k;
  const d = new THREE.Vector3(...dir).normalize().multiplyScalar(r);
  v.camera.position.copy(c.clone().add(d));
  v.controls.target.copy(c);
  v.camera.near = r / 200; v.camera.far = r * 200; v.camera.updateProjectionMatrix();
}

// BufferGeometry from vertex list + triangle list (+ optional per-vertex colors)
export function meshGeometry(V, F, colors = null) {
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(V.flat(), 3));
  g.setIndex(F.flat());
  if (colors) g.setAttribute("color", new THREE.Float32BufferAttribute(colors.flat(), 3));
  g.computeVertexNormals();
  return g;
}

export function paperMaterial(opts = {}) {
  return new THREE.MeshStandardMaterial({ color: 0xf2efe6, roughness: 0.85, metalness: 0.0, side: THREE.DoubleSide,
    flatShading: true, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1, ...opts });
}

export function arrow(from, dir, len, color) {
  const d = new THREE.Vector3(...dir); const L = len || d.length(); d.normalize();
  return new THREE.ArrowHelper(d, new THREE.Vector3(...from), L, color, Math.min(0.25 * L, 0.03), Math.min(0.12 * L, 0.015));
}

export function sphere(pos, r, color) {
  const m = new THREE.Mesh(new THREE.SphereGeometry(r, 16, 12), new THREE.MeshBasicMaterial({ color }));
  m.position.set(...pos);
  return m;
}

export function polyline(points, color, opacity = 1) {
  const g = new THREE.BufferGeometry().setFromPoints(points.map(p => new THREE.Vector3(...p)));
  return new THREE.Line(g, new THREE.LineBasicMaterial({ color, transparent: opacity < 1, opacity }));
}

// ------------------------------------------------------------------ recording
export class Recorder {
  constructor(canvas) { this.canvas = canvas; this.rec = null; this.chunks = []; }
  get active() { return !!this.rec; }
  start(fps = 60) {
    const stream = this.canvas.captureStream(fps);
    const mime = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"].find(m => MediaRecorder.isTypeSupported(m));
    this.rec = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 12e6 });
    this.chunks = [];
    this.rec.ondataavailable = e => e.data.size && this.chunks.push(e.data);
    this.rec.start(250);
  }
  stop() {
    return new Promise(res => {
      if (!this.rec) return res(null);
      this.rec.onstop = () => { const b = new Blob(this.chunks, { type: "video/webm" }); this.rec = null; res(b); };
      this.rec.stop();
    });
  }
}

export async function saveBlob(blob, name, toServer = true) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = name; a.click();
  if (toServer) {
    const fd = new FormData(); fd.append("file", blob, name); fd.append("name", name);
    const r = await fetch("/api/promo/save", { method: "POST", body: fd }).then(r => r.json()).catch(() => null);
    return r && r.ok ? r.data.path : null;
  }
  return null;
}

export function screenshot(v, name) {
  v.renderer.render(v.scene, v.camera);
  return new Promise(res => v.renderer.domElement.toBlob(b => res(b), "image/png"));
}
