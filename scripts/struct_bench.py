"""Structural model benchmarks with analytic answers (review of the paper shell model, 2026-11-30).

    uv run python scripts/struct_bench.py [--out data/struct_dev]

Linear statics (K u = f at the rest shape - what the modal aeroelastic model uses), clamped roots, nu = 0 so
beam and plate theory coincide for cylindrical bending.

B1  cantilever plate (one layer): tip deflection vs P L^3 / (3 D b); mesh sizes 2-8 mm      -> bending element
B2  strip folded in half: two layers, crease at the tip, both roots clamped; bounds 2 D (free slip) .. 8 D
    (laminate)                                                                                -> layer coupling
B3  V-section cantilever (two plates joined at a crease, 30 deg each side), load through the apex:
    beam theory P L^3 / (3 E I), I = t b^3 sin^2(g) / 6                                       -> membrane
Each benchmark runs a list of model configurations (keyword arguments of PaperShell).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as spla
import triangle as tr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from paperfold.structure.shell import PaperShell  # noqa: E402

E, NU, T = 5.0e9, 0.0, 1.0e-4
D1 = E * T ** 3 / (12 * (1 - NU ** 2))


class _Mesh:
    def __init__(self, V2, V3, F, crease_edges, tri_facet):
        self.V2, self.V3, self.F = V2, V3, F
        self.crease_edges = np.asarray(crease_edges, int).reshape(-1, 2)
        self.tri_facet = np.asarray(tri_facet, int)


class _Plane:
    def __init__(self, mesh, stack=None):
        self.mesh, self.thickness, self.gsm = mesh, T, 80.0
        self.stack = stack or {"tri_key": np.asarray(mesh.tri_facet) * 1000,
                               "vert_offset": np.zeros((len(mesh.V3), 3))}


CLAMP = 0.006      # clamped zone length: a clamp on one line of nodes is a pin (hinge mechanism)


def rect_mesh(Lx, Ly, h, x_lines=(), y_lines=(), x0=0.0):
    """Delaunay mesh of [x0,Lx]x[0,Ly] with straight interior lines (creases, clamp edges) as constraints."""
    pts = [(x0, 0), (Lx, 0), (Lx, Ly), (x0, Ly)]
    seg = [(0, 1), (1, 2), (2, 3), (3, 0)]
    for x in x_lines:
        i = len(pts)
        pts += [(x, 0), (x, Ly)]
        seg.append((i, i + 1))
    for y in y_lines:
        i = len(pts)
        pts += [(0, y), (Lx, y)]
        seg.append((i, i + 1))
    m = tr.triangulate({"vertices": np.array(pts, float), "segments": np.array(seg)}, f"pq30a{0.5 * h * h:.10f}")
    return m["vertices"], m["triangles"]


def edges_on(V2, F, pred):
    out = set()
    for tri in F:
        for k in range(3):
            a, b = tri[k], tri[(k + 1) % 3]
            if pred(V2[a]) and pred(V2[b]):
                out.add((min(a, b), max(a, b)))
    return np.array(sorted(out), int).reshape(-1, 2)


def linear_solve(sh: PaperShell, fixed, f):
    sh.fixed = np.asarray(fixed)
    sh._sparsity()
    _, _, H = sh.energy_grad_hess(sh.X0)
    free = sh.free
    u = np.zeros(3 * sh.n)
    u[free] = spla.spsolve(H[free][:, free].tocsc(), f.ravel()[free])
    return u.reshape(-1, 3)


def make_shell(plane, cfg):
    kw = dict(E=E, nu=1e-12, bending_factor=1.0)
    kw.update(cfg)
    return PaperShell(plane, **kw)


# ------------------------------------------------------------------------------------------- benchmarks
def b1_cantilever(cfg, h, L=0.10, b=0.02, P=1e-3):
    V2, F = rect_mesh(L, b, h, x_lines=(0.0,), x0=-CLAMP)
    V3 = np.c_[V2, np.zeros(len(V2))]
    sh = make_shell(_Plane(_Mesh(V2, V3, F, [], np.zeros(len(F)))), cfg)
    fixed = np.where(V2[:, 0] < 1e-9)[0]
    tip = np.where(V2[:, 0] > L - 1e-9)[0]
    f = np.zeros((len(V2), 3))
    f[tip, 2] = P / len(tip)
    u = linear_solve(sh, fixed, f)
    w = u[tip, 2].mean()
    return w, P * L ** 3 / (3 * D1 * b)


def b2_folded_strip(cfg, h, L=0.10, b=0.02, P=1e-3):
    V2, F = rect_mesh(2 * L + CLAMP, b, h, x_lines=(0.0, L, 2 * L), x0=-CLAMP)
    x, y = V2[:, 0], V2[:, 1]
    lower = x <= L + 1e-12
    X3 = np.where(lower, x, 2 * L - x)                 # the clamp zones of both layers coincide (x < 0)
    Z3 = np.zeros(len(V2))
    lh = np.where(x < L - 1e-12, 0.0, np.where(x > L + 1e-12, 1.0, 0.5))      # stacking height per vertex
    V3 = np.c_[X3, y, Z3]
    cent = V2[F].mean(1)
    facet = (cent[:, 0] > L).astype(int)
    crease = edges_on(V2, F, lambda p: abs(p[0] - L) < 1e-12)
    stack = {"tri_key": facet.copy(), "vert_offset": np.c_[np.zeros((len(V2), 2)), lh]}   # one group, heights 0/1
    plane = _Plane(_Mesh(V2, V3, F, crease, facet), stack)
    sh = make_shell(plane, cfg)
    fixed = np.where((x < 1e-9) | (x > 2 * L - 1e-9))[0]
    tip = np.where(np.abs(x - L) < 1e-9)[0]
    f = np.zeros((len(V2), 3))
    f[tip, 2] = P / len(tip)
    u = linear_solve(sh, fixed, f)
    w = u[tip, 2].mean()
    w1 = P * L ** 3 / (3 * D1 * b)
    return w, w1 / 2, w1 / 8, w1 * 7 / 32          # free slip, laminate, end-connected (crease + clamps)


def b3_vsection(cfg, h, L=0.10, b=0.02, gamma=30.0, P=1e-3):
    V2, F = rect_mesh(L, 2 * b, h, x_lines=(0.0,), y_lines=(b,), x0=-CLAMP)
    g = np.radians(gamma)
    x, s = V2[:, 0], V2[:, 1] - b                     # s: distance from the crease across the plate
    V3 = np.c_[x, s * np.cos(g), np.abs(s) * np.sin(g)]
    cent = V2[F].mean(1)
    facet = (cent[:, 1] > b).astype(int)
    crease = edges_on(V2, F, lambda p: abs(p[1] - b) < 1e-12)
    sh = make_shell(_Plane(_Mesh(V2, V3, F, crease, facet)), cfg)
    fixed = np.where(x < 1e-9)[0]
    tip = np.where((x > L - 1e-9) & (np.abs(s) < 1e-9))[0]
    f = np.zeros((len(V2), 3))
    f[tip, 2] = P / len(tip)
    u = linear_solve(sh, fixed, f)
    w = u[tip, 2].mean()
    I = T * b ** 3 * np.sin(g) ** 2 / 6
    return w, P * L ** 3 / (3 * E * I)


CONFIGS = {
    "v1 current (membrane x0.01, ties)": dict(membrane_factor=0.01),
    "v1 + full membrane": dict(membrane_factor=1.0),
    "contact, coincident layers": dict(membrane_factor=1.0, layers="contact"),
    "v2 contact + offsets": dict(membrane_factor=1.0, layers="contact", offsets=True),
    "v2, contact penalty /10": dict(membrane_factor=1.0, layers="contact", offsets=True, contact_factor=3.0),
    "v2, contact penalty x10": dict(membrane_factor=1.0, layers="contact", offsets=True, contact_factor=300.0),
    "bonded + offsets (laminate bound)": dict(membrane_factor=1.0, layers="bonded", offsets=True, contact_factor=1e3),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "struct_dev"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for name, cfg in CONFIGS.items():
        r = res.setdefault(name, {})
        for h in (0.008, 0.004, 0.002):
            w, wa = b1_cantilever(cfg, h)
            r[f"B1 h={h * 1e3:.0f}mm"] = {"ratio": w / wa}
            w, ws, wl, we = b2_folded_strip(cfg, h)
            r[f"B2 h={h * 1e3:.0f}mm"] = {"D_eff/D": (ws * 2) / w, "end_connected": ws * 2 / we}
            w, wa = b3_vsection(cfg, h)
            r[f"B3 h={h * 1e3:.0f}mm"] = {"ratio": w / wa}
        print(name)
        for k, v in r.items():
            print("   ", k, {kk: (f"{vv:.4g}") for kk, vv in v.items()})
    (out / "bench_current.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
