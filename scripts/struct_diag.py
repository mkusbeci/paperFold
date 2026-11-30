"""Where does a design deform? Strain-energy split of the modal aeroelastic solution (v1 vs v2).

    uv run python scripts/struct_diag.py --design 463 [--V 5 --alpha 8]

Energy shares: membrane, panel bending (smooth hinges), each crease (by fold step), layer coupling. Plus the
loads per layer key (which layer of a stack the aero loads are applied to).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from paperfold.aero.aeroelastic import AeroelasticModel, ModalAeroelastic  # noqa: E402
from paperfold.aero.vlm import FlowCondition  # noqa: E402
from paperfold.model import PaperPlane  # noqa: E402
from paperfold.structure.shell import dihedral_np  # noqa: E402
from paperfold.surrogate import db  # noqa: E402


def split(sh, U, plane):
    X = sh.X0 + U
    out = {}
    # membrane (CST StVK, numpy)
    F = sh.F[sh.mem_idx]
    Ds = np.stack([X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]], axis=2)        # (m,3,2)
    Fd = Ds @ sh.Dinv[sh.mem_idx]
    C = np.einsum("mki,mkj->mij", Fd, Fd)
    Eg = 0.5 * (C - np.eye(2))
    tr = Eg[:, 0, 0] + Eg[:, 1, 1]
    out["membrane"] = float((sh.A[sh.mem_idx] * (0.5 * sh.lam * tr ** 2 + sh.mu * (Eg ** 2).sum((1, 2)))).sum())
    th = dihedral_np(X, sh.hinges)
    d = np.angle(np.exp(1j * (th - sh.theta0)))
    eh = 0.5 * sh.k_h * d ** 2
    out["panel bending"] = float(eh[~sh.is_crease].sum())
    # creases by fold step
    m = plane.mesh
    cstep = {(min(a, b), max(a, b)): s for (a, b), s in zip(m.crease_edges, m.crease_step)}
    steps = plane.engine.steps
    for k in np.where(sh.is_crease)[0]:
        a, b = sh.hinges[k, :2]
        s = cstep.get((min(a, b), max(a, b)), -1)
        name = f"crease: {steps[s].name}" if 0 <= s < len(steps) else "crease: ?"
        out[name] = out.get(name, 0.0) + float(eh[k])
    if sh.G is not None:
        g = sh.G @ U.ravel()
        out["layer contact"] = float(0.5 * sh.k_contact * g @ g)
    if len(sh.ties):
        p = (sh.tie_w[:, :, None] * X[sh.ties[:, 1:]]).sum(1)
        dl = X[sh.ties[:, 0]] - p - sh.tie_d0
        out["layer ties"] = float(0.5 * sh.k_tie * (dl ** 2).sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", type=int, default=463)
    ap.add_argument("--V", type=float, default=5.0)
    ap.add_argument("--alpha", type=float, default=8.0)
    a = ap.parse_args()
    params = db.get_design(a.design)["params"]
    for model in ("v1", "v2"):
        plane = PaperPlane.from_params(params)
        am = AeroelasticModel(plane, shell_kwargs={"model": model})
        mm = ModalAeroelastic(am, n_modes=12)
        r = mm.solve(FlowCondition(V=a.V, alpha=a.alpha))
        eps = 1e-3          # quadratic (linearised) energies: the modal U is linear, Green strain of U is not
        e = {k: v / eps ** 2 for k, v in split(am.shell, eps * r.U, plane).items()}
        tot = sum(e.values())
        print(f"\n{model}: max deflection {r.max_deflection * 1e3:.2f} mm, dCm {r.coeffs['Cm'] - r.aero_rigid.Cm:+.4f}, "
              f"strain energy {tot * 1e6:.2f} uJ")
        for k, v in sorted(e.items(), key=lambda kv: -kv[1]):
            if v / tot > 0.005:
                print(f"   {100 * v / tot:5.1f} %  {k}")
        # where are the largest displacements (relative to the clamped keel)
        dn = np.linalg.norm(r.U, axis=1)
        i = np.argsort(dn)[-5:]
        print("   largest displacements at x,y,z [mm]:", [tuple(np.round(am.shell.X0[j] * 1e3, 0)) for j in i])
        # aero load per layer (stack) key
        if am.shell.stack is not None:
            f = am.nodal_loads(r.aero_rigid.panel_force)
            key_of_vert = np.full(am.shell.n, -1)
            key_of_vert[am.shell.F.ravel()] = np.repeat(am.shell.stack["tri_key"], 3)
            h = am.shell.stack["tri_key"] % 1000
            loaded_tris = np.unique(am.l_tri)
            print("   lattice loads go to triangles at stacking heights:",
                  {int(k): int(v) for k, v in zip(*np.unique(h[loaded_tris], return_counts=True))})


if __name__ == "__main__":
    main()
