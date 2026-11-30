"""Modal truncation check: coupled static aeroelastic solution with the full stiffness matrix vs the modal model.

    uv run python scripts/struct_modal_conv.py --design 591 [--V 5 --alpha 8] [--save data/struct_dev/U_591.npz]

Full: u = K^-1 f(lattice(u)) with inertia relief, under-relaxed fixed-point iteration (linear structure, VLM on the
deformed lattice each step). Modal: ModalAeroelastic with 12 / 24 / 48 modes (the study uses 8-12).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as spla

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from paperfold.aero.aeroelastic import AeroelasticModel, ModalAeroelastic  # noqa: E402
from paperfold.aero.vlm import VLM, FlowCondition  # noqa: E402
from paperfold.model import PaperPlane  # noqa: E402
from paperfold.surrogate import db  # noqa: E402


def full_static(am, cond, relax=0.5, tol=1e-6, max_it=60):
    sh = am.shell
    _, _, H = sh.energy_grad_hess(sh.X0)
    free = sh.free
    lu = spla.splu(H[free][:, free].tocsc())
    U = np.zeros_like(sh.X0)
    for it in range(max_it):
        lat = am.displaced_lattice(U)
        r = VLM(lat, ref_point=am.plane.cg, **am.ref, **am.vlm_kwargs).solve(cond)
        f = am.nodal_loads(r.panel_force)
        f = f - sh.mass[:, None] * (f.sum(0) / sh.mass.sum())[None, :]
        u = np.zeros(3 * sh.n)
        u[free] = lu.solve(f.ravel()[free])
        Un = u.reshape(-1, 3)
        ch = np.abs(Un - U).max()
        U = U + relax * (Un - U)
        if ch < tol:
            break
    return U, r, it


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", type=int, default=591)
    ap.add_argument("--V", type=float, default=5.0)
    ap.add_argument("--alpha", type=float, default=8.0)
    ap.add_argument("--models", default="v1,v2")
    ap.add_argument("--save", default="")
    a = ap.parse_args()
    params = db.get_design(a.design)["params"]
    cond = FlowCondition(V=a.V, alpha=a.alpha)
    saved = {}
    for model in a.models.split(","):
        plane = PaperPlane.from_params(params)
        am = AeroelasticModel(plane, shell_kwargs={"model": model})
        U, r, it = full_static(am, cond)
        rig = am.rigid.solve(cond)
        print(f"\n{model}: rigid CL {rig.CL:.4f} Cm {rig.Cm:+.4f}")
        print(f"  full K coupled ({it} its): max defl {np.linalg.norm(U, axis=1).max() * 1e3:6.2f} mm  CL {r.CL:.4f}  "
              f"Cm {r.Cm:+.4f}  Cl {r.Cl:+.4f}")
        saved[f"{model}_full"] = U
        for n in (12, 24, 48):
            mm = ModalAeroelastic(am, n_modes=n)
            mr = mm.solve(cond)
            print(f"  modal {n:2d} modes:        max defl {mr.max_deflection * 1e3:6.2f} mm  CL {mr.coeffs['CL']:.4f}  "
                  f"Cm {mr.coeffs['Cm']:+.4f}  Cl {mr.coeffs['Cl']:+.4f}   f1..3 {np.round(mm.freq_hz[:3], 1)}")
            saved[f"{model}_modal{n}"] = mr.U
        saved[f"{model}_X0"] = am.shell.X0
        saved[f"{model}_F"] = am.shell.F
    if a.save:
        np.savez_compressed(a.save, **saved)


if __name__ == "__main__":
    main()
