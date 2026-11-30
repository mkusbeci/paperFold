"""Unilateral contact and symmetry check for the v2 structural model.

    uv run python scripts/struct_contact_check.py --design 591 [--V 5 --alpha 8]

Static linear solve under the rigid VLM load (inertia relief, clamped keel): closed contact (as in the modal model)
vs an active set where contacts that open are released (layers separate, no adhesion), re-solved until stable.
Reports deflection and the VLM coefficients on each deformed shape, and the elastic CY / Cl / Cn at beta = 0
(should be ~0 for a mirror-symmetric design).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as spla

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from paperfold.aero.aeroelastic import AeroelasticModel  # noqa: E402
from paperfold.aero.vlm import VLM, FlowCondition  # noqa: E402
from paperfold.model import PaperPlane  # noqa: E402
from paperfold.surrogate import db  # noqa: E402


def static(sh, f, active=None):
    f = f - sh.mass[:, None] * (f.sum(0) / sh.mass.sum())[None, :]
    _, _, H = sh.energy_grad_hess(sh.X0)
    if active is not None:          # replace the contact block by the active contacts only
        H = H - sh.KG
        Ga = sh.G[np.where(active)[0]]
        H = H + (Ga.T @ Ga).tocsc() * sh.k_contact
    free = sh.free
    u = np.zeros(3 * sh.n)
    u[free] = spla.spsolve(H[free][:, free].tocsc(), f.ravel()[free])
    return u.reshape(-1, 3)


def coeffs(am, U, cond):
    lat = am.displaced_lattice(U)
    r = VLM(lat, ref_point=am.plane.cg, **am.ref, **am.vlm_kwargs).solve(cond)
    return {k: round(float(getattr(r, k)), 4) for k in ("CL", "Cm", "CY", "Cl", "Cn")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", type=int, default=591)
    ap.add_argument("--V", type=float, default=5.0)
    ap.add_argument("--alpha", type=float, default=8.0)
    a = ap.parse_args()
    params = db.get_design(a.design)["params"]
    cond = FlowCondition(V=a.V, alpha=a.alpha)
    for model in ("v1", "v2"):
        plane = PaperPlane.from_params(params)
        am = AeroelasticModel(plane, shell_kwargs={"model": model})
        sh = am.shell
        r0 = am.rigid.solve(cond)
        f = am.nodal_loads(r0.panel_force)
        print(f"\n{model}: rigid {coeffs(am, np.zeros_like(sh.X0), cond)}")
        U = static(sh, f)
        print(f"  closed contact: max defl {np.linalg.norm(U, axis=1).max() * 1e3:.2f} mm  {coeffs(am, U, cond)}")
        if sh.G is None:
            continue
        c = sh.contacts
        sgn = np.sign((c["d0"] * c["n"]).sum(1))
        active = np.ones(len(sgn), bool)
        for it in range(30):
            Ua = static(sh, f, active)
            opening = sh.contact_gaps(Ua) * sgn
            new = active & ~(opening > 1e-9)
            # a released contact closes again if its layers would interpenetrate
            new |= ~active & (opening < -1e-9)
            if (new == active).all():
                break
            active = new
        print(f"  active set ({it} its, {100 * (1 - active.mean()):.0f} % of contacts open): max defl "
              f"{np.linalg.norm(Ua, axis=1).max() * 1e3:.2f} mm  {coeffs(am, Ua, cond)}  "
              f"max penetration {max(0.0, -opening[active].min()) * 1e6:.1f} um")


if __name__ == "__main__":
    main()
