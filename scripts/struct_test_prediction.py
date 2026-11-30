"""Predictions for a bench test that discriminates the structural models (v1 / v2 frictionless / v2b bonded).

    uv run python scripts/struct_test_prediction.py [--designs 591 463] [--mass 1.0]

Test: fold the design (80 gsm A4), clamp the keel along its length (binder clip / two rulers), put a small weight
(default a 1 g paper clip) on the wing at the trailing-edge tip corner, measure how far that corner drops (ruler, or a
photo against a grid before/after). Self-weight is the same in both readings and cancels.
The model: linear statics, keel clamped (as in the aeroelastic model), point load at the node nearest the corner.
Also reports the corner drop for the load at the leading-edge wing tip and the first natural frequency (a flick test:
count the wing-tip vibration with a phone slow-motion video).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as spla

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from paperfold.model import PaperPlane  # noqa: E402
from paperfold.structure.shell import PaperShell  # noqa: E402
from paperfold.surrogate import db  # noqa: E402


def corner_nodes(X, side=1):
    """Trailing-edge tip corner (max x at the largest |y|) and leading-edge tip on one wing side."""
    y = side * X[:, 1]
    tipzone = y > y.max() - 0.012
    te = np.where(tipzone)[0][np.argmax(X[tipzone, 0])]
    le = np.where(tipzone)[0][np.argmin(X[tipzone, 0])]
    return te, le


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--designs", type=int, nargs="+", default=[591, 463])
    ap.add_argument("--mass", type=float, default=1.0, help="test weight [g]")
    a = ap.parse_args()
    P = a.mass * 1e-3 * 9.81
    out = {}
    for did in a.designs:
        d = db.get_design(did)
        plane = PaperPlane.from_params(d["params"])
        row = {}
        for model in ("v1", "v2", "v2b"):
            sh = PaperShell(plane, model=model)
            _, _, H = sh.energy_grad_hess(sh.X0)
            free = sh.free
            lu = spla.splu(H[free][:, free].tocsc())
            te, le = corner_nodes(sh.X0)
            res = {}
            for name, node in (("TE corner", te), ("LE tip", le)):
                f = np.zeros(3 * sh.n)
                f[3 * node + 2] = -P
                u = np.zeros(3 * sh.n)
                u[free] = lu.solve(f[free])
                res[f"load at {name}: drop [mm]"] = round(-u[3 * node + 2] * 1e3, 2)
            # first natural frequency (clamped keel)
            import scipy.sparse as sp
            M = sp.diags(np.repeat(sh.mass, 3)[free])
            w2 = spla.eigsh(H[free][:, free].tocsc(), k=2, M=M.tocsc(), sigma=-1e-6, which="LM")[0]
            res["f1 [Hz]"] = round(float(np.sqrt(max(w2.min(), 0)) / (2 * np.pi)), 1)
            res["corner at x,y [mm]"] = [round(float(v) * 1e3) for v in sh.X0[te, :2]]
            row[model] = res
            print(did, d["name"], model, res, flush=True)
        out[str(did)] = {"name": d["name"], **row}
    p = ROOT / "data" / "struct_dev" / "test_predictions.json"
    p.write_text(json.dumps(out, indent=1))
    print("wrote", p)


if __name__ == "__main__":
    main()
