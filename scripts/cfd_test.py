"""Dev helper: write + run one OpenFOAM case for a preset."""
import sys, time
import numpy as np
from paperfold.model import PaperPlane
from paperfold.aero.panels import envelope_surfaces, lattice
from paperfold.aero.vlm import VLM, FlowCondition
from paperfold.flight.aerotable import body_coeffs
from paperfold.cfd.openfoam import CFDCase, CFDSettings, write_case, lattice_triangles, run_case, read_forces, coefficients, mesh_stats
name, alpha = sys.argv[1], float(sys.argv[2])
n_iter = int(sys.argv[3]) if len(sys.argv) > 3 else 400
procs = int(sys.argv[4]) if len(sys.argv) > 4 else 16
p = PaperPlane.from_preset(name)
lat = lattice(envelope_surfaces(p), panel=0.008)
v = VLM(lat, ref_point=p.cg)
case = CFDCase(f"test_{name}_a{alpha:g}", V=5.0, alpha=alpha, beta=0.0, ref={"S": v.S, "b": v.b, "c": v.c, "cg": p.cg.tolist()},
               settings=CFDSettings(n_iter=n_iter, n_procs=procs))
d = write_case(f"data/cfd/{case.name}", lattice_triangles(lat.P), case)
t = time.time(); r = run_case(d); print("run ok", r["ok"], round(time.time() - t, 1), "s"); print(r["status"])
print(mesh_stats(d))
f = read_forces(d)
if f is not None:
    c = coefficients(case, f)
    r0 = v.solve(FlowCondition(V=5, alpha=alpha))
    print("CFD :", {k: round(x, 4) for k, x in c.items()})
    print("VLM : CL %.4f CD %.4f Cm %.4f" % (r0.CL, r0.CD, r0.Cm))
