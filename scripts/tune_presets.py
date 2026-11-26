"""Find the elevator deflection that trims each preset into a 5 m/s glide (elastic VLM)."""
import numpy as np
from paperfold.geometry.designs import PRESETS
from paperfold.model import PaperPlane
from paperfold.aero.aeroelastic import AeroelasticModel, ModalAeroelastic
from paperfold.aero.vlm import FlowCondition, RHO

def trim(name, el, V=5.0, **kw):
    p = PaperPlane.from_preset(name, elevator=el, **kw); W = p.mass * 9.81
    mm = ModalAeroelastic(AeroelasticModel(p), n_modes=10)
    al = np.arange(-2, 25, 0.5)
    r = [mm.solve(FlowCondition(V=V, alpha=a)).coeffs for a in al]
    cm = np.array([x["Cm"] for x in r]); cl = np.array([x["CL"] for x in r])
    need = 2 * W / (RHO * V * V * mm.m.rigid.S)
    i = np.where((cm[:-1] > 0) & (cm[1:] <= 0))[0]
    if not len(i): return None, need, cm[0]
    i = i[0]; f = cm[i] / (cm[i] - cm[i + 1])
    return cl[i] + f * (cl[i + 1] - cl[i]), need, al[i] + 0.5 * f

import sys
for name in sys.argv[1:] or PRESETS:
    best = None
    for el in (0, 1.5, 3, 4.5, 6, 8):
        cl, need, a = trim(name, el)
        print(f"  {name} elevator {el}: trimCL={cl} need={need:.3f} a={a}", flush=True)
        if cl is not None and (best is None or abs(cl - need) < abs(best[1] - need)):
            best = (el, cl, a)
    print(name, "BEST", best, flush=True)
