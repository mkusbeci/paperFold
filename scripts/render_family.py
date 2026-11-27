import sys, numpy as np, pyvista as pv
from paperfold.model import PaperPlane
from paperfold.geometry.designs import build
items = [("nakamura", {}), ("wide_glider", {}), ("arrow", {"landscape": 1.0}), ("dart", {})]
pl = pv.Plotter(off_screen=True, shape=(2, 4), window_size=(2400, 1000))
for i, (n, kw) in enumerate(items):
    p = PaperPlane(build(n, **kw))
    print(n, kw, "mass %.2f g" % (p.mass*1e3), "span %.0f mm len %.0f" % (p.extents()["span"]*1e3, p.extents()["length"]*1e3), "cg %.0f" % (p.cg[0]*1e3), p.engine.summary()["warnings"], "unreached", p.pose.unreached)
    V, F, fid, lay = p.render_mesh()
    m = pv.PolyData(V, np.c_[np.full(len(F), 3), F].ravel())
    for r, view in ((0, "iso"), (1, "xy")):
        pl.subplot(r, i); pl.add_mesh(m, color="#f2efe6", show_edges=True, edge_color="gray", line_width=0.2); pl.add_text(f"{n} {kw}", font_size=9)
        pl.view_xy() if view == "xy" else (pl.view_isometric())
pl.screenshot("data/shots/families.png")
