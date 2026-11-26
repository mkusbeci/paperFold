"""Quick offscreen render of a preset (dev helper)."""
import sys, time
import numpy as np
import pyvista as pv
from paperfold.model import PaperPlane

name = sys.argv[1] if len(sys.argv) > 1 else "dart"
out = sys.argv[2] if len(sys.argv) > 2 else f"data/render_{name}.png"
t = time.time()
p = PaperPlane.from_preset(name)
print("build s", round(time.time() - t, 2))
print(p.engine.summary())
print("links", len(p.links), "unreached", p.pose.unreached)
print("mesh V", p.mesh.V3.shape, "F", p.mesh.F.shape, "creases", len(p.mesh.crease_edges))
print("mass g", p.mass * 1e3, "cg", p.cg, "ext", p.extents())
V, F, fid, lay = p.render_mesh()
mesh = pv.PolyData(V, np.c_[np.full(len(F), 3), F].ravel())
mesh.cell_data["layer"] = lay
pl = pv.Plotter(off_screen=True, shape=(1, 3), window_size=(1800, 600))
for i, (pos, title) in enumerate([("iso", "iso"), ("xy", "top"), ("yz", "front")]):
    pl.subplot(0, i)
    pl.add_mesh(mesh, scalars="layer", show_edges=True, edge_color="gray", line_width=0.3, cmap="viridis")
    pl.add_axes()
    pl.add_text(title, font_size=10)
    if pos == "iso":
        pl.view_isometric(); pl.camera.azimuth = 180; pl.reset_camera()
    elif pos == "xy":
        pl.view_xy()
    else:
        pl.view_yz(negative=True)
pl.screenshot(out)
print("saved", out)
