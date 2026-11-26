"""Render a finished RANS case (PyVista, off-screen): Cp on the paper + velocity on cut planes."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..surrogate import db


def _find_vtk(d: Path, name: str):
    c = sorted((d / "postProcessing" / name).glob("*/*.vtk"))
    return c[-1] if c else None


def render_run(rid: int, size=(1400, 900)) -> Path | None:
    import pyvista as pv
    r = [x for x in db.runs() if x["id"] == rid]
    if not r or not r[0]["case_dir"]:
        return None
    d = Path(r[0]["case_dir"])
    out = d / "render.png"
    if out.exists():
        return out
    meta = json.loads((d / "case.json").read_text())
    V = meta["case"]["V"]
    q = 0.5 * V * V
    pv.OFF_SCREEN = True
    pl = pv.Plotter(off_screen=True, window_size=size, shape=(2, 2))
    vtk_dir = d / "VTK"
    patches = sorted(vtk_dir.rglob("paper*.vtk")) if vtk_dir.exists() else []
    title = f"run {rid}: alpha={meta['case']['alpha']:.1f}  beta={meta['case']['beta']:.1f}  V={V:.1f} m/s"
    for k, f in enumerate(patches[:2]):
        pl.subplot(0, k)
        m = pv.read(f)
        if "p" in m.array_names:
            m["Cp"] = m["p"] / q
            pl.add_mesh(m, scalars="Cp", cmap="coolwarm", clim=(-0.8, 0.5), show_scalar_bar=(k == 1),
                        scalar_bar_args={"title": "Cp", "color": "white"})
        pl.add_text(("side A " if k == 0 else "side B ") + "Cp" + ("   " + title if k == 0 else ""),
                    font_size=9, color="white")
        pl.set_background("#0b1016")
        pl.view_xy()
        pl.camera.zoom(1.3)
    outlines = [pv.read(f).extract_feature_edges(boundary_edges=True, feature_edges=False, manifold_edges=False)
                for f in patches[:1]]
    for k, (name, view, lab) in enumerate((("wingPlane", "xz", "|U|/V, slice through the wing"),
                                            ("wakePlane", "yz", "|U|/V behind the trailing edge (tip vortices)"))):
        pl.subplot(1, k)
        f = _find_vtk(d, name)
        if f:
            m = pv.read(f)
            if "U" in m.array_names:
                m["|U|/V"] = np.linalg.norm(m["U"], axis=1) / V
                c = np.array(meta["case"]["ref"]["cg"])
                m = m.clip_box([c[0] - 0.25, c[0] + 0.45, -0.2, 0.2, c[2] - 0.12, c[2] + 0.12], invert=False)
                pl.add_mesh(m, scalars="|U|/V", cmap="viridis", clim=(0.7, 1.2), show_scalar_bar=(k == 1),
                            scalar_bar_args={"title": "|U|/V", "color": "white"})
        for o in outlines:
            pl.add_mesh(o, color="white", line_width=1)
        pl.add_text(lab, font_size=9, color="white")
        pl.set_background("#0b1016")
        if view == "xz":
            pl.view_xz()
        else:
            pl.view_yz(negative=True)
        pl.camera.zoom(1.4)
    pl.screenshot(str(out))
    pl.close()
    return out
