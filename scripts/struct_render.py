"""Render v1 vs v2 deformed shapes (coupled static aeroelastic solution, alpha 8, 5 m/s) for the review.

    uv run python scripts/struct_render.py [--designs 591 463] [--scale 5]

Needs data/struct_dev/U_<id>.npz from scripts/struct_modal_conv.py --save. Output PNGs in data/struct_dev/ and
OneDrive archive/human_in_the_loop/07_structural_model_review/.
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pyvista as pv
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paperfold.viz import overlay as ov  # noqa: E402

ARCH = Path(r"C:\Users\mkusb\OneDrive\paperFold\archive\human_in_the_loop\07_structural_model_review")
NAMES = {591: "champion (Nakamura lock, design 591)", 463: "classic arrow (design 463)"}


def panel(X0, F, U, scale, title, clim, size=(900, 700)):
    pl = pv.Plotter(off_screen=True, window_size=size)
    pl.set_background("#0b1016", top="#1d2836")
    faces = np.c_[np.full(len(F), 3), F].ravel()
    m0 = pv.PolyData(X0, faces)
    m = pv.PolyData(X0 + scale * U, faces)
    m["|u| mm"] = np.linalg.norm(U, axis=1) * 1e3
    pl.add_mesh(m0, color="#9aa7b4", opacity=0.18)
    pl.add_mesh(m, scalars="|u| mm", cmap="inferno", clim=clim, smooth_shading=True,
                scalar_bar_args={"title": "|u| [mm]", "color": "white", "vertical": True, "position_x": 0.86,
                                 "position_y": 0.15, "height": 0.6, "title_font_size": 16, "label_font_size": 13})
    c = X0.mean(0)
    L = np.ptp(X0[:, 0])
    pl.camera_position = [tuple(c + L * np.array([1.25, -1.35, 0.85])), tuple(c), (0, 0, 1)]
    pl.camera.view_angle = 30
    img = pl.screenshot(return_img=True)
    pl.close()
    im = Image.fromarray(img)
    ov.draw_text(im, title, (24, 18, size[0] - 24, 90), 26, ov.FG, bold=True, max_lines=2)
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--designs", type=int, nargs="+", default=[591, 463])
    ap.add_argument("--scale", type=float, default=5.0)
    a = ap.parse_args()
    ARCH.mkdir(parents=True, exist_ok=True)
    for did in a.designs:
        d = np.load(ROOT / "data" / "struct_dev" / f"U_{did}.npz")
        mx = max(np.linalg.norm(d["v1_full"], axis=1).max(), np.linalg.norm(d["v2_full"], axis=1).max()) * 1e3
        row = []
        for model, lab in (("v1", "v1 (current): membrane x0.01, glued layers, D x10"),
                           ("v2", "v2: full membrane, contact layers, measured D")):
            U = d[f"{model}_full"]
            row.append(panel(d[f"{model}_X0"], d[f"{model}_F"], U, a.scale,
                             f"{lab}\nmax {np.linalg.norm(U, axis=1).max() * 1e3:.1f} mm  (shown x{a.scale:g})",
                             (0, mx)))
        img = np.concatenate(row, axis=1)
        band = Image.new("RGB", (img.shape[1], 70), (8, 12, 17))
        ov.draw_text(band, f"{NAMES.get(did, did)}: static aeroelastic deformation at α = 8°, V = 5 m/s",
                     (24, 14, img.shape[1] - 24, 64), 28, ov.ACCENT, bold=True)
        out = np.concatenate([np.asarray(band), img], axis=0)
        p = ROOT / "data" / "struct_dev" / f"deformation_v1_v2_{did}.png"
        Image.fromarray(out).save(p)
        shutil.copy(p, ARCH / p.name)
        print("wrote", p)


if __name__ == "__main__":
    main()
