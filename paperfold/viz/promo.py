"""Promotional video rendering of a simulated flight (PyVista off-screen -> MP4).

Writes to the promo folder (C:\\Users\\mkusb\\OneDrive\\paperFold by default):
  paperfold_<design>_<timestamp>.mp4   chase camera, trail, ground grid, HUD text
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ..aero.vlm import G2B


def _quat_R(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def render_flight_video(params, launch, wind, use_surrogate=True, name="", progress=None, fps=30,
                        size=(1920, 1080), out_dir=None, flex=1.0, slow=1.0) -> dict:
    import pyvista as pv
    from ..web import services as sv
    data = sv.run_flight(params, launch, wind, use_surrogate, save=False, design_name=name)
    T = data["traj"]
    t = np.array(T["t"])
    V0 = np.array(data["mesh"]["V"])
    F = np.array(data["mesh"]["F"])
    Phi = np.array(data["Phi"])         # (n,3,k)
    eta = np.array(data["eta"])
    cg = np.array(data["cg"])
    out_dir = Path(out_dir or sv.PROMO_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"paperfold_{(name or 'design').replace(' ', '_')}_{int(time.time())}.mp4"

    pv.OFF_SCREEN = True
    pl = pv.Plotter(off_screen=True, window_size=size)
    pl.set_background("#b5d6f0", top="#3a73b8")
    ground = pv.Plane(center=(15, 0, 0), direction=(0, 0, 1), i_size=60, j_size=30, i_resolution=60, j_resolution=30)
    pl.add_mesh(ground, color="#6a9a55", show_edges=True, edge_color="#86b06f", line_width=1)
    for i in range(0, 31, 5):
        pl.add_point_labels([[i, -2.2, 0.05]], [f"{i} m"], font_size=22, text_color="white", shape=None,
                            show_points=False, always_visible=True)
    faces = np.c_[np.full(len(F), 3), F].ravel()
    mesh = pv.PolyData(V0.copy(), faces)
    actor = pl.add_mesh(mesh, color="#fbf8ef", smooth_shading=False, specular=0.2)
    trail_pts = np.c_[T["x"], T["y"], T["h"]]
    hud = pl.add_text("", position="upper_left", font_size=14, color="white")
    pl.add_text(f"paperFold · {data['stats'].get('model', 'VLM')}", position="lower_right", font_size=10, color="white")
    pl.open_movie(str(path), framerate=fps, quality=8)
    t_end = t[-1] + 0.8
    frames = int(t_end * fps * slow)
    cam_pos = None
    trail_actor = None
    for k in range(frames):
        tk = min(k / (fps * slow), t[-1])
        i = int(np.clip(np.searchsorted(t, tk) - 1, 0, len(t) - 1))
        R = _quat_R(T["qw"][i], T["qx"][i], T["qy"][i], T["qz"][i])
        pos_ned = np.array([T["x"][i], T["y"][i], -T["h"][i]])
        U = (Phi @ eta[i]) * flex if len(eta) and Phi.size else 0.0
        Vb = (G2B @ ((V0 + U) - cg).T).T                  # geometry -> body about CG
        Ve = Vb @ R.T + pos_ned                           # body -> NED
        disp = np.c_[Ve[:, 0], Ve[:, 1], -Ve[:, 2]]       # NED -> x fwd, y right, z up
        mesh.points = disp
        P = np.array([T["x"][i], T["y"][i], T["h"][i]])
        want = P + np.array([-0.9, -0.55, 0.3])
        cam_pos = want if cam_pos is None else cam_pos + 0.12 * (want - cam_pos)
        pl.camera.position = cam_pos
        pl.camera.focal_point = P
        pl.camera.up = (0, 0, 1)
        if trail_actor is not None:
            pl.remove_actor(trail_actor)
        if i > 1:
            pts = trail_pts[:i + 1]
            trail_actor = pl.add_mesh(pv.lines_from_points(pts), color="#ffb547", line_width=3)
        hud.SetText(2, f"t {tk:4.2f} s   alt {T['h'][i]:4.2f} m   dist {np.hypot(T['x'][i], T['y'][i]):5.2f} m   "
                       f"V {T['V'][i]:4.2f} m/s   alpha {T['alpha'][i]:5.1f} deg")
        pl.write_frame()
        if progress and k % 10 == 0:
            progress(k / frames, f"frame {k}/{frames}")
    pl.close()
    return {"path": str(path), "frames": frames, "stats": data["stats"]}


def render_fold_video(params, name="", progress=None, fps=30, size=(1920, 1080), out_dir=None,
                      sec_per_fold=1.6, turntable_sec=6.0) -> dict:
    """Fold sequence on a table followed by a turntable of the finished airplane (MP4)."""
    import pyvista as pv
    from ..geometry.designs import build
    from ..geometry.kinematics import solve_pose
    from ..model import PaperPlane
    from ..web import services as sv
    plane = PaperPlane(build(sv.full_params(params)))
    eng, mesh = plane.engine, plane.mesh
    n_f = len(eng.fold_steps())
    out_dir = Path(out_dir or sv.PROMO_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"paperfold_fold_{(name or 'design').replace(' ', '_')}_{int(time.time())}.mp4"
    faces = np.c_[np.full(len(mesh.F), 3), mesh.F].ravel()
    # front / back colouring through per-cell normals is not available for a single surface: colour by layer
    layer = np.array([eng.facets[f].layer for f in mesh.tri_facet], float)
    pv.OFF_SCREEN = True
    pl = pv.Plotter(off_screen=True, window_size=size)
    pl.set_background("#20262e", top="#4a5a6c")
    table = pv.Plane(center=(0.105, 0.15, -0.004), direction=(0, 0, 1), i_size=0.6, j_size=0.6)
    table_actor = pl.add_mesh(table, color="#6b4f3a", ambient=0.3)
    poly = pv.PolyData(np.c_[mesh.V2, np.zeros(len(mesh.V2))], faces)
    poly.cell_data["layer"] = layer
    pl.add_mesh(poly, color="#fbf8ef", show_edges=False, specular=0.15, smooth_shading=False)
    edges_actor = None
    cap = pl.add_text("", position="upper_left", font_size=16, color="white")
    pl.add_text("paperFold - one A4 sheet, no glue", position="lower_right", font_size=11, color="white")
    pl.open_movie(str(path), framerate=fps, quality=8)
    frames_fold = int(sec_per_fold * fps * (n_f + 1))
    pl.camera_position = [(0.105, -0.32, 0.42), (0.105, 0.14, 0.0), (0, 0, 1)]
    steps = [eng.steps[k] for k in eng.fold_steps()]
    total = frames_fold + int(turntable_sec * fps)
    for k in range(frames_fold):
        p = (n_f + 1) * k / max(frames_fold - 1, 1)
        pose = solve_pose(eng, plane.design.root_pt, links=plane.links, progress=min(p, n_f))
        if p > n_f:   # open to final 3D angles
            f = min(1.0, p - n_f)
            ang = {s: 180 + (eng.steps[s].angle - 180) * f for s in eng.fold_steps()}
            pose = solve_pose(eng, plane.design.root_pt, links=plane.links, angles=ang, progress=n_f)
        poly.points = mesh.place(pose)
        i = min(int(p), n_f - 1)
        cap.SetText(2, f"step {i + 1}/{n_f}: {steps[i].name}" if p <= n_f else "shape: wings, dihedral, elevators")
        pl.write_frame()
        if progress and k % 10 == 0:
            progress(k / total, f"fold frame {k}")
    # turntable of the finished airplane in the flight frame
    poly.points = plane.mesh.place(plane.pose, plane.align)
    c = plane.mesh.V3.mean(0)
    nt = int(turntable_sec * fps)
    pl.remove_actor(cap)
    table_actor.SetVisibility(False)
    for k in range(nt):
        a = 2 * np.pi * k / nt
        pl.camera_position = [(c[0] + 0.38 * np.cos(a), c[1] + 0.38 * np.sin(a), c[2] + 0.18), tuple(c), (0, 0, 1)]
        pl.write_frame()
    pl.close()
    return {"path": str(path), "frames": total}
