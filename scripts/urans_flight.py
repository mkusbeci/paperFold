"""A full free flight with unsteady RANS + aeroelastics + 6-DOF (one throw), coupled in 10 ms chunks.

    uv run python scripts/urans_flight.py --design 591 --structure v1 [--throw 0] [--chunk 0.01] [--tmax 4]
                                          [--out data/urans_flight/591_v1] [--procs 12] [--resume]

1. steady RANS on the elastically deformed shape at the launch condition (same pipeline as the study's CFD runs);
2. transient case from it (paperfold.cfd.urans: body-fixed mesh, MRF rotation about the CG, mesh motion);
3. per chunk: far field = relative wind -V_cg (body), MRF rate ramped from the current to the predicted body rate,
   paper displacement from the structure -> URANS -> rigid-body integration (RK4, 1 ms) with the CFD force/moment
   history of every time step -> quasi-static elastic update from the CFD surface pressure (modal model of the
   chosen structural model, inertia relief, under-relaxed) -> next chunk.
The rigid body has the bare paper mass and inertia: the URANS forces contain the fluid's added-mass reaction.
The initial elastic shape is the modal (VLM) solution at launch; during flight the shape changes with the CFD loads
(eta = eta_launch + Omega^-2 (Q_cfd(t) - Q_cfd(0))). Results: <out>/flight.json (one record per chunk).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

G = 9.81
RHO = 1.204
G2B = np.diag([-1.0, 1.0, -1.0])


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


class Coupled:
    def __init__(self, a):
        os.environ["PAPERFOLD_STRUCTURE"] = a.structure          # read by every PaperShell built from here on
        from paperfold import study
        from paperfold.surrogate import db
        from paperfold.surrogate import pipeline as pl
        self.a = a
        self.out = Path(a.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.params = db.get_design(a.design)["params"]
        self.plane, self.am, self.mm = pl.lofi_model(self.params)
        self.throw = dict(study.THROWS[a.throw])
        if getattr(a, "height", None):                          # e.g. a 10 m tower throw
            self.throw["height"] = float(a.height)
        self.m = float(self.plane.mass)
        self.I = G2B @ self.plane.inertia @ G2B.T
        self.Iinv = np.linalg.inv(self.I)
        self.cg = np.asarray(self.plane.cg, float)
        # added (apparent) mass / inertia, body axes - the same thin-plate estimate as the flight tables. Used only to
        # stabilise the partitioned coupling (added-mass partitioned scheme): it sits on the left-hand side of the
        # rigid-body equations and the same estimate times the prescribed acceleration is added to the CFD force,
        # which contains the fluid's true added-mass reaction to that acceleration.
        RHO_ = 1.204
        c, b = self.am.ref["c_ref"], self.am.ref["b_ref"]
        ma = np.array([0.0, 0.0, RHO_ * np.pi / 4 * c * c * b, RHO_ * np.pi / 128 * b ** 4 * c * 0.5,
                       RHO_ * np.pi / 128 * c ** 4 * b, 0.0])
        keel = sum(sf.poly.area for sf in self.am.surfaces if abs(sf.normal[1]) > 0.9)
        if keel > 0:
            L_ = max(float(np.ptp(self.am.lat0.P[..., 0])), 1e-3)
            ma[1] = RHO_ * np.pi / 4 * (keel / L_) ** 2 * L_
        self.ma = ma
        Ma = np.diag(ma)
        am_file = Path(a.out) / "added_mass.json"
        if am_file.exists():                 # heave / pitch block identified with the URANS case itself
            am = json.loads(am_file.read_text())
            Ma[2, 2] = 0.5 * (am["heave"]["m_ww_kg"] + am["heave"]["m_ww_from_end_kg"])
            Ma[4, 4] = 0.5 * (am["pitch"]["I_qq_kgm2"] + am["pitch"]["I_qq_from_end"])
            Ma[2, 4] = Ma[4, 2] = 0.5 * (am["heave"]["m_qw_kgm"] + am["pitch"]["m_wq_kgm"])
            print("added mass from CFD: m_ww %.3g kg, I_qq %.3g kg m2, m_wq %.3g kg m" % (Ma[2, 2], Ma[4, 4], Ma[2, 4]))
        self.Ma = Ma
        Mrb = np.zeros((6, 6))
        Mrb[:3, :3] = self.m * np.eye(3)
        Mrb[3:, 3:] = self.I
        self.Mtot_inv = np.linalg.inv(Mrb + Ma)

    # ------------------------------------------------------------------ setup
    def build(self):
        from paperfold.aero.panels import deflect_flaps
        from paperfold.aero.vlm import FlowCondition
        from paperfold.cfd import openfoam as of
        from paperfold.cfd import urans
        from paperfold.surrogate import pipeline as pl
        th = self.throw
        V0, a0 = th["speed"], th["pitch"]                      # released level: alpha = pitch
        steady = self.out / "steady"
        if not (steady / "status.txt").exists() or "done" not in (steady / "status.txt").read_text():
            lofi, lat, ref = pl.lofi_eval(self.params, a0, 0.0, V0, True)
            P0 = deflect_flaps(self.am.lat0, lat.P)
            case = of.CFDCase("steady", V=V0, alpha=a0, beta=0.0, ref=ref,
                              settings=of.CFDSettings(n_procs=self.a.procs, n_iter=600),
                              meta={"design": self.a.design, "structure": self.a.structure, "purpose": "urans_flight"})
            of.write_case(steady, of.lattice_triangles(P0), case)
            np.save(steady / "lattice_P0.npy", P0)
            print("steady RANS at launch ...", flush=True)
            res = of.run_case(steady)
            if not res["ok"]:
                raise RuntimeError(f"steady case failed: {res}")
        meta = json.loads((steady / "case.json").read_text())
        mr = self.mm.solve(FlowCondition(V=V0, alpha=a0))
        self.eta_launch = mr.eta.copy()
        self.P0 = np.load(steady / "lattice_P0.npy")
        cfd_dir = self.out / "urans"
        if not cfd_dir.exists():
            urans.setup(steady, cfd_dir, cg=meta["case"]["ref"]["cg"], U0=meta["U"], n_procs=self.a.procs)
        self.case = cfd_dir
        self._tri_maps = {}
        T = np.concatenate([self.P0[:, [0, 1, 2]], self.P0[:, [0, 2, 3]]])
        area = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
        self.tri_ok = np.where(area > 1e-12)[0]
        from scipy.spatial import cKDTree
        self.tri_tree = cKDTree(T[self.tri_ok].mean(1))
        self.T0 = T
        self.panel_tree = cKDTree(self.P0.mean(1))

    # ------------------------------------------------------------------ structure <-> CFD maps
    def _bary(self, X):
        key = (len(X), float(X[0, 0]), float(X[-1, 2]))
        if key in self._tri_maps:
            return self._tri_maps[key]
        from paperfold.structure.shell import _closest_bary
        _, cand = self.tri_tree.query(X, k=min(8, len(self.tri_ok)))
        tri = np.zeros(len(X), int)
        W = np.zeros((len(X), 3))
        for i, x in enumerate(X):
            best = None
            for c in np.atleast_1d(cand[i]):
                t = self.tri_ok[c]
                w, d = _closest_bary(x, self.T0[t])
                if best is None or d < best[0]:
                    best = (d, t, w)
            tri[i], W[i] = best[1], best[2]
        self._tri_maps[key] = (tri, W)
        return tri, W

    def lattice_disp(self, U):
        from paperfold.aero.panels import deflect_flaps
        P = deflect_flaps(self.am.lat0, self.am.displaced_lattice(U).P)
        dP = P - self.P0
        return np.concatenate([dP[:, [0, 1, 2]], dP[:, [0, 2, 3]]])

    def point_disp_fn(self, U):
        dT = self.lattice_disp(U)

        def f(X):
            tri, W = self._bary(X)
            return (W[:, :, None] * dT[tri]).sum(1)
        return f

    def cfd_modal_force(self, t_dir):
        """Generalised forces Q = Phi^T f (inertia relief) from the CFD paper pressure at the chunk end."""
        import pyvista as pv
        base = self.case / "postProcessing" / "paperSurface"
        d = max((p for p in base.iterdir() if p.is_dir()), key=lambda p: float(p.name))
        pf = np.zeros((len(self.P0), 3))
        Ftot = np.zeros(3)
        for name in ("paper.vtk", "paperSlave.vtk"):
            f = d / name
            if not f.exists():
                continue
            s = pv.read(str(f))
            s = s.compute_cell_sizes(length=False, volume=False)
            n = s.compute_normals(cell_normals=True, point_normals=False, auto_orient_normals=False,
                                  consistent_normals=False, split_vertices=False)["Normals"]
            p = np.asarray(s.cell_data["p"])
            Fc = RHO * p[:, None] * np.asarray(s.cell_data["Area"])[:, None] * n
            _, idx = self.panel_tree.query(s.cell_centers().points)
            np.add.at(pf, idx, Fc)
            Ftot += Fc.sum(0)
        f = self.am.nodal_loads(pf)
        f = f - self.am.shell.mass[:, None] * (f.sum(0) / self.am.shell.mass.sum())[None, :]
        return self.mm.Phi.T @ f.ravel(), Ftot

    # ------------------------------------------------------------------ rigid body
    def rb_deriv(self, s, Fb, Mb, a_presc, wd_presc):
        vb, q, w = s[3:6], s[6:10], s[10:13]
        from paperfold.flight.sim import quat_to_R
        R = quat_to_R(q)
        g_b = R.T @ np.array([0, 0, G])
        # added-mass partitioned scheme: (M_rb + M_a) acc = F_cfd + M_a acc_prescribed + ...
        rhs = np.r_[Fb + self.m * (g_b - np.cross(w, vb)), Mb - np.cross(w, self.I @ w)]
        rhs = rhs + self.Ma @ np.r_[a_presc, wd_presc]
        acc = self.Mtot_inv @ rhs
        dv, dw = acc[:3], acc[3:]
        dq = 0.5 * quat_mul(q, np.r_[0.0, w])
        return np.r_[R @ vb, dv, dq, dw]

    def integrate(self, s, tf, Fg, Mg, t0, t1, a_presc, wd_presc, h=1e-3):
        """RK4 over [t0, t1] with the CFD force / moment history (geometry axes about the CG) interpolated in time."""
        def FM(t):
            F = np.array([np.interp(t, tf, Fg[:, k]) for k in range(3)])
            M = np.array([np.interp(t, tf, Mg[:, k]) for k in range(3)])
            return G2B @ F, G2B @ M
        n = max(1, int(round((t1 - t0) / h)))
        h = (t1 - t0) / n
        t = t0
        for _ in range(n):
            k1 = self.rb_deriv(s, *FM(t), a_presc, wd_presc)
            k2 = self.rb_deriv(s + 0.5 * h * k1, *FM(t + 0.5 * h), a_presc, wd_presc)
            k3 = self.rb_deriv(s + 0.5 * h * k2, *FM(t + 0.5 * h), a_presc, wd_presc)
            k4 = self.rb_deriv(s + h * k3, *FM(t + h), a_presc, wd_presc)
            s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            s[6:10] /= np.linalg.norm(s[6:10])
            t += h
        return s

    # ------------------------------------------------------------------ flight
    def run(self):
        from paperfold.cfd import urans
        from paperfold.flight.sim import euler_to_quat, quat_to_euler
        a = self.a
        self.build()
        log_path = self.out / "flight.json"
        st = json.loads(log_path.read_text()) if (a.resume and log_path.exists()) else None
        if st:
            rec = st["records"]
            s = np.array(st["state"])
            eta = np.array(st["eta"])
            Q0 = np.array(st["Q0"]) if st.get("Q0") is not None else None
            dw_prev = np.array(st["dw_prev"])
            dv_prev = np.array(st.get("dv_prev", [0.0, 0.0, 0.0]))
            v_cfd, w_cfd = np.array(st["v_cfd"]), np.array(st["w_cfd"])
            Vsrc = np.array(st["Vsrc"])
            t = float(st["t"])
        else:
            th = self.throw
            q0 = euler_to_quat(0.0, np.radians(th["pitch"]), 0.0)
            th_ = np.radians(th["pitch"])                       # released level: alpha = pitch (as FlightSim)
            s = np.r_[0.0, 0.0, -th["height"], th["speed"] * np.cos(th_), 0.0, th["speed"] * np.sin(th_), q0,
                      0.0, 0.0, 0.0]
            eta = self.eta_launch.copy()
            Q0, rec, dw_prev, t = None, [], np.zeros(3), float(urans.latest_time(self.case))
            dv_prev = np.zeros(3)
            v_cfd, w_cfd = s[3:6].copy(), s[10:13].copy()       # motion prescribed to the CFD (continuous)
            Vsrc = np.zeros(3)                                   # running value of the frame-acceleration table
        U_struct = (self.mm.Phi @ eta).reshape(-1, 3)
        while t < a.tmax - 1e-9 and -s[2] > 0.0:
            t1 = round(t + a.chunk, 9)
            tdir = urans.latest_time(self.case)
            vb, w = s[3:6], s[10:13]
            # the CFD motion is continuous: it starts where the last chunk's prescription ended and ramps to the
            # predicted rigid-body state (a jump at a chunk boundary is an added-mass impulse - unstable for paper)
            v_tgt, w_tgt = vb + dv_prev * a.chunk, w + dw_prev * a.chunk
            urans.set_farfield_ramp(self.case, tdir, [(t, -(G2B @ v_cfd)), (t1, -(G2B @ v_tgt))])
            w0g, w1g = G2B @ w_cfd, G2B @ w_tgt
            lat_ = np.abs(w0g[[0, 2]]).max() + np.abs(w1g[[0, 2]]).max()
            wm = 0.5 * (w0g + w1g)
            axis = (wm / np.linalg.norm(wm)) if lat_ > 1e-3 and np.linalg.norm(wm) > 1e-6 else np.array([0.0, 1.0, 0.0])
            urans.set_mrf_table(self.case, axis, [(t, float(w0g @ axis)), (t1, float(w1g @ axis))])
            a_presc, wd_presc = (v_tgt - v_cfd) / a.chunk, (w_tgt - w_cfd) / a.chunk
            # uniform frame acceleration so the interior flow follows the relative wind: dU_far/dt + Omega x U_far
            Uf0, Uf1 = -(G2B @ v_cfd), -(G2B @ v_tgt)
            S = (Uf1 - Uf0) / a.chunk + np.cross(0.5 * (w0g + w1g), 0.5 * (Uf0 + Uf1))
            urans.set_frame_acceleration(self.case, [(t, Vsrc), (t1, Vsrc + S * a.chunk)])
            Vsrc = Vsrc + S * a.chunk
            urans.set_paper_displacement(self.case, tdir, self.point_disp_fn(U_struct - (self.mm.Phi @ self.eta_launch).reshape(-1, 3)))
            r = urans.run_chunk(self.case, t1, n_procs=a.procs)
            if r["rc"] != 0:
                raise RuntimeError(f"URANS chunk failed at t = {t:.4f} (see {self.case}/log.foamRun)")
            f = urans.read_chunk_forces(self.case, t)
            w_before, v_before = s[10:13].copy(), s[3:6].copy()
            s = self.integrate(s, f["t"], f["F"], f["M"], t, t1, a_presc, wd_presc)
            v_cfd, w_cfd = v_tgt, w_tgt
            dw_prev = (s[10:13] - w_before) / a.chunk
            dv_prev = (s[3:6] - v_before) / a.chunk
            # quasi-static elastic update from the CFD surface pressure
            Q, Fp = self.cfd_modal_force(urans.latest_time(self.case))
            if Q0 is None:
                Q0 = Q.copy()
            eta_t = self.eta_launch + (Q - Q0) / self.mm.w2
            if not a.frozen_structure:
                eta = eta + a.relax * (eta_t - eta)
            U_struct = (self.mm.Phi @ eta).reshape(-1, 3)
            dmax = float(np.linalg.norm(U_struct, axis=1).max())
            if dmax > 0.02:                                        # same cap as the modal model
                eta *= 0.02 / dmax
                U_struct *= 0.02 / dmax
            t = t1
            vb, w = s[3:6], s[10:13]
            V = float(np.linalg.norm(vb))
            roll, pitch, yaw = quat_to_euler(s[6:10])
            qS = 0.5 * RHO * V * V * self.am.ref["S_ref"]
            Fm = G2B @ f["F"][len(f["t"]) // 2:].mean(0)
            Mm = G2B @ f["M"][len(f["t"]) // 2:].mean(0)
            al = np.arctan2(vb[2], vb[0])
            CL = (-Fm[2] * np.cos(al) + Fm[0] * np.sin(al)) / qS
            CD = (-Fm[0] * np.cos(al) - Fm[2] * np.sin(al)) / qS
            rec.append({"t": t, "x": float(s[0]), "y": float(s[1]), "h": float(-s[2]), "V": V,
                        "alpha": float(np.degrees(al)), "beta": float(np.degrees(np.arcsin(np.clip(vb[1] / V, -1, 1)))),
                        "pitch": float(np.degrees(pitch)), "roll": float(np.degrees(roll)), "yaw": float(np.degrees(yaw)),
                        "q": float(np.degrees(w[1])), "CL": float(CL), "CD": float(CD),
                        "Cm": float(Mm[1] / (qS * self.am.ref["c_ref"])), "defl_mm": dmax * 1e3,
                        "Fp_check": [float(x) for x in Fp], "F_cfd": [float(x) for x in f["F"][-1]],
                        "steps": int(len(f["t"])), "wall": round(r["wall"], 1),
                        "energy": float(G * (-s[2]) + 0.5 * V * V)})
            log_path.write_text(json.dumps({"design": a.design, "structure": a.structure, "throw": self.throw,
                                            "chunk": a.chunk, "records": rec, "state": s.tolist(), "eta": eta.tolist(),
                                            "Q0": Q0.tolist(), "dw_prev": dw_prev.tolist(), "dv_prev": dv_prev.tolist(),
                                            "v_cfd": v_cfd.tolist(), "w_cfd": w_cfd.tolist(), "Vsrc": Vsrc.tolist(),
                                            "t": t}, indent=0))
            if abs(t / 0.1 - round(t / 0.1)) < 1e-6:            # checkpoint every 0.1 s (CFD state + flight state)
                import shutil
                ck = self.out / "ckpt" / f"{t:.2f}"
                tdn = urans.latest_time(self.case)
                for pd in urans.processor_dirs(self.case):
                    shutil.copytree(pd / tdn, ck / pd.name / tdn, dirs_exist_ok=True)
                shutil.copy(log_path, ck / "flight.json")
            # prune old time directories: every restart scans them (over /mnt/d), and 400 of them made the chunks
            # 2-3x slower (ClockTime 110 s vs ExecutionTime 22 s); the restart only needs the latest one
            import shutil
            for pd in urans.processor_dirs(self.case):
                for td in pd.iterdir():
                    try:
                        tv = float(td.name)
                    except ValueError:
                        continue
                    if td.is_dir() and 0.0 < tv < t - 0.045:
                        shutil.rmtree(td, ignore_errors=True)
            e = rec[-1]
            print(f"t {t:6.3f}  x {e['x']:6.2f} h {e['h']:5.2f}  V {V:5.2f}  alpha {e['alpha']:6.2f}  pitch {e['pitch']:6.2f} "
                  f"q {e['q']:7.1f}  CL {CL:6.3f} CD {CD:6.3f}  defl {dmax * 1e3:5.2f} mm  [{r['wall']:.0f} s]",
                  flush=True)
        print("FLIGHT DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", type=int, default=591)
    ap.add_argument("--structure", default="v1")
    ap.add_argument("--throw", type=int, default=0)
    ap.add_argument("--chunk", type=float, default=0.01)
    ap.add_argument("--tmax", type=float, default=4.0)
    ap.add_argument("--height", type=float, default=None, help="release height (m), default the throw's 1.8 m")
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--out", default="")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--frozen-structure", action="store_true", help="keep the launch shape (rigid flight test)")
    ap.add_argument("--relax", type=float, default=0.5, help="under-relaxation of the quasi-static elastic update")
    a = ap.parse_args()
    if not a.out:
        a.out = str(ROOT / "data" / "urans_flight" / (f"{a.design}_{a.structure}_throw{a.throw}"
                                                      + (f"_h{a.height:g}" if a.height else "")))
    Coupled(a).run()


if __name__ == "__main__":
    main()
