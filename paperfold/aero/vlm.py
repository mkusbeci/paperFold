"""Vortex lattice method for folded paper airplanes (low-fidelity aerodynamics).

* Vortex rings on a quad lattice (``panels.lattice``), 1/4-3/4 rule.
* Trailing wakes from every trailing-edge ring (straight, along +x body axis by
  default so that the influence matrix is independent of the flow angles and
  can be LU-factorised once per geometry).
* Forces by Kutta-Joukowski on every bound segment using the full local
  velocity (freestream + rotation + induced), giving lift, induced drag,
  side force and all moments.
* Polhamus / Lamar suction analogy on free leading and side edges: paper has
  razor-sharp edges, so leading-edge suction is not realised as thrust but
  as a separated edge vortex producing extra normal force ("vortex lift").
* Skin friction drag from a flat-plate law on both sides of every panel.

Frames: geometry frame (x aft, y right, z up) for all vectors.  The body
frame used by the flight dynamics (x fwd, y right, z down) is obtained with
``G2B`` (rotation by pi about y).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from shapely.geometry import Polygon
from shapely.ops import unary_union

from .panels import Lattice

RHO = 1.204          # kg/m^3, air at 20 C
NU = 1.516e-5        # m^2/s
G2B = np.diag([-1.0, 1.0, -1.0])   # geometry -> body (and back, it is its own inverse)


def biot_savart(P: np.ndarray, A: np.ndarray, B: np.ndarray, core: float = 1e-4) -> np.ndarray:
    """Velocity induced at points P (M,3) by unit-strength segments A->B (K,3). Returns (M,K,3)."""
    r1 = P[:, None, :] - A[None, :, :]
    r2 = P[:, None, :] - B[None, :, :]
    r0 = (B - A)[None, :, :]
    cr = np.cross(r1, r2)
    cr2 = (cr ** 2).sum(-1)
    n1 = np.linalg.norm(r1, axis=-1)
    n2 = np.linalg.norm(r2, axis=-1)
    l0sq = (r0 ** 2).sum(-1)
    denom = cr2 + (core ** 2) * l0sq
    with np.errstate(divide="ignore", invalid="ignore"):
        k = ((r0 * (r1 / np.maximum(n1, 1e-12)[..., None] - r2 / np.maximum(n2, 1e-12)[..., None])).sum(-1)) / denom
    k = np.where((n1 < 1e-10) | (n2 < 1e-10) | (denom < 1e-30) | ~np.isfinite(k), 0.0, k)
    return (k / (4 * np.pi))[..., None] * cr


@dataclass
class FlowCondition:
    V: float = 5.0            # m/s airspeed
    alpha: float = 5.0        # deg
    beta: float = 0.0         # deg
    p: float = 0.0            # rad/s body rates (x fwd, y right, z down)
    q: float = 0.0
    r: float = 0.0
    rho: float = RHO

    def U_geom(self) -> np.ndarray:
        a, b = np.radians(self.alpha), np.radians(self.beta)
        return self.V * np.array([np.cos(a) * np.cos(b), -np.sin(b), np.sin(a) * np.cos(b)])

    def omega_geom(self) -> np.ndarray:
        return G2B @ np.array([self.p, self.q, self.r])


@dataclass
class AeroResult:
    cond: FlowCondition
    F: np.ndarray             # total force, geometry frame (N)
    M: np.ndarray             # moment about ref point, geometry frame (N m)
    CL: float
    CD: float
    CY: float
    Cl: float                 # body-axis rolling moment coeff
    Cm: float                 # pitching
    Cn: float                 # yawing
    CDi: float
    CDf: float
    CL_vortex: float
    gamma: np.ndarray
    dCp: np.ndarray           # pressure jump per panel (lower - upper, along +n)
    panel_force: np.ndarray   # (N,3)
    ref: dict = field(default_factory=dict)

    @property
    def LD(self):
        return self.CL / self.CD if self.CD > 0 else np.nan

    def as_dict(self) -> dict:
        return {k: float(getattr(self, k)) for k in ("CL", "CD", "CY", "Cl", "Cm", "Cn", "CDi", "CDf", "CL_vortex")} | {
            "LD": float(self.LD), "alpha": self.cond.alpha, "beta": self.cond.beta, "V": self.cond.V}


class VLM:
    def __init__(self, lat: Lattice, ref_point: np.ndarray, S_ref: float | None = None, b_ref: float | None = None,
                 c_ref: float | None = None, wake_length: float = 30.0, wake_dir=(1.0, 0.0, 0.0),
                 cf_factor: float = 1.6, suction_analogy: bool = True, core: float = 5e-4):
        self.lat = lat
        self.ref = np.asarray(ref_point, float)
        self.cf_factor = cf_factor
        self.suction = suction_analogy
        self.core = core
        self.wake_dir = np.asarray(wake_dir, float) / np.linalg.norm(wake_dir)
        self.wake_length = wake_length
        S, b, c, L = reference_geometry(lat)
        self.S = S_ref or S
        self.b = b_ref or b
        self.c = c_ref or c
        self.length = L
        self._build()

    # ------------------------------------------------------------------ setup
    def _segments(self):
        lat = self.lat
        R = lat.R
        A, B, owner, kind = [], [], [], []
        for s in range(4):
            A.append(R[:, s])
            B.append(R[:, (s + 1) % 4])
            owner.append(np.arange(lat.N))
            kind.append(np.full(lat.N, s))
        te = np.where(lat.te)[0]
        w = self.wake_dir * self.wake_length
        # wake ring: R3->R2 (cancels TE), R2->R2+w, R2+w->R3+w, R3+w->R3
        W0, W1 = R[te, 3], R[te, 2]
        for a_, b_ in ((W0, W1), (W1, W1 + w), (W1 + w, W0 + w), (W0 + w, W0)):
            A.append(a_)
            B.append(b_)
            owner.append(te)
            kind.append(np.full(len(te), 9))
        return np.vstack(A), np.vstack(B), np.concatenate(owner), np.concatenate(kind)

    def _build(self):
        lat = self.lat
        self.sA, self.sB, self.sOwner, self.sKind = self._segments()
        N = lat.N
        Vind = biot_savart(lat.C, self.sA, self.sB, self.core)          # (N, Ks, 3)
        Vn = (Vind * lat.n[:, None, :]).sum(-1)                           # (N, Ks)
        AIC = np.zeros((N, N))
        np.add.at(AIC.T, self.sOwner, Vn.T)
        self.AIC = AIC
        self.lu = lu_factor(AIC)
        # bound segments carrying force: the 4 ring segments, except TE segment of TE rings
        mask = (self.sKind < 4) & ~((self.sKind == 2) & lat.te[self.sOwner])
        self.fseg = np.where(mask)[0]
        mids = 0.5 * (self.sA[self.fseg] + self.sB[self.fseg])
        self.fmid = mids
        self.fl = self.sB[self.fseg] - self.sA[self.fseg]
        Vm = biot_savart(mids, self.sA, self.sB, self.core)               # (Kf, Ks, 3)
        # induced velocity at force midpoints per unit ring circulation: (Kf, N, 3)
        Wm = np.zeros((len(mids), N, 3))
        for d in range(3):
            tmp = np.zeros((N, len(mids)))
            np.add.at(tmp, self.sOwner, Vm[:, :, d].T)
            Wm[:, :, d] = tmp.T
        self.Wm = Wm

    # ------------------------------------------------------------------ solve
    def solve(self, cond: FlowCondition) -> AeroResult:
        lat = self.lat
        U0 = cond.U_geom()
        om = cond.omega_geom()
        Uc = U0[None, :] - np.cross(om[None, :], lat.C - self.ref)
        rhs = -(Uc * lat.n).sum(1)
        gam = lu_solve(self.lu, rhs)
        # local velocity at force segments
        Um = U0[None, :] - np.cross(om[None, :], self.fmid - self.ref) + np.einsum("knd,n->kd", self.Wm, gam)
        owner = self.sOwner[self.fseg]
        kind = self.sKind[self.fseg]
        G = gam[owner]
        Fs = cond.rho * G[:, None] * np.cross(Um, self.fl)               # (Kf,3)

        CLv_force = np.zeros(3)
        Fs_raw = Fs.copy()
        if self.suction:
            # Paper has razor-sharp edges: no leading-edge thrust anywhere.  On every leading / side
            # edge the in-plane (suction) component of the segment force is removed; on *free* edges
            # it reappears as normal force (Polhamus / Lamar vortex-lift analogy).
            n_o = lat.n[owner]
            edge = (kind == 0) & (lat.row[owner] == 0)
            edge |= (kind == 3) & lat.free_side_l[owner]
            edge |= (kind == 1) & lat.free_side_r[owner]
            free = ((kind == 0) & lat.free_le[owner]) | ((kind == 3) & lat.free_side_l[owner]) |                    ((kind == 1) & lat.free_side_r[owner])
            if edge.any():
                Fn = (Fs[edge] * n_o[edge]).sum(1)
                Ft = Fs[edge] - Fn[:, None] * n_o[edge]
                cen = lat.R[owner[edge]].mean(1)
                out = self.fmid[edge] - cen
                out -= (out * n_o[edge]).sum(1)[:, None] * n_o[edge]
                suction = (Ft * out).sum(1) > 0
                mag = np.linalg.norm(Ft, axis=1)
                sgn = np.sign(Fn + 1e-30)
                newF = Fs[edge].copy()
                fr = free[edge]
                rot = suction & fr
                rem = suction & ~fr
                newF[rot] = (Fn[rot] + sgn[rot] * mag[rot])[:, None] * n_o[edge][rot]
                newF[rem] = Fn[rem][:, None] * n_o[edge][rem]
                CLv_force = (newF[rot] - Fs[edge][rot]).sum(0)
                Fs[edge] = newF
        # per-panel force (sum of its own segments)
        panel_F = np.zeros((lat.N, 3))
        np.add.at(panel_F, owner, Fs)
        # Induced drag from the Trefftz plane (far field, >= 0, robust for non-planar folded shapes);
        # the near-field Kutta-Joukowski drag of strongly non-planar lattices is unreliable (it can
        # even produce thrust).  Replace the drag-direction component of the inviscid force with it.
        e_D0 = U0 / np.linalg.norm(U0)
        Di = self.trefftz_drag(gam, cond.rho)
        # sharp edges: suction that is not realised (removed / rotated to vortex lift) adds drag
        D_edge = float((Fs - Fs_raw).sum(0) @ e_D0)
        dDrag = Di + max(D_edge, 0.0) - panel_F.sum(0) @ e_D0
        w_area = lat.area / lat.area.sum()
        panel_F += dDrag * w_area[:, None] * e_D0[None, :]
        self._dDrag = dDrag
        # friction
        Upan = U0[None, :] - np.cross(om[None, :], lat.C - self.ref)
        Umag = np.linalg.norm(Upan, axis=1)
        Re = max(cond.V, 0.1) * self.length / NU
        cf = self.cf_factor * 1.328 / np.sqrt(Re)
        Df = 0.5 * cond.rho * Umag[:, None] * Upan * cf * 2.0 * lat.area[:, None]
        panel_F += Df
        F = panel_F.sum(0)
        M = np.cross(lat.C - self.ref, panel_F).sum(0)
        # (segment forces act at segment midpoints: refine moment with their actual positions)
        M = np.cross(self.fmid - self.ref, Fs).sum(0) + np.cross(lat.C - self.ref, Df).sum(0) +             np.cross(lat.C - self.ref, self._dDrag * (lat.area / lat.area.sum())[:, None] * e_D0[None, :]).sum(0)

        qS = 0.5 * cond.rho * cond.V ** 2 * self.S
        a, b = np.radians(cond.alpha), np.radians(cond.beta)
        # wind axes in geometry frame: drag along U0, lift perpendicular in the x-z plane, up positive
        e_D = U0 / np.linalg.norm(U0)
        e_L = np.array([-np.sin(a), 0.0, np.cos(a)])
        e_Y = np.cross(e_L, e_D)        # sideforce
        CD = F @ e_D / qS
        CL = F @ e_L / qS
        CY = F @ e_Y / qS
        CDf = Df.sum(0) @ e_D / qS
        Mb = G2B @ M
        Cl = Mb[0] / (qS * self.b)
        Cm = Mb[1] / (qS * self.c)
        Cn = Mb[2] / (qS * self.b)
        dCp = ((panel_F - Df) * lat.n).sum(1) / (0.5 * cond.rho * cond.V ** 2 * lat.area)
        return AeroResult(cond, F, M, CL, CD, CY, Cl, Cm, Cn, CD - CDf, CDf, CLv_force @ e_L / qS, gam, dCp,
                          panel_F, {"S": self.S, "b": self.b, "c": self.c, "length": self.length,
                                    "ref_point": self.ref.tolist()})

    # ------------------------------------------------------------------ Trefftz plane
    def trefftz_drag(self, gam: np.ndarray, rho: float) -> float:
        """Induced drag from the wake trace in a plane normal to the wake direction.

        Every trailing-edge ring sheds two semi-infinite legs (strength +G at R2, -G at R3, along the
        wake direction).  In the Trefftz plane they are 2D point vortices; the induced drag is
        D = -rho/2 * sum_k G_k (v_k . n_k) l_k over the wake-trace segments R3 -> R2."""
        lat = self.lat
        te = np.where(lat.te)[0]
        if len(te) == 0:
            return 0.0
        w = self.wake_dir
        e1 = np.cross(w, [0.0, 0.0, 1.0]) if abs(w[2]) < 0.9 else np.cross(w, [0.0, 1.0, 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(w, e1)
        P = lambda X: np.c_[X @ e1, X @ e2]
        pa, pb = P(lat.R[te, 3]), P(lat.R[te, 2])
        G = gam[te]
        nodes = np.vstack([pb, pa])
        kap = np.r_[G, -G]
        # merge coincident wake legs (adjacent strips, surfaces meeting at a crease): their strengths
        # cancel / add exactly as in the continuous sheet
        from scipy.spatial import cKDTree
        tree = cKDTree(nodes)
        lab = -np.ones(len(nodes), int)
        for i in range(len(nodes)):
            if lab[i] >= 0:
                continue
            for j in tree.query_ball_point(nodes[i], 5e-4):
                if lab[j] < 0:
                    lab[j] = i
        uniq = np.unique(lab)
        nodes_m = np.array([nodes[lab == u].mean(0) for u in uniq])
        kap_m = np.array([kap[lab == u].sum() for u in uniq])
        keep = np.abs(kap_m) > 1e-12 * max(1.0, np.abs(kap).max())
        nodes_m, kap_m = nodes_m[keep], kap_m[keep]
        mid = 0.5 * (pa + pb)
        t = pb - pa
        L = np.linalg.norm(t, axis=1)
        ok = L > 1e-9
        if not len(kap_m) or not ok.any():
            return 0.0
        core2 = (0.25 * np.median(L[ok])) ** 2          # Rankine-like core ~ quarter strip width
        r = mid[:, None, :] - nodes_m[None, :, :]
        r2 = (r ** 2).sum(-1) + core2
        v = (kap_m[None, :, None] / (2 * np.pi * r2[..., None])) * np.stack([-r[..., 1], r[..., 0]], -1)
        v = v.sum(1)
        n = np.c_[-t[:, 1], t[:, 0]] / np.maximum(L, 1e-12)[:, None]
        return float(max(0.0, -0.5 * rho * np.sum((G * (v * n).sum(1) * L)[ok])))

    # ------------------------------------------------------------------ field
    def velocity(self, P: np.ndarray, cond: FlowCondition, gam: np.ndarray) -> np.ndarray:
        """Total velocity (geometry frame, body-fixed observer) at points P."""
        V = biot_savart(np.atleast_2d(P), self.sA, self.sB, self.core * 5)
        ind = (V * gam[self.sOwner][None, :, None]).sum(1)
        om = cond.omega_geom()
        return cond.U_geom()[None, :] - np.cross(om[None, :], np.atleast_2d(P) - self.ref) + ind

    def streamlines(self, cond: FlowCondition, gam: np.ndarray, seeds: np.ndarray, length: float = 0.6,
                    ds: float = 0.004) -> list[np.ndarray]:
        lines = []
        P = np.array(seeds, float)
        paths = [P.copy()]
        for _ in range(int(length / ds)):
            U = self.velocity(P, cond, gam)
            U /= np.maximum(np.linalg.norm(U, axis=1), 1e-9)[:, None]
            Pm = P + 0.5 * ds * U
            Um = self.velocity(Pm, cond, gam)
            Um /= np.maximum(np.linalg.norm(Um, axis=1), 1e-9)[:, None]
            P = P + ds * Um
            paths.append(P.copy())
        arr = np.stack(paths, 1)
        return [arr[i] for i in range(len(seeds))]


def reference_geometry(lat: Lattice):
    """Projected planform area (xy), span, mean geometric chord, overall length."""
    polys = []
    for k in range(lat.N):
        q = lat.P[k][:, :2]
        pg = Polygon(q)
        if pg.is_valid and pg.area > 1e-10:
            polys.append(pg)
    U = unary_union([p.buffer(1e-5) for p in polys])
    S = U.area
    b = float(np.ptp(lat.P[:, :, 1]))
    L = float(np.ptp(lat.P[:, :, 0]))
    c = S / max(b, 1e-6)
    return S, b, c, L
