"""Aerodynamic database of one design for the flight simulator.

Body axes (x fwd, y right, z down).  Static coefficients on a regular grid

    CX, CY, CZ, Cl, Cm, Cn  (alpha, beta, V)

plus rate derivatives  dC/d(p b/2V), dC/d(q c/2V), dC/d(r b/2V)  as functions
of alpha, and the modal amplitudes eta(alpha, V) of the static aeroelastic
deformation (for display).

Sources
-------
* ``build_table``: rigid VLM + modal static aeroelastic correction + a
  post-stall blend (low fidelity, always available, a few seconds).
* ``AeroTable.add_correction``: increments learned by the surrogate from
  RANS CFD (multi-fidelity, see ``paperfold.surrogate``).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..aero.vlm import G2B, RHO, FlowCondition

COEFS = ("CX", "CY", "CZ", "Cl", "Cm", "Cn")


def body_coeffs(res, qS: float, b: float, c: float) -> np.ndarray:
    Fb = G2B @ res.F
    Mb = G2B @ res.M
    return np.array([Fb[0] / qS, Fb[1] / qS, Fb[2] / qS, Mb[0] / (qS * b), Mb[1] / (qS * c), Mb[2] / (qS * b)])


def stall_alpha(AR: float) -> float:
    """Stall / vortex-breakdown angle estimate (deg). Run-5 RANS (alpha 0-16 deg, 29 designs, AR 1.2-3.4): lift
    still linear at 16 deg for every aspect ratio (AR ~3: a constant ~15 % slope loss, not stall) - the former
    onset (14 deg at AR 3.5 with a 4-deg logistic width: 50-60 % flat-plate weight at 16 deg) created fake pitch
    stability through the flat plate's moment."""
    return float(np.interp(AR, [0.6, 1.2, 2.0, 3.5], [34.0, 30.0, 25.0, 22.0]))


@dataclass
class AeroTable:
    alpha: np.ndarray            # deg
    beta: np.ndarray             # deg
    V: np.ndarray                # m/s
    C: np.ndarray                # (6, na, nb, nv)
    Cp: np.ndarray               # (6, na) per unit p_hat
    Cq: np.ndarray               # (6, na)
    Cr: np.ndarray               # (6, na)
    eta: np.ndarray              # (na, nv, nmodes) modal amplitudes at beta = 0
    S: float
    b: float
    c: float
    mass: float
    cg: np.ndarray               # geometry frame
    inertia: np.ndarray          # body frame (3x3)
    added_mass: np.ndarray       # (6,) diagonal added mass/inertia in body axes
    meta: dict = field(default_factory=dict)

    # -------------------------------------------------------------- interpolation
    def _lin(self, grid, x):
        x = float(np.clip(x, grid[0], grid[-1]))
        i = int(np.clip(np.searchsorted(grid, x) - 1, 0, len(grid) - 2))
        t = (x - grid[i]) / (grid[i + 1] - grid[i])
        return i, t

    def coeffs(self, alpha, beta, V, p_hat=0.0, q_hat=0.0, r_hat=0.0) -> np.ndarray:
        ia, ta = self._lin(self.alpha, alpha)
        ib, tb = self._lin(self.beta, beta)
        iv, tv = self._lin(self.V, V)
        C = self.C
        c = 0.0
        for da, wa in ((0, 1 - ta), (1, ta)):
            for db, wb in ((0, 1 - tb), (1, tb)):
                for dv, wv in ((0, 1 - tv), (1, tv)):
                    w = wa * wb * wv
                    if w:
                        c = c + w * C[:, ia + da, ib + db, iv + dv]
        dyn = (1 - ta) * (self.Cp[:, ia] * p_hat + self.Cq[:, ia] * q_hat + self.Cr[:, ia] * r_hat) + \
            ta * (self.Cp[:, ia + 1] * p_hat + self.Cq[:, ia + 1] * q_hat + self.Cr[:, ia + 1] * r_hat)
        return c + dyn

    def eta_at(self, alpha, V) -> np.ndarray:
        ia, ta = self._lin(self.alpha, alpha)
        iv, tv = self._lin(self.V, V)
        e = self.eta
        return ((1 - ta) * (1 - tv) * e[ia, iv] + ta * (1 - tv) * e[ia + 1, iv] +
                (1 - ta) * tv * e[ia, iv + 1] + ta * tv * e[ia + 1, iv + 1])

    def wind_coeffs(self, alpha, beta, V) -> dict:
        """CL, CD, CY (wind axes) from body coefficients."""
        CX, CY, CZ = self.coeffs(alpha, beta, V)[:3]
        a, b = np.radians(alpha), np.radians(beta)
        # body -> wind
        CD = -(CX * np.cos(a) * np.cos(b) + CY * np.sin(b) + CZ * np.sin(a) * np.cos(b))
        CL = CX * np.sin(a) - CZ * np.cos(a)
        Cy = -CX * np.cos(a) * np.sin(b) + CY * np.cos(b) - CZ * np.sin(a) * np.sin(b)
        return {"CL": CL, "CD": CD, "CY": Cy}

    def static_margin(self, alpha: float, V: float, da: float = 1.0) -> float:
        """Static margin -dCm/dCL (fraction of the reference chord) at alpha, beta = 0, from the table."""
        cm1, cm2 = self.coeffs(alpha - da, 0.0, V)[4], self.coeffs(alpha + da, 0.0, V)[4]
        cl1, cl2 = self.wind_coeffs(alpha - da, 0, V)["CL"], self.wind_coeffs(alpha + da, 0, V)["CL"]
        return float(-(cm2 - cm1) / (cl2 - cl1)) if abs(cl2 - cl1) > 1e-6 else float("nan")

    def trims(self, V: float, a_lo: float = -5.0, a_hi: float = 30.0) -> list[dict]:
        """All statically stable pitch trims (Cm = 0, dCm/dalpha < 0, CL > 0) at beta = 0 in [a_lo, a_hi]."""
        a = np.linspace(max(a_lo, self.alpha[0]), min(a_hi, self.alpha[-1]), 400)
        cm = np.array([self.coeffs(x, 0.0, V)[4] for x in a])
        out = []
        for i in range(len(a) - 1):
            if cm[i] > 0 >= cm[i + 1]:
                at = a[i] + (a[i + 1] - a[i]) * cm[i] / (cm[i] - cm[i + 1])
                w = self.wind_coeffs(at, 0, V)
                if w["CL"] <= 0:
                    continue
                out.append({"alpha": float(at), "CL": float(w["CL"]), "CD": float(w["CD"]),
                            "LD": float(w["CL"] / w["CD"]) if w["CD"] > 0 else None,
                            "V_glide": float(np.sqrt(2 * self.mass * 9.81 / (RHO * self.S * max(w["CL"], 1e-3)))),
                            "sm": self.static_margin(at, V)})
        return out

    def trim(self, V: float, a_lo: float = -5.0, a_hi: float = 30.0) -> dict | None:
        """Lowest-alpha statically stable trim with positive lift in the flying range (None if there is none).
        (Before 2026-11-27 this scanned from -30 deg and could return an inverted trim, e.g. -20 deg.)"""
        t = self.trims(V, a_lo, a_hi)
        return t[0] if t else None

    def add_correction(self, dC: np.ndarray, source: str = "surrogate"):
        """Add a multi-fidelity increment dC of shape (6, na, nb, nv).

        dC is learnt as RANS - elastic VLM *without* the post-stall blend, so it belongs to the attached-flow part:
        table = (1-w) VLM + w FP  ->  corrected = (1-w)(VLM + dC) + w FP = table + (1-w) dC.  Adding dC unweighted
        counted separation twice at high alpha (run 5: corrected Cm made a RANS-neutral design look 16 % stable)."""
        a_st = self.meta.get("alpha_stall")
        if a_st is not None:
            w = _stall_weight(np.asarray(self.alpha, dtype=float), float(a_st))
            dC = dC * (1.0 - w)[None, :, None, None]
        self.C = self.C + dC
        self.meta.setdefault("corrections", []).append(source)

    # -------------------------------------------------------------- io
    def to_npz(self, path):
        np.savez_compressed(path, alpha=self.alpha, beta=self.beta, V=self.V, C=self.C, Cp=self.Cp, Cq=self.Cq,
                            Cr=self.Cr, eta=self.eta, S=self.S, b=self.b, c=self.c, mass=self.mass, cg=self.cg,
                            inertia=self.inertia, added_mass=self.added_mass, meta=np.array([repr(self.meta)]))

    @classmethod
    def from_npz(cls, path) -> "AeroTable":
        d = np.load(path, allow_pickle=False)
        import ast
        meta = ast.literal_eval(str(d["meta"][0])) if "meta" in d else {}
        return cls(d["alpha"], d["beta"], d["V"], d["C"], d["Cp"], d["Cq"], d["Cr"], d["eta"], float(d["S"]),
                   float(d["b"]), float(d["c"]), float(d["mass"]), d["cg"], d["inertia"], d["added_mass"], meta)


def build_table(plane, alphas=None, betas=None, speeds=None, aeroelastic: bool = True, n_modes: int = 12,
                progress=None, calib="active") -> tuple[AeroTable, object]:
    """Low-fidelity aero database (rigid VLM + modal static aeroelasticity + RANS calibration + stall blend).

    ``calib``: "active" (the stored, cross-validated calibration of ``surrogate.calib``), a coefficient dict, or
    None (pure VLM). Returns (table, modal_model or None)."""
    from ..aero.aeroelastic import AeroelasticModel, ModalAeroelastic
    alphas = np.arange(-30.0, 50.01, 2.5) if alphas is None else np.asarray(alphas, float)
    betas = np.array([-15.0, -7.5, 0.0, 7.5, 15.0]) if betas is None else np.asarray(betas, float)
    speeds = np.array([2.0, 4.0, 6.0, 9.0, 13.0, 18.0]) if speeds is None else np.asarray(speeds, float)
    model = AeroelasticModel(plane)
    vlm = model.rigid
    S, b, c = vlm.S, vlm.b, vlm.c
    modal = ModalAeroelastic(model, n_modes=n_modes) if aeroelastic else None
    na, nb, nv = len(alphas), len(betas), len(speeds)
    C = np.zeros((6, na, nb, nv))
    nm = modal.Phi.shape[1] if modal else 0
    eta = np.zeros((na, nv, nm))
    AR = b * b / S
    a_st = stall_alpha(AR)
    total = na * nb * nv
    k = 0
    for i, a in enumerate(alphas):
        for j, be in enumerate(betas):
            for l, V in enumerate(speeds):
                cond = FlowCondition(V=V, alpha=a, beta=be)
                qS = 0.5 * RHO * V * V * S
                if modal:
                    mr = modal.solve(cond)
                    cb = body_coeffs(mr.aero_rigid, qS, b, c)
                    # linear elastic increment in body axes, from modal coefficient derivatives
                    d = modal.dC @ mr.eta     # (CL, CD, CY, Cl, Cm, Cn) increments
                    ar = np.radians(a)
                    dCL, dCD, dCY = d[0], d[1], d[2]
                    cb = cb + np.array([dCL * np.sin(ar) - dCD * np.cos(ar), dCY, -dCL * np.cos(ar) - dCD * np.sin(ar),
                                        d[3], d[4], d[5]])
                    if be == 0.0:
                        eta[i, l] = mr.eta
                else:
                    cb = body_coeffs(vlm.solve(cond), qS, b, c)
                C[:, i, j, l] = cb
                k += 1
                if progress:
                    progress(k / total)
    # RANS calibration of the attached-flow coefficients (aspect-ratio dependent neutral point and lift slope)
    if calib == "active":
        from ..surrogate.calib import load_active
        calib = load_active()
    if calib:
        from ..surrogate.calib import apply as apply_calib
        C = apply_calib(C, alphas, AR, calib, betas=betas,
                        winglet=float(dict(plane.design.params).get("winglet", 0.0)))
    # post-stall blend towards flat-plate normal-force behaviour
    lat = vlm.lat
    wz = lat.area * np.abs(lat.n[:, 2])
    x_c = float((lat.C[:, 0] * wz).sum() / wz.sum())          # planform centroid (geometry x)
    C = _stall_blend(C, alphas, a_st, x_c, plane.cg[0], c)
    # rate derivatives (rigid VLM, beta = 0, V = 6 m/s)
    Vr = 6.0
    qS = 0.5 * RHO * Vr * Vr * S
    Cp = np.zeros((6, na))
    Cq = np.zeros((6, na))
    Cr = np.zeros((6, na))
    h = 0.02
    for i, a in enumerate(alphas):
        base = body_coeffs(vlm.solve(FlowCondition(V=Vr, alpha=a)), qS, b, c)
        rp = body_coeffs(vlm.solve(FlowCondition(V=Vr, alpha=a, p=h * 2 * Vr / b)), qS, b, c)
        rq = body_coeffs(vlm.solve(FlowCondition(V=Vr, alpha=a, q=h * 2 * Vr / c)), qS, b, c)
        rr = body_coeffs(vlm.solve(FlowCondition(V=Vr, alpha=a, r=h * 2 * Vr / b)), qS, b, c)
        w = _stall_weight(a, a_st)
        Cp[:, i] = (rp - base) / h * (1 - 0.5 * w)
        Cq[:, i] = (rq - base) / h * (1 - 0.5 * w)
        Cr[:, i] = (rr - base) / h * (1 - 0.5 * w)
    _symmetrize(C, Cp, Cq, Cr, betas)
    # mass properties in body axes
    I_b = G2B @ plane.inertia @ G2B.T
    # added (apparent) mass of a thin plate: translation normal to the wing and pitch / roll
    am = np.array([0.0, 0.0, RHO * np.pi / 4 * c * c * b, RHO * np.pi / 128 * b ** 4 * c * 0.5,
                   RHO * np.pi / 128 * c ** 4 * b, 0.0])
    # sideways added mass from the keel (vertical plate)
    keel_area = sum(s.poly.area for s in model.surfaces if abs(s.normal[1]) > 0.9)
    if keel_area > 0:
        hk = keel_area / max(vlm.length, 1e-3)
        am[1] = RHO * np.pi / 4 * hk * hk * vlm.length
    meta = {"source": "vlm" + ("+modal_aeroelastic" if modal else "") + ("+calib" if calib else ""),
            "calib": (calib or {}).get("version"), "alpha_stall": a_st, "AR": AR,
            "x_c": x_c, "x_cg": float(plane.cg[0]),
            "design": getattr(plane.design, "name", ""), "params": dict(plane.design.params)}
    tab = AeroTable(alphas, betas, speeds, C, Cp, Cq, Cr, eta, S, b, c, plane.mass, plane.cg, I_b, am, meta)
    return tab, modal


def _stall_weight(a, a_st, width=2.5):
    return 1.0 / (1.0 + np.exp(-(abs(a) - a_st) / width))


def _stall_blend(C, alphas, a_st, x_c, x_cg, c_ref):
    """Blend towards a flat-plate separated-flow model beyond stall / vortex breakdown.

    Normal force CN = 1.15 sin(alpha) acting at the planform centroid x_c."""
    out = C.copy()
    for i, a in enumerate(alphas):
        w = _stall_weight(a, a_st)
        if w < 1e-3:
            continue
        ar = np.radians(a)
        CN = 1.15 * np.sin(ar)
        CX_fp, CZ_fp = -0.03, -CN
        Cm_fp = -CN * (x_c - x_cg) / c_ref
        out[0, i] = (1 - w) * C[0, i] + w * CX_fp
        out[2, i] = (1 - w) * C[2, i] + w * CZ_fp
        out[4, i] = (1 - w) * C[4, i] + w * Cm_fp
        out[3, i] = (1 - 0.5 * w) * C[3, i]
        out[5, i] = (1 - 0.5 * w) * C[5, i]
    return out


def _symmetrize(C, Cp, Cq, Cr, betas):
    """Enforce left/right mirror symmetry (all designs of the family are symmetric).

    Longitudinal (CX, CZ, Cm) are even in beta and independent of p, r; lateral (CY, Cl, Cn) are odd in
    beta and independent of q.  Removes numerical noise from near-degenerate left/right wing modes."""
    b = np.asarray(betas)
    if not np.allclose(np.sort(b), np.sort(-b)):
        return
    mirror_idx = [int(np.argmin(np.abs(b + x))) for x in b]
    even, odd = [0, 2, 4], [1, 3, 5]
    Cm_ = C[:, :, mirror_idx, :]
    C[even] = 0.5 * (C[even] + Cm_[even])
    C[odd] = 0.5 * (C[odd] - Cm_[odd])
    Cp[even] = 0.0
    Cr[even] = 0.0
    Cq[odd] = 0.0
