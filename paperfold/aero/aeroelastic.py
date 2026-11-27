"""Static aeroelastic coupling: VLM aerodynamics <-> discrete-shell paper structure.

Partitioned fixed-point iteration (with under-relaxation):

    U = 0
    repeat:
        lattice <- rigid lattice displaced by U (interpolated from the shell mesh)
        VLM solve  -> panel forces
        map panel forces to shell nodes (barycentric on nearest triangle)
        shell solve (keel clamped, inertia relief) -> U_new
        U <- U + relax (U_new - U)
    until max|U_new - U| < tol

Paper airplanes fly at q = 0.5 rho V^2 ~ 15 Pa (5 m/s) to 60 Pa (10 m/s
launch), wings deflect by millimetres: dihedral increases with load,
flexible trailing edges / elevators wash out.  The converged shape and loads
are what the surrogate learns as a function of (design, alpha, V).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from ..structure.shell import PaperShell, _closest_bary
from .panels import envelope_surfaces, lattice
from .vlm import VLM, AeroResult, FlowCondition


@dataclass
class AeroelasticResult:
    aero: AeroResult
    U: np.ndarray                 # shell node displacements (n,3)
    lattice_P: np.ndarray         # deformed lattice corners
    history: list = field(default_factory=list)
    converged: bool = False

    @property
    def max_deflection(self) -> float:
        return float(np.linalg.norm(self.U, axis=1).max())


class AeroelasticModel:
    def __init__(self, plane, panel: float = 0.008, shell_kwargs: dict | None = None, vlm_kwargs: dict | None = None):
        self.plane = plane
        self.surfaces = envelope_surfaces(plane)
        self.lat0 = lattice(self.surfaces, panel=panel)
        self.vlm_kwargs = dict(vlm_kwargs or {})
        self.rigid = VLM(self.lat0, ref_point=plane.cg, **self.vlm_kwargs)
        self.ref = dict(S_ref=self.rigid.S, b_ref=self.rigid.b, c_ref=self.rigid.c)
        self.shell = PaperShell(plane, **(shell_kwargs or {}))
        self._build_maps()

    def _closest_on_surface(self, pts, surf_idx):
        X, F = self.shell.X0, self.shell.F
        tri_facet = self.plane.mesh.tri_facet
        out_t = np.zeros(len(pts), int)
        out_w = np.zeros((len(pts), 3))
        cache = {}
        for k, (p, s) in enumerate(zip(pts, surf_idx)):
            if s not in cache:
                tris = np.where(np.isin(tri_facet, self.surfaces[s].facets))[0]
                if len(tris) == 0:
                    tris = np.arange(len(F))
                cache[s] = (tris, cKDTree(X[F[tris]].mean(1)))
            tris, tree = cache[s]
            _, cand = tree.query(p, k=min(10, len(tris)))
            best = None
            for c in np.atleast_1d(cand):
                t = tris[c]
                w, d = _closest_bary(p, X[F[t]])
                if best is None or d < best[0]:
                    best = (d, t, w)
            out_t[k], out_w[k] = best[1], best[2]
        return out_t, out_w

    def _build_maps(self):
        lat = self.lat0
        corners = lat.P.reshape(-1, 3)
        surf_c = np.repeat(lat.surf, 4)
        self.c_tri, self.c_w = self._closest_on_surface(corners, surf_c)
        self.l_tri, self.l_w = self._closest_on_surface(lat.C, lat.surf)

    def displaced_lattice(self, U):
        F = self.shell.F
        dU = (U[F[self.c_tri]] * self.c_w[:, :, None]).sum(1).reshape(self.lat0.P.shape)
        return self.lat0.copy_with_points(self.lat0.P + dU)

    def nodal_loads(self, panel_force):
        F = self.shell.F
        f = np.zeros((self.shell.n, 3))
        for j in range(3):
            np.add.at(f, F[self.l_tri, j], panel_force * self.l_w[:, j:j + 1])
        return f

    def solve(self, cond: FlowCondition, max_iter: int = 10, relax: float = 0.8, tol: float = 2e-5,
              verbose: bool = False) -> AeroelasticResult:
        U = np.zeros_like(self.shell.X0)
        hist = []
        res = None
        converged = False
        for it in range(max_iter):
            lat = self.displaced_lattice(U) if it else self.lat0
            vlm = self.rigid if it == 0 else VLM(lat, ref_point=self.plane.cg, **self.ref, **self.vlm_kwargs)
            res = vlm.solve(cond)
            f = self.nodal_loads(res.panel_force)
            sres = self.shell.solve(f, X_init=self.shell.X0 + U, load_steps=1)
            dU = sres.U - U
            change = float(np.abs(dU).max())
            hist.append({"it": it, "CL": res.CL, "CD": res.CD, "Cm": res.Cm, "max_defl": float(np.linalg.norm(sres.U, axis=1).max()),
                         "change": change, "shell_its": sres.iterations})
            if verbose:
                print(hist[-1])
            U = U + relax * dU
            if change < tol:
                converged = True
                break
        # final aero on the converged shape
        lat = self.displaced_lattice(U)
        vlm = VLM(lat, ref_point=self.plane.cg, **self.ref, **self.vlm_kwargs)
        res = vlm.solve(cond)
        return AeroelasticResult(res, U, lat.P, hist, converged)


# --------------------------------------------------------------------------- modal (linear) approach
@dataclass
class ModalResult:
    aero_rigid: AeroResult
    coeffs: dict               # elastic coefficients (linearised)
    eta: np.ndarray            # modal amplitudes
    U: np.ndarray              # nodal displacement (n,3)
    q: float
    divergence_margin: float   # smallest eigenvalue of (K - qA) / K scale (<= 0 means divergence)

    @property
    def max_deflection(self) -> float:
        return float(np.linalg.norm(self.U, axis=1).max())


class ModalAeroelastic:
    """Linear static aeroelasticity in a structural modal basis.

        (Omega^2 - q A) eta = q Q0(alpha)        (mass-normalised modes)

    * Omega^2, Phi : lowest ``n_modes`` modes of the clamped-keel shell
    * Q0           : generalised aero force of the rigid plane per unit q
    * A            : aero stiffness per unit q, dQ/deta from VLM runs on the
                     lattice displaced along each mode (computed once at a
                     reference condition; linear aerodynamics)
    * inertia relief applied to every force vector
    Coefficient increments dC/deta are stored too, so the elastic aero
    coefficients for any (alpha, beta, V, rates) are a small linear solve.
    """

    COEFS = ("CL", "CD", "CY", "Cl", "Cm", "Cn")

    def __init__(self, model: AeroelasticModel, n_modes: int = 16, ref_alpha: float = 6.0, ref_V: float = 6.0,
                 amp: float = 1e-3, max_deflection: float = 0.02):
        self.max_deflection = max_deflection
        import scipy.sparse.linalg as spla
        self.m = model
        sh = model.shell
        _, _, H = sh.energy_grad_hess(sh.X0)
        free = sh.free
        K = H[free][:, free].tocsc()
        mdiag = np.repeat(sh.mass, 3)[free]
        import scipy.sparse as sp
        Mm = sp.diags(mdiag).tocsc()
        k = min(n_modes, K.shape[0] - 2)
        w2, Phi_f = spla.eigsh(K, k=k, M=Mm, sigma=-1e-6, which="LM")
        order = np.argsort(w2)
        self.w2 = w2[order]
        Phi = np.zeros((3 * sh.n, k))
        Phi[free] = Phi_f[:, order]                   # mass-normalised: Phi^T M Phi = I
        self.Phi = Phi
        self.freq_hz = np.sqrt(np.maximum(self.w2, 0)) / (2 * np.pi)
        self.ref_alpha, self.ref_V = ref_alpha, ref_V
        self.amp = amp
        self._aero_derivatives()

    # ---- helpers
    def _relief(self, f):
        sh = self.m.shell
        a = f.sum(0) / sh.mass.sum()
        return f - sh.mass[:, None] * a[None, :]

    def _Q(self, aero_res):
        f = self._relief(self.m.nodal_loads(aero_res.panel_force))
        return self.Phi.T @ f.ravel()

    def _coef_vec(self, r):
        return np.array([getattr(r, c) for c in self.COEFS])

    def _aero_derivatives(self):
        m = self.m
        cond = FlowCondition(V=self.ref_V, alpha=self.ref_alpha)
        q = 0.5 * cond.rho * cond.V ** 2
        r0 = m.rigid.solve(cond)
        Q0 = self._Q(r0)
        c0 = self._coef_vec(r0)
        k = self.Phi.shape[1]
        A = np.zeros((k, k))
        dC = np.zeros((len(self.COEFS), k))
        self.mode_scale = np.zeros(k)
        for j in range(k):
            U = self.Phi[:, j].reshape(-1, 3)
            s = self.amp / max(np.linalg.norm(U, axis=1).max(), 1e-12)   # eta giving `amp` metres max
            self.mode_scale[j] = s
            lat = m.displaced_lattice(U * s)
            vlm = VLM(lat, ref_point=m.plane.cg, **m.ref, **m.vlm_kwargs)
            rj = vlm.solve(cond)
            A[:, j] = (self._Q(rj) - Q0) / (s * q)
            dC[:, j] = (self._coef_vec(rj) - c0) / s
        self.A = A          # per unit q
        self.dC = dC        # coefficient change per unit eta (at the reference condition)

    # ---- solve
    def solve(self, cond: FlowCondition) -> ModalResult:
        r0 = self.m.rigid.solve(cond)
        q = 0.5 * cond.rho * cond.V ** 2
        Q0 = self._Q(r0)
        Kae = np.diag(self.w2) - q * self.A
        eta = np.linalg.solve(Kae, Q0)
        ev = np.linalg.eigvals(np.diag(1 / np.sqrt(self.w2)) @ Kae @ np.diag(1 / np.sqrt(self.w2)))
        margin = float(np.min(ev.real))
        U = (self.Phi @ eta).reshape(-1, 3)
        # near / beyond divergence the linear solution explodes: cap the deflection (the real sheet
        # would buckle or tumble; the study rejects such designs via divergence_speed())
        dmax = float(np.linalg.norm(U, axis=1).max())
        if margin < 0.05 or dmax > self.max_deflection:
            scale = min(1.0, self.max_deflection / max(dmax, 1e-12)) if margin >= 0.05 else                 self.max_deflection / max(dmax, 1e-12)
            eta = eta * scale
            U = U * scale
        dc = self.dC @ eta  # coefficient increments (coefficients are q-normalised)
        coeffs = {c: float(getattr(r0, c) + dc[i]) for i, c in enumerate(self.COEFS)}
        coeffs["LD"] = coeffs["CL"] / coeffs["CD"] if coeffs["CD"] > 0 else float("nan")
        return ModalResult(r0, coeffs, eta, U, q, margin)

    def deformed(self, cond: FlowCondition) -> tuple[ModalResult, AeroResult]:
        """Modal solution + a full VLM evaluation on the deformed shape (for pressures / display)."""
        mr = self.solve(cond)
        lat = self.m.displaced_lattice(mr.U)
        vlm = VLM(lat, ref_point=self.m.plane.cg, **self.m.ref, **self.m.vlm_kwargs)
        return mr, vlm.solve(cond)

    def divergence_speed(self, rho: float = 1.204) -> float:
        q = self.divergence_q()
        return float(np.sqrt(2 * q / rho)) if np.isfinite(q) else float("inf")

    def divergence_q(self) -> float:
        """Smallest positive dynamic pressure where (Omega^2 - q A) becomes singular."""
        import scipy.linalg as sla
        ev = sla.eigvals(np.diag(self.w2), self.A)
        ev = ev[np.isfinite(ev)]
        pos = ev.real[(ev.real > 0) & (np.abs(ev.imag) < 1e-6 * np.abs(ev.real) + 1e-12)]
        return float(pos.min()) if len(pos) else float("inf")
