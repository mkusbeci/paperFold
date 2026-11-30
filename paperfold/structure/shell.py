"""Discrete-shell structural model of folded paper (static, geometrically nonlinear).

Model (on the conforming multi-layer sheet mesh, ``SheetMesh``):

* **Membrane** - constant-strain triangles, St.Venant-Kirchhoff with the flat
  sheet as rest metric (paper is inextensible in practice; this just keeps
  it so).
* **Bending** - discrete-shell hinge on every interior edge (Grinspun et al.
  2003): E = k/2 (theta - theta0)^2 with k = 3 D |e|^2 / (2 (A1 + A2)) and
  D = E t^3 / (12 (1 - nu^2)).
* **Creases** - edges on fold lines use a hinge of stiffness kappa |e| with
  kappa = D / L*, L* (``crease_length``) ~ 10 mm for copy paper.  theta0 is
  the folded rest angle, so creases spring back towards their folded state.
* **Layers** (``layers``) - paper layers lying on top of each other (flaps,
  the two keel halves...):
  - ``"ties"`` (model v1): coincident layers, every vertex tied in 3D to the
    nearest flat triangle of the other layer.  Locks on non-matching meshes
    (mesh-dependent 2.6-5.9 D for a two-layer stack, scripts/struct_bench.py);
  - ``"contact"`` (model v2): layers at their physical stacking offsets
    (``offsets=True``), frictionless closed contact in the normal direction
    against a quadratic fit of the facing layer (no locking, layers slide);
  - ``"bonded"``: contact plus tangential coupling (laminate, upper bound).
  See ``paperfold.structure.layers``.
* **Boundary conditions** - the keel is clamped and *inertia relief* is
  applied: every node carries -m_i * F_aero/M so loads are self-balanced,
  which is exactly the free-flight situation in a steady glide.

Element Hessians are obtained with torch autograd (vmap over elements) and
assembled into a sparse matrix for Newton iterations (scipy sparse LU).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
from scipy.spatial import cKDTree
from torch.func import hessian, vmap, grad

from ..model import PAPER_DEFAULTS, STRUCTURE_MODELS, PaperPlane, structure_model

torch.set_default_dtype(torch.float64)


# --------------------------------------------------------------------------- element energies
def _membrane(x, Dinv, A, lam, mu):
    # x: (3,3) vertices; Dinv: (2,2) inverse rest edge matrix (sheet coords)
    Ds = torch.stack([x[1] - x[0], x[2] - x[0]], dim=1)      # (3,2)
    Fd = Ds @ Dinv                                            # (3,2)
    C = Fd.T @ Fd
    E = 0.5 * (C - torch.eye(2, dtype=x.dtype))
    tr = E[0, 0] + E[1, 1]
    return A * (0.5 * lam * tr * tr + mu * (E * E).sum())


def _hinge(x, theta0, k):
    # x: (4,3) = a, b (edge), c (tri 1), d (tri 2)
    a, b, c, d = x[0], x[1], x[2], x[3]
    e = b - a
    n1 = torch.linalg.cross(e, c - a)
    n2 = torch.linalg.cross(d - a, e)
    en = e / torch.linalg.norm(e)
    s = (torch.linalg.cross(n1, n2) * en).sum()
    co = (n1 * n2).sum()
    r = torch.sqrt(s * s + co * co) + 1e-30
    s, co = s / r, co / r
    s0, c0 = torch.sin(theta0), torch.cos(theta0)
    dth = torch.atan2(s * c0 - co * s0, co * c0 + s * s0)
    return 0.5 * k * dth * dth


def _tie(x, w, d0, k):
    # x: (4,3) = vertex, tri a, b, c ; w: (3,) barycentric ; d0: rest offset vector
    p = w[0] * x[1] + w[1] * x[2] + w[2] * x[3]
    dlt = x[0] - p - d0
    return 0.5 * k * (dlt * dlt).sum()


def dihedral_np(X, hinges):
    a, b, c, d = (X[hinges[:, i]] for i in range(4))
    e = b - a
    n1 = np.cross(e, c - a)
    n2 = np.cross(d - a, e)
    en = e / np.linalg.norm(e, axis=1)[:, None]
    s = (np.cross(n1, n2) * en).sum(1)
    co = (n1 * n2).sum(1)
    return np.arctan2(s, co)


@dataclass
class ShellResult:
    X: np.ndarray            # deformed positions
    U: np.ndarray            # displacement
    iterations: int
    residual: float
    energy: float


class PaperShell:
    def __init__(self, plane: PaperPlane, E: float | None = None, nu: float | None = None,
                 crease_length: float | None = None, tie_tol: float = 1.2e-3, k_tie: float = 5e3,
                 device: str = "cpu", max_step: float = 5e-3, membrane_factor: float | None = None,
                 bending_factor: float | None = None, layers: str | None = None, offsets: bool | None = None,
                 contact_factor: float | None = None, model: str | None = None):
        # named structural model (model.STRUCTURE_MODELS); explicit keyword arguments override it
        self.model_name = model or structure_model()
        pre = dict(STRUCTURE_MODELS[self.model_name])
        membrane_factor = pre.get("membrane_factor", 0.01) if membrane_factor is None else membrane_factor
        bending_factor = pre.get("bending_factor") if bending_factor is None else bending_factor
        layers = pre.get("layers", "ties") if layers is None else layers
        offsets = pre.get("offsets", False) if offsets is None else offsets
        contact_factor = pre.get("contact_factor", 30.0) if contact_factor is None else contact_factor
        self.plane = plane
        m = plane.mesh
        self.X0 = m.V3.copy()
        self.F = m.F
        self.n = len(self.X0)
        self.layers, self.offsets = layers, offsets
        self.stack = None
        if offsets or layers != "ties":
            from .layers import stack_info
            self.stack = stack_info(plane)
            if offsets:
                self.X0 = self.X0 + self.stack["vert_offset"] * plane.thickness
        self.E = E or PAPER_DEFAULTS["E"]
        self.nu = nu or PAPER_DEFAULTS["nu"]
        self.t = plane.thickness
        self.bending_factor = PAPER_DEFAULTS.get("bending_factor", 1.0) if bending_factor is None else bending_factor
        self.D = self.bending_factor * self.E * self.t ** 3 / (12 * (1 - self.nu ** 2))
        self.kappa = self.D / (crease_length or PAPER_DEFAULTS["crease_length"])
        self.device = device
        self.max_step = max_step
        # membrane
        # rest metric from the folded 3D rest shape (stress free by construction)
        X0, F = self.X0, self.F
        e1 = X0[F[:, 1]] - X0[F[:, 0]]
        e2 = X0[F[:, 2]] - X0[F[:, 0]]
        l1 = np.linalg.norm(e1, axis=1)
        u1 = e1 / np.maximum(l1, 1e-15)[:, None]
        nrm = np.cross(e1, e2)
        area2 = np.linalg.norm(nrm, axis=1)
        Dm = np.zeros((len(F), 2, 2))
        Dm[:, 0, 0] = l1
        Dm[:, 0, 1] = (e2 * u1).sum(1)
        Dm[:, 1, 1] = area2 / np.maximum(l1, 1e-15)
        self.A = 0.5 * area2
        good = self.A > 1e-9                      # skip slivers in the membrane energy
        self.mem_idx = np.where(good)[0]
        Dm[~good] = np.eye(2)
        self.Dinv = np.linalg.inv(Dm)
        # Membrane softening: paper is ~1e9 times stiffer in-plane than in bending, which makes
        # Newton iterations crawl.  Scaling the membrane by 1e-2 keeps strains < 1 % (still
        # effectively inextensible) and restores fast convergence.
        self.lam = self.E * self.nu / (1 - self.nu ** 2) * self.t * membrane_factor
        self.mu = self.E / (2 * (1 + self.nu)) * self.t * membrane_factor
        # hinges
        self._build_hinges()
        # layer coupling
        self.G = None
        if layers == "ties":
            self._build_ties(tie_tol, k_tie)
        else:
            self.ties = np.zeros((0, 4), int)
            self.tie_w = np.zeros((0, 3))
            self.tie_d0 = np.zeros((0, 3))
            self.k_tie = k_tie
            self._build_contacts(tie_tol, contact_factor, bonded=(layers == "bonded"))
        # lumped masses
        rho_a = plane.gsm * 1e-3
        a = self.X0[self.F[:, 1]] - self.X0[self.F[:, 0]]
        b = self.X0[self.F[:, 2]] - self.X0[self.F[:, 0]]
        tri_area = 0.5 * np.linalg.norm(np.cross(a, b), axis=1)
        self.mass = np.zeros(self.n)
        np.add.at(self.mass, self.F.ravel(), np.repeat(rho_a * tri_area / 3, 3))
        self.fixed = self._keel_nodes()
        self._sparsity()

    # ------------------------------------------------------------------ topology
    def _build_hinges(self):
        F = self.F
        edges = {}
        for t, tri in enumerate(F):
            for k in range(3):
                a, b, c = tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]
                key = (min(a, b), max(a, b))
                edges.setdefault(key, []).append((t, a, b, c))
        crease = {(min(a, b), max(a, b)) for a, b in self.plane.mesh.crease_edges}
        H, k, is_c = [], [], []
        for key, lst in edges.items():
            if len(lst) != 2:
                continue
            (t1, a, b, c), (t2, a2, b2, d) = lst
            # orient: edge a->b as in tri 1, d from tri 2
            H.append((a, b, c, d))
            el = np.linalg.norm(self.plane.mesh.V2[a] - self.plane.mesh.V2[b])
            if key in crease:
                k.append(self.kappa * el)
                is_c.append(True)
            else:
                k.append(self.D * el ** 2 / (self.A[t1] + self.A[t2]))
                is_c.append(False)
        self.hinges = np.array(H, dtype=int)
        self.k_h = np.array(k)
        self.is_crease = np.array(is_c)
        self.theta0 = dihedral_np(self.X0, self.hinges)

    def _build_ties(self, tol, k_tie):
        X, F = self.X0, self.F
        cent = X[F].mean(1)
        tree = cKDTree(cent)
        tri_facet = self.plane.mesh.tri_facet
        vert_tris = [[] for _ in range(self.n)]
        for t, tri in enumerate(F):
            for v in tri:
                vert_tris[v].append(t)
        ties, ws = [], []
        rmax = tol + 0.012
        for v in range(self.n):
            own = set(vert_tris[v])
            own_f = {tri_facet[t] for t in own}
            best = None
            for t in tree.query_ball_point(X[v], rmax):
                if t in own or tri_facet[t] in own_f:
                    continue
                if v in F[t]:
                    continue
                w, dist = _closest_bary(X[v], X[F[t]])
                if dist < tol and (best is None or dist < best[0]):
                    best = (dist, t, w)
            if best is not None:
                ties.append((v, *F[best[1]]))
                ws.append(best[2])
        self.ties = np.array(ties, dtype=int).reshape(-1, 4)
        self.tie_w = np.array(ws).reshape(-1, 3)
        T = self.ties
        self.tie_d0 = (X[T[:, 0]] - (self.tie_w[:, :, None] * X[T[:, 1:]]).sum(1)) if len(T) else np.zeros((0, 3))
        self.k_tie = k_tie

    def _build_contacts(self, tol, factor, bonded):
        from .layers import build_contacts, contact_matrix
        X, F = self.X0, self.F
        el = np.linalg.norm(X[F[:, [1, 2, 0]]] - X[F], axis=2)
        self.h_mesh = float(np.median(el))
        v, nb, w, nrm, d0 = build_contacts(X, F, self.stack["tri_key"], tol, self.h_mesh)
        self.contacts = dict(v=v, nb=nb, w=w, n=nrm, d0=d0)
        self.G = contact_matrix(v, nb, w, nrm, self.n, bonded)
        # penalty: stiff against the local bending stiffness of one layer (D / h^2), not a material property
        self.k_contact = factor * self.D / self.h_mesh ** 2
        self.KG = (self.G.T @ self.G).tocsc() * self.k_contact

    def contact_gaps(self, U):
        """Normal gap of every contact for a displacement field U (n,3): > 0 opening (layers separate)."""
        if self.G is None:
            return np.zeros(0)
        return self.G @ U.ravel()

    def _keel_nodes(self):
        """Clamp the keel: nodes of triangles lying in the symmetry plane (|n_y| > 0.95, |y| small)."""
        X, F = self.X0, self.F
        n = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
        n /= np.linalg.norm(n, axis=1)[:, None]
        keel_tris = (np.abs(n[:, 1]) > 0.95) & (np.abs(X[F].mean(1)[:, 1]) < 3e-3)
        nodes = np.unique(F[keel_tris])
        if len(nodes) == 0:     # fallback: nodes closest to the symmetry plane
            nodes = np.where(np.abs(X[:, 1]) < 2e-3)[0]
        return nodes

    def _sparsity(self):
        def dof(idx):  # (E,k) vertex idx -> (E, 3k) dofs
            return (idx[:, :, None] * 3 + np.arange(3)[None, None, :]).reshape(len(idx), -1)
        blocks = [dof(self.F[self.mem_idx]), dof(self.hinges)]
        if len(self.ties):
            blocks.append(dof(self.ties))
        rows, cols = [], []
        for d in blocks:
            k = d.shape[1]
            rows.append(np.repeat(d, k, axis=1).ravel())
            cols.append(np.tile(d, (1, k)).ravel())
        self._rows = np.concatenate(rows)
        self._cols = np.concatenate(cols)
        self._dofs = blocks
        free = np.ones(3 * self.n, bool)
        free[(self.fixed[:, None] * 3 + np.arange(3)).ravel()] = False
        self.free = free

    # ------------------------------------------------------------------ energy / derivatives
    def _tensors(self, X):
        dev = self.device
        T = lambda a: torch.as_tensor(a, device=dev)
        Xt = T(X)
        return Xt[T(self.F[self.mem_idx])], Xt[T(self.hinges)], (Xt[T(self.ties)] if len(self.ties) else None)

    def energy_grad_hess(self, X, need_hess=True):
        dev = self.device
        T = lambda a: torch.as_tensor(a, device=dev)
        xm, xh, xt = self._tensors(X)
        Dinv, A = T(self.Dinv[self.mem_idx]), T(self.A[self.mem_idx])
        lam, mu = float(self.lam), float(self.mu)
        th0, kh = T(self.theta0), T(self.k_h)
        fm = lambda x, Di, a: _membrane(x, Di, a, lam, mu)
        E = vmap(fm)(xm, Dinv, A).sum() + vmap(_hinge)(xh, th0, kh).sum()
        gm = vmap(grad(fm))(xm, Dinv, A).reshape(len(self.mem_idx), -1)
        gh = vmap(grad(_hinge))(xh, th0, kh).reshape(len(self.hinges), -1)
        g = np.zeros(3 * self.n)
        np.add.at(g, self._dofs[0].ravel(), gm.cpu().numpy().ravel())
        np.add.at(g, self._dofs[1].ravel(), gh.cpu().numpy().ravel())
        if xt is not None:
            w, d0 = T(self.tie_w), T(self.tie_d0)
            ft = lambda x, ww, dd: _tie(x, ww, dd, float(self.k_tie))
            E = E + vmap(ft)(xt, w, d0).sum()
            gt = vmap(grad(ft))(xt, w, d0).reshape(len(self.ties), -1)
            np.add.at(g, self._dofs[2].ravel(), gt.cpu().numpy().ravel())
        if self.G is not None:
            du = (X - self.X0).ravel()
            gc = self.KG @ du
            E = E + 0.5 * float(du @ gc)
            g = g + gc
        if not need_hess:
            return float(E), g, None
        Hm = vmap(hessian(fm))(xm, Dinv, A).reshape(len(self.mem_idx), 9, 9)
        Hh = vmap(hessian(_hinge))(xh, th0, kh).reshape(len(self.hinges), 12, 12)
        data = [Hm.cpu().numpy().ravel(), Hh.cpu().numpy().ravel()]
        if xt is not None:
            Ht = vmap(hessian(ft))(xt, w, d0).reshape(len(self.ties), 12, 12)
            data.append(Ht.cpu().numpy().ravel())
        H = sp.coo_matrix((np.concatenate(data), (self._rows, self._cols)), shape=(3 * self.n, 3 * self.n)).tocsc()
        if self.G is not None:
            H = H + self.KG
        return float(E), g, H

    # ------------------------------------------------------------------ solve
    def solve(self, f_ext: np.ndarray, X_init: np.ndarray | None = None, inertia_relief: bool = True,
              tol: float = 1e-5, max_iter: int = 30, load_steps: int = 1) -> ShellResult:
        """Static equilibrium under nodal forces f_ext (n,3), optionally in load increments."""
        X = X_init
        total_it = 0
        for k in range(1, load_steps + 1):
            r = self._solve(f_ext * (k / load_steps), X, inertia_relief, tol, max_iter)
            X = r.X
            total_it += r.iterations
        r.iterations = total_it
        return r

    def _solve(self, f_ext, X_init, inertia_relief, tol, max_iter) -> ShellResult:
        f = f_ext.copy()
        if inertia_relief:
            a = f.sum(0) / self.mass.sum()
            f = f - self.mass[:, None] * a[None, :]
        fv = f.ravel()
        X = (self.X0 if X_init is None else X_init).copy()
        free = self.free
        res = np.inf
        it = 0
        Etot = 0.0
        for it in range(1, max_iter + 1):
            E, g, H = self.energy_grad_hess(X)
            r = g - fv
            res = np.linalg.norm(r[free])
            if res < tol * max(1e-3, np.linalg.norm(fv[free])) and it > 1:
                break
            Hff = H[free][:, free] + sp.identity(free.sum()) * 1e-9
            try:
                dx = spla.spsolve(Hff, -r[free])
            except Exception:
                dx = spla.lsqr(Hff, -r[free])[0]
            # trust region: limit the largest nodal move per iteration
            mx = np.abs(dx).max()
            step = min(1.0, self.max_step / mx) if mx > 0 else 1.0
            Pi0 = E - fv @ X.ravel()
            for _ in range(12):
                Xn = X.ravel().copy()
                Xn[free] += step * dx
                Xn = Xn.reshape(-1, 3)
                En, _, _ = self.energy_grad_hess(Xn, need_hess=False)
                if En - fv @ Xn.ravel() <= Pi0 + 1e-12:
                    break
                step *= 0.5
            X = Xn
            Etot = En
            if np.abs(step * dx).max() < 1e-10:
                break
        return ShellResult(X, X - self.X0, it, float(res), Etot)


def _closest_bary(p, tri):
    """Barycentric weights of the closest point on triangle tri (3,3) to p, and the distance."""
    a, b, c = tri
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = ab @ ap, ac @ ap
    if d1 <= 0 and d2 <= 0:
        return np.array([1.0, 0, 0]), np.linalg.norm(p - a)
    bp = p - b
    d3, d4 = ab @ bp, ac @ bp
    if d3 >= 0 and d4 <= d3:
        return np.array([0, 1.0, 0]), np.linalg.norm(p - b)
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        v = d1 / (d1 - d3)
        return np.array([1 - v, v, 0]), np.linalg.norm(p - (a + v * ab))
    cp = p - c
    d5, d6 = ab @ cp, ac @ cp
    if d6 >= 0 and d5 <= d6:
        return np.array([0, 0, 1.0]), np.linalg.norm(p - c)
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        w = d2 / (d2 - d6)
        return np.array([1 - w, 0, w]), np.linalg.norm(p - (a + w * ac))
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return np.array([0, 1 - w, w]), np.linalg.norm(p - (b + w * (c - b)))
    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    q = a + ab * v + ac * w
    return np.array([1 - v - w, v, w]), np.linalg.norm(p - q)
