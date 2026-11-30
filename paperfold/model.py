"""PaperPlane: a folded design placed in 3D with mass properties.

    plane = PaperPlane.from_preset("dart")
    plane.mass, plane.cg, plane.inertia      # SI units, geometry frame
    plane.mesh.V3, plane.mesh.F               # 3D sheet mesh (all layers)

Geometry frame: x aft (nose at x=0), y right wing, z up.  See
``paperfold.geometry.kinematics``.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .geometry.designs import Design, build
from .geometry.kinematics import alignment, find_links, solve_pose
from .geometry.sheetmesh import SheetMesh, build_sheet_mesh

PAPER_DEFAULTS = {
    "thickness_per_gsm": 0.1e-3 / 80.0,   # m per (g/m^2): 80 gsm copy paper ~ 0.10 mm
    "E": 5.0e9,                            # Pa; with t=0.1 mm gives D~4.6e-4 N m (measured 80 gsm: 0.3-0.6 mN m)
    "nu": 0.3,
    "crease_length": 0.010,                # L* = B/kappa (m), crease stiffness length scale
    # Calibration: effective bending/crease stiffness multiplier.  A single 0.1 mm sheet with
    # independent (unbonded) layers makes the classic dart statically unstable (static margin
    # -14 %), contradicting flight tests (Ng et al. 2009: stable glide, CL~0.17 at 4-6 m/s, rigid
    # aluminium replicas match).  Pressed creases and friction-locked layer stacks act partly as a
    # laminate; a factor of 10 gives a stable dart (SM +4 %, first wing mode ~24 Hz).
    "bending_factor": 10.0,
    # structural model used when nothing else is requested (env PAPERFOLD_STRUCTURE overrides): see STRUCTURE_MODELS
    "structure": "v1",
}

# Structural models (paperfold.structure.shell.PaperShell keyword sets).
# v1 (2026-11-26, used by studies 1-7): membrane softened x0.01 for Newton convergence, coincident layers tied in 3D
#     to the facing flat triangles (locks: mesh-dependent stack stiffness), bending_factor 10 calibrated on the dart.
# v2 (2026-11-30, colleague review): full membrane (the modal model is linear - no Newton iteration to protect),
#     layers at their physical stacking offsets with frictionless normal contact against a quadratic fit of the
#     facing layer (scripts/struct_bench.py: matches plate, V-section and folded-strip analytics), measured paper
#     bending stiffness (bending_factor 1).
STRUCTURE_MODELS = {
    "v1": {"membrane_factor": 0.01, "bending_factor": 10.0, "layers": "ties", "offsets": False},
    "v2": {"membrane_factor": 1.0, "bending_factor": 1.0, "layers": "contact", "offsets": True,
           "contact_factor": 30.0},
    # v2 with layers that cannot slip (friction-locked stacks): the upper bound of the interlayer coupling
    "v2b": {"membrane_factor": 1.0, "bending_factor": 1.0, "layers": "bonded", "offsets": True,
            "contact_factor": 1000.0},
}


def structure_model() -> str:
    import os
    return os.environ.get("PAPERFOLD_STRUCTURE") or PAPER_DEFAULTS["structure"]


@dataclass
class MassProps:
    mass: float
    cg: np.ndarray
    inertia: np.ndarray       # about cg, geometry frame


class PaperPlane:
    def __init__(self, design: Design, mesh_h: float = 0.008, angles: dict | None = None):
        self.design = design
        self.engine = design.engine
        self.links = find_links(self.engine)
        self.pose = solve_pose(self.engine, design.root_pt, angles=angles, links=self.links)
        self.align = alignment(self.engine, self.pose, design.nose_pt, design.tail_pt,
                               design.right_pt, design.left_pt)
        self.mesh: SheetMesh = build_sheet_mesh(self.engine, self.links, h=mesh_h)
        self.mesh.place(self.pose, self.align)
        # nose at x = 0
        valid = ~np.isnan(self.mesh.V3[:, 0])
        shift = np.array([self.mesh.V3[valid, 0].min(), 0.0, 0.0])
        self.mesh.V3 -= shift
        S = np.eye(4)
        S[:3, 3] = -shift
        self.align = S @ self.align
        self.gsm = design.gsm
        self.thickness = design.gsm * PAPER_DEFAULTS["thickness_per_gsm"]

    @classmethod
    def from_preset(cls, name: str, **kw) -> "PaperPlane":
        return cls(build(name, **kw))

    @classmethod
    def from_params(cls, params: dict, **kw) -> "PaperPlane":
        return cls(build(params), **kw)

    # ------------------------------------------------------------------ transforms
    def facet_T(self, fi: int) -> np.ndarray:
        return self.align @ self.pose.T[fi]

    # ------------------------------------------------------------------ mass properties
    @cached_property
    def massprops(self) -> MassProps:
        V, F = self.mesh.V3, self.mesh.F
        rho_a = self.gsm * 1e-3                  # kg/m^2
        a = V[F[:, 1]] - V[F[:, 0]]
        b = V[F[:, 2]] - V[F[:, 0]]
        area = 0.5 * np.linalg.norm(np.cross(a, b), axis=1)
        m = rho_a * area
        c = V[F].mean(axis=1)
        M = m.sum()
        cg = (m[:, None] * c).sum(0) / M
        # inertia: triangle as 3 point masses at edge midpoints (exact for 2nd moments of a triangle)
        I = np.zeros((3, 3))
        mids = [(V[F[:, 0]] + V[F[:, 1]]) / 2, (V[F[:, 1]] + V[F[:, 2]]) / 2, (V[F[:, 2]] + V[F[:, 0]]) / 2]
        for mp in mids:
            r = mp - cg
            r2 = (r ** 2).sum(1)
            I += ((m / 3)[:, None, None] * (r2[:, None, None] * np.eye(3) - r[:, :, None] * r[:, None, :])).sum(0)
        return MassProps(M, cg, I)

    @property
    def mass(self):
        return self.massprops.mass

    @property
    def cg(self):
        return self.massprops.cg

    @property
    def inertia(self):
        return self.massprops.inertia

    # ------------------------------------------------------------------ geometry stats
    def extents(self) -> dict:
        V = self.mesh.V3
        return {"length": float(np.ptp(V[:, 0])), "span": float(np.ptp(V[:, 1])), "height": float(np.ptp(V[:, 2]))}

    def render_mesh(self, gap: float = 0.25e-3):
        """Per-facet duplicated vertices with small offsets between stacked layers (for display).

        Returns (V, F, facet_id_per_tri, layer_per_tri).
        """
        eng = self.engine
        Vs, Fs, fid, lay = [], [], [], []
        off = 0
        for fi in range(len(eng.facets)):
            tris = np.where(self.mesh.tri_facet == fi)[0]
            if len(tris) == 0 or fi not in self.pose.T:
                continue
            F = self.mesh.F[tris]
            used, inv = np.unique(F, return_inverse=True)
            T = self.facet_T(fi)
            h = np.c_[self.mesh.V2[used], np.zeros(len(used)), np.ones(len(used))]
            # flat-state "up" in local frame is +z if facet not mirrored, -z if mirrored
            up_local = -1.0 if eng.facets[fi].flipped else 1.0
            h[:, 2] = up_local * eng.facets[fi].layer * gap
            V = (h @ T.T)[:, :3]
            V[:, 0] -= 0.0
            Vs.append(V)
            Fs.append(inv.reshape(-1, 3) + off)
            fid.append(np.full(len(F), fi))
            lay.append(np.full(len(F), eng.facets[fi].layer))
            off += len(used)
        return np.vstack(Vs), np.vstack(Fs), np.concatenate(fid), np.concatenate(lay)
