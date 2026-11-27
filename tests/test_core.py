"""Core regression tests (run: uv run pytest -q).  ~1-2 min, no OpenFOAM needed."""
import numpy as np
import pytest
import triangle as tr
from types import SimpleNamespace
from shapely.geometry import Polygon

from paperfold.geometry.designs import PRESETS, build
from paperfold.model import PaperPlane


@pytest.fixture(scope="module")
def dart():
    return PaperPlane.from_preset("dart")


# ---------------------------------------------------------------- geometry
@pytest.mark.parametrize("name", list(PRESETS))
def test_presets_fold(name):
    p = PaperPlane.from_preset(name)
    assert p.pose.unreached == []
    assert abs(p.mass - 0.21 * 0.297 * 0.080) < 1e-5          # A4, 80 gsm, nothing discarded
    assert abs(p.cg[1]) < 1e-6                                 # symmetric
    assert p.engine.n_cuts <= 3
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    F, n = p.mesh.F, len(p.mesh.V3)
    A = sp.coo_matrix((np.ones(3 * len(F)), (F.ravel(), np.roll(F, 1, axis=1).ravel())), shape=(n, n))
    assert connected_components(A, directed=False)[0] == 1     # one sheet, no cracks


def test_dart_matches_literature(dart):
    """Ng et al. 2009: A4 dart b ~ 0.16 m, S ~ 0.023 m^2, AR ~ 1.1."""
    from paperfold.aero.panels import envelope_surfaces, lattice
    from paperfold.aero.vlm import VLM
    v = VLM(lattice(envelope_surfaces(dart)), ref_point=dart.cg)
    assert 0.15 < v.b < 0.17
    assert 0.020 < v.S < 0.025
    assert 1.0 < v.b ** 2 / v.S < 1.25


def test_cut_limit():
    from paperfold.geometry.fold import FoldEngine, FoldError
    e = FoldEngine()
    for i in range(3):
        e.cut((0.01 * (i + 1), -0.01), (0.01 * (i + 1), 0.02))
    with pytest.raises(FoldError):
        e.cut((0.05, -0.01), (0.05, 0.02))


# ---------------------------------------------------------------- aerodynamics
def _flat(poly):
    from paperfold.aero.panels import Surface, lattice
    S = Surface(np.zeros(3), np.array([1., 0, 0]), np.array([0, 1., 0]), np.array([0, 0, 1.]), Polygon(poly), [0])
    return lattice([S], panel=0.01, n_chord_max=10)


def test_vlm_rectangular_wing():
    from paperfold.aero.vlm import VLM, FlowCondition
    lat = _flat([(0, -0.3), (0.1, -0.3), (0.1, 0.3), (0, 0.3)])          # AR 6
    r = VLM(lat, ref_point=[0.025, 0, 0], suction_analogy=False, cf_factor=0).solve(FlowCondition(alpha=5))
    cla = r.CL / np.radians(5)
    assert 4.1 < cla < 4.6                                               # lifting-surface theory ~4.3-4.5
    assert abs(r.CDi - r.CL ** 2 / (np.pi * 6)) / r.CDi < 0.05           # near-elliptic loading


def test_vlm_delta_vortex_lift():
    from paperfold.aero.vlm import VLM, FlowCondition
    lat = _flat([(0, 0), (0.3, -0.075), (0.3, 0.075)])                   # AR 1 delta
    pot = VLM(lat, ref_point=[0.15, 0, 0], suction_analogy=False, cf_factor=0).solve(FlowCondition(alpha=20)).CL
    vor = VLM(lat, ref_point=[0.15, 0, 0], suction_analogy=True, cf_factor=0).solve(FlowCondition(alpha=20)).CL
    assert 0.38 < pot < 0.48 and vor > pot + 0.15                        # Polhamus: 0.44 + 0.35


# ---------------------------------------------------------------- structure
def test_shell_cantilever_matches_beam():
    from paperfold.structure.shell import PaperShell
    L, W = 0.10, 0.02
    pts = np.array([[-0.01, 0], [0, 0], [L, 0], [L, W], [0, W], [-0.01, W]])
    segs = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0], [1, 4]])
    t = tr.triangulate({"vertices": pts, "segments": segs}, "pqa0.000004")
    V2, F = t["vertices"], t["triangles"]
    mesh = SimpleNamespace(V2=V2, V3=np.c_[V2, np.zeros(len(V2))], F=F, crease_edges=np.zeros((0, 2), int),
                           tri_facet=np.zeros(len(F), int))
    sh = PaperShell(SimpleNamespace(mesh=mesh, thickness=1e-4, gsm=80.0), bending_factor=1.0)
    sh.fixed = np.where(V2[:, 0] < 1e-9)[0]
    sh._sparsity()
    tip = np.where(V2[:, 0] > L - 1e-9)[0]
    P = 1e-5
    f = np.zeros((len(V2), 3))
    f[tip, 2] = P / len(tip)
    r = sh.solve(f, inertia_relief=False)
    EI = sh.E * W * sh.t ** 3 / 12 / (1 - sh.nu ** 2)
    assert abs(r.U[tip, 2].mean() / (P * L ** 3 / (3 * EI)) - 1) < 0.05


# ---------------------------------------------------------------- flight
def test_flight_arrow_glides():
    from paperfold.flight.aerotable import build_table
    from paperfold.flight.sim import FlightSim, Launch
    p = PaperPlane.from_preset("arrow")
    tab, _ = build_table(p, alphas=np.arange(-10, 45.01, 5.0), betas=np.array([-10, 0, 10.0]),
                         speeds=np.array([2.0, 5.0, 9.0, 14.0]), n_modes=8)
    out = FlightSim(tab).run(Launch(speed=6, pitch=2, height=1.8))
    st = out["stats"]
    assert st["landed"] and st["flight_time"] > 1.2
    assert 4.0 < st["distance"] < 25.0
    assert abs(st["lateral_drift"]) < 1.0


# ---------------------------------------------------------------- cfd case generation
def test_openfoam_case_written(tmp_path, dart):
    from paperfold.aero.panels import envelope_surfaces, lattice
    from paperfold.cfd.openfoam import CFDCase, write_case, lattice_triangles
    lat = lattice(envelope_surfaces(dart))
    case = CFDCase("t", V=5, alpha=8, beta=0, ref={"S": 0.02, "b": 0.16, "c": 0.14, "cg": dart.cg.tolist()})
    d = write_case(tmp_path / "case", lattice_triangles(lat.P), case)
    for f in ("Allrun", "system/snappyHexMeshDict", "system/controlDict", "0/U", "0/p", "constant/geometry/paper.stl"):
        assert (d / f).exists()
    assert "faceType baffle" in (d / "system/snappyHexMeshDict").read_text()
    assert "splitMeshRegions" in (d / "Allrun").read_text()


# ---------------------------------------------------------------- families
@pytest.mark.parametrize("name", ["nakamura", "wide_glider"])
def test_family_presets_fold(name):
    p = PaperPlane(build(name))
    assert p.pose.unreached == [] and not p.engine.warnings
    assert abs(p.mass - 0.21 * 0.297 * 0.080) < 1e-5
    assert abs(p.cg[1]) < 1e-6


def test_surrogate_encoding_families():
    from paperfold.surrogate.models import encode
    a = encode({"family": "lock"}, 5, 0, 5)
    b = encode({"family": "wide"}, 5, 0, 5)
    c = encode({}, 5, 0, 5)
    assert len(a) == len(b) == len(c) and not np.allclose(a, b)
