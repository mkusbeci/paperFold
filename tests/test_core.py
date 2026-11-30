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


# ---------------------------------------------------------------- multi-fidelity tables
def _toy_table(a_st=14.0):
    from paperfold.flight.aerotable import AeroTable
    al = np.arange(-10, 30.01, 2.0)
    C = np.zeros((6, len(al), 2, 2))
    C[2] = (-0.05 * al)[:, None, None]               # CZ = -CL
    C[4] = (0.002 * al)[:, None, None]               # unstable: Cm rises with alpha
    z = np.zeros((6, len(al)))
    return AeroTable(al, np.array([0.0, 10.0]), np.array([5.0, 10.0]), C, z, z, z, np.zeros((len(al), 1, 0)), 0.02, 0.2, 0.1,
                     0.005, np.zeros(3), np.eye(3) * 1e-5, np.zeros(6), {"alpha_stall": a_st})


def test_correction_weighted_by_attached_flow():
    """The surrogate increment (RANS - VLM without stall blend) must fade out where the stall blend takes over."""
    from paperfold.flight.aerotable import _stall_weight
    tab = _toy_table()
    dC = np.zeros_like(tab.C)
    dC[4] = -0.02
    tab.add_correction(dC)
    w = _stall_weight(tab.alpha, 14.0)
    assert np.allclose(tab.C[4, :, 0, 0], 0.002 * tab.alpha - 0.02 * (1 - w))
    assert abs(tab.C[4, -1, 0, 0] - 0.002 * 30) < 0.003      # deep stall: blend only


def test_rans_anchor_and_trim():
    from paperfold.flight.anchor import anchor_table, rans_trim
    tab = _toy_table()
    pts = {a: {"CX": 0.0, "CZ": -0.05 * a, "CL": 0.05 * a, "Cm": 0.01 - 0.002 * a} for a in (0.0, 4.0, 8.0, 12.0, 16.0)}
    t = rans_trim(pts)
    assert t is not None and abs(t["alpha"] - 5.0) < 1e-6 and abs(t["sm"] - 0.04) < 1e-6
    shift = anchor_table(tab, pts, retrim_alpha=8.0)
    assert abs(tab.coeffs(8.0, 0.0, 5.0)[4]) < 1e-9 and abs(shift - 0.006) < 1e-9
    assert rans_trim({a: dict(p, Cm=0.01 + 0.001 * a) for a, p in pts.items()}) is None


def test_cfd_surface_has_deflected_elevator():
    """The VLM keeps elevator flaps in the wing plane; the CFD surface must carry the real deflection."""
    from paperfold.aero.panels import deflect_flaps, envelope_surfaces, lattice
    from paperfold.web.services import full_params
    dz = {}
    for e in (5.0, 15.0):
        lat = lattice(envelope_surfaces(PaperPlane(build(full_params({**PRESETS["arrow"], "elevator": e})))))
        P = deflect_flaps(lat)
        moved = np.abs(P - lat.P).max(axis=(1, 2)) > 1e-6
        assert moved.any() and (~moved).sum() > 0.8 * len(moved)      # only the flaps move
        dz[e] = (P - lat.P)[..., 2].max()                              # geometry z up: up-elevator raises the TE
    assert dz[5.0] > 5e-4 and dz[15.0] / dz[5.0] == pytest.approx(np.sin(np.radians(15)) / np.sin(np.radians(5)), rel=0.1)


def test_fold_animation_no_paper_through_paper():
    """Fold animation: layers wrap round their creases, wing folds take one side of the stack only."""
    from paperfold.geometry.families import FAMILY_PRESETS
    from paperfold.geometry.designs import default_params
    from paperfold.viz.foldrender import fold_penetrations
    assert sum(fold_penetrations(dict(default_params(), **PRESETS["arrow"]), n=11).values()) == 0
    ev = fold_penetrations(dict(default_params(), **FAMILY_PRESETS["nakamura"]), n=11)
    # the lock crease runs at the flap points, so the tip folds over them without passing through any layer
    assert sum(ev.values()) == 0, ev


def test_no_torn_creases_in_3d_shape():
    """Every crease joins its two facets in the shaped 3D pose; hinges agree with the flat-folded placements."""
    from paperfold.geometry.designs import default_params
    from paperfold.geometry.families import FAMILY_PRESETS
    from paperfold.geometry.kinematics import _reflection, crease_gaps
    for prm in (dict(default_params(), **PRESETS["arrow"]), dict(default_params(), **FAMILY_PRESETS["nakamura"])):
        plane = PaperPlane(build(prm))
        assert not plane.pose.unreached
        assert crease_gaps(plane.engine, plane.pose) == []
        for L in plane.links:
            rel = np.linalg.inv(plane.engine.facets[L.right].M) @ plane.engine.facets[L.left].M
            assert np.allclose(rel, np.eye(3), atol=1e-6) if L.flat_open else np.allclose(rel, _reflection(L.a, L.b), atol=1e-6)


def test_rans_calibration_shifts_neutral_point():
    """calib.apply: dCm = a0 + a1 AR + (b0 + b1 AR) CL moves the neutral point by -(b0 + b1 AR) of c_ref."""
    from paperfold.surrogate import calib
    alphas = np.arange(-4.0, 12.01, 2.0)
    C = np.zeros((6, len(alphas), 1, 1))
    a = np.radians(alphas)
    CL = 2.0 * a                                     # lift slope 2/rad, Cm = -0.05 CL (5 % margin)
    C[2, :, 0, 0] = -CL * np.cos(a)
    C[0, :, 0, 0] = CL * np.sin(a)
    C[4, :, 0, 0] = -0.05 * CL
    coef = {"Cm": [0.0, 0.0, -0.04, 0.0], "CL": [0.1, 0.0]}
    out = calib.apply(C, alphas, 1.6, coef)
    CL2 = out[0, :, 0, 0] * np.sin(a) - out[2, :, 0, 0] * np.cos(a)
    sm = -np.polyfit(CL2, out[4, :, 0, 0], 1)[0]
    assert CL2 == pytest.approx(1.1 * CL, abs=1e-9)                # lift-slope factor 1 + k0
    assert sm == pytest.approx((0.05 + 0.04) / 1.1, rel=1e-6)     # margin grows by the calibrated shift


@pytest.mark.parametrize("name", ["arrow", "nakamura", "wide_glider"])
def test_lattice_covers_surfaces(name):
    """The vortex lattice (also the CFD surface) covers every lifting surface: a root edge tilted in the
    surface's (xi, eta) frame once left a wedge-shaped slot along the centre line ("cut bug")."""
    from paperfold.aero.panels import envelope_surfaces, lattice
    from paperfold.aero.vlm import VLM, FlowCondition
    from paperfold.geometry.designs import default_params
    from paperfold.geometry.families import FAMILY_PRESETS
    prm = dict(default_params(), **(PRESETS.get(name) or FAMILY_PRESETS[name]))
    plane = PaperPlane(build(prm))
    S = envelope_surfaces(plane)
    lat = lattice(S)
    for si, s in enumerate(S):
        if abs(s.normal[2]) > 0.5:
            assert lat.area[lat.surf == si].sum() == pytest.approx(s.poly.area, rel=0.01), s.name
    # the wings meet at the centre line without overlapping: the solution must not depend on the vortex core
    cl = [VLM(lat, ref_point=plane.cg, core=c).solve(FlowCondition(V=5, alpha=6)).CL for c in (2e-4, 2e-3)]
    assert cl[0] == pytest.approx(cl[1], abs=0.01)


def test_export_template(tmp_path):
    """Printable template: 2-page PDF (crease pattern at 1:1 + instructions) and the parameter JSON."""
    import json
    from paperfold.export import design_sheet, export_template
    s = design_sheet("nakamura")
    assert {c["mv"] for c in s["creases"]} == {"valley", "mountain"}
    assert s["n_cuts"] == 2 and s["cuts"] and not s["warnings"] and not s["torn"]
    assert (s["w"], s["h"]) == (0.21, 0.297)
    pdf = export_template("arrow", tmp_path / "arrow.pdf")
    data = pdf.read_bytes()
    import re
    assert data.startswith(b"%PDF") and len(re.findall(rb"/Type\s*/Page[^s]", data)) == 2
    assert json.loads((tmp_path / "arrow.json").read_text())["elevator"] == PRESETS["arrow"]["elevator"]


def test_calibration_default(monkeypatch, tmp_path):
    """Without data/models/calib.json (fresh clone) the calibration shipped with the package is used."""
    from paperfold.surrogate import calib
    monkeypatch.setattr(calib, "_path", lambda: tmp_path / "missing.json")
    rec = calib.load_active()
    assert rec is not None and rec["version"] == "0ed60d2d"
    assert not any(rec["Cm"]) and any(rec["CL"])            # run 7: Cm gate closed, CL gate open
