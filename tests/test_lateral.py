"""Lateral-directional stability (flight.stability), lateral calibration (surrogate.calib) and RANS lateral anchoring."""
import numpy as np

from paperfold.flight.aerotable import AeroTable
from paperfold.flight.anchor import anchor_lateral
from paperfold.flight.sim import FlightSim
from paperfold.flight.stability import glide_trim, lateral_derivatives, modes
from paperfold.surrogate import calib


def synthetic_table(Cn_beta=0.05, Cl_beta=-0.1, CY_beta=-0.3, Cn_r=-0.1):
    """Linear glider: CL = 3 alpha, CD = 0.03 + 0.5 CL^2, Cm = 0.02 - 0.6 alpha (trim ~1.9 deg), lateral derivatives
    as given (per rad); rate derivatives Cl_p -0.4, Cl_r 0.1, Cm_q -3, Cn_r as given. Mass 5 g, paper-plane inertia."""
    al = np.arange(-30.0, 50.01, 2.5)
    be = np.array([-10.0, 0.0, 10.0])
    V = np.array([2.0, 6.0, 15.0])
    C = np.zeros((6, len(al), len(be), len(V)))
    for i, a in enumerate(al):
        ar = np.radians(a)
        CL = 3.0 * ar
        CD = 0.03 + 0.5 * CL ** 2
        CX = CL * np.sin(ar) - CD * np.cos(ar)
        CZ = -CL * np.cos(ar) - CD * np.sin(ar)
        for j, b in enumerate(be):
            br = np.radians(b)
            C[:, i, j, :] = np.array([CX, CY_beta * br, CZ, Cl_beta * br, 0.02 - 0.6 * ar, Cn_beta * br])[:, None]
    na = len(al)
    Cp = np.zeros((6, na))
    Cq = np.zeros((6, na))
    Cr = np.zeros((6, na))
    Cp[3] = -0.4
    Cr[3] = 0.1
    Cr[5] = Cn_r
    Cq[4] = -3.0
    I = np.diag([2.0e-5, 3.0e-5, 4.5e-5])
    return AeroTable(al, be, V, C, Cp, Cq, Cr, np.zeros((na, len(V), 0)), S=0.02, b=0.18, c=0.11, mass=0.005,
                     cg=np.zeros(3), inertia=I, added_mass=np.zeros(6), meta={"params": {"winglet": 0.0}})


def test_glide_trim_is_an_equilibrium():
    sim = FlightSim(synthetic_table())
    tr = glide_trim(sim, 5.0)
    assert tr is not None and tr["residual"] < 1e-6
    assert 1.0 < tr["alpha"] < 3.0 and tr["gamma"] < 0          # trim ~1.9 deg, descending glide


def test_lateral_derivatives_read_back():
    d = lateral_derivatives(synthetic_table(Cn_beta=0.05, Cl_beta=-0.1), 2.0, 6.0)
    assert abs(d["Cn_beta"] - 0.05) < 1e-9 and abs(d["Cl_beta"] + 0.1) < 1e-9 and abs(d["Cn_r"] + 0.1) < 1e-9


def test_weathercock_stable_vs_unstable():
    stable = modes(FlightSim(synthetic_table(Cn_beta=0.05, Cl_beta=-0.1)))
    unstable = modes(FlightSim(synthetic_table(Cn_beta=-0.03, Cl_beta=-0.02, Cn_r=-0.01)))
    assert stable["lat_max_real"] < 0 and np.isinf(stable["lat_t2"])
    assert unstable["lat_max_real"] > 0 and unstable["lat_t2"] < 5.0
    assert stable["coupling"] < 1e-6                       # symmetric trim: longitudinal and lateral decouple


def test_lateral_calibration_is_odd_in_beta_and_scales_with_free_tips():
    tab = synthetic_table()
    coef = {"Cm": [0, 0, 0, 0], "CL": [0, 0], "lat": [0.05, 0.3]}
    C0 = tab.C.copy()
    C1 = calib.apply(C0, tab.alpha, 1.7, coef, betas=tab.beta, winglet=0.0)
    C2 = calib.apply(C0, tab.alpha, 1.7, coef, betas=tab.beta, winglet=0.02)
    d1, d2 = C1[3] - C0[3], C2[3] - C0[3]
    assert np.allclose(d1[:, 1], 0) and np.allclose(d1[:, 0], -d1[:, 2])          # zero at beta 0, odd
    i = int(np.argmin(np.abs(tab.alpha - 10.0)))
    assert d1[i, 2, 0] > d2[i, 2, 0] > 0                    # positive CL: less dihedral effect, most without winglets
    assert np.allclose(np.delete(C1, 3, axis=0), np.delete(C0, 3, axis=0))       # only Cl changes


def test_anchor_lateral_hits_the_rans_derivatives():
    tab = synthetic_table(Cn_beta=-0.01, Cl_beta=-0.15)
    target = {6.0: {"CY_beta": -0.08, "Cl_beta": -0.033, "Cn_beta": -0.0087}}
    anchor_lateral(tab, target)
    d = lateral_derivatives(tab, 6.0, 5.0)
    assert abs(d["Cl_beta"] + 0.033) < 1e-6 and abs(d["Cn_beta"] + 0.0087) < 1e-6 and abs(d["CY_beta"] + 0.08) < 1e-6
