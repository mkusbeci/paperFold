"""Dynamic stability of the trimmed glide: linearisation of the 6-DOF model (``FlightSim``) and its modes.

The study used to check only *static pitch* stability (trim + static margin). The coupled URANS flight of the
run-7 champion turned through 112 deg: it is directionally unstable (Cn_beta < 0), which a symmetric throw on
symmetric tables never shows. This module gives the lateral-directional picture of a design from its aero table:

* ``glide_trim``: steady straight glide (alpha, V, flight-path angle) from the table, Newton on the full model;
* ``linearise``: numerical Jacobian of the 6-DOF equations (same added mass, rate derivatives, aeroelastic tables)
  in the states (u, w, q, theta) and (v, p, r, phi); at a symmetric trim the two blocks decouple;
* ``modes``: short period / phugoid and roll / spiral / Dutch roll (or the real roots of a directional divergence);
* ``lateral_derivatives``: static Cy_beta, Cl_beta, Cn_beta (per rad, body axes) at the trim.

Body axes x fwd / y right / z down; beta > 0 = wind from the right. Cn_beta > 0 is weathercock stable,
Cl_beta < 0 the stabilising dihedral effect.
"""
from __future__ import annotations

import numpy as np

from .sim import FlightSim, G, euler_to_quat

LONG = ("u", "w", "q", "theta")
LAT = ("v", "p", "r", "phi")


def lateral_derivatives(tab, alpha: float, V: float, dbeta: float = 5.0) -> dict:
    """Static lateral derivatives (per rad) from the table at (alpha, V): central difference over +-dbeta."""
    cp, cm = tab.coeffs(alpha, dbeta, V), tab.coeffs(alpha, -dbeta, V)
    d = (cp - cm) / (2 * np.radians(dbeta))
    return {"CY_beta": float(d[1]), "Cl_beta": float(d[3]), "Cn_beta": float(d[5]),
            "Cl_p": float(np.interp(alpha, tab.alpha, tab.Cp[3])), "Cn_r": float(np.interp(alpha, tab.alpha, tab.Cr[5])),
            "Cl_r": float(np.interp(alpha, tab.alpha, tab.Cr[3])), "Cn_p": float(np.interp(alpha, tab.alpha, tab.Cp[5]))}


def _state(x_long, x_lat=(0.0, 0.0, 0.0, 0.0)):
    u, w, q, th = x_long
    v, p, r, ph = x_lat
    quat = euler_to_quat(ph, th, 0.0)
    return np.r_[0.0, 0.0, -10.0, u, v, w, quat, p, q, r]


def _rates(sim, x):
    """Time derivatives of (u, w, q, theta, v, p, r, phi) from the full nonlinear model."""
    u, w, q, th, v, p, r, ph = x
    ds = sim.deriv(_state((u, w, q, th), (v, p, r, ph)), np.zeros(3))
    du, dv, dw = ds[3:6]
    dp, dq, dr = ds[10:13]
    dth = q * np.cos(ph) - r * np.sin(ph)
    dph = p + (q * np.sin(ph) + r * np.cos(ph)) * np.tan(th)
    return np.array([du, dw, dq, dth, dv, dp, dr, dph])


def glide_trim(sim: FlightSim, V0: float = 5.0, alpha0: float | None = None, iters: int = 40) -> dict | None:
    """Steady straight glide: (u, w, theta) with du = dw = dq = 0 at q = 0 (Newton, numerical Jacobian).

    Starts from the table's stable pitch trim at V0 and the glide speed / angle implied by CL, CD."""
    tab = sim.tab
    if alpha0 is None:
        tr = tab.trim(V0, 0.0, 25.0)
        if tr is None:
            return None
        alpha0 = tr["alpha"]
    w_ = tab.wind_coeffs(alpha0, 0.0, V0)
    CL, CD = max(w_["CL"], 0.05), max(w_["CD"], 0.01)
    gam = -np.arctan2(CD, CL)
    V = float(np.clip(np.sqrt(2 * sim.m * G * np.cos(gam) / (1.204 * tab.S * CL)), 1.5, 15.0))
    a = np.radians(alpha0)
    y = np.array([V * np.cos(a), V * np.sin(a), a + gam])          # u, w, theta

    def res(y):
        return _rates(sim, np.r_[y[0], y[1], 0.0, y[2], 0.0, 0.0, 0.0, 0.0])[:3]
    for _ in range(iters):
        r0 = res(y)
        if np.max(np.abs(r0)) < 1e-7:
            break
        J = np.zeros((3, 3))
        for k in range(3):
            h = 1e-5 * max(1.0, abs(y[k]))
            e = np.zeros(3)
            e[k] = h
            J[:, k] = (res(y + e) - res(y - e)) / (2 * h)
        try:
            step = np.linalg.solve(J, -r0)
        except np.linalg.LinAlgError:
            return None
        y = y + np.clip(step, -0.5, 0.5)
    r0 = res(y)
    if not np.all(np.isfinite(y)) or np.max(np.abs(r0)) > 1e-4:
        return None
    V = float(np.hypot(y[0], y[1]))
    alpha = float(np.degrees(np.arctan2(y[1], y[0])))
    return {"u": float(y[0]), "w": float(y[1]), "theta": float(y[2]), "V": V, "alpha": alpha,
            "gamma": float(np.degrees(y[2]) - alpha), "residual": float(np.max(np.abs(r0)))}


def linearise(sim: FlightSim, trim: dict) -> np.ndarray:
    """8x8 Jacobian in (u, w, q, theta, v, p, r, phi) at the glide trim."""
    x0 = np.array([trim["u"], trim["w"], 0.0, trim["theta"], 0.0, 0.0, 0.0, 0.0])
    A = np.zeros((8, 8))
    scale = np.array([1e-3, 1e-3, 1e-3, 1e-4, 1e-3, 1e-3, 1e-3, 1e-4])
    for k in range(8):
        e = np.zeros(8)
        e[k] = scale[k]
        A[:, k] = (_rates(sim, x0 + e) - _rates(sim, x0 - e)) / (2 * scale[k])
    return A


def _classify_lat(ev):
    ev = sorted(ev, key=lambda z: (abs(z.imag) > 1e-6, -abs(z.real)))
    out = {}
    cplx = [z for z in ev if z.imag > 1e-6]
    real = sorted([z.real for z in ev if abs(z.imag) <= 1e-6], key=lambda x: -abs(x))
    if cplx:
        z = cplx[0]
        wn = abs(z)
        out["dutch_roll"] = {"real": float(z.real), "omega_n": float(wn), "zeta": float(-z.real / wn),
                             "period": float(2 * np.pi / z.imag)}
        if len(real) >= 1:
            out["roll"] = {"real": float(real[0])}
        if len(real) >= 2:
            out["spiral"] = {"real": float(real[-1])}
    else:                                  # Dutch roll split into two real roots (directional divergence if > 0)
        out["roll"] = {"real": float(real[0])}
        out["spiral"] = {"real": float(real[-1])}
        out["directional"] = {"real": [float(x) for x in real[1:-1]]}
    return out


def modes(sim: FlightSim, V0: float = 5.0) -> dict | None:
    """Glide trim + longitudinal and lateral-directional eigenvalues (1/s).

    ``lat_max_real``: the least stable lateral root; ``lat_t2``: its time to double (s, inf if stable)."""
    tr = glide_trim(sim, V0)
    if tr is None:
        return None
    A = linearise(sim, tr)
    ev_long = np.linalg.eigvals(A[:4, :4])
    ev_lat = np.linalg.eigvals(A[4:, 4:])
    coupling = float(np.abs(A[:4, 4:]).max() + np.abs(A[4:, :4]).max())
    lmax = float(np.max(ev_lat.real))
    out = {"trim": tr, "long_eig": [[float(z.real), float(z.imag)] for z in ev_long],
           "lat_eig": [[float(z.real), float(z.imag)] for z in ev_lat], "coupling": coupling,
           "lat_max_real": lmax, "lat_t2": float(np.log(2) / lmax) if lmax > 1e-9 else float("inf"),
           "long_max_real": float(np.max(ev_long.real)), "lat": _classify_lat(list(ev_lat))}
    out["derivatives"] = lateral_derivatives(sim.tab, tr["alpha"], tr["V"])
    return out
