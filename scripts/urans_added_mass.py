"""Identify the added-mass matrix (heave / pitch, body axes) of a design with the URANS case itself.

    uv run python scripts/urans_added_mass.py --flight-dir data/urans_flight/591_v1_throw0

On a fresh transient copy of the launch case: triangular pulses of the prescribed motion (accelerate 10 ms, decelerate
10 ms, inside ONE chunk so the corners are inside a run). Across a corner the velocity is continuous but the
acceleration jumps by 2a, so the force / moment jump there is purely the added-mass reaction:
    jump(F) = -2 M a.
Heave pulse (body w via the far-field ramp) -> m_ww, m_qw; pitch pulse (MRF rate) -> m_wq, I_qq.
Writes <flight-dir>/added_mass.json (6x6 body-axis matrix, heave/pitch block from CFD, rest from the plate estimate).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from paperfold.cfd import urans  # noqa: E402

G2B = np.diag([-1.0, 1.0, -1.0])


def jumps(f, tc, n=3):
    """Force / moment jump across time tc (mean of n steps after minus n before, corner step excluded)."""
    t = f["t"]
    i = int(np.searchsorted(t, tc))
    b = slice(max(0, i - n - 1), i - 1)
    a = slice(i + 1, i + 1 + n)
    return f["F"][a].mean(0) - f["F"][b].mean(0), f["M"][a].mean(0) - f["M"][b].mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flight-dir", default=str(ROOT / "data" / "urans_flight" / "591_v1_throw0"))
    ap.add_argument("--procs", type=int, default=12)
    a = ap.parse_args()
    fd = Path(a.flight_dir)
    meta = json.loads((fd / "steady" / "case.json").read_text())
    U0 = np.array(meta["U"])
    case = ROOT / "data" / "urans_dev" / "added_mass_id"
    urans.setup(fd / "steady", case, cg=meta["case"]["ref"]["cg"], U0=U0, n_procs=a.procs)
    z3 = np.zeros(3)

    def source(t0, tab_U, tab_w, dur):
        # frame-acceleration source V(t) with dV/dt = dU_far/dt + Omega x U_far (1 ms knots)
        ts = np.linspace(t0, t0 + dur, int(round(dur / 1e-3)) + 1)
        Uf = np.array([[np.interp(x, [p_[0] for p_ in tab_U], [p_[1][k] for p_ in tab_U]) for k in range(3)] for x in ts])
        Om = np.array([np.interp(x, [p_[0] for p_ in tab_w], [p_[1] for p_ in tab_w]) for x in ts])
        V = [z3]
        for i in range(1, len(ts)):
            dt = ts[i] - ts[i - 1]
            om = np.array([0.0, 0.5 * (Om[i] + Om[i - 1]), 0.0])
            V.append(V[-1] + (Uf[i] - Uf[i - 1]) + np.cross(om, 0.5 * (Uf[i] + Uf[i - 1])) * dt)
        urans.set_frame_acceleration(case, list(zip(ts, V)))
    # settle the steady -> transient start-up
    t = float(urans.latest_time(case))
    urans.set_farfield_ramp(case, urans.latest_time(case), [(t, U0), (t + 0.03, U0)])
    source(t, [(t, U0), (t + 0.03, U0)], [(t, 0.0), (t + 0.03, 0.0)], 0.03)
    urans.run_chunk(case, t + 0.03, n_procs=a.procs)
    res = {}
    # heave pulse: body w up by dw (body z down) -> far field (geometry) gains +dw in z
    dw, T = 0.10, 0.01
    t = float(urans.latest_time(case))
    td = urans.latest_time(case)
    tab = [(t, U0), (t + T, U0 + np.array([0, 0, dw])), (t + 2 * T, U0), (t + 3 * T, U0)]
    urans.set_farfield_ramp(case, td, tab)
    source(t, tab, [(t, 0.0), (t + 3 * T, 0.0)], 3 * T)
    urans.run_chunk(case, t + 3 * T, n_procs=a.procs)
    f = urans.read_chunk_forces(case, t)
    acc = dw / T                                      # body z acceleration during the first ramp (+, downwards)
    dF1, dM1 = jumps(f, t + T)                        # acceleration +a -> -a
    dF0, dM0 = jumps(f, t + 1e-9 + 2e-4)              # 0 -> +a (first steps)
    dF2, dM2 = jumps(f, t + 2 * T)                    # -a -> 0
    Fb1, Mb1 = G2B @ dF1, G2B @ dM1
    Fb2, Mb2 = G2B @ dF2, G2B @ dM2
    # jump at the mid corner = -M * (-2a) ... reaction opposes the body acceleration: F = -M a_body
    m_ww = float(Fb1[2] / (2 * acc))
    m_qw = float(Mb1[1] / (2 * acc))
    res["heave"] = {"dw": dw, "a": acc, "mid_jump_Fz_b": float(Fb1[2]), "end_jump_Fz_b": float(Fb2[2]),
                    "m_ww_kg": m_ww, "m_ww_from_end_kg": float(-Fb2[2] / acc), "m_qw_kgm": m_qw}
    print("heave:", res["heave"], flush=True)
    # pitch pulse: body q up by dq (nose up) = geometry omega_y
    dq = 2.0
    t = float(urans.latest_time(case))
    urans.set_farfield_ramp(case, urans.latest_time(case), [(t, U0), (t + 3 * T, U0)])
    wtab = [(t, 0.0), (t + T, dq), (t + 2 * T, 0.0), (t + 3 * T, 0.0)]
    urans.set_mrf_table(case, [0.0, 1.0, 0.0], wtab)
    source(t, [(t, U0), (t + 3 * T, U0)], wtab, 3 * T)
    urans.run_chunk(case, t + 3 * T, n_procs=a.procs)
    urans.set_mrf_table(case, [0.0, 1.0, 0.0], [(t + 3 * T, 0.0), (t + 4 * T, 0.0)])
    f = urans.read_chunk_forces(case, t)
    qd = dq / T
    dF1, dM1 = jumps(f, t + T)
    dF2, dM2 = jumps(f, t + 2 * T)
    Fb1, Mb1 = G2B @ dF1, G2B @ dM1
    I_qq = float(Mb1[1] / (2 * qd))
    m_wq = float(Fb1[2] / (2 * qd))
    res["pitch"] = {"dq": dq, "qdot": qd, "mid_jump_My_b": float(Mb1[1]), "end_jump_My_b": float((G2B @ dM2)[1]),
                    "I_qq_kgm2": I_qq, "I_qq_from_end": float(-(G2B @ dM2)[1] / qd), "m_wq_kgm": m_wq}
    print("pitch:", res["pitch"], flush=True)
    (fd / "added_mass.json").write_text(json.dumps(res, indent=1))
    print("wrote", fd / "added_mass.json")


if __name__ == "__main__":
    main()
