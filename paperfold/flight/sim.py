"""6-DOF flight simulation of a paper airplane.

Frames
------
* Earth: NED (x forward along the launch heading, y right, z down).  Outputs
  are given as (x, y, h) with h = -z (altitude) for display.
* Body: x forward (nose), y right wing, z down.

Model
-----
* rigid body, quaternion attitude, RK4 (dt = 1 ms by default)
* aerodynamic coefficients from an ``AeroTable`` (alpha, beta, V, rates),
  which already contains the static aeroelastic deformation for each speed
* apparent (added) mass of the air: a 5 g paper plane displaces/accelerates
  an air mass of the same order, which strongly damps heave/pitch/roll
* wind: constant vector + Dryden-like gusts (first-order Gauss-Markov per
  axis, intensity sigma, length scale L), deterministic for a given seed
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np

from ..aero.vlm import RHO
from .aerotable import AeroTable

G = 9.81


@dataclass
class Launch:
    height: float = 1.8          # m
    speed: float = 6.0           # m/s
    pitch: float = 2.0           # deg, body attitude at release
    gamma: float = 0.0           # deg, flight-path angle of the throw
    bank: float = 0.0            # deg
    heading: float = 0.0         # deg
    pitch_rate: float = 0.0      # deg/s at release
    sideslip: float = 0.0        # deg, sideslip at release (beta > 0: relative wind from the right; disturbed throws)
    yaw_rate: float = 0.0        # deg/s at release (+ = nose right)


@dataclass
class Wind:
    speed: float = 0.0           # m/s, mean wind speed
    direction: float = 180.0     # deg, direction the wind blows FROM, relative to the launch heading (180 = tailwind)
    vertical: float = 0.0        # m/s, updraft (+) / downdraft (-)
    gust_sigma: float = 0.0      # m/s rms turbulence
    gust_length: float = 5.0     # m, turbulence length scale
    seed: int = 1

    def mean_ned(self) -> np.ndarray:
        d = np.radians(self.direction)
        # wind blows FROM direction d -> moves towards d + 180
        return np.array([-self.speed * np.cos(d), -self.speed * np.sin(d), -self.vertical])


@dataclass
class SimOptions:
    dt: float = 1e-3
    t_max: float = 30.0
    out_hz: float = 60.0
    floor: float = 0.0           # ground altitude


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def euler_to_quat(roll, pitch, yaw):
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    return np.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                     cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])


def quat_to_euler(q):
    w, x, y, z = q
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


class FlightSim:
    def __init__(self, table: AeroTable):
        self.tab = table
        self.m = table.mass
        I = table.inertia.copy()
        am = table.added_mass
        self.Mt = self.m + am[:3]                   # translational inertia per body axis
        self.I = I
        self.It = I + np.diag(am[3:])
        self.It_inv = np.linalg.inv(self.It)

    def _aero(self, v_rel, w):
        tab = self.tab
        V = max(np.linalg.norm(v_rel), 0.3)
        u, v, ww = v_rel
        alpha = np.degrees(np.arctan2(ww, u))
        beta = np.degrees(np.arcsin(np.clip(v / V, -1, 1)))
        ph, qh, rh = w[0] * tab.b / (2 * V), w[1] * tab.c / (2 * V), w[2] * tab.b / (2 * V)
        Vt = float(np.clip(V, tab.V[0], tab.V[-1]))
        if tab.alpha[0] <= alpha <= tab.alpha[-1]:
            C = tab.coeffs(alpha, beta, Vt, ph, qh, rh)
        else:
            # all-quadrant flat plate (tumbling, backwards flight): normal force at the planform
            # centroid + friction along the body axis; rate damping from the nearest table edge
            a_edge = float(np.clip(alpha, tab.alpha[0], tab.alpha[-1]))
            C = tab.coeffs(a_edge, beta, Vt, ph, qh, rh) - tab.coeffs(a_edge, beta, Vt)
            ar = np.radians(alpha)
            CN = 1.15 * np.sin(ar) * np.cos(np.radians(beta))
            x_c = tab.meta.get("x_c", tab.cg[0])
            C = C + np.array([-0.03 * np.cos(ar), -0.4 * np.sin(np.radians(beta)), -CN, 0.0,
                              -CN * (x_c - tab.cg[0]) / tab.c, 0.0])
        qbar = 0.5 * RHO * V * V
        F = qbar * tab.S * C[:3]
        M = qbar * tab.S * np.array([tab.b * C[3], tab.c * C[4], tab.b * C[5]])
        return F, M, alpha, beta, V, C

    def deriv(self, s, wind_e):
        pos, vb, q, w = s[:3], s[3:6], s[6:10], s[10:13]
        R = quat_to_R(q)
        v_rel = vb - R.T @ wind_e
        F, M, *_ = self._aero(v_rel, w)
        g_b = R.T @ np.array([0, 0, G])
        mv = self.m * vb
        dv = (F + self.m * g_b - np.cross(w, mv) - np.cross(w, (self.Mt - self.m) * v_rel)) / self.Mt
        dw = self.It_inv @ (M - np.cross(w, self.I @ w))
        dq = 0.5 * quat_mul(q, np.r_[0.0, w])
        dpos = R @ vb
        return np.r_[dpos, dv, dq, dw]

    def run(self, launch: Launch = Launch(), wind: Wind = Wind(), opts: SimOptions = SimOptions()) -> dict:
        th = np.radians(launch.pitch)
        ga = np.radians(launch.gamma)
        q = euler_to_quat(np.radians(launch.bank), th, np.radians(launch.heading))
        a0 = th - ga
        bs = np.radians(launch.sideslip)
        vb = launch.speed * np.array([np.cos(a0) * np.cos(bs), np.sin(bs), np.sin(a0) * np.cos(bs)])
        s = np.r_[0.0, 0.0, -launch.height, vb, q, 0.0, np.radians(launch.pitch_rate), np.radians(launch.yaw_rate)]
        rng = np.random.default_rng(wind.seed)
        gust = np.zeros(3)
        dt = opts.dt
        n_out = max(1, int(round(1.0 / (opts.out_hz * dt))))
        rec = {k: [] for k in ("t", "x", "y", "h", "roll", "pitch", "yaw", "V", "Vg", "alpha", "beta", "CL", "CD",
                               "qw", "qx", "qy", "qz", "p", "q", "r", "eta")}
        t = 0.0
        k = 0
        landed = False
        diverged = False
        while t < opts.t_max:
            # gusts (Gauss-Markov), frozen during the RK stages
            if wind.gust_sigma > 0:
                Vref = max(np.linalg.norm(s[3:6]), 1.0)
                a = Vref / wind.gust_length
                gust += -a * gust * dt + wind.gust_sigma * np.sqrt(2 * a * dt) * rng.standard_normal(3)
            wind_e = wind.mean_ned() + gust
            if k % n_out == 0:
                self._record(rec, t, s, wind_e)
            k1 = self.deriv(s, wind_e)
            k2 = self.deriv(s + 0.5 * dt * k1, wind_e)
            k3 = self.deriv(s + 0.5 * dt * k2, wind_e)
            k4 = self.deriv(s + dt * k3, wind_e)
            s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            s[6:10] /= np.linalg.norm(s[6:10])
            t += dt
            k += 1
            if -s[2] <= opts.floor:
                landed = True
                break
            if not np.all(np.isfinite(s)) or np.linalg.norm(s[3:6]) > 60.0 or np.linalg.norm(s[10:13]) > 200.0:
                diverged = True
                break
        self._record(rec, t, s, wind.mean_ned() + gust)
        out = {k: np.asarray(v) for k, v in rec.items()}
        out["landed"] = landed and not diverged
        out["stats"] = self.stats(out, launch)
        out["stats"]["diverged"] = diverged
        # energy audit: without wind nothing may add mechanical energy (g h + V^2/2, inertial speed)
        if wind.speed == 0 and wind.vertical == 0 and wind.gust_sigma == 0 and len(out["t"]) > 3:
            t = out["t"]
            vx, vy, vh = (np.gradient(out[k], t) for k in ("x", "y", "h"))
            E = (G * out["h"] + 0.5 * (vx ** 2 + vy ** 2 + vh ** 2))[:-5]     # skip touchdown samples
            gain = float(np.max(E - np.minimum.accumulate(E))) if len(E) > 2 else 0.0
            out["stats"]["energy_gain"] = gain
            out["stats"]["energy_ok"] = gain < 0.06 * E[0] + 0.5 if len(E) else True
        return out

    def _record(self, rec, t, s, wind_e):
        pos, vb, q, w = s[:3], s[3:6], s[6:10], s[10:13]
        R = quat_to_R(q)
        v_rel = vb - R.T @ wind_e
        F, M, alpha, beta, V, C = self._aero(v_rel, w)
        roll, pitch, yaw = quat_to_euler(q)
        wc = self.tab.wind_coeffs(float(np.clip(alpha, self.tab.alpha[0], self.tab.alpha[-1])), beta,
                                  float(np.clip(V, self.tab.V[0], self.tab.V[-1])))
        rec["t"].append(t)
        rec["x"].append(pos[0])
        rec["y"].append(pos[1])
        rec["h"].append(-pos[2])
        rec["roll"].append(np.degrees(roll))
        rec["pitch"].append(np.degrees(pitch))
        rec["yaw"].append(np.degrees(yaw))
        rec["V"].append(V)
        rec["Vg"].append(np.linalg.norm((R @ vb)[:2]))
        rec["alpha"].append(alpha)
        rec["beta"].append(beta)
        rec["CL"].append(wc["CL"])
        rec["CD"].append(wc["CD"])
        rec["qw"].append(q[0]); rec["qx"].append(q[1]); rec["qy"].append(q[2]); rec["qz"].append(q[3])
        rec["p"].append(w[0]); rec["q"].append(w[1]); rec["r"].append(w[2])
        if self.tab.eta.shape[-1]:
            rec["eta"].append(self.tab.eta_at(float(np.clip(alpha, self.tab.alpha[0], self.tab.alpha[-1])),
                                              float(np.clip(V, self.tab.V[0], self.tab.V[-1]))) * (V / max(V, 1e-6)))
        else:
            rec["eta"].append(np.zeros(0))

    @staticmethod
    def stats(out, launch: Launch) -> dict:
        x, y, h, t = out["x"], out["y"], out["h"], out["t"]
        dist = np.hypot(x - x[0], y - y[0])
        drop = launch.height - h[-1]
        # glide ratio over the second half of the flight (after the launch transient)
        i0 = len(t) // 2
        dh = h[i0] - h[-1]
        glide = float((dist[-1] - dist[i0]) / dh) if dh > 1e-3 else None
        return {
            "flight_time": float(t[-1]),
            "distance": float(dist[-1]),
            "max_distance": float(dist.max()),
            "max_altitude": float(h.max()),
            "max_speed": float(np.max(out["V"])),
            "mean_speed": float(np.mean(out["V"])),
            "lateral_drift": float(y[-1] - y[0]),
            "glide_ratio_overall": float(dist[-1] / drop) if drop > 1e-3 else None,
            "glide_ratio_late": glide,
            "max_alpha": float(np.max(out["alpha"])),
            "min_alpha": float(np.min(out["alpha"])),
            "landed": bool(out["landed"]),
            "loops": int(np.sum(np.abs(np.diff(np.unwrap(np.radians(out["pitch"])))) ) // (2 * np.pi)),
        }
