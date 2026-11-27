"""Surrogate models for the multi-fidelity aerodynamic correction.

Inputs  x : normalised design parameters (PARAM_SPACE order) + alpha, |beta|, V
Outputs y : CFD - VLM increments of (CX, CY, CZ, Cl, Cm, Cn)

Lateral symmetry: training uses |beta|; the odd coefficients (CY, Cl, Cn)
change sign with beta (``mirror``).

Two model kinds with predictive uncertainty (needed by active learning):
* ``GPSurrogate``  - one ARD Matern-5/2 Gaussian process per output
  (scikit-learn); best for the first few hundred CFD runs (Keane & Voutchkov).
* ``MLPEnsemble``  - ensemble of small MLPs trained on the GPU (PyTorch);
  scales to thousands of samples, std across members = epistemic uncertainty.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field

import numpy as np

from ..geometry.designs import PARAM_SPACE

TARGETS = ("CX", "CY", "CZ", "Cl", "Cm", "Cn")
ODD = np.array([0, 1, 0, 1, 0, 1], bool)          # odd in beta
PARAM_KEYS = list(PARAM_SPACE.keys())
PARAM_KEYS_V1 = [k for k in PARAM_KEYS if k != "landscape"]
FLOW_RANGES = {"alpha": (-10.0, 45.0), "beta": (0.0, 20.0), "V": (2.0, 18.0)}


def encode_v1(params: dict, alpha: float, beta: float, V: float) -> np.ndarray:
    """Classic-family features (models trained before the family study, 15 inputs)."""
    x = []
    for k in PARAM_KEYS_V1:
        lo, hi = PARAM_SPACE[k][0], PARAM_SPACE[k][1]
        x.append((float(params.get(k, PARAM_SPACE[k][2])) - lo) / (hi - lo))
    for k, v in (("alpha", alpha), ("beta", abs(beta)), ("V", V)):
        lo, hi = FLOW_RANGES[k]
        x.append((v - lo) / (hi - lo))
    return np.array(x)


def _all_ranges():
    from ..geometry.families import COMMON, FAMILIES, SPECIFIC
    rng = {}
    for f in FAMILIES:
        sp = {**SPECIFIC[f], **COMMON} if f != "classic" else {**PARAM_SPACE}
        for k, v in sp.items():
            lo, hi = rng.get(k, (v[0], v[1]))
            rng[k] = (min(lo, v[0]), max(hi, v[1]))
    return rng


def encode(params: dict, alpha: float, beta: float, V: float) -> np.ndarray:
    """Family-aware features: all family parameters (family defaults where not applicable),
    family one-hot, alpha, |beta|, V."""
    from ..geometry.families import FAMILIES, family_defaults
    fam = params.get("family", "classic")
    base = family_defaults(fam) if fam != "classic" else {k: v[2] for k, v in PARAM_SPACE.items()}
    rng = _all_ranges()
    x = []
    for k in sorted(rng):
        lo, hi = rng[k]
        v = float(params.get(k, base.get(k, 0.5 * (lo + hi))))
        x.append((v - lo) / (hi - lo) if hi > lo else 0.0)
    x += [1.0 if fam == f else 0.0 for f in FAMILIES]
    for k, v in (("alpha", alpha), ("beta", abs(beta)), ("V", V)):
        lo, hi = FLOW_RANGES[k]
        x.append((v - lo) / (hi - lo))
    return np.array(x)


def model_n_in(model):
    n = getattr(model, "n_in", None)
    if n is None and getattr(model, "gps", None):
        n = model.gps[0].n_features_in_
    if n is None and hasattr(model, "x_mu"):
        n = len(model.x_mu)
    return n


def encode_for(model, params, alpha, beta, V):
    n = model_n_in(model)
    if n == len(PARAM_KEYS_V1) + 3:
        return encode_v1(params, alpha, beta, V)
    return encode(params, alpha, beta, V)


FEATURES = PARAM_KEYS + ["alpha", "beta", "V"]


def mirror(y: np.ndarray, beta: float) -> np.ndarray:
    y = np.array(y, float)
    if beta < 0:
        y[..., ODD] *= -1
    return y


class Surrogate:
    kind = "base"

    def fit(self, X, Y):
        raise NotImplementedError

    def predict(self, X) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path) -> "Surrogate":
        with open(path, "rb") as f:
            return pickle.load(f)


class GPSurrogate(Surrogate):
    kind = "gp"

    def __init__(self, restarts: int = 2):
        self.restarts = restarts
        self.gps = []

    def fit(self, X, Y):
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
        X, Y = np.asarray(X), np.asarray(Y)
        self.n_in = X.shape[1]
        self.y_mu = Y.mean(0)
        self.y_sd = Y.std(0) + 1e-9
        Yn = (Y - self.y_mu) / self.y_sd
        d = X.shape[1]
        self.gps = []
        for j in range(Y.shape[1]):
            k = ConstantKernel(1.0, (1e-3, 1e2)) * Matern(length_scale=np.ones(d), length_scale_bounds=(5e-2, 1e2), nu=2.5) \
                + WhiteKernel(1e-2, (1e-6, 1.0))
            gp = GaussianProcessRegressor(k, normalize_y=False, n_restarts_optimizer=self.restarts, random_state=j)
            gp.fit(X, Yn[:, j])
            self.gps.append(gp)
        return self

    def predict(self, X):
        X = np.atleast_2d(X)
        mus, sds = [], []
        for j, gp in enumerate(self.gps):
            m, s = gp.predict(X, return_std=True)
            mus.append(m * self.y_sd[j] + self.y_mu[j])
            sds.append(s * self.y_sd[j])
        return np.stack(mus, 1), np.stack(sds, 1)

    def relevance(self) -> dict:
        """ARD length scales (short = influential) per output."""
        from ..geometry.families import FAMILIES
        names = (sorted(_all_ranges()) + [f"family_{f}" for f in FAMILIES] + ["alpha", "beta", "V"]
                 if model_n_in(self) != len(PARAM_KEYS_V1) + 3 else PARAM_KEYS_V1 + ["alpha", "beta", "V"])
        out = {}
        for t, gp in zip(TARGETS, self.gps):
            ls = gp.kernel_.k1.k2.length_scale
            out[t] = dict(zip(names, np.round(1.0 / np.asarray(ls), 4).tolist()))
        return out


class MLPEnsemble(Surrogate):
    kind = "mlp"

    def __init__(self, n_members: int = 8, hidden: int = 96, epochs: int = 1500, lr: float = 3e-3, wd: float = 1e-4):
        self.n_members, self.hidden, self.epochs, self.lr, self.wd = n_members, hidden, epochs, lr, wd
        self.states = []

    def _net(self, d_in, d_out):
        import torch.nn as nn
        h = self.hidden
        return nn.Sequential(nn.Linear(d_in, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                             nn.Linear(h, d_out))

    def fit(self, X, Y):
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        X, Y = np.asarray(X, np.float32), np.asarray(Y, np.float32)
        self.n_in = X.shape[1]
        self.x_mu, self.x_sd = X.mean(0), X.std(0) + 1e-6
        self.y_mu, self.y_sd = Y.mean(0), Y.std(0) + 1e-9
        Xt = torch.tensor((X - self.x_mu) / self.x_sd, device=dev)
        Yt = torch.tensor((Y - self.y_mu) / self.y_sd, device=dev)
        self.d_in, self.d_out = X.shape[1], Y.shape[1]
        self.states = []
        n = len(X)
        for m in range(self.n_members):
            torch.manual_seed(1000 + m)
            net = self._net(self.d_in, self.d_out).to(dev).float()
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs)
            idx = torch.randint(0, n, (n,), device=dev)          # bootstrap
            for ep in range(self.epochs):
                opt.zero_grad()
                loss = ((net(Xt[idx]) - Yt[idx]) ** 2).mean()
                loss.backward()
                opt.step()
                sched.step()
            self.states.append({k: v.detach().cpu() for k, v in net.state_dict().items()})
        return self

    def predict(self, X):
        import torch
        X = np.atleast_2d(np.asarray(X, np.float32))
        Xt = torch.tensor((X - self.x_mu) / self.x_sd)
        preds = []
        with torch.no_grad():
            for st in self.states:
                net = self._net(self.d_in, self.d_out).float()
                net.load_state_dict(st)
                preds.append(net(Xt).numpy())
        P = np.stack(preds) * self.y_sd + self.y_mu
        return P.mean(0), P.std(0)


def make(kind: str) -> Surrogate:
    return {"gp": GPSurrogate, "mlp": MLPEnsemble}[kind]()


def cross_validate(kind: str, X, Y, k: int = 5, seed: int = 0) -> dict:
    """k-fold CV: RMSE, R2 and calibration (fraction of |err| < 2 sigma) per output."""
    X, Y = np.asarray(X), np.asarray(Y)
    n = len(X)
    k = max(2, min(k, n))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, k)
    P = np.zeros_like(Y)
    Sd = np.zeros_like(Y)
    for f in folds:
        tr = np.setdiff1d(perm, f)
        m = make(kind).fit(X[tr], Y[tr])
        P[f], Sd[f] = m.predict(X[f])
    err = P - Y
    out = {}
    for j, t in enumerate(TARGETS):
        ss = ((Y[:, j] - Y[:, j].mean()) ** 2).sum()
        out[t] = {"rmse": float(np.sqrt((err[:, j] ** 2).mean())),
                  "r2": float(1 - (err[:, j] ** 2).sum() / ss) if ss > 0 else None,
                  "cover2s": float((np.abs(err[:, j]) < 2 * Sd[:, j] + 1e-12).mean())}
    return {"per_target": out, "pred": P.tolist(), "true": Y.tolist(), "std": Sd.tolist()}
