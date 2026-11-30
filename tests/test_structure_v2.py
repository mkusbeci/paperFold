"""Structural model v2 (colleague review 2026-11-30): analytic benchmarks of scripts/struct_bench.py as tests."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import struct_bench as sb  # noqa: E402

from paperfold.model import STRUCTURE_MODELS, structure_model  # noqa: E402
from paperfold.structure.shell import PaperShell  # noqa: E402

V2_BENCH = dict(membrane_factor=1.0, layers="contact", offsets=True, contact_factor=STRUCTURE_MODELS["v2"]["contact_factor"])


def _strip(h=0.004, L=0.1):
    V2, F = sb.rect_mesh(2 * L + sb.CLAMP, 0.02, h, x_lines=(0.0, L, 2 * L), x0=-sb.CLAMP)
    x = V2[:, 0]
    X3 = np.where(x <= L + 1e-12, x, 2 * L - x)
    lh = np.where(x < L - 1e-12, 0.0, np.where(x > L + 1e-12, 1.0, 0.5))
    facet = (V2[F].mean(1)[:, 0] > L).astype(int)
    mesh = sb._Mesh(V2, np.c_[X3, V2[:, 1], np.zeros(len(V2))], F,
                    sb.edges_on(V2, F, lambda p: abs(p[0] - L) < 1e-12), facet)
    return sb._Plane(mesh, {"tri_key": facet.copy(), "vert_offset": np.c_[np.zeros((len(V2), 2)), lh]})


def test_default_model_is_v1():
    assert structure_model() == "v1"


def test_contact_gap_reproduces_polynomials():
    sh = PaperShell(_strip(), E=5e9, nu=1e-12, bending_factor=1.0, **V2_BENCH)
    X = sh.X0
    assert len(sh.contact_gaps(np.zeros_like(X))) > 100
    for U, scale in ((np.tile([0, 0, 1e-3], (sh.n, 1)), 1e-3), (np.c_[np.zeros((sh.n, 2)), 0.5 * X[:, 0] ** 2], 5e-3)):
        assert np.abs(sh.contact_gaps(U)).max() < 1e-3 * scale


def test_vsection_membrane():
    w, wa = sb.b3_vsection(dict(membrane_factor=1.0), 0.004)
    assert abs(w / wa - 1) < 0.06                    # beam theory; v1 (membrane x0.01) is ~90x too flexible
    w1, _ = sb.b3_vsection(dict(membrane_factor=0.01), 0.004)
    assert w1 / wa > 50


def test_folded_strip_layers():
    w, ws, wl, we = sb.b2_folded_strip(V2_BENCH, 0.004)
    assert abs(we / w - 1) < 0.08                     # crease-connected two-layer beam (32/7 D)
    w, ws, wl, we = sb.b2_folded_strip(dict(V2_BENCH, offsets=False), 0.004)
    assert abs(ws / w - 1) < 0.2                      # coincident frictionless layers: free slip (2 D)
    w, ws, wl, we = sb.b2_folded_strip(dict(V2_BENCH, layers="bonded", contact_factor=1e3), 0.004)
    assert abs(wl / w - 1) < 0.2                      # bonded: laminate (8 D)
