"""Printable fold template: crease pattern at true scale + numbered folding instructions (PDF).

    uv run python -m paperfold.export --preset arrow -o arrow.pdf
    uv run python -m paperfold.export --params my_design.json -o my_design.pdf
    uv run python -m paperfold.export --params data/study_quick/report/hall_of_fame.json --index 0 -o best.pdf
    uv run python -m paperfold.export --family lock --set lock_angle=36 elevator=8 -o lock.pdf

Page 1 is the unfolded sheet at 1:1 (print at "actual size" / 100 %, no "fit to page"). Lines are drawn as seen
from the printed side, which is the *front* of the sheet: blue dashed = valley fold (paper comes towards you),
red dash-dot = mountain fold (paper goes away from you), thick black = cut. The number next to a line is the step
on page 2. The printer cannot print to the edge, so lines stop a few millimetres short of it; fold the printed
sheet itself. Page 2 lists the steps and the design's key numbers (mass, span, centre of gravity, ...).

Python: ``export_template(params, "out.pdf")`` (params: a preset name or a parameter dict, see
``paperfold.geometry.designs.build``, or a ``Design`` object from your own fold sequence). Also writes ``out.json`` with the full parameter set unless ``json=False``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

VALLEY = dict(color="#1f63c6", ls=(0, (6, 3)), lw=1.1)
MOUNTAIN = dict(color="#c62828", ls=(0, (9, 3, 2, 3)), lw=1.1)
CUT = dict(color="black", ls="-", lw=2.0)
MM_PER_INCH = 25.4


def _resolve(params) -> dict:
    """Full parameter dict for a preset name or a (partial) parameter dict."""
    from .geometry.designs import PRESETS
    from .geometry.families import FAMILY_PRESETS
    from .web.services import full_params
    if isinstance(params, str):
        if params in FAMILY_PRESETS:
            return full_params(FAMILY_PRESETS[params])
        if params in PRESETS:
            return full_params(PRESETS[params])
        raise KeyError(f"unknown preset {params!r} (classic: {sorted(PRESETS)}, families: {sorted(FAMILY_PRESETS)})")
    return full_params(params)


def design_sheet(params) -> dict:
    """Crease pattern, cuts, steps and key numbers of a design (sheet coordinates in metres)."""
    from .geometry.designs import Design, build
    from .geometry.kinematics import crease_gaps
    from .model import PaperPlane
    if isinstance(params, Design):                 # a custom fold sequence (examples/06_custom_fold_sequence.py)
        d, p = params, dict(params.params, family=params.family, gsm=params.gsm)
    else:
        p = _resolve(params)
        d = build(p)
    plane = PaperPlane(d)
    eng = d.engine
    creases = []
    for L in plane.links:
        if L.flat_open:
            continue
        phi = L.s * eng.steps[L.step].angle
        creases.append({"a": np.array(L.shared.coords[0]), "b": np.array(L.shared.coords[-1]),
                        "mv": "valley" if phi > 0 else "mountain", "step": int(L.step)})
    cuts = [{"a": np.asarray(c.a), "b": np.asarray(c.b), "step": int(c.step)} for c in eng.cuts]
    ext = plane.extents()
    mp = plane.massprops
    return {"params": p, "family": p.get("family", "classic"), "w": eng.width, "h": eng.height,
            "creases": creases, "cuts": cuts, "discarded": [np.asarray(pg.exterior.coords) for pg in eng.discarded],
            "steps": [{"kind": s.kind, "name": s.name, "description": s.description, "fold_type": s.fold_type,
                       "angle": s.angle, "role": s.role} for s in eng.steps],
            "warnings": list(eng.warnings), "torn": bool(crease_gaps(eng, plane.pose)),
            "mass": float(mp.mass), "cg": mp.cg.tolist(), "extents": ext, "n_cuts": int(eng.n_cuts),
            "max_layers": int(eng.summary()["max_layers"])}


def _shape_angle(st: dict) -> str:
    """Human-readable final 3D angle of a fold step (the flat engine folds everything to 180 deg first)."""
    a = st["angle"]
    if st["kind"] != "fold" or abs(abs(a) - 180.0) < 1e-6:
        return ""
    role = st["role"] or ""
    if role.startswith("wing"):
        return f"  Open it to {a:.0f}° from the keel ({90 - a:+.0f}° dihedral)."
    if role.startswith("elevator"):
        return f"  Set the flap to {-a:+.1f}° (+ = trailing edge up)."
    if role.startswith("winglet"):
        return f"  Set the winglet to {abs(a):.0f}° from the wing."
    return f"  Final angle {abs(a):.0f}°."


def export_template(params, path, json_out: bool = True, title: str | None = None) -> Path:
    """Write the two-page PDF template (and the parameter JSON next to it). Returns the PDF path."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    s = design_sheet(params)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    W, H = s["w"] * 1e3, s["h"] * 1e3                  # mm
    name = title or (params if isinstance(params, str) else getattr(params, "name", None)
                     or f"{s['family']} design")
    numbers = {}                                        # step index -> number shown to the user (1-based)
    for k, st in enumerate(s["steps"]):
        numbers[k] = len(numbers) + 1
    with PdfPages(path) as pdf:
        # ---------------------------------------------------------------- page 1: crease pattern at 1:1
        fig = plt.figure(figsize=(W / MM_PER_INCH, H / MM_PER_INCH))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")
        for pg in s["discarded"]:
            ax.fill(pg[:, 0] * 1e3, pg[:, 1] * 1e3, color="#dddddd", zorder=0)
        best = {}                                       # longest segment per step carries the label
        for c in s["creases"]:
            a, b = c["a"] * 1e3, c["b"] * 1e3
            ax.plot([a[0], b[0]], [a[1], b[1]], **(VALLEY if c["mv"] == "valley" else MOUNTAIN), zorder=2)
            ln = float(np.hypot(*(b - a)))
            if ln > best.get(c["step"], (0, None))[0]:
                best[c["step"]] = (ln, (a + b) / 2)
        for c in s["cuts"]:
            a, b = c["a"] * 1e3, c["b"] * 1e3
            ax.plot([a[0], b[0]], [a[1], b[1]], **CUT, zorder=3)
            best.setdefault(c["step"], (0, (a + b) / 2))
        for st, (_, m) in best.items():
            x, y = np.clip(m, [8, 8], [W - 8, H - 8])
            ax.text(x, y, str(numbers[st]), fontsize=7, ha="center", va="center", zorder=4,
                    bbox=dict(boxstyle="circle,pad=0.2", fc="white", ec="#555555", lw=0.5))
        ax.annotate("", xy=(W / 2, H - 12), xytext=(W / 2, H - 32),
                    arrowprops=dict(arrowstyle="->", color="#888888", lw=0.8))
        ax.text(W / 2 + 3, H - 24, "nose", fontsize=7, color="#888888", va="center")
        leg = (f"{name}  ·  print at 100 % (actual size) on A4 {s['params'].get('gsm', 80):.0f} g/m², fold this sheet "
               "with the print facing you\nblue dashed = valley  ·  red dash-dot = mountain  ·  black = cut  ·  "
               "numbers = steps on page 2")
        ax.text(W / 2, 9, leg, fontsize=6, ha="center", va="bottom", color="#444444", linespacing=1.4)
        pdf.savefig(fig)
        plt.close(fig)
        # ---------------------------------------------------------------- page 2: instructions + key numbers
        fig = plt.figure(figsize=(210 / MM_PER_INCH, 297 / MM_PER_INCH))
        fig.text(0.08, 0.95, f"Folding instructions: {name}", fontsize=14, weight="bold", va="top")
        y = 0.91
        for k, st in enumerate(s["steps"]):
            kind = ("CUT" if st["kind"] == "cut" else st["fold_type"].upper()) if st["kind"] in ("fold", "cut") else \
                st["kind"].upper()
            txt = f"{numbers[k]:2d}. {st['name']} [{kind}] – {st['description']}{_shape_angle(st)}"
            import textwrap
            for i, line in enumerate(textwrap.wrap(txt, 98, subsequent_indent="      ")):
                fig.text(0.08, y, line, fontsize=8.5, va="top", family="DejaVu Sans")
                y -= 0.019
            y -= 0.006
        e = s["extents"]
        cg = s["cg"]
        facts = [("family", s["family"]), ("mass", f"{s['mass'] * 1e3:.2f} g"),
                 ("span × length", f"{e['span'] * 1e3:.0f} × {e['length'] * 1e3:.0f} mm"),
                 ("centre of gravity", f"{cg[0] * 1e3:.0f} mm behind the nose, {cg[2] * 1e3:+.0f} mm vertical"),
                 ("cuts", f"{s['n_cuts']} (rule: ≤ 3)"), ("most layers in one place", str(s["max_layers"])),
                 ("rule check", "ok" if not s["warnings"] and not s["torn"] else
                  "; ".join(s["warnings"] + (["a crease does not close in 3D (torn)"] if s["torn"] else [])))]
        y -= 0.02
        fig.text(0.08, y, "Key numbers", fontsize=11, weight="bold", va="top")
        y -= 0.03
        for k_, v in facts:
            fig.text(0.08, y, k_, fontsize=8.5, va="top", color="#555555")
            fig.text(0.38, y, v, fontsize=8.5, va="top")
            y -= 0.02
        y -= 0.02
        fig.text(0.08, y, "Parameters", fontsize=11, weight="bold", va="top")
        y -= 0.03
        items = [(k_, v) for k_, v in s["params"].items() if k_ != "family"]
        for i, (k_, v) in enumerate(items):
            col, row = i % 2, i // 2
            fig.text(0.08 + 0.45 * col, y - 0.018 * row, f"{k_} = {v:.4g}", fontsize=8, va="top", family="monospace")
        fig.text(0.08, 0.03, "Throw it level and gently (about 5–6 m/s). If it dives, bend both elevators up a little; "
                 "if it climbs and stalls, bend them down.", fontsize=7.5, color="#555555")
        pdf.savefig(fig)
        plt.close(fig)
    if json_out:
        path.with_suffix(".json").write_text(json.dumps(s["params"], indent=1, default=float))
    return path


def _parse_set(items) -> dict:
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k.strip()] = float(v)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Printable A4 fold template (PDF) of a paperFold design.")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--preset", help="classic preset (dart, arrow, ...) or family preset (nakamura, wide_glider)")
    g.add_argument("--params", help="JSON file with design parameters: a parameter dict, {'params': {...}}, or a "
                                    "list such as a study's report/hall_of_fame.json (see --index)")
    g.add_argument("--family", choices=("classic", "lock", "wide"), help="start from the family defaults")
    ap.add_argument("--set", nargs="*", metavar="KEY=VALUE", help="override parameters, e.g. elevator=8 dihedral=3")
    ap.add_argument("--index", type=int, default=0, help="entry of a list given with --params (0 = the best)")
    ap.add_argument("-o", "--out", default="paperfold_template.pdf")
    a = ap.parse_args(argv)
    if a.params:
        p = json.loads(Path(a.params).read_text())
        if isinstance(p, list):                 # e.g. hall_of_fame.json
            p = p[a.index]
        p = p.get("params", p)
    elif a.family:
        p = {"family": a.family}
    else:
        p = _resolve(a.preset or "arrow")
    p = dict(_resolve(p) if isinstance(p, dict) else p, **_parse_set(a.set))
    out = export_template(p, a.out, title=a.preset)
    print("written", out, "and", out.with_suffix(".json"))


if __name__ == "__main__":
    main()
