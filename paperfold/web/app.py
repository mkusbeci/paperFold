"""paperFold web GUI (Flask).

Run:  uv run paperfold-gui      (or: uv run python -m paperfold.web.app)
Open: http://127.0.0.1:5000

Pages: Workflow (/), Design & Fold (/design), Aero & Aeroelastics (/aero),
Surrogate training (/train), Flight simulator (/flight), Docs (/docs).
"""
from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

import numpy as np
from flask import Flask, abort, jsonify, render_template, request, send_file

from ..geometry.designs import PARAM_SPACE, PRESETS, default_params
from ..surrogate import db
from . import services as sv

ROOT = Path(__file__).resolve().parents[2]
app = Flask(__name__, static_folder="static", template_folder="templates")
app.json.sort_keys = False
_json_default = app.json.default


def _np_default(o):
    """numpy scalars / arrays in results (e.g. the flight energy audit's np.bool_) -> plain JSON types."""
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return _json_default(o)


app.json.default = _np_default


def ok(data=None, **kw):
    d = {"ok": True}
    if data is not None:
        d["data"] = data
    d.update(kw)
    return jsonify(d)


@app.errorhandler(Exception)
def on_error(e):
    if hasattr(e, "code") and getattr(e, "code", 500) < 500:
        return jsonify({"ok": False, "error": str(e)}), e.code
    traceback.print_exc()
    return jsonify({"ok": False, "error": f"{type(e).__name__}: {e}"}), 500


# --------------------------------------------------------------------------- pages
@app.route("/")
def page_workflow():
    req = (ROOT / "requirements.txt").read_text(encoding="utf-8", errors="ignore") if (ROOT / "requirements.txt").exists() else ""
    return render_template("workflow.html", page="workflow", requirements=req)


@app.route("/design")
def page_design():
    return render_template("design.html", page="design")


@app.route("/aero")
def page_aero():
    return render_template("aero.html", page="aero")


@app.route("/train")
def page_train():
    return render_template("train.html", page="train")


@app.route("/flight")
def page_flight():
    return render_template("flight.html", page="flight")


@app.route("/docs/img/<path:fname>")
def docs_img(fname: str):
    from flask import send_from_directory
    return send_from_directory(ROOT / "docs" / "img", fname)


@app.route("/docs")
@app.route("/docs/<path:name>")
def page_docs(name: str = "README"):
    import markdown
    docs_dir = ROOT / "docs"
    files = sorted(p.stem for p in docs_dir.glob("*.md")) +         sorted(f"tutorials/{p.stem}" for p in (docs_dir / "tutorials").glob("*.md"))
    name = name.removesuffix(".md")
    path = (docs_dir / f"{name}.md").resolve() if name != "README" else ROOT / "README.md"
    if not path.exists() or docs_dir.resolve() not in path.parents and path != ROOT / "README.md":
        abort(404)
    html = markdown.markdown(path.read_text(encoding="utf-8"), extensions=["tables", "fenced_code", "toc"])
    return render_template("docs.html", page="docs", html=html, files=files, current=name)


# --------------------------------------------------------------------------- api: meta
@app.get("/api/meta")
def api_meta():
    from ..geometry.families import FAMILIES, FAMILY_PRESETS, family_space
    sp = lambda space: {k: {"min": v[0], "max": v[1], "default": v[2], "unit": v[3], "desc": v[4]}  # noqa: E731
                        for k, v in space.items()}
    presets = {k: dict(default_params(), **v, family="classic") for k, v in PRESETS.items()}
    presets.update({k: sv.full_params(v) | {"family": v["family"]} for k, v in FAMILY_PRESETS.items()})
    return ok({"param_space": sp(PARAM_SPACE),                                  # classic (older clients)
               "families": {f: sp(PARAM_SPACE if f == "classic" else family_space(f)) for f in FAMILIES},
               "presets": presets})


@app.get("/api/status")
def api_status():
    return ok(sv.workflow_status())


@app.get("/api/designs")
def api_designs():
    return ok(db.list_designs()[:200])


@app.post("/api/design/save")
def api_design_save():
    j = request.get_json(force=True)
    did = db.add_design(j.get("name") or "custom", sv.full_params(j.get("params")), notes=j.get("notes", "saved from GUI"))
    return ok({"id": did})


@app.post("/api/design/build")
def api_design_build():
    j = request.get_json(force=True)
    t = time.time()
    data = sv.design_payload(j.get("params") or {})
    data["seconds"] = time.time() - t
    return ok(data)


# --------------------------------------------------------------------------- api: aero
@app.post("/api/aero/sweep")
def api_aero_sweep():
    j = request.get_json(force=True)
    return ok(sv.aero_sweep(j.get("params") or {}, V=float(j.get("V", 5)), beta=float(j.get("beta", 0)),
                            use_surrogate=bool(j.get("surrogate", True))))


@app.post("/api/aero/field")
def api_aero_field():
    j = request.get_json(force=True)
    return ok(sv.aero_field(j.get("params") or {}, float(j.get("alpha", 8)), float(j.get("beta", 0)),
                            float(j.get("V", 5)), bool(j.get("elastic", True)), bool(j.get("streamlines", True)),
                            float(j.get("exaggerate", 1.0))))


# --------------------------------------------------------------------------- api: flight
@app.post("/api/flight/run")
def api_flight_run():
    j = request.get_json(force=True)
    anchor = None
    if j.get("rans"):
        rd = sv.rans_design(j.get("params") or {})
        if rd is None:
            return jsonify({"ok": False, "error": "this design has no RANS alpha sweep in the database (tutorial 7)"})
        anchor = {"design_id": rd["design_id"]}
    return ok(sv.run_flight(j.get("params") or {}, j.get("launch") or {}, j.get("wind") or {},
                            use_surrogate=bool(j.get("surrogate", True)), design_name=j.get("name", ""), anchor=anchor))


@app.post("/api/design/rans")
def api_design_rans():
    """Does this exact design have a RANS alpha sweep in the database? (Flight page: fly on RANS data)"""
    return ok(sv.rans_design((request.get_json(force=True) or {}).get("params") or {}))


@app.get("/api/flights")
def api_flights():
    return ok(db.list_flights(100))


@app.post("/api/promo/save")
def api_promo_save():
    f = request.files.get("file")
    if not f:
        abort(400)
    sv.PROMO_DIR.mkdir(parents=True, exist_ok=True)
    name = Path(request.form.get("name") or f.filename or f"paperfold_{int(time.time())}.webm").name
    path = sv.PROMO_DIR / name
    f.save(path)
    return ok({"path": str(path)})


@app.post("/api/promo/render")
def api_promo_render():
    """Server-side PyVista render of a flight to MP4 (background job)."""
    j = request.get_json(force=True)
    from ..viz.promo import render_flight_video
    jid = sv.start_job("promo_video", render_flight_video, j.get("params") or {}, j.get("launch") or {},
                       j.get("wind") or {}, bool(j.get("surrogate", True)), j.get("name") or "")
    return ok({"job": jid})


@app.post("/api/promo/fold")
def api_promo_fold():
    """Server-side fold-sequence + turntable MP4 (background job)."""
    j = request.get_json(force=True)
    from ..viz.foldrender import render_fold_video_v2
    jid = sv.start_job("promo_fold_video", render_fold_video_v2, j.get("params") or {}, j.get("name") or "")
    return ok({"job": jid})


# --------------------------------------------------------------------------- api: training
@app.get("/api/train/runs")
def api_train_runs():
    rows = db.runs()
    designs = {d["id"]: d["name"] for d in db.list_designs()}
    out = []
    for r in rows[-500:]:
        out.append({k: r[k] for k in ("id", "design_id", "alpha", "beta", "V", "status", "source", "cells", "seconds", "batch")}
                   | {"design": designs.get(r["design_id"], "?"),
                      "cfd": {k: r["cfd"].get(k) for k in ("CL", "CD", "Cm")} if r["cfd"] else None,
                      "lofi": {k: r["lofi"].get(k) for k in ("CL", "CD", "Cm", "max_deflection")} if r["lofi"] else None})
    return ok(out)


@app.get("/api/train/models")
def api_train_models():
    ms = db.list_models()
    for m in ms:
        if m["metrics"]:
            m["metrics"].pop("info", None)
    return ok(ms[:20])


@app.post("/api/train/queue")
def api_train_queue():
    from ..surrogate import pipeline as pl
    j = request.get_json(force=True)
    kind = j.get("kind", "lhs")
    if kind == "presets":
        ids = pl.add_preset_runs()
    elif kind == "lhs":
        ids = pl.initial_batch(int(j.get("n", 8)), int(j.get("per", 3)), seed=int(j.get("seed", int(time.time()) % 10000)))
    elif kind == "active":
        ids = [p.get("run_id") for p in pl.propose(int(j.get("n", 8)), kind=j.get("model"))]
    else:
        abort(400)
    return ok({"queued": len(ids)})


@app.post("/api/train/run")
def api_train_run():
    from ..surrogate import pipeline as pl
    j = request.get_json(force=True)
    jid = sv.start_job("cfd_queue", lambda progress: pl.run_queue(j.get("max"), int(j.get("parallel", 2)),
                                                                  int(j.get("procs", 12)), int(j.get("iters", 600)),
                                                                  progress=progress))
    return ok({"job": jid})


@app.post("/api/train/fit")
def api_train_fit():
    from ..surrogate import pipeline as pl
    j = request.get_json(force=True)
    kind = j.get("model", "gp")
    jid = sv.start_job("train_" + kind, lambda progress: {k: v for k, v in pl.train(kind).items() if k != "metrics"})
    return ok({"job": jid})


@app.post("/api/train/clear_failed")
def api_clear_failed():
    db.q("UPDATE cfd_runs SET status='queued' WHERE status='failed'")
    return ok()


@app.get("/api/jobs")
def api_jobs():
    return ok(db.list_jobs(20))


@app.get("/api/cfd/<int:rid>/render.png")
def api_cfd_render(rid: int):
    from ..viz.cfdview import render_run
    path = render_run(rid)
    if not path:
        abort(404)
    return send_file(path, mimetype="image/png")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    app.run(host=a.host, port=a.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
