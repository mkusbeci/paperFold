"""SQLite project database (data/paperfold.db).

Tables
------
designs   : named parameter sets of the classic family
cfd_runs  : one RANS case each (design, alpha, beta, V) with its status,
            CFD coefficients and the matching low-fidelity (VLM elastic)
            coefficients on the same deformed geometry
models    : trained surrogates (file path + metrics)
flights   : simulated flights (launch, wind, statistics) - the "flight data collection"
jobs      : background jobs shown on the workflow page
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
# PAPERFOLD_DB: use another database file (e.g. an isolated copy for structural-model experiments)
DB_PATH = Path(__import__("os").environ.get("PAPERFOLD_DB") or DATA / "paperfold.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS designs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT, params TEXT, created REAL, notes TEXT
);
CREATE TABLE IF NOT EXISTS cfd_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    design_id INTEGER, alpha REAL, beta REAL, V REAL, aeroelastic INTEGER,
    status TEXT, case_dir TEXT, source TEXT, cells INTEGER, seconds REAL,
    cfd TEXT, lofi TEXT, extra TEXT, created REAL, updated REAL, batch TEXT
);
CREATE TABLE IF NOT EXISTS models (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT, path TEXT, metrics TEXT, n_train INTEGER, created REAL, notes TEXT
);
CREATE TABLE IF NOT EXISTS flights (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    design_id INTEGER, design_name TEXT, launch TEXT, wind TEXT, stats TEXT, source TEXT, created REAL
);
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT, status TEXT, progress REAL, message TEXT, result TEXT, created REAL, updated REAL
);
"""

_lock = threading.RLock()


def connect() -> sqlite3.Connection:
    DATA.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=30, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def q(sql, args=(), one=False):
    with _lock:
        con = connect()
        try:
            cur = con.execute(sql, args)
            con.commit()
            rows = cur.fetchall()
            if sql.strip().upper().startswith("INSERT"):
                return cur.lastrowid
            return (rows[0] if rows else None) if one else rows
        finally:
            con.close()


def dumps(x) -> str:
    return json.dumps(x, default=float)


def loads(s):
    return json.loads(s) if s else None


# ------------------------------------------------------------------ designs
def add_design(name: str, params: dict, notes: str = "") -> int:
    row = q("SELECT id FROM designs WHERE name=? AND params=?", (name, dumps(params)), one=True)
    if row:
        return row["id"]
    return q("INSERT INTO designs(name, params, created, notes) VALUES(?,?,?,?)", (name, dumps(params), time.time(), notes))


def get_design(did: int) -> dict | None:
    r = q("SELECT * FROM designs WHERE id=?", (did,), one=True)
    return {"id": r["id"], "name": r["name"], "params": loads(r["params"]), "created": r["created"]} if r else None


def list_designs() -> list[dict]:
    return [{"id": r["id"], "name": r["name"], "params": loads(r["params"]), "created": r["created"]}
            for r in q("SELECT * FROM designs ORDER BY id DESC")]


# ------------------------------------------------------------------ cfd runs
def add_run(design_id, alpha, beta, V, aeroelastic=True, source="lhs", batch="") -> int:
    return q("INSERT INTO cfd_runs(design_id, alpha, beta, V, aeroelastic, status, source, created, updated, batch)"
             " VALUES(?,?,?,?,?,?,?,?,?,?)", (design_id, alpha, beta, V, int(aeroelastic), "queued", source, time.time(),
                                             time.time(), batch))


def update_run(rid, **kw):
    sets, args = [], []
    for k, v in kw.items():
        sets.append(f"{k}=?")
        args.append(dumps(v) if isinstance(v, (dict, list)) else v)
    sets.append("updated=?")
    args.append(time.time())
    args.append(rid)
    q(f"UPDATE cfd_runs SET {', '.join(sets)} WHERE id=?", tuple(args))


def runs(status: str | None = None) -> list[dict]:
    rows = q("SELECT * FROM cfd_runs" + (" WHERE status=?" if status else "") + " ORDER BY id",
             (status,) if status else ())
    out = []
    for r in rows:
        d = dict(r)
        for k in ("cfd", "lofi", "extra"):
            d[k] = loads(d[k])
        out.append(d)
    return out


# ------------------------------------------------------------------ models / flights / jobs
def add_model(kind, path, metrics, n_train, notes="") -> int:
    return q("INSERT INTO models(kind, path, metrics, n_train, created, notes) VALUES(?,?,?,?,?,?)",
             (kind, str(path), dumps(metrics), n_train, time.time(), notes))


def latest_model(kind: str | None = None) -> dict | None:
    r = q("SELECT * FROM models" + (" WHERE kind=?" if kind else "") + " ORDER BY id DESC LIMIT 1",
          (kind,) if kind else (), one=True)
    if not r:
        return None
    d = dict(r)
    d["metrics"] = loads(d["metrics"])
    return d


def list_models() -> list[dict]:
    out = []
    for r in q("SELECT * FROM models ORDER BY id DESC"):
        d = dict(r)
        d["metrics"] = loads(d["metrics"])
        out.append(d)
    return out


def add_flight(design_id, design_name, launch, wind, stats, source="sim") -> int:
    return q("INSERT INTO flights(design_id, design_name, launch, wind, stats, source, created) VALUES(?,?,?,?,?,?,?)",
             (design_id, design_name, dumps(launch), dumps(wind), dumps(stats), source, time.time()))


def list_flights(limit=200) -> list[dict]:
    out = []
    for r in q("SELECT * FROM flights ORDER BY id DESC LIMIT ?", (limit,)):
        d = dict(r)
        for k in ("launch", "wind", "stats"):
            d[k] = loads(d[k])
        out.append(d)
    return out


def add_job(kind, message="") -> int:
    return q("INSERT INTO jobs(kind, status, progress, message, created, updated) VALUES(?,?,?,?,?,?)",
             (kind, "running", 0.0, message, time.time(), time.time()))


def update_job(jid, **kw):
    sets, args = [], []
    for k, v in kw.items():
        sets.append(f"{k}=?")
        args.append(dumps(v) if isinstance(v, (dict, list)) else v)
    sets.append("updated=?")
    args.append(time.time())
    args.append(jid)
    q(f"UPDATE jobs SET {', '.join(sets)} WHERE id=?", tuple(args))


def list_jobs(limit=30) -> list[dict]:
    out = []
    for r in q("SELECT * FROM jobs ORDER BY id DESC LIMIT ?", (limit,)):
        d = dict(r)
        d["result"] = loads(d["result"])
        out.append(d)
    return out
