"""Tutorial 7 (advanced, needs OpenFOAM in WSL) – RANS CFD for your design and a comparison with the fast model.

    uv run python examples/07_rans_for_my_design.py [--alphas 0 6 12] [--procs 12]

Queues RANS cases (OpenFOAM k-omega SST on the aeroelastically deformed paper, 5 m/s) for one design in the CFD
database (data/paperfold.db), runs them (~1.5-2 min each), and prints RANS next to the elastic vortex lattice for the
same shapes. Every case is kept in data/cfd/<case>/ (for ParaView: create an empty case.foam there and open it).
"""
import argparse

from paperfold.surrogate import db
from paperfold.surrogate import pipeline as pl
from paperfold.web.services import full_params

MY_DART = {"family": "classic", "nose_angle1": 42.0, "nose_angle2": 20.0, "nose_drop": 0.025,
           "keel_nose": 0.012, "keel_tail": 0.020, "dihedral": 4.0, "elevator": 8.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.0, 6.0, 12.0])
    ap.add_argument("--procs", type=int, default=12, help="MPI ranks per case")
    a = ap.parse_args()
    params = full_params(MY_DART) | {"family": "classic"}
    did = db.add_design("tutorial_my_dart", params, notes="examples/07")       # returns the existing id if known
    done = {r["alpha"] for r in db.runs("done") if r["design_id"] == did and r["V"] == 5.0 and r["beta"] == 0}
    for al in a.alphas:
        if al not in done:
            db.add_run(did, al, 0.0, 5.0, True, "tutorial", "tutorial")            # alpha, beta, V, aeroelastic
    print(f"design {did}: running {len([x for x in a.alphas if x not in done])} RANS case(s) ...")
    pl.run_queue(None, parallel=1, procs=a.procs, n_iter=600,
                 progress=lambda f, m: print(f"  {100 * f:3.0f} % {m}", flush=True))
    print("\n alpha |   CL VLM   CL RANS |   CD VLM   CD RANS |   Cm VLM   Cm RANS")
    for r in sorted((r for r in db.runs("done") if r["design_id"] == did), key=lambda r: r["alpha"]):
        lo, hi = r["lofi"], r["cfd"]
        print(f" {r['alpha']:5.1f} | {lo['CL']:8.3f} {hi['CL']:8.3f}  | {lo['CD']:8.4f} {hi['CD']:8.4f}  | "
              f"{lo['Cm']:8.4f} {hi['Cm']:8.4f}   ({r['case_dir']})")
    failed = [r for r in db.runs("failed") if r["design_id"] == did]
    if failed:
        print(f"{len(failed)} case(s) failed - see the log.* files in their case folders")


if __name__ == "__main__":
    main()
