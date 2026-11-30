# Tutorial 7 (advanced) – RANS CFD and calibration

Script: [`examples/07_rans_for_my_design.py`](../../examples/07_rans_for_my_design.py) · time: 30 minutes +
~2 min per CFD case · needs OpenFOAM

The fast model (vortex lattice) is good at lift and drag but its pitching moment – the number that decides
stability – is uncertain by about as much as the margins being designed for. RANS CFD is the referee: it checks the
fast model, calibrates it, and has the final word on a champion.

## Set-up (once)

paperFold drives **OpenFOAM Foundation v14**. On Windows it runs in WSL:

1. `wsl --install -d Ubuntu-22.04`, then inside Ubuntu install OpenFOAM 14 from
   [openfoam.org/download](https://openfoam.org/download/) so that `/opt/openfoam14/etc/bashrc` exists, plus
   OpenMPI.
2. Check: `wsl -d Ubuntu-22.04 -- bash -lc "source /opt/openfoam14/etc/bashrc && simpleFoam -help"`.
3. Other distribution names or install paths: change `WSL_DISTRO` and `FOAM_BASHRC` at the top of
   `paperfold/cfd/openfoam.py`. On Linux, the same scripts can run without WSL with small changes to `run_case`.

Details of the case (meshing with snappyHexMesh, the zero-thickness paper as a baffle, k-ω SST, forces about the
CG) and solved pitfalls: [CFD.md](../CFD.md).

## RANS for your design

```
uv run python examples/07_rans_for_my_design.py --alphas 0 8 --procs 12
```

```python
from paperfold.surrogate import db
from paperfold.surrogate import pipeline as pl
from paperfold.web.services import full_params

did = db.add_design("tutorial_my_dart", full_params(my_dart) | {"family": "classic"})
for alpha in (0.0, 8.0):
    db.add_run(did, alpha, 0.0, 5.0, True, "tutorial", "tutorial")     # alpha, beta, V, aeroelastic, source, batch
pl.run_queue(None, parallel=1, procs=12, n_iter=600)                   # runs every queued case
for r in db.runs("done"):
    if r["design_id"] == did:
        print(r["alpha"], r["lofi"]["CL"], r["cfd"]["CL"], r["lofi"]["Cm"], r["cfd"]["Cm"], r["case_dir"])
```

For every case the pipeline computes the elastic deformation at that flow condition, writes the deformed surface
(with the real elevator deflection) as an STL, meshes it, runs OpenFOAM, and stores RANS and VLM coefficients for the
*same* shape in the database (`data/paperfold.db`). Result for `my_dart`:

```
 alpha |   CL VLM   CL RANS |   CD VLM   CD RANS |   Cm VLM   Cm RANS
   0.0 |   -0.064   -0.059  |   0.0189   0.0156  |   0.0281   0.0250
   8.0 |    0.160    0.169  |   0.0337   0.0327  |  -0.0161  -0.0193
```

The cases stay in `data/cfd/<case>/` (VTK surface output in `VTK/`; for ParaView create an empty `case.foam` file
in the folder and open it), or click a run on the GUI's CFD page for a rendered view. Failed cases keep their `log.*` files; `UPDATE cfd_runs SET status='queued' WHERE status='failed'`
re-queues them.

## Calibrate the fast model

```python
from paperfold.surrogate import calib
rec = calib.refit()            # fits on all elastic 5 m/s, beta = 0 RANS runs (>= 6 designs), saves data/models/calib.json
print(rec["cv"])               # leave-one-design-out RMSE with / without correction and the gate per part
```

The calibration has six coefficients with a physical meaning (aspect-ratio-dependent pitching-moment offset,
neutral-point shift and lift-slope factor). Each part is only used if it predicts *unseen designs* at least 15 %
better than no correction. With the published data the lift part passes and the pitching-moment part does not:
on the corrected mesh the vortex lattice's pitching moment needs no systematic correction. Once
`data/models/calib.json` exists it replaces the shipped calibration in every aero table (delete `data/tables/`).

The Gaussian-process surrogate (GUI: CFD & Surrogate page, `pl.train("gp")`, `pl.propose(...)` for active
learning) learns the remaining RANS − VLM difference over all 20 inputs; in the study it only chooses where to run
CFD next. See [SURROGATE.md](../SURROGATE.md).

## RANS acceptance of a study

```
uv run python scripts/rans_acceptance.py --study data/study_mine --per-family 6 --final 4
```

1. takes the best *distinct* designs of every family;
2. runs RANS α-sweeps (0–16°, 5 m/s) for them;
3. flies them on their own RANS data (the aero table is shifted onto the RANS points), with the trim restored by a
   constant pitching-moment shift – like a thrower bending the elevator;
4. converts that shift into a real elevator angle, sweeps those designs again and flies them without any shift.
   Accepted = a stable trim in the RANS points alone with ≥ 3 % margin and valid flights; the best is the champion.

Results: `<study>/report/acceptance.md` and `acceptance.json`. The PDF report (`scripts/study_pdf.py`) and the
final video (`scripts/final_video.py`) use them.

## Lessons from the published study

* **Check the CFD geometry, not only the solver.** Twice the CFD surface was wrong in a way the fast model shared:
  elevators missing, then a slot along the centre line. Two models that agree are not validated if they share an
  input – the test that catches it is one line (the meshed area must equal the geometric area).
* **Low-fidelity stability margins of a few percent are not certifiable.** Never crown a design without flying it on
  its own RANS data.

**Back to the [user guide](../USER_GUIDE.md).**
