# Design optimisation (`paperfold/optimize.py`)

Maximises the **trimmed glide ratio** of the classic family at V = 5 m/s.

* Variables: nose_angle1, nose_angle2, nose_drop, keel_nose, keel_tail, dihedral, elevator (−2…12°).
* Evaluation (~10 s): fold → sheet mesh → modal static aeroelastic model → α sweep −2…24° with the
  surrogate ΔC correction (latest GP) → pitch trim (Cm = 0, dCm/dα < 0).
* Score = L/D at trim − 20·max(0, 0.02 − static margin) − 0.5·max(0, V_glide − 8 m/s); no trim → ≈ −1.
* Search: start design (arrow) + 16 Latin-hypercube samples + 24 shrinking-radius local perturbations
  around the incumbent. History → `data/optim/<name>.json`.

```
uv run python -m paperfold.optimize          # writes data/optim/glide.json
uv run python scripts/make_workflow_video.py # full-workflow promo video (uses that file)
```

First run (2026-11-26, GP trained on 33 RANS runs): arrow start → best L/D 5.8 (statically stable,
~1.5° dihedral, 1.2° elevator, uniform keel depth). Treat as a low-fidelity optimum until the surrogate
has more data; verify the winner with dedicated RANS runs (add it as a design and queue an α sweep).
