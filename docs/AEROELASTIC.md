# Structure and static aeroelasticity

## Discrete shell (`structure/shell.py`)

On the multi-layer `SheetMesh` (every physical layer):

| term | model |
|------|-------|
| membrane | CST St.Venant–Kirchhoff, rest metric = folded rest shape (stress free), **softened ×0.01** (paper is ~10⁹× stiffer in-plane than in bending; softening keeps strains < 1 % and makes Newton converge) |
| bending | hinge per interior edge, k = D·|e|²/(A₁+A₂) (calibrated: cantilever within 1 % of beam theory, mesh converged) |
| creases | hinge k = κ·|e|, κ = D/L*, L* = 10 mm, rest angle = folded angle |
| layers | vertex→nearest-triangle penalty ties (k = 5000 N/m) preserving the rest offset |
| BCs | keel triangles clamped, inertia relief (f − m·F/M) |

Element energies are written in torch; gradients/Hessians come from `vmap(grad/hessian)`, assembled to a
scipy sparse matrix; Newton with a 5 mm trust region and energy line search.

### Calibration (important)

`PAPER_DEFAULTS` (model.py): E = 5 GPa, ν = 0.3, t = gsm·0.1 mm/80, **`bending_factor` = 10**.
With independent layers (factor 1) the classic dart becomes statically unstable (static margin −14 %) and
deflects centimetres, contradicting flight tests and rigid replicas (Ng et al.). Pressed creases and
friction-locked stacks behave partly like a laminate (bending ∝ n³ instead of n). Factor 10 → stable dart
(SM ≈ +4 %), first wing mode ≈ 24 Hz, deflections of a few mm at glide. **This is the main structural
uncertainty — calibrate with real measurements (wing tip deflection under a known load, tap test
frequency) when available.**

## Coupling

`AeroelasticModel` builds barycentric maps lattice corners ↔ shell triangles (per envelope surface) and
panel forces → nodal loads. `solve()` is a nonlinear partitioned fixed point (kept for experiments; it
oscillates for floppy sheets).

**Default: `ModalAeroelastic`** (linear static aeroelasticity, as in NASTRAN SOL 144):

```
(Ω² − q A) η = q Q0(α, β)     mass-normalised clamped-keel modes, n = 10–16
A[:, j] = dQ/dη_j from a VLM run with the lattice displaced along mode j (reference α = 6°, V = 6 m/s)
dC/dη_j stored -> elastic coefficients = rigid + dC·η
```

Gives deformation and coefficients for any (α, β, V) in milliseconds, the divergence dynamic pressure
(`divergence_q`, generalized eigenvalues of (Ω², A)), and η(α, V) for live wing flex in the flight view.
Accuracy check: dart α = 10°, V = 5 m/s modal CL 0.1006 vs full VLM on the deformed shape 0.0977.

Flutter is not modelled (would need unsteady aerodynamics; paper flutter at launch is real — future work:
doublet-lattice or UVLM + the existing modes).
