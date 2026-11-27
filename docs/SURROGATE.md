# Multi-fidelity surrogate

Following Keane & Voutchkov (surrogates for aero sections) and the AIAA AASM benchmarks
(Bekemeyer et al. 2025): cheap physics (VLM + aeroelastic modes) everywhere, expensive RANS where it
matters, and a data-driven model of the **difference**.

## Sample = one RANS run (`surrogate/pipeline.py`)

1. design params (`PARAM_SPACE`, gsm fixed at 80) + flow (α, β, V)
2. low-fidelity: `ModalAeroelastic` deformation at (α, β, V) → deformed lattice → VLM body coefficients
3. high-fidelity: the *same* deformed lattice → OpenFOAM RANS → body coefficients
4. target ΔC = C_RANS − C_VLM for (CX, CY, CZ, Cl, Cm, Cn)

Using the same deformed shape for both fidelities makes Δ a pure aerodynamic correction (viscous effects,
separation, thickness-free baffle physics vs. potential flow), independent of the structural calibration.
Note: runs 1–19 used `bending_factor = 1` (tagged in `extra.structure`); later runs use 10.

## Features & symmetry (`surrogate/models.py`)

x = normalised params (12) + α, |β|, V. Training folds β ≥ 0; CY, Cl, Cn flip sign with β (`mirror`).

## Models

* `GPSurrogate`: one GP per output, ConstantKernel × ARD Matérn-5/2 + White, normalised targets,
  2 optimizer restarts. ARD length scales → input relevance shown on the Train page.
* `MLPEnsemble`: 8 bootstrapped 3×96 SiLU MLPs, AdamW + cosine schedule, trained on the GPU; ensemble std
  = epistemic uncertainty. Better once there are many hundreds of samples.
* `cross_validate`: k-fold RMSE, R², and calibration (fraction of |error| < 2σ).

## Sampling and active learning ("configurations of interest")

* `initial_batch`: Latin hypercube designs (35 % perturbed around presets), 3 stratified flow conditions per
  design (α bins −4–6, 6–14, 14–32°, β = 0 in 65 %, V 3–11 m/s).
* `add_preset_runs`: α sweep 0–20° at 5 m/s for every preset (validation anchors).
* `propose(n)`: candidates (random designs × flow) scored by
  `normalised predictive std × (0.3 + flight relevance) × low-fi gap`, where flight relevance is a Gaussian
  around the gliding regime (α ≈ 9 ± 8°, β ≈ 0, V ≈ 6 ± 4 m/s) and the gap term favours points where the
  predicted |ΔCm| + |ΔCZ| is large; greedy batch selection with a repulsion radius for diversity.
* `validation_report`: error of the latest model on runs it was not trained on — every active-learning
  batch is first a *blind validation* of the previous model, then training data.

## Use in flight

`correction_grid` evaluates ΔC on the AeroTable grid and `AeroTable.add_correction` adds it; outside the
trained α range the correction fades to zero over 10° so the stall model takes over.

## CLI

```
uv run python scripts/train_loop.py --presets --lhs 14 --per-design 3 --rounds 2 --al 8 --parallel 2 --procs 12
```
Logs in `data/logs/`, models in `data/models/*.pkl`, everything indexed in `data/paperfold.db`.

## Quality gate

`quality_gate(info)`: a correction is applied to a coefficient only if the k-fold CV RMSE of the model is at
least 15 % below the RMS of dC itself (the error of applying no correction). With the corrected VLM this is
currently not met for any coefficient (Nov 2026, n = 194), i.e. the low-fidelity model is as good as the data allows.
