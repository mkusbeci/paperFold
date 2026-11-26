# Flight simulation

## Aero table (`flight/aerotable.py`)

`build_table(plane)` (~10 s): grid α −10…45° (2.5°), β ±15° (5 values), V 2…18 m/s (6 values):
rigid VLM + modal aeroelastic increment (`ModalAeroelastic.dC · η`) → body coefficients
(CX, CY, CZ, Cl, Cm, Cn); post-stall blend; rate derivatives vs α from VLM with p, q, r
(p̂ = pb/2V, q̂ = qc/2V, r̂ = rb/2V); η(α, V) modal amplitudes for display; mass, CG, body inertia;
**added mass** (thin-plate formulas: heave ρπ/4 c²b, pitch ρπ/128 c⁴b, roll, keel side force).
`AeroTable.trim(V)` finds the stable pitch trim. Saved as `.npz`.

## Equations (`flight/sim.py`)

State: NED position, body velocity, quaternion (body→NED), body rates. RK4, dt = 1 ms, output 60 Hz.

```
(m + m_a) v̇ = F_aero + m g_b − ω × (m v) − ω × (m_a v_rel)
(I + I_a) ω̇ = M_aero − ω × (I ω)
q̇ = ½ q ⊗ (0, ω),   ẋ = R(q) v
```
α = atan2(w, u), β = asin(v/V) from the air-relative velocity; beyond the table α a flat-plate model
handles tumbling. Ground contact ends the flight.

Wind: mean vector (speed, direction "from" relative to the launch heading, vertical) + gusts as
first-order Gauss–Markov per axis (σ, length scale L, seeded → reproducible).

Statistics: flight time, distance, max altitude/speed, mean speed, overall and late glide ratio, α range,
lateral drift, loops, trim at 5 m/s.

## Views and recording

`/flight`: sky, ground texture, metre markers, speed-coloured trail, shadows; cameras chase / side /
launcher / top / wide / orbit; playback rate; flex × (0, 1, 3, 10) scales the modal deformation;
**● rec** records the canvas to WebM (60 fps, 12 Mbit/s) from launch to landing and uploads it to the
promo folder `C:\Users\mkusb\OneDrive\paperFold`; 📷 screenshots; 🎬 MP4 renders a 1080p chase video with
PyVista on the server (`viz/promo.py`, background job). The Design page 🎬 renders a fold-sequence + turntable MP4 (`render_fold_video`). Every simulated flight is logged in the DB
(Workflow page → "Latest flights").
