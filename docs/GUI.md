# Web GUI

`uv run paperfold-gui [--port 5000]` → http://127.0.0.1:5000. Flask (threaded) + vanilla ES modules +
three.js r170 (vendored, import map in `base.html`). The **current design** is shared between pages via
`localStorage` (`paperfold.design`); `?preset=<name>` on any page selects a preset.

| page | file | notes |
|------|------|-------|
| Workflow `/` | workflow.html | 5-step pipeline cards with live counts, jobs, flight log, block diagram |
| Design `/design` | design.html, design.js, fold.js | family selector (classic / lock / wide; sliders from `/api/meta` `families`), sliders, presets (classic + family presets), 3D (front/back of sheet coloured), fold-sequence animation (client-side kinematics), crease pattern (print A4 template), step-by-step instructions |
| Aero `/aero` | aero.html, aero.js | ΔCp on (deformed) lattice, ghost of deformed sheet, CG/CP/NP, force + freestream arrows, streamlines; polars rigid / elastic / surrogate (±2σ) / RANS points; static margin |
| Train `/train` | train.html, train.js | queue presets / LHS / active learning, run queue (job), train GP/MLP (job), CV parity per target, metrics, ARD relevance, coverage plot, runs table, click a run → PyVista CFD render |
| Flight `/flight` | flight.html, flight.js | launch & weather, cameras, telemetry, statistics, recording |
| Docs `/docs` | docs.html | renders README, docs/*.md and docs/tutorials/*.md; images from docs/img (`/docs/img/<file>`) |

## API (JSON, `{"ok": true, "data": ...}`)

`GET /api/meta, /api/status, /api/designs, /api/flights, /api/jobs, /api/train/runs, /api/train/models,
/api/cfd/<id>/render.png` · `POST /api/design/build {params}, /api/design/save {name, params},
/api/aero/sweep {params, V, beta, surrogate}, /api/aero/field {params, alpha, beta, V, elastic,
streamlines, exaggerate}, /api/flight/run {params, launch, wind, surrogate, name, rans}, /api/design/rans {params} (RANS sweep of this exact design?),
/api/promo/save (multipart file), /api/promo/render (flight MP4), /api/promo/fold (fold-sequence MP4), /api/train/queue {kind: presets|lhs|active},
/api/train/run {parallel, procs, iters}, /api/train/fit {model}, /api/train/clear_failed`.

Responses are JSON with numpy scalars / arrays converted (`app.json.default`; a numpy bool in the flight
statistics once made every `/api/flight/run` fail with HTTP 500).

Long tasks run as background threads registered in the `jobs` table (`services.start_job`).

Headless screenshots for checking the UI: `scripts/shoot.sh "/flight?preset=arrow" data/shots/flight.png 40000`
(Chrome, isolated profile, SwiftShader WebGL).
