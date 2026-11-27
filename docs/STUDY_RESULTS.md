# Study results – the ultimate paper airplane (run 4, 2026-11-27)

5,131 evaluations (4,368 valid) over three families (classic / Nakamura lock / wide glider, portrait or landscape
sheet), 15 evolution-strategy optimisations, 96 RANS verification runs + 6 active-learning rounds (260 valid RANS
runs in the database), gust re-ranking. Full report: `data/study/report/report.md` (copied to the promo folder
`study/`). Earlier runs were aborted because the optimiser exploited model bugs (see CLAUDE.md).

## Family ceilings (score = 0.6 mean + 0.4 worst distance of 3 throws from 1.8 m)

| family | best score | best mean distance |
|---|---|---|
| classic (arrow-type) | 13.61 | 14.6 m |
| wide glider (landscape) | 13.35 | 14.7 m |
| Nakamura lock | 11.56 | 12.6 m |
| reference: arrow preset | ~9.0 | ~10.6 m |

## Winner

Classic family on a **landscape** sheet: nose_angle1 36.4°, nose_angle2 28.0°,
nose_drop 43 mm, keel 13→18 mm, dihedral
0.5°, winglets 8 mm at 79°, elevator -2.2°.
Span 174 mm, length 200 mm.

* standard throw (6.5 m/s, 3°, 1.8 m): **16.3 m** vs 11.1 m for the arrow preset (+47 %), smooth flat glide
* three throws: mean 14.6 m, worst 12.1 m; **gusts (σ 0.4 m/s): 14.9 m** – the only robust design in
  the hall of fame (#2–#10 rely on a zoom-climb + dive and collapse to 5–8 m in gusts)
* RANS check of this exact design: CL/CD within ~0.03/0.01 of the VLM; L/D max ≈ 6.1 (α 8°, 5 m/s), 6.6 at 8 m/s
* parameters: `data/study/report/hall_of_fame.json` [0]; template: `template_1.png`;
  fold video: `<promo>/study/paperfold_fold_v2_ultimate_winner_*.mp4`

## Lessons

* the corrected VLM tracks RANS (RMS CL 0.05–0.07, CD 0.01–0.02, Cm 0.03); with 260 RANS runs the GP surrogate has
  no skill over "no correction" → corrections stay gated off (honest result, not a failure)
* ~1/3 of active-learning candidates near the stability edge were aeroelastically divergent (wasted RANS);
  filter candidates with a cheap divergence check next time
* the next study should include gust robustness in the score itself
