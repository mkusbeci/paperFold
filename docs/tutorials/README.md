# paperFold tutorials

Start with the [user guide](../USER_GUIDE.md) (installation, concepts, GUI, command-line cheat sheet). Every
tutorial has a runnable script in [`examples/`](../../examples); outputs go to `examples/output/`.

| # | tutorial | script | run time |
|---|---|---|---|
| 1 | [Create a design and print it](01_create_a_design.md) | `examples/01_build_and_print.py` | 6 s |
| 2 | [Analyse a design](02_analyse_a_design.md) | `examples/02_analyse.py` | 1 min |
| 3 | [Fly it](03_fly_it.md) | `examples/03_fly.py` | 30 s |
| 4 | [Score and compare designs](04_score_and_compare.md) | `examples/04_score_and_sweep.py` | 1.5 min |
| 5 | [Optimise a design](05_optimise.md) | `examples/05_optimise.py` | 4 min |
| 6 | [Write your own fold sequence](06_your_own_fold_sequence.md) | `examples/06_custom_fold_sequence.py` | 20 s |
| 7 | [RANS CFD and calibration (advanced, OpenFOAM)](07_cfd_and_calibration.md) | `examples/07_rans_for_my_design.py` | ~2 min per case |

Run times measured on a 14-core desktop (8 worker processes where the script is parallel).

**GUI video walkthroughs** (screen recordings of the real GUI with captions): a tour, *design & fold*, *analyse* and
*fly* (~2–4 min each). They are recorded by `scripts/tutorial_videos.py` (Playwright drives the GUI in headless
Chrome; `uv pip install playwright`, GUI running on port 5000).

```
uv run python examples/01_build_and_print.py
```
