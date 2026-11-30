"""Tutorial 1 – create a design, check it against the rules and print a fold template.

    uv run python examples/01_build_and_print.py

Writes examples/output/my_dart.pdf (crease pattern at 1:1 + folding instructions) and my_dart.json.
"""
from pathlib import Path

from paperfold.export import export_template
from paperfold.geometry.designs import PRESETS, build
from paperfold.geometry.families import FAMILY_PRESETS, family_space
from paperfold.geometry.kinematics import crease_gaps
from paperfold.model import PaperPlane

OUT = Path(__file__).with_name("output")
OUT.mkdir(exist_ok=True)

# 1. What can I start from? -------------------------------------------------------------------------------------
print("classic presets:", sorted(PRESETS))                 # dart, dart_elevator, arrow, winglet_dart, glider
print("family presets: ", sorted(FAMILY_PRESETS))          # nakamura (lock family), wide_glider (wide family)
print("lock family parameters:")
for k, (lo, hi, default, unit, what) in family_space("lock").items():
    print(f"  {k:15s} {lo:7.3f} .. {hi:7.3f} {unit:5s} (default {default}) {what}")

# 2. A design is a parameter dict. Unspecified parameters take the family defaults. ------------------------------
my_dart = {
    "family": "classic",
    "nose_angle1": 42.0,      # first corner fold, degrees from the centre line
    "nose_angle2": 20.0,      # second edge fold (0 = none)
    "nose_drop": 0.025,       # fold the tip down 25 mm -> blunt, heavier nose
    "keel_nose": 0.012, "keel_tail": 0.020,   # keel depth (m) at nose and tail
    "dihedral": 4.0,          # degrees
    "elevator": 8.0,          # two slits + flaps bent 8 deg trailing edge up
}

# 3. Fold it. build() runs the flat-folding engine step by step; PaperPlane places it in 3D. --------------------
design = build(my_dart, name="my_dart")
eng = design.engine
print("\nsteps:")
for i, st in enumerate(eng.steps, 1):
    print(f"  {i:2d}. {st.name:28s} {st.kind:4s} {st.fold_type:8s} {st.description}")
print("summary:", eng.summary())                          # facets, creases, cuts, max layers, warnings

plane = PaperPlane(design)
torn = crease_gaps(eng, plane.pose)
ok = not eng.warnings and not plane.pose.unreached and not torn and eng.n_cuts <= 3
print(f"\nrule check: {'OK' if ok else 'FAILED'}  (warnings {eng.warnings}, open creases {torn})")

# 4. Mass properties (SI units, geometry frame: x aft from the nose, y right, z up) ---------------------------------
ext = plane.extents()
print(f"mass {plane.mass * 1e3:.2f} g, span {ext['span'] * 1e3:.0f} mm, length {ext['length'] * 1e3:.0f} mm")
print(f"centre of gravity {plane.cg[0] * 1e3:.1f} mm behind the nose")

# 5. Printable template (page 1 at true scale: print at 100 %, then fold the printed sheet) -----------------------
pdf = export_template(my_dart, OUT / "my_dart.pdf", title="my dart")
print("\ntemplate:", pdf)
