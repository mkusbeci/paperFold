"""Unsteady RANS (URANS) of a paper airplane in free flight, body-fixed mesh, run in time chunks.

The mesh stays attached to the airplane (built once by the steady pipeline, ``openfoam.write_case``):

* **translation**: the far field sees the relative wind -V_cg(t) in body axes (``uniformInletOutlet`` with a time
  table, pressure ``outletInlet``), and the whole domain carries the uniform frame-acceleration source
  dU_far/dt + Omega x U_far (``fvModels`` ``acceleration``). Without that source the interior fluid keeps its old
  velocity and a change of the relative wind only creeps in from the inlet (~0.1 s to reach the plane) - the first
  coupled flight saw angle-of-attack changes late and diverged;
* **rotation**: one MRF zone over the whole domain about the CG with the body rate Omega(t) - Coriolis and
  centripetal terms, the paper walls ``MRFnoSlip``, the far field non-rotating. The Euler term dOmega/dt x r is
  neglected (slow pitch rates of a glider);
* **elastic deformation**: ``displacementLaplacian`` mesh motion, the paper patches carry the structural displacement
  (``pointDisplacement``), the far field is fixed.

Each chunk (a few ms) starts from the latest written time: Python edits the far-field velocity, the MRF rate and the
paper displacement, runs ``foamRun -parallel`` to the chunk end, and reads the forces (every time step) and the
paper surface pressure (VTK at the chunk end). See ``scripts/urans_flight.py`` for the coupled flight.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from . import openfoam as of

HEADER = of.HEADER


def _w(path: Path, cls: str, loc: str, obj: str, body: str):
    of._w(Path(path), cls, loc, obj, body)


def _wsl(script: str, case: Path, log: str, timeout=None) -> int:
    """Run a bash snippet inside the case directory in WSL with OpenFOAM sourced."""
    p = Path(case) / f"_{log}.sh"
    p.write_text(f"#!/bin/bash\nsource {of.FOAM_BASHRC} >/dev/null 2>&1\ncd \"$(dirname \"$0\")\"\n{script}\n",
                 newline="\n")
    env = dict(os.environ, MSYS_NO_PATHCONV="1")
    r = subprocess.run(["wsl", "-d", of.WSL_DISTRO, "--", "bash", f"{of.win_to_wsl(p)}"], capture_output=True,
                       text=True, timeout=timeout, env=env)
    return r.returncode


def setup(src: Path, dst: Path, *, cg, U0, n_procs: int = 12, dt: float = 1e-4, max_co: float = 10.0,
          mrf: bool = True, moving: bool = True, turbulence: str = "kOmegaSST", write_pressure: bool = True) -> Path:
    """Transient case in ``dst`` from the converged steady case ``src`` (mesh + latest fields as initial state)."""
    src, dst = Path(src), Path(dst)
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "constant").mkdir(parents=True)
    (dst / "system").mkdir()
    shutil.copytree(src / "constant" / "polyMesh", dst / "constant" / "polyMesh")
    for f in ("physicalProperties",):
        shutil.copy(src / "constant" / f, dst / "constant" / f)
    shutil.copy(src / "system" / "decomposeParDict", dst / "system" / "decomposeParDict")
    dec = (dst / "system" / "decomposeParDict").read_text()
    dec = re.sub(r"numberOfSubdomains\s+\d+;", f"numberOfSubdomains {n_procs};", dec)
    (dst / "system" / "decomposeParDict").write_text(dec, newline="\n")
    last = max((p for p in src.iterdir() if p.is_dir() and re.fullmatch(r"[0-9.eE+-]+", p.name) and p.name != "0"),
               key=lambda p: float(p.name))
    (dst / "0").mkdir()
    for f in ("U", "p", "k", "omega", "nut"):
        shutil.copy(last / f, dst / "0" / f)
    _w(dst / "constant" / "momentumTransport", "dictionary", "constant", "momentumTransport",
       f"\nsimulationType RAS;\nRAS {{ model {turbulence}; turbulence on; }}\n")
    cgs = of._vec(cg)
    funcs = f"""
functions
{{
    forces
    {{
        type            forces;
        libs            ("libforces.so");
        writeControl    timeStep;
        writeInterval   1;
        patches         (paperGroup);
        rho             rhoInf;
        rhoInf          1.204;
        CofR            {cgs};
    }}
"""
    if write_pressure:
        funcs += """    paperSurface
    {
        type            surfaces;
        libs            ("libsampling.so");
        writeControl    writeTime;
        surfaceFormat   vtk;
        writeFormat     binary;
        fields          (p);
        interpolationScheme cell;
        surfaces
        {
            paper      { type patch; patches (paper); interpolate false; }
            paperSlave { type patch; patches (paper_slave); interpolate false; }
        }
    }
"""
    funcs += "}\n"
    _w(dst / "system" / "controlDict", "dictionary", "system", "controlDict", f"""
solver          incompressibleFluid;
startFrom       latestTime;
startTime       0;
stopAt          endTime;
endTime         0;
deltaT          {dt:g};
adjustTimeStep  yes;
maxCo           {max_co:g};
maxDeltaT       3e-4;
writeControl    adjustableRunTime;
writeInterval   1;
purgeWrite      3;
writeFormat     ascii;
writePrecision  9;
writeCompression off;
timeFormat      general;
timePrecision   9;
runTimeModifiable true;
{funcs}""")
    _w(dst / "system" / "fvSchemes", "dictionary", "system", "fvSchemes", """
ddtSchemes { default backward; }
gradSchemes { default Gauss linear; grad(U) cellLimited Gauss linear 1; }
divSchemes
{
    default none;
    div(phi,U)      Gauss linearUpwindV grad(U);
    div(phi,k)      Gauss limitedLinear 1;
    div(phi,omega)  Gauss limitedLinear 1;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear limited corrected 0.5; }
interpolationSchemes { default linear; }
snGradSchemes { default limited corrected 0.5; }
wallDist { method meshWave; }
""")
    _w(dst / "system" / "fvSolution", "dictionary", "system", "fvSolution", """
solvers
{
    p       { solver GAMG; smoother GaussSeidel; tolerance 1e-6; relTol 0.01; }
    pFinal  { $p; relTol 0; }
    "pcorr.*" { $p; tolerance 1e-5; relTol 0; }
    "(U|k|omega)"      { solver smoothSolver; smoother GaussSeidel; tolerance 1e-7; relTol 0.1; nSweeps 1; }
    "(U|k|omega)Final" { $U; relTol 0; }
    cellDisplacement   { solver GAMG; smoother GaussSeidel; tolerance 1e-8; relTol 0; }
}
PIMPLE
{
    momentumPredictor yes;
    nOuterCorrectors 2;
    nCorrectors 2;
    nNonOrthogonalCorrectors 1;
    correctPhi yes;
}
relaxationFactors { equations { ".*" 1; } }
cache { grad(U); }
""")
    # translational frame acceleration: without it, a change of the far-field relative wind only creeps in from the
    # inlet with the flow (~0.1 s to reach the plane; tangential components do not even trigger a pressure
    # adjustment) - the CFD saw angle-of-attack changes late. The uniform source S = dU_far/dt + Omega x U_far makes
    # the interior flow follow the prescribed relative wind (the MRF Coriolis term supplies -Omega x U).
    _w(dst / "constant" / "fvModels", "dictionary", "constant", "fvModels", """
frameAcceleration
{
    type            acceleration;
    cellZone        all;
    U               U;
    velocity        table ((0 (0 0 0)) (1000 (0 0 0)));
}
""")
    if mrf:
        _w(dst / "constant" / "MRFProperties", "dictionary", "constant", "MRFProperties", f"""
MRF
{{
    cellZone    all;
    origin      {cgs};
    axis        (0 1 0);
    omega       0;
    nonRotatingPatches (farfield);
}}
""")
    if moving:
        _w(dst / "constant" / "dynamicMeshDict", "dictionary", "constant", "dynamicMeshDict", """
mover
{
    type            displacementLaplacian;
    libs            ("libfvMotionSolvers.so");
    diffusivity     inverseDistance (paperGroup);
}
""")
        _w(dst / "0" / "pointDisplacement", "pointVectorField", "0", "pointDisplacement", """
dimensions      [0 1 0 0 0 0 0];
internalField   uniform (0 0 0);
boundaryField
{
    farfield    { type fixedValue; value uniform (0 0 0); }
    paper       { type fixedValue; value uniform (0 0 0); }
    paper_slave { type fixedValue; value uniform (0 0 0); }
}
""")
    # initial fields are binary (steady run): convert to ascii, set the far field and the wall conditions
    script = "foamFormatConvert -time 0 > log.formatConvert 2>&1\n"
    rc = _wsl(script, dst, "convert")
    if rc != 0:
        raise RuntimeError(f"foamFormatConvert failed in {dst}")
    # far field: freestreamVelocity cannot vary in time within a run, so a velocity step at every chunk boundary
    # gave added-mass impulses (paper is so light that explicit coupling then went unstable). uniformInletOutlet
    # takes a time table: the relative wind ramps smoothly across each chunk.
    ut = (dst / "0" / "U").read_text()
    ut = replace_block(ut, "farfield", f"\n        type            uniformInletOutlet;\n"
                                       f"        uniformInletValue table ((0 {of._vec(U0)}));\n"
                                       f"        value           uniform {of._vec(U0)};\n    ")
    (dst / "0" / "U").write_text(ut, newline="\n")
    pt = (dst / "0" / "p").read_text()
    pt = replace_block(pt, "farfield", "\n        type            outletInlet;\n        outletValue     uniform 0;\n"
                                       "        value           uniform 0;\n    ")
    (dst / "0" / "p").write_text(pt, newline="\n")
    if mrf:
        ut = (dst / "0" / "U").read_text()
        # paper walls rotate with the frame (after the format conversion the patches are listed individually)
        ut, n = re.subn(r"((?:paper|paper_slave|paperGroup)\s*\{\s*type\s+)noSlip;", r"\1MRFnoSlip;", ut)
        if n == 0:
            raise RuntimeError("no paper noSlip boundary condition found in 0/U")
        (dst / "0" / "U").write_text(ut, newline="\n")
    rc = _wsl(f"decomposePar -force > log.decomposePar 2>&1", dst, "decompose")
    if rc != 0:
        raise RuntimeError(f"decomposePar failed in {dst}")
    return dst


# ------------------------------------------------------------------------------------------- chunk editing
def replace_entry(text: str, block: str, key: str, value: str) -> str:
    """Replace ``key <anything>;`` inside the boundary block ``block { ... }`` (balanced braces / parentheses).

    Written fields carry entries as ``uniform (..)``, ``nonuniform List<vector> N (...)`` or a Function1 - the scan
    finds the terminating ';' at parenthesis depth 0 whatever the form."""
    m = re.search(rf"\b{re.escape(block)}\s*\{{", text)
    if not m:
        raise RuntimeError(f"block {block} not found")
    i, depth = m.end(), 1
    while depth:                                       # end of the block
        c = text[i]
        depth += (c == "{") - (c == "}")
        i += 1
    blk = text[m.end():i - 1]
    k = re.search(rf"(^|\s){re.escape(key)}\s", blk)
    if not k:
        raise RuntimeError(f"{key} not found in {block}")
    j = k.end()
    while blk[j].isspace():
        j += 1
    if blk[j] == "{":                                  # dictionary-valued entry (decomposePar writes Function1s so)
        d = 0
        while True:
            d += (blk[j] == "{") - (blk[j] == "}")
            j += 1
            if d == 0:
                break
        new_blk = blk[:k.end()] + " " + value + ";" + blk[j:]
    else:
        d = 0
        while True:
            c = blk[j]
            if c == "(":
                d += 1
            elif c == ")":
                d -= 1
            elif c == ";" and d == 0:
                break
            j += 1
        new_blk = blk[:k.end()] + " " + value + blk[j:]
    return text[:m.end()] + new_blk + text[i - 1:]


def replace_block(text: str, block: str, body: str) -> str:
    """Replace the whole body of the boundary block ``block { ... }``."""
    m = re.search(rf"\b{re.escape(block)}\s*\{{", text)
    if not m:
        raise RuntimeError(f"block {block} not found")
    i, depth = m.end(), 1
    while depth:
        depth += (text[i] == "{") - (text[i] == "}")
        i += 1
    return text[:m.end()] + body + text[i - 1:]


def set_farfield_ramp(case: Path, t: str, table):
    """Relative-wind ramp [(t, U), ...] for the chunk starting at time directory t (uniformInletOutlet far field)."""
    val = "table (" + " ".join(f"({tt:.9g} {of._vec(u)})" for tt, u in table) + ")"
    for pd in processor_dirs(case):
        f = pd / t / "U"
        f.write_text(replace_entry(f.read_text(), "farfield", "uniformInletValue", val), newline="\n")


def set_farfield(time_dir: Path, U=None, table=None):
    """Far-field velocity in one time directory's U file: a uniform vector, or a time table [(t, U), ...]
    (linear ramp across a chunk: no velocity jump at chunk boundaries)."""
    f = Path(time_dir) / "U"
    if table is not None:
        val = "table (" + " ".join(f"({t:.9g} {of._vec(u)})" for t, u in table) + ")"
    else:
        val = "uniform " + of._vec(U)
    f.write_text(replace_entry(f.read_text(), "farfield", "freestreamValue", val), newline="\n")


def set_farfield_all(case: Path, t: str, table):
    for pd in processor_dirs(case):
        set_farfield(pd / t, table=table)


def processor_dirs(case: Path) -> list[Path]:
    return sorted((p for p in Path(case).glob("processor*") if p.is_dir()), key=lambda p: int(p.name[9:]))


def latest_time(case: Path) -> str:
    pd = processor_dirs(case)[0]
    ts = [p.name for p in pd.iterdir() if p.is_dir() and re.fullmatch(r"[0-9.eE+-]+", p.name)]
    return max(ts, key=float)


def set_mrf_omega(case: Path, omega_vec):
    """MRF axis / rate from the body angular velocity (body axes, rad/s)."""
    w = np.asarray(omega_vec, float)
    mag = float(np.linalg.norm(w))
    axis = w / mag if mag > 1e-9 else np.array([0.0, 1.0, 0.0])
    f = Path(case) / "constant" / "MRFProperties"
    s = f.read_text()
    s = re.sub(r"axis\s+\([^)]*\);", f"axis        {of._vec(axis)};", s)
    s = re.sub(r"omega\s+[^;]+;", f"omega       {mag:.8g};", s)
    f.write_text(s, newline="\n")


def set_frame_acceleration(case: Path, table):
    """Uniform frame-acceleration source: 'velocity' table [(t, V), ...] whose slope is the source (m/s^2)."""
    f = Path(case) / "constant" / "fvModels"
    s = f.read_text()
    val = "table (" + " ".join(f"({t:.9g} {of._vec(v)})" for t, v in table) + ")"
    s = re.sub(r"velocity\s+table\s*\(.*?\)\s*\);", lambda m: f"velocity        {val};", s, flags=re.S)
    f.write_text(s, newline="\n")


def set_mrf_table(case: Path, axis, table):
    """MRF rotation about a fixed axis with a signed rate ramp [(t, omega), ...] across the chunk."""
    f = Path(case) / "constant" / "MRFProperties"
    s = f.read_text()
    s = re.sub(r"axis\s+\([^)]*\);", f"axis        {of._vec(axis)};", s)
    val = "table (" + " ".join(f"({t:.9g} {w:.8g})" for t, w in table) + ")"
    s = re.sub(r"omega\s+[^;]+;", f"omega       {val};", s)
    f.write_text(s, newline="\n")


def set_paper_displacement(case: Path, t: str, disp_of_point):
    """Write the paper patches' pointDisplacement in every processor at time t.

    disp_of_point(X) -> (n,3): displacement of the paper points from their ORIGINAL positions X (n,3) (the
    displacementLaplacian solver displaces from points0, so the field is the total displacement since setup)."""
    for pd in processor_dirs(case):
        f = pd / t / "pointDisplacement"
        if not f.exists():
            continue
        pp = _proc_patch_points(pd)
        s = f.read_text()
        for patch in ("paper", "paper_slave"):
            X = pp.get(patch)
            if X is None or len(X) == 0:
                continue
            d = disp_of_point(X)
            lst = f"nonuniform List<vector> {len(d)}\n(\n" + "\n".join(of._vec(x) for x in d) + "\n)"
            pat = re.compile(rf"({patch}\s*\{{\s*type\s+fixedValue;\s*value\s+)(uniform\s*\([^)]*\)|nonuniform\s+List<vector>\s*\d+\s*\(.*?\n\))",
                             re.S)
            s, n = pat.subn(lambda m: m.group(1) + lst, s)
            if n == 0:
                raise RuntimeError(f"patch {patch} not found in {f}")
        f.write_text(s, newline="\n")


_pp_cache: dict = {}


def _proc_patch_points(pd: Path) -> dict:
    """{patch: original coordinates of the patch's points, in the processor's patch point order}."""
    if pd in _pp_cache:
        return _pp_cache[pd]
    from .foamio import read_boundary, read_faces, read_points
    poly = pd / "constant" / "polyMesh"
    bnd = read_boundary(poly / "boundary")
    faces = read_faces(poly / "faces")
    pts = read_points(poly / "points")
    out = {}
    for name, info in bnd.items():
        if name not in ("paper", "paper_slave") or info["nFaces"] == 0:
            continue
        s, n = info["startFace"], info["nFaces"]
        # OpenFOAM primitivePatch point order: first appearance over the patch faces
        seen, order = set(), []
        for fc in faces[s:s + n]:
            for v in fc:
                if v not in seen:
                    seen.add(v)
                    order.append(v)
        out[name] = pts[np.array(order, int)]
    _pp_cache[pd] = out
    return out


def run_chunk(case: Path, t_end: float, n_procs: int = 12, timeout=None) -> dict:
    """Advance the case to t_end; returns wall time and the return code."""
    cd = Path(case) / "system" / "controlDict"
    s = cd.read_text()
    s = re.sub(r"^endTime\s+[^;]+;", f"endTime         {t_end:.9g};", s, flags=re.M)     # top level only
    t_now = float(latest_time(case))
    s = re.sub(r"^writeInterval\s+[^;]+;", f"writeInterval   {t_end - t_now:.9g};", s, flags=re.M)
    cd.write_text(s, newline="\n")
    t0 = time.time()
    rc = _wsl(f"mpirun --use-hwthread-cpus -np {n_procs} foamRun -parallel >> log.foamRun 2>&1", case, "chunk",
              timeout=timeout)
    return {"rc": rc, "wall": time.time() - t0}


def read_chunk_forces(case: Path, t_start: float) -> dict:
    """Forces / moments (pressure + viscous, body axes, about the CofR) written during the chunk starting at t_start."""
    base = Path(case) / "postProcessing" / "forces"
    dirs = [d for d in base.iterdir() if d.is_dir() and abs(float(d.name) - t_start) < 1e-9] if base.exists() else []
    if not dirs:
        dirs = sorted(base.iterdir(), key=lambda d: float(d.name))[-1:]
    rows = []
    for line in (dirs[0] / "forces.dat").read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        rows.append([float(x) for x in re.findall(r"[-+]?[0-9.]+(?:[eE][-+]?[0-9]+)?", line)])
    A = np.array([r for r in rows if len(r) == 13])
    # time ((Fp)(Fv)) ((Mp)(Mv))
    return {"t": A[:, 0], "F": A[:, 1:4] + A[:, 4:7], "M": A[:, 7:10] + A[:, 10:13]}
