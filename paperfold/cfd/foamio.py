"""Minimal readers for ascii OpenFOAM mesh files (boundary, faces / faceCompactList, label lists)."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np


def _body(path: Path) -> str:
    s = Path(path).read_text(errors="ignore")
    s = re.sub(r"/\*.*?\*/", "", s, flags=re.S)
    s = re.sub(r"//[^\n]*", "", s)
    i = s.find("FoamFile")
    if i >= 0:
        j = s.find("}", i)
        s = s[j + 1:]
    return s


def _cls(path: Path) -> str:
    m = re.search(r"class\s+(\w+);", Path(path).read_text(errors="ignore")[:2000])
    return m.group(1) if m else ""


def read_label_list(path: Path) -> np.ndarray:
    s = _body(path)
    m = re.search(r"(\d+)\s*\(", s)
    n = int(m.group(1))
    if n == 0:
        return np.zeros(0, int)
    inner = s[m.end():s.rfind(")")]
    return np.fromstring(inner, dtype=np.int64, sep=" ")[:n]


def read_faces(path: Path) -> list:
    path = Path(path)
    s = _body(path)
    if _cls(path) == "faceCompactList":
        # two lists: offsets (n+1), then labels
        m1 = re.search(r"(\d+)\s*\(", s)
        n1 = int(m1.group(1))
        e1 = s.find(")", m1.end())
        offs = np.fromstring(s[m1.end():e1], dtype=np.int64, sep=" ")[:n1]
        rest = s[e1 + 1:]
        m2 = re.search(r"(\d+)\s*\(", rest)
        n2 = int(m2.group(1))
        e2 = rest.find(")", m2.end())
        labs = np.fromstring(rest[m2.end():e2], dtype=np.int64, sep=" ")[:n2]
        return [labs[offs[i]:offs[i + 1]] for i in range(n1 - 1)]
    m = re.search(r"(\d+)\s*\(", s)
    n = int(m.group(1))
    faces = [np.array(x.split(), int) for x in re.findall(r"\d+\(([^)]*)\)", s[m.end():])]
    return faces[:n]


def read_boundary(path: Path) -> dict:
    s = _body(path)
    out = {}
    for m in re.finditer(r"(\w+)\s*\{([^}]*)\}", s):
        d = m.group(2)
        nf = re.search(r"nFaces\s+(\d+);", d)
        sf = re.search(r"startFace\s+(\d+);", d)
        if nf and sf:
            out[m.group(1)] = {"nFaces": int(nf.group(1)), "startFace": int(sf.group(1))}
    return out


def read_points(path: Path) -> np.ndarray:
    s = _body(path)
    m = re.search(r"(\d+)\s*\(", s)
    n = int(m.group(1))
    v = np.array(re.findall(r"\(([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\)", s[m.end():])[:n], float)
    return v
