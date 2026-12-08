#!/usr/bin/env python3
"""Metamorphic tests of SurtGIS terrain and hydrology commands.

Each relation transforms the input DEM in a way whose exact effect on the
output is known, runs the CLI on both, and counts the cells where the
output of the transformed DEM differs from the transformed output
(cf. Kearney et al. 2026, metamorphic testing of TopoToolbox).

Relations
---------
shift      z + c          -> slope, aspect, accumulations unchanged; fill - c
scale      k z, k > 0     -> tan(slope) x k; aspect, D8/Dinf/MFD unchanged
rot90/180/270, fliplr, flipud, transpose (square grid, square cells)
                          -> output transformed the same way; aspect
                             re-oriented; hillshade with the azimuth turned
monotone   f(z) increasing -> fill(f(z)) = f(fill(z))  (flat fill, eps 0)

DEMs
----
cone   z = 100 - r + 0.2 u, u ~ U[0, 1), 1 m cells: no pits and no exact
       ties, so any difference under rotation or reflection is a defect.
fbm    300 x 300 crop of benchmarks/results/dems/fbm_1000_raw.tif (10 m),
       used for terrain derivatives and for the fill relations.
fbmf   the fbm crop filled with priority-flood (eps 1e-3): it has slope
       ties, so rotation differences here measure tie-breaking.

Inputs and outputs are Float64 GeoTIFFs. Usage:
  metamorphic.py --surtgis target/release/surtgis --out DIR
"""

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
from osgeo import gdal, osr

gdal.UseExceptions()
ROOT = Path(__file__).resolve().parents[2]
FBM = ROOT / "benchmarks" / "results" / "dems" / "fbm_1000_raw.tif"


# ─── I/O ────────────────────────────────────────────────────────────

def write(path: Path, z: np.ndarray, cell: float):
    ds = gdal.GetDriverByName("GTiff").Create(str(path), z.shape[1], z.shape[0], 1,
                                              gdal.GDT_Float64)
    ds.SetGeoTransform((500000.0, cell, 0.0, 6300000.0, 0.0, -cell))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(32719)
    ds.SetProjection(srs.ExportToWkt())
    ds.GetRasterBand(1).WriteArray(z)
    ds = None


def read(path: Path) -> np.ndarray:
    ds = gdal.Open(str(path))
    b = ds.GetRasterBand(1)
    a = b.ReadAsArray().astype(np.float64)
    nd = b.GetNoDataValue()
    if nd is not None and not np.isnan(nd):
        a[a == nd] = np.nan
    return a


# ─── geometry of the transforms ─────────────────────────────────────
# Array rows grow southwards, columns eastwards. A downslope direction is
# the vector (e, n); aspect = atan2(e, n) clockwise from north.

TRANSFORMS = {
    "rot90": (lambda a: np.rot90(a, 1), lambda e, n: (-n, e)),
    "rot180": (lambda a: np.rot90(a, 2), lambda e, n: (-e, -n)),
    "rot270": (lambda a: np.rot90(a, 3), lambda e, n: (n, -e)),
    "fliplr": (np.fliplr, lambda e, n: (-e, n)),
    "flipud": (np.flipud, lambda e, n: (e, -n)),
    "transpose": (lambda a: a.T.copy(), lambda e, n: (-n, -e)),
}


def map_aspect(asp_deg: np.ndarray, vec) -> np.ndarray:
    a = np.radians(asp_deg)
    e, n = vec(np.sin(a), np.cos(a))
    return np.degrees(np.arctan2(e, n)) % 360


def map_azimuth(az: float, vec) -> float:
    return float(map_aspect(np.array([az]), vec)[0])


# ─── runner ─────────────────────────────────────────────────────────

class Runner:
    def __init__(self, exe: Path, work: Path):
        self.exe, self.work, self.n = exe, work, 0

    def __call__(self, z: np.ndarray, cell: float, steps) -> np.ndarray:
        """steps: list of (args with {in}/{out}/{tmp} placeholders)."""
        self.n += 1
        d = self.work / f"r{self.n:04d}"
        d.mkdir(parents=True)
        src = d / "in.tif"
        write(src, z, cell)
        names = {"in": str(src), "out": str(d / "out.tif"), "tmp": str(d / "tmp.tif")}
        for args in steps:
            cmd = [str(self.exe), *[a.format(**names) for a in args], "--no-provenance"]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"{' '.join(cmd)}\n{r.stderr[-800:]}")
        return read(d / "out.tif")


ALGOS = {
    "slope": [["terrain", "slope", "{in}", "{out}"]],
    "aspect": [["terrain", "aspect", "{in}", "{out}"]],
    "fill": [["hydrology", "priority-flood", "{in}", "{out}", "--epsilon", "0"]],
    "d8": [["hydrology", "flow-direction", "{in}", "{tmp}"],
           ["hydrology", "flow-accumulation", "{tmp}", "{out}"]],
    "dinf": [["hydrology", "flow-direction-dinf", "{in}", "{tmp}"],
             ["hydrology", "flow-accumulation-dinf", "{tmp}", "{out}"]],
    "mfd": [["hydrology", "flow-accumulation-mfd", "{in}", "{out}"]],
}


def hillshade_steps(az: float):
    return [["terrain", "hillshade", "{in}", "{out}", "--azimuth", repr(az)]]


# ─── comparison ─────────────────────────────────────────────────────

def compare(got, want, tol_abs, tol_rel, circular=False, mask=None):
    m = np.isfinite(got) & np.isfinite(want)
    nan_mismatch = int((np.isfinite(got) != np.isfinite(want)).sum())
    if mask is not None:
        m &= mask
    d = got[m] - want[m]
    if circular:
        d = (d + 180) % 360 - 180
    bad = np.abs(d) > tol_abs + tol_rel * np.abs(want[m])
    return {"cells": int(m.sum()), "violations": int(bad.sum()) + nan_mismatch,
            "nan_mismatch": nan_mismatch,
            "max_abs_diff": float(np.abs(d).max()) if d.size else 0.0}


# ─── DEMs ───────────────────────────────────────────────────────────

def cone(n=201, seed=7):
    rng = np.random.default_rng(seed)
    c = n // 2
    rr, cc = np.mgrid[0:n, 0:n]
    r = np.hypot(rr - c, cc - c)
    z = 100.0 - r + 0.2 * rng.random((n, n))
    return z, 1.0


def fbm_crop(n=300):
    a = read(FBM)
    o = (a.shape[0] - n) // 2
    return a[o:o + n, o:o + n].copy(), 10.0


def check_cone(z):
    """No interior pit (except the apex region) and no exact D8 ties."""
    n = z.shape[0]
    pits = ties = 0
    dist = {(dr, dc): np.hypot(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc}
    for r in range(1, n - 1):
        for c in range(1, n - 1):
            s = [(z[r, c] - z[r + dr, c + dc]) / d for (dr, dc), d in dist.items()]
            mx = max(s)
            pits += mx <= 0
            ties += mx > 0 and s.count(mx) > 1
    return pits, ties


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surtgis", type=Path, default=ROOT / "target" / "release" / "surtgis")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    run = Runner(a.surtgis, a.out / "work")
    rows = []

    def add(dem, algo, rel, res, tol):
        rows.append({"dem": dem, "algo": algo, "relation": rel, "tolerance": tol, **res})
        flag = "OK " if res["violations"] == 0 else "FAIL"
        print(f"{flag} {dem:5s} {algo:9s} {rel:10s} cells={res['cells']:6d} "
              f"viol={res['violations']:6d} max|d|={res['max_abs_diff']:.3g}", flush=True)

    zc, cc = cone()
    pits, ties = check_cone(zc)
    print(f"cone: {pits} interior cells without a lower neighbour, {ties} D8 ties")
    zf, cf = fbm_crop()
    zff = run(zf, cf, ALGOS["fill"][:0] + [["hydrology", "priority-flood", "{in}", "{out}",
                                             "--epsilon", "0.001"]])

    # 1. Terrain derivatives on fbm: shift, scale, rotations/reflections.
    base = {k: run(zf, cf, ALGOS[k]) for k in ("slope", "aspect")}
    flat = base["slope"] < 1e-6
    c = 1000.0
    add("fbm", "slope", "shift", compare(run(zf + c, cf, ALGOS["slope"]), base["slope"], 1e-8, 0), "1e-8 deg")
    add("fbm", "aspect", "shift", compare(run(zf + c, cf, ALGOS["aspect"]), base["aspect"], 1e-7, 0,
                                          circular=True, mask=~flat), "1e-7 deg")
    k = 2.5
    s2 = run(zf * k, cf, ALGOS["slope"])
    add("fbm", "slope", "scale", compare(np.tan(np.radians(s2)), k * np.tan(np.radians(base["slope"])),
                                         0, 1e-9), "rel 1e-9 on tan")
    add("fbm", "aspect", "scale", compare(run(zf * k, cf, ALGOS["aspect"]), base["aspect"], 1e-7, 0,
                                          circular=True, mask=~flat), "1e-7 deg")
    hs0 = run(zf, cf, hillshade_steps(315.0))
    for name, (tf, vec) in TRANSFORMS.items():
        zt = tf(zf)
        add("fbm", "slope", name, compare(run(zt, cf, ALGOS["slope"]), tf(base["slope"]), 1e-9, 0), "1e-9 deg")
        add("fbm", "aspect", name, compare(run(zt, cf, ALGOS["aspect"]),
                                           map_aspect(tf(base["aspect"]), vec), 1e-7, 0,
                                           circular=True, mask=~tf(flat)), "1e-7 deg")
        az = map_azimuth(315.0, vec)
        add("fbm", "hillshade", name, compare(run(zt, cf, hillshade_steps(az)), tf(hs0), 1e-6, 0),
            f"1e-6, azimuth {az:.0f}")

    # 2. Fill (flat, eps 0) on raw fbm: shift, monotone, rotations/reflections.
    f0 = run(zf, cf, ALGOS["fill"])
    add("fbm", "fill", "shift", compare(run(zf + c, cf, ALGOS["fill"]) - c, f0, 1e-9, 0), "1e-9 m")
    g = lambda x: np.exp(x / 500.0)  # noqa: E731  strictly increasing
    add("fbm", "fill", "monotone", compare(run(g(zf), cf, ALGOS["fill"]), g(f0), 0, 1e-12), "rel 1e-12")
    for name, (tf, _) in TRANSFORMS.items():
        add("fbm", "fill", name, compare(run(tf(zf), cf, ALGOS["fill"]), tf(f0), 0, 0), "exact")

    # 3. Accumulation on the cone (no ties) and the filled fbm (ties).
    for dem, z, cell in (("cone", zc, cc), ("fbmf", zff, cf)):
        for algo in ("d8", "dinf", "mfd"):
            a0 = run(z, cell, ALGOS[algo])
            tol_rel = 0 if algo == "d8" else 1e-9
            add(dem, algo, "shift", compare(run(z + c, cell, ALGOS[algo]), a0, 0, tol_rel), f"rel {tol_rel}")
            add(dem, algo, "scale", compare(run(z * k, cell, ALGOS[algo]), a0, 0, tol_rel), f"rel {tol_rel}")
            for name, (tf, _) in TRANSFORMS.items():
                add(dem, algo, name, compare(run(tf(z), cell, ALGOS[algo]), tf(a0), 0, tol_rel),
                    f"rel {tol_rel}")

    with open(a.out / "metamorphic.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["dem", "algo", "relation", "tolerance", "cells",
                                            "violations", "nan_mismatch", "max_abs_diff"])
        wr.writeheader()
        wr.writerows(rows)
    fails = sum(r["violations"] > 0 for r in rows)
    print(f"{len(rows)} relations, {fails} with violations")
    return 0


if __name__ == "__main__":
    sys.exit(main())
