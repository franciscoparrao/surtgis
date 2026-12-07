#!/usr/bin/env python3
"""Accuracy of contributing area against the analytical cases of
Prescott et al. (2025, Earth Surf. Dynam. 13, 239-256,
doi:10.5194/esurf-13-239-2025), for SurtGIS, TauDEM, WhiteboxTools, SAGA
and GRASS, with D8, D-infinity and MFD (p = 1.1).

The protocol follows the authors' evaluation codes (Zenodo
10.5281/zenodo.10947079, MFDandDInfevaluationcodes/*.c), read line by line:

* 101 x 101 grid, cell size 1 m, centre at (i, j) = (51, 51), 1-based.
* Outward cone  z = 50 - r on the whole grid;  a = 0.5 r + 1;  cells r <= 50.
* Inward cone   z = r, routed only where r <= 50 (outside: nodata);
                a = (50^2 - r^2) / (2 r);  cells r <= 50 except the centre.
* Plane         z = -(i-1) s cos(300 deg) + (j-1) s sin(300 deg), s = 0.05;
                cells with i < 101 and j < 101.
* Metrics: mean absolute error and mean bias of a - a_true, a in m^2/m.
  With a 1 m cell, accumulation in cells (own cell included) equals a.

The plane reference in MFDplane.c walks upstream in steps of (0.5, 1),
i.e. 26.6 deg from the j axis, while the line of steepest descent is at
30 deg (0.5, 0.866), and it stops at the last whole step inside the grid.
Both that reference ("prescott") and an exact one ("exact", see
plane_exact) are reported.

Two anchors check the harness itself:
1. the authors' TauDEM 5.3.7 outputs (their *sca.tif) scored by this code
   against our TauDEM 5.3.8 run on the same surfaces;
2. a faithful Python port of their MFD (mfdarearoute) against SurtGIS MFD.

Run on the benchmark node with the bench26 Python (numpy + GDAL).
"""

import argparse
import csv
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from osgeo import gdal, osr

gdal.UseExceptions()

HOME = Path.home()
ENVS = HOME / "micromamba" / "envs"
BASE = HOME / "surtgis_bench26"
SURTGIS = BASE / "src" / "target" / "release" / "surtgis"
WBT = ENVS / "bench26" / "lib" / "python3.12" / "site-packages" / "whitebox" / "WBT" / "whitebox_tools"
N = 101
C = 51  # centre, 1-based
NODATA = -9999.0

JJ, II = np.mgrid[1:N + 1, 1:N + 1]  # array[j-1, i-1]: rows = j, cols = i
R = np.hypot(II - C, JJ - C)


# ─── surfaces and analytical solutions ──────────────────────────────

def surface(case: str) -> np.ndarray:
    if case == "coneout":
        return 50.0 - R
    if case == "conein":
        z = R.copy()
        z[R > 50] = np.nan
        return z
    if case == "plane":
        s, asp = 0.05, math.radians(300)
        return -(II - 1) * s * math.cos(asp) + (JJ - 1) * s * math.sin(asp)
    raise ValueError(case)


def plane_prescott() -> np.ndarray:
    """MFDplane.c's reference, reproduced exactly (float32 like the C)."""
    a = np.zeros((N, N))
    c = np.float32(math.cos(math.radians(300)))
    for j in range(1, N + 1):
        for i in range(1, N + 1):
            ib, jb = np.float32(i), np.float32(j)
            while 1 <= ib <= N and 1 <= jb <= N:
                ib -= c
                jb -= np.float32(1)
            ib += c
            jb += np.float32(1)
            a[j - 1, i - 1] = math.hypot(i - ib, j - jb) + 1
    return a


def plane_exact() -> np.ndarray:
    """Exact a on the plane for cells of 1 m: distance from the cell centre
    to the upstream edge of the grid (cell edges at 0.5 and N + 0.5) along
    the steepest-descent line, plus 0.5 for the downstream half of the cell,
    which a cell-centred accumulation that counts the own cell includes."""
    # Downslope direction in (i, j): -grad z.
    s, asp = 0.05, math.radians(300)
    gi, gj = -s * math.cos(asp), s * math.sin(asp)  # dz/di, dz/dj
    di, dj = -gi, -gj
    norm = math.hypot(di, dj)
    ui, uj = -di / norm, -dj / norm  # upstream unit vector
    t = np.full((N, N), np.inf)
    for u, coord in ((ui, II), (uj, JJ)):
        if u < 0:
            t = np.minimum(t, (coord - 0.5) / -u)
        elif u > 0:
            t = np.minimum(t, (N + 0.5 - coord) / u)
    return t + 0.5


def truth(case: str, ref: str = "prescott") -> tuple[np.ndarray, np.ndarray]:
    """(a_true, mask of evaluated cells)."""
    if case == "coneout":
        return 0.5 * R + 1, R <= 50
    if case == "conein":
        with np.errstate(divide="ignore"):
            a = (50.0 ** 2 - R ** 2) / (2 * R)
        return a, (R <= 50) & (R > 0)
    if case == "plane":
        a = plane_prescott() if ref == "prescott" else plane_exact()
        return a, (II < N) & (JJ < N)
    raise ValueError(case)


def score(a: np.ndarray, case: str, ref: str = "prescott") -> dict:
    at, m = truth(case, ref)
    m = m & np.isfinite(a)
    d = a[m] - at[m]
    n_expected = int(truth(case, ref)[1].sum())
    return {"n": int(m.sum()), "n_expected": n_expected, "mae": float(np.abs(d).mean()),
            "bias": float(d.mean()), "rel_mae": float(np.abs(d).mean() / at[m].mean())}


# ─── reference MFD: port of mfdarearoute (MFD*.c) ───────────────────

def prescott_mfd(z: np.ndarray, route_mask: np.ndarray, p: float = 1.1) -> np.ndarray:
    """Port of mfdarearoute + the sorted sweep in MFD*.c. Neighbours are
    clamped at the grid edge (iup/idown), weights are (drop)^p for cardinal
    and (drop/sqrt2)^p for diagonal neighbours, and only interior cells pass
    area on. Area starts at 1 per cell (cell of 1 m^2)."""
    zz = np.where(np.isfinite(z), z, np.inf).astype(np.float32)
    area = np.ones((N, N), dtype=np.float32)
    order = np.argsort(-zz, axis=None, kind="stable")
    inv = np.float32(0.707106781187)
    nbrs = [(0, 1, 1), (0, -1, 1), (1, 0, 1), (-1, 0, 1),
            (1, 1, inv), (-1, 1, inv), (1, -1, inv), (-1, -1, inv)]
    for flat in order:
        r, c = divmod(int(flat), N)
        if not route_mask[r, c]:
            continue
        h = zz[r, c]
        w = []
        for dr, dc, f in nbrs:
            rr, cc = min(max(r + dr, 0), N - 1), min(max(c + dc, 0), N - 1)
            drop = h - zz[rr, cc]
            w.append((rr, cc, (drop * f) ** p if drop > 0 else 0.0))
        tot = sum(x for _, _, x in w)
        if 0 < r < N - 1 and 0 < c < N - 1 and tot > 0:
            for rr, cc, x in w:
                area[rr, cc] += area[r, c] * x / tot
    return area.astype(np.float64)


# ─── I/O ────────────────────────────────────────────────────────────

def write_tif(path: Path, z: np.ndarray):
    drv = gdal.GetDriverByName("GTiff")
    ds = drv.Create(str(path), N, N, 1, gdal.GDT_Float32)
    ds.SetGeoTransform((500000.0, 1.0, 0.0, 6300000.0 + N, 0.0, -1.0))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(32719)
    ds.SetProjection(srs.ExportToWkt())
    b = ds.GetRasterBand(1)
    b.SetNoDataValue(NODATA)
    b.WriteArray(np.where(np.isfinite(z), z, NODATA).astype(np.float32))
    ds = None


def read_tif(path: Path) -> np.ndarray:
    ds = gdal.Open(str(path))
    b = ds.GetRasterBand(1)
    a = b.ReadAsArray().astype(np.float64)
    nd = b.GetNoDataValue()
    if nd is not None:
        a[a == nd] = np.nan
    return a


# ─── tools ──────────────────────────────────────────────────────────

def env_for(name: str) -> dict:
    e = dict(os.environ)
    p = ENVS / name
    e["PATH"] = f"{p / 'bin'}:{e['PATH']}"
    e["GDAL_DATA"] = str(p / "share" / "gdal")
    e["PROJ_DATA"] = str(p / "share" / "proj")
    e["LC_ALL"] = "C"
    e["SURTGIS_NO_PROVENANCE"] = "1"
    return e


def grass(dem: Path, work: Path, body: str) -> list[str]:
    script = (f"r.external input={dem} output=dem --quiet --overwrite && g.region raster=dem && "
              f"{body} && r.out.gdal -c -m -f input=out output={work / 'out.tif'} format=GTiff "
              f"type=Float64 --quiet")
    return [str(ENVS / "bench26-grass" / "bin" / "grass"), "--tmp-project", str(dem),
            "--exec", "sh", "-c", script]


def commands(tool: str, algo: str, dem: Path, w: Path):
    """(env, [steps], self_counted, transform). self_counted: does the
    output include the cell's own area? transform maps raw output to cells."""
    o = lambda n: str(w / n)  # noqa: E731
    S, d = str(SURTGIS), str(dem)
    td = ENVS / "bench26-taudem" / "bin"
    mpi = [str(td / "mpiexec"), "-n", "1"]
    sg = [str(ENVS / "bench26-saga" / "bin" / "saga_cmd"), "-c=1"]
    wb = [str(WBT), "--max_procs=1"]
    ident = lambda a: a  # noqa: E731
    table = {
        ("surtgis", "d8"): ("bench26", [[S, "hydrology", "flow-direction", d, o("d8.tif")],
                                        [S, "hydrology", "flow-accumulation", o("d8.tif"),
                                         o("out.tif"), "--include-self"]], ident),
        ("surtgis", "dinf"): ("bench26", [[S, "hydrology", "flow-direction-dinf", d, o("ang.tif")],
                                          [S, "hydrology", "flow-accumulation-dinf", o("ang.tif"),
                                           o("out.tif")]], None),
        ("surtgis", "mfd"): ("bench26", [[S, "hydrology", "flow-accumulation-mfd", d, o("out.tif"),
                                          "--exponent", "1.1"]], None),
        ("taudem", "d8"): ("bench26-taudem", [[*mpi, str(td / "d8flowdir"), "-fel", d, "-p", o("p.tif"),
                                               "-sd8", o("sd8.tif")],
                                              [*mpi, str(td / "aread8"), "-p", o("p.tif"), "-ad8",
                                               o("out.tif"), "-nc"]], ident),
        ("taudem", "dinf"): ("bench26-taudem", [[*mpi, str(td / "dinfflowdir"), "-fel", d, "-ang",
                                                 o("ang.tif"), "-slp", o("slp.tif")],
                                                [*mpi, str(td / "areadinf"), "-ang", o("ang.tif"),
                                                 "-sca", o("out.tif"), "-nc"]], ident),
        ("wbt", "d8"): ("bench26", [[*wb, "--run=D8FlowAccumulation", f"--input={d}",
                                     f"--output={o('out.tif')}", "--out_type=cells"]], ident),
        ("wbt", "dinf"): ("bench26", [[*wb, "--run=DInfFlowAccumulation", f"--input={d}",
                                       f"--output={o('out.tif')}", "--out_type=cells"]], ident),
        ("wbt", "mfd"): ("bench26", [[*wb, "--run=FD8FlowAccumulation", f"--dem={d}",
                                      f"--output={o('out.tif')}", "--out_type=cells",
                                      "--exponent=1.1"]], ident),
        ("saga", "d8"): ("bench26-saga", [[*sg, "ta_hydrology", "0", "-ELEVATION", d, "-FLOW",
                                           o("out.tif"), "-METHOD", "0"]], ident),
        ("saga", "dinf"): ("bench26-saga", [[*sg, "ta_hydrology", "0", "-ELEVATION", d, "-FLOW",
                                             o("out.tif"), "-METHOD", "3"]], ident),
        ("saga", "mfd"): ("bench26-saga", [[*sg, "ta_hydrology", "0", "-ELEVATION", d, "-FLOW",
                                            o("out.tif"), "-METHOD", "4", "-CONVERGENCE", "1.1"]],
                          ident),
        # r.watershed: negative values mark cells draining off the map.
        ("grass", "d8"): ("bench26-grass", [grass(dem, w, "r.watershed -s elevation=dem "
                                                          "accumulation=out --quiet")], np.abs),
        ("grass", "mfd"): ("bench26-grass", [grass(dem, w, "r.watershed elevation=dem "
                                                           "accumulation=out --quiet")], np.abs),
    }
    return table.get((tool, algo))


def run(tool, algo, dem, work, log):
    spec = commands(tool, algo, dem, work)
    if spec is None:
        return None, "n/a"
    envname, steps, tf = spec
    env = env_for(envname)
    for cmd in steps:
        log.write(("$ " + " ".join(cmd) + "\n").encode())
        log.flush()
        rc = subprocess.run(cmd, env=env, cwd=work, stdout=log, stderr=log).returncode
        if rc != 0:
            return None, f"exit{rc}"
    out = work / "out.tif"
    if not out.exists():
        return None, "no_output"
    a = read_tif(out)
    return a, tf


def self_offset(a: np.ndarray) -> float:
    """Value at the outward cone's apex, which has nothing upstream:
    0 if the tool leaves the own cell out, 1 if it counts it."""
    return float(a[C - 1, C - 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prescott-dir", type=Path, required=True,
                    help="unzipped Zenodo 10947079 archive (folder 'zenodo')")
    ap.add_argument("--out", type=Path, default=BASE / "results_acc")
    a = ap.parse_args()
    out = a.out
    shutil.rmtree(out / "work", ignore_errors=True)
    (out / "work").mkdir(parents=True)
    log = open(out / "acc.log", "wb")
    rows = []

    # Surfaces and self-convention probe (outward cone apex).
    dems = {}
    for case in ("coneout", "conein", "plane"):
        p = out / f"{case}.tif"
        write_tif(p, surface(case))
        dems[case] = p

    tools = ["surtgis", "taudem", "wbt", "saga", "grass"]
    algos = ["d8", "dinf", "mfd"]
    offsets = {}
    for tool in tools:
        for algo in algos:
            w = out / "work" / f"{tool}_{algo}_probe"
            w.mkdir()
            arr, tf = run(tool, algo, dems["coneout"], w, log)
            if arr is None:
                continue
            raw = arr if not callable(tf) else tf(arr)
            offsets[(tool, algo)] = self_offset(raw)

    for case in ("coneout", "conein", "plane"):
        for tool in tools:
            for algo in algos:
                w = out / "work" / f"{tool}_{algo}_{case}"
                w.mkdir()
                arr, tf = run(tool, algo, dems[case], w, log)
                if arr is None:
                    if tf != "n/a":
                        rows.append({"case": case, "tool": tool, "algo": algo, "ref": "",
                                     "status": tf})
                    continue
                if callable(tf):
                    arr = tf(arr)
                off = offsets.get((tool, algo), 1.0)
                add = 1.0 - round(off)  # make every output count the own cell
                arr = arr + add
                np.save(out / f"{tool}_{algo}_{case}.npy", arr)
                refs = ["prescott", "exact"] if case == "plane" else ["prescott"]
                for ref in refs:
                    rows.append({"case": case, "tool": tool, "algo": algo, "ref": ref,
                                 "status": "ok", "self_added": add, **score(arr, case, ref)})

    # Anchor 1: the authors' TauDEM 5.3.7 D-inf outputs.
    tdir = a.prescott_dir / "taudeminputsandoutputs"
    for case in ("coneout", "conein", "plane"):
        p = tdir / case / f"{case}sca.tif"
        if p.exists():
            arr = read_tif(p)
            refs = ["prescott", "exact"] if case == "plane" else ["prescott"]
            for ref in refs:
                rows.append({"case": case, "tool": "prescott-taudem-5.3.7", "algo": "dinf",
                             "ref": ref, "status": "ok", "self_added": 0, **score(arr, case, ref)})

    # Anchor 2: port of the authors' MFD.
    for case in ("coneout", "conein", "plane"):
        z = surface(case)
        route = np.isfinite(z) if case == "conein" else np.ones_like(z, dtype=bool)
        arr = prescott_mfd(z, route)
        np.save(out / f"prescott-port_mfd_{case}.npy", arr)
        refs = ["prescott", "exact"] if case == "plane" else ["prescott"]
        for ref in refs:
            rows.append({"case": case, "tool": "prescott-port", "algo": "mfd", "ref": ref,
                         "status": "ok", "self_added": 0, **score(arr, case, ref)})

    fields = ["case", "tool", "algo", "ref", "status", "self_added", "n", "n_expected",
              "mae", "bias", "rel_mae"]
    with open(out / "accuracy.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        for r in rows:
            wr.writerow(r)
    print("self-cell offsets at the outward cone apex:", {f"{k[0]}/{k[1]}": v for k, v in offsets.items()})
    for r in rows:
        if r["status"] != "ok":
            print(f"{r['case']:8s} {r['tool']:22s} {r['algo']:5s} {r['status']}")
        else:
            print(f"{r['case']:8s} {r['tool']:22s} {r['algo']:5s} {r['ref']:8s} "
                  f"n={r['n']:5d}/{r['n_expected']:5d} MAE={r['mae']:8.3f} bias={r['bias']:+8.3f} "
                  f"relMAE={r['rel_mae']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
