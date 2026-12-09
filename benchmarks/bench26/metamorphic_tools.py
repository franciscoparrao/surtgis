#!/usr/bin/env python3
"""The metamorphic relations of metamorphic.py, run on GDAL, GRASS,
WhiteboxTools, TauDEM and SAGA (and SurtGIS again, for the same table),
on the benchmark node with the bench26 environments.

Same DEMs and relations as metamorphic.py. Every tool reads the same
Float64 GeoTIFF; for accumulation all tools get the same filled fbm
(SurtGIS priority-flood, eps 1e-3) and the same rough cone.

Tolerance follows the output's sample type, so type rounding is not a
violation: Float64 -> as in metamorphic.py; Float32 -> 1e-5 relative
(+1e-6 absolute, 1e-3 degrees for aspect); Byte/Int16 hillshade -> 1 grey
level. Accumulations are compared as written by each tool (own cell
counted or not does not matter: the relation compares a tool with itself);
GRASS r.watershed values are taken in absolute value.

Usage (on the node):
  PROJ_DATA=... GDAL_DATA=... python metamorphic_tools.py --out DIR
"""

import argparse
import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from osgeo import gdal

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metamorphic as M  # noqa: E402

gdal.UseExceptions()
HOME = Path.home()
ENVS = HOME / "micromamba" / "envs"
BASE = HOME / "surtgis_bench26"
SURTGIS = BASE / "src" / "target" / "release" / "surtgis"
WBT = ENVS / "bench26" / "lib" / "python3.12" / "site-packages" / "whitebox" / "WBT" / "whitebox_tools"
M.FBM = BASE / "dems" / "fbm_1000_raw.tif"


def env_for(name):
    e = dict(os.environ)
    p = ENVS / name
    e["PATH"] = f"{p / 'bin'}:{e['PATH']}"
    e["GDAL_DATA"] = str(p / "share" / "gdal")
    e["PROJ_DATA"] = str(p / "share" / "proj")
    e["LC_ALL"] = "C"
    e["SURTGIS_NO_PROVENANCE"] = "1"
    e["OMP_NUM_THREADS"] = "4"
    return e


def grass(body):
    def f(i, o, t):
        script = (f"r.external input={i} output=dem --quiet --overwrite && g.region raster=dem && "
                  f"{body} && r.out.gdal -c -m -f input=out output={o} format=GTiff type=Float64 --quiet")
        return [[str(ENVS / "bench26-grass" / "bin" / "grass"), "--tmp-project", i, "--exec", "sh", "-c",
                 script]]
    return f


def S(*a):
    return [str(SURTGIS), *a]


SG = [str(ENVS / "bench26-saga" / "bin" / "saga_cmd"), "-c=4"]
WB = [str(WBT), "--max_procs=4"]
TD = ENVS / "bench26-taudem" / "bin"
MPI = [str(TD / "mpiexec"), "-n", "1"]
GD = str(ENVS / "bench26" / "bin" / "gdaldem")

# tool -> algo -> (env, f(in, out, tmp, az) -> [steps], postprocess)
TOOLS = {
    "surtgis": {
        "slope": ("bench26", lambda i, o, t, az: [S("terrain", "slope", i, o)], None),
        "aspect": ("bench26", lambda i, o, t, az: [S("terrain", "aspect", i, o)], None),
        "hillshade": ("bench26", lambda i, o, t, az: [S("terrain", "hillshade", i, o, "--azimuth", repr(az))], None),
        "fill": ("bench26", lambda i, o, t, az: [S("hydrology", "priority-flood", i, o, "--epsilon", "0")], None),
        "d8": ("bench26", lambda i, o, t, az: [S("hydrology", "flow-direction", i, t),
                                               S("hydrology", "flow-accumulation", t, o)], None),
        "dinf": ("bench26", lambda i, o, t, az: [S("hydrology", "flow-direction-dinf", i, t),
                                                 S("hydrology", "flow-accumulation-dinf", t, o)], None),
        "mfd": ("bench26", lambda i, o, t, az: [S("hydrology", "flow-accumulation-mfd", i, o)], None),
    },
    "gdal": {
        "slope": ("bench26", lambda i, o, t, az: [[GD, "slope", i, o, "-compute_edges"]], None),
        "aspect": ("bench26", lambda i, o, t, az: [[GD, "aspect", i, o, "-compute_edges"]], None),
        "hillshade": ("bench26", lambda i, o, t, az: [[GD, "hillshade", i, o, "-compute_edges", "-az", repr(az)]], None),
    },
    "grass": {
        "slope": ("bench26-grass", lambda i, o, t, az: grass("r.slope.aspect elevation=dem slope=out --quiet")(i, o, t), None),
        "aspect": ("bench26-grass", lambda i, o, t, az: grass("r.slope.aspect -n elevation=dem aspect=out --quiet")(i, o, t), None),
        "hillshade": ("bench26-grass", lambda i, o, t, az: grass(f"r.relief input=dem output=out azimuth={az} --quiet")(i, o, t), None),
        "fill": ("bench26-grass", lambda i, o, t, az: grass("r.fill.dir input=dem output=out direction=dir --quiet")(i, o, t), None),
        "d8": ("bench26-grass", lambda i, o, t, az: grass("r.watershed -s elevation=dem accumulation=out --quiet")(i, o, t), np.abs),
        "mfd": ("bench26-grass", lambda i, o, t, az: grass("r.watershed elevation=dem accumulation=out --quiet")(i, o, t), np.abs),
    },
    "wbt": {
        "slope": ("bench26", lambda i, o, t, az: [[*WB, "--run=Slope", f"--dem={i}", f"--output={o}"]], None),
        "aspect": ("bench26", lambda i, o, t, az: [[*WB, "--run=Aspect", f"--dem={i}", f"--output={o}"]], None),
        "hillshade": ("bench26", lambda i, o, t, az: [[*WB, "--run=Hillshade", f"--dem={i}", f"--output={o}",
                                                       f"--azimuth={az}"]], None),
        "fill": ("bench26", lambda i, o, t, az: [[*WB, "--run=FillDepressions", f"--dem={i}", f"--output={o}"]], None),
        "d8": ("bench26", lambda i, o, t, az: [[*WB, "--run=D8FlowAccumulation", f"--input={i}", f"--output={o}",
                                                "--out_type=cells"]], None),
        "dinf": ("bench26", lambda i, o, t, az: [[*WB, "--run=DInfFlowAccumulation", f"--input={i}",
                                                  f"--output={o}", "--out_type=cells"]], None),
        "mfd": ("bench26", lambda i, o, t, az: [[*WB, "--run=FD8FlowAccumulation", f"--dem={i}", f"--output={o}",
                                                 "--out_type=cells", "--exponent=1.1"]], None),
    },
    "taudem": {
        "fill": ("bench26-taudem", lambda i, o, t, az: [[*MPI, str(TD / "pitremove"), "-z", i, "-fel", o]], None),
        "d8": ("bench26-taudem", lambda i, o, t, az: [[*MPI, str(TD / "d8flowdir"), "-fel", i, "-p", t,
                                                       "-sd8", t + ".sd8.tif"],
                                                      [*MPI, str(TD / "aread8"), "-p", t, "-ad8", o, "-nc"]], None),
        "dinf": ("bench26-taudem", lambda i, o, t, az: [[*MPI, str(TD / "dinfflowdir"), "-fel", i, "-ang", t,
                                                         "-slp", t + ".slp.tif"],
                                                        [*MPI, str(TD / "areadinf"), "-ang", t, "-sca", o, "-nc"]], None),
    },
    "saga": {
        "slope": ("bench26-saga", lambda i, o, t, az: [[*SG, "ta_morphometry", "0", "-ELEVATION", i, "-SLOPE", o,
                                                        "-METHOD", "2", "-UNIT_SLOPE", "1"]], None),
        "aspect": ("bench26-saga", lambda i, o, t, az: [[*SG, "ta_morphometry", "0", "-ELEVATION", i, "-SLOPE", t,
                                                         "-ASPECT", o, "-METHOD", "2", "-UNIT_ASPECT", "1"]], None),
        "hillshade": ("bench26-saga", lambda i, o, t, az: [[*SG, "ta_lighting", "0", "-ELEVATION", i, "-SHADE", o,
                                                            "-AZIMUTH", repr(az)]], None),
        "fill": ("bench26-saga", lambda i, o, t, az: [[*SG, "ta_preprocessor", "4", "-ELEV", i, "-FILLED", o,
                                                       "-MINSLOPE", "0"]], None),
        "d8": ("bench26-saga", lambda i, o, t, az: [[*SG, "ta_hydrology", "0", "-ELEVATION", i, "-FLOW", o,
                                                     "-METHOD", "0"]], None),
        "dinf": ("bench26-saga", lambda i, o, t, az: [[*SG, "ta_hydrology", "0", "-ELEVATION", i, "-FLOW", o,
                                                       "-METHOD", "3"]], None),
        "mfd": ("bench26-saga", lambda i, o, t, az: [[*SG, "ta_hydrology", "0", "-ELEVATION", i, "-FLOW", o,
                                                      "-METHOD", "4", "-CONVERGENCE", "1.1"]], None),
    },
}


class Run:
    def __init__(self, work):
        self.work, self.n = work, 0

    def __call__(self, tool, algo, z, cell, az=315.0):
        envname, fn, post = TOOLS[tool][algo]
        self.n += 1
        d = self.work / f"r{self.n:05d}_{tool}_{algo}"
        d.mkdir(parents=True)
        i, o, t = str(d / "in.tif"), str(d / "out.tif"), str(d / "tmp.tif")
        M.write(Path(i), z, cell)
        with open(d / "log.txt", "wb") as log:
            for cmd in fn(i, o, t, az):
                r = subprocess.run(cmd, env=env_for(envname), cwd=d, stdout=log, stderr=log)
                if r.returncode != 0:
                    return None, None
        if not Path(o).exists():
            return None, None
        ds = gdal.Open(o)
        dtype = gdal.GetDataTypeName(ds.GetRasterBand(1).DataType)
        ds = None
        a = M.read(Path(o))
        shutil.rmtree(d, ignore_errors=True)
        return (post(a) if post else a), dtype


def tolerance(algo, dtype, base_abs, base_rel):
    """(abs, rel) for a relation given the output sample type."""
    if dtype in ("Byte", "Int16", "UInt16", "Int32") and algo == "hillshade":
        return 1.0, 0.0
    if dtype == "Float32":
        if algo == "aspect":
            return 1e-3, 0.0
        return max(base_abs, 1e-6), max(base_rel, 1e-5)
    return base_abs, base_rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tools", default="surtgis,gdal,grass,wbt,taudem,saga")
    a = ap.parse_args()
    shutil.rmtree(a.out / "work", ignore_errors=True)
    a.out.mkdir(parents=True, exist_ok=True)
    run = Run(a.out / "work")
    rows = []

    zf, cf = M.fbm_crop()
    zc, cc = M.cone()
    envn, _, _ = TOOLS["surtgis"]["fill"]
    # filled fbm with eps 1e-3 (same input for every tool's accumulation)
    d = a.out / "work" / "fbmf"
    d.mkdir(parents=True)
    M.write(d / "in.tif", zf, cf)
    subprocess.run(S("hydrology", "priority-flood", str(d / "in.tif"), str(d / "out.tif"), "--epsilon", "0.001"),
                   env=env_for(envn), check=True, capture_output=True)
    zff = M.read(d / "out.tif")

    def add(tool, dem, algo, rel, res, tol):
        rows.append({"tool": tool, "dem": dem, "algo": algo, "relation": rel, "tolerance": tol, **res})
        flag = "OK " if res["violations"] == 0 else "FAIL"
        print(f"{flag} {tool:7s} {dem:5s} {algo:9s} {rel:10s} cells={res['cells']:6d} "
              f"viol={res['violations']:6d} nan_mm={res['nan_mismatch']:5d} max|d|={res['max_abs_diff']:.3g}",
              flush=True)

    def rel(tool, dem, algo, name, got, want, dtype, base_abs, base_rel, circular=False, mask=None):
        if got is None or want is None:
            rows.append({"tool": tool, "dem": dem, "algo": algo, "relation": name, "tolerance": "",
                         "cells": 0, "violations": -1, "nan_mismatch": 0, "max_abs_diff": float("nan")})
            print(f"ERR  {tool:7s} {dem:5s} {algo:9s} {name}", flush=True)
            return
        ta, tr = tolerance(algo, dtype, base_abs, base_rel)
        add(tool, dem, algo, name, M.compare(got, want, ta, tr, circular=circular, mask=mask),
            f"{dtype} abs {ta:g} rel {tr:g}")

    c, k = 1000.0, 2.5
    for tool in a.tools.split(","):
        algos = TOOLS[tool]
        # terrain derivatives on fbm
        if "slope" in algos:
            s0, dt = run(tool, "slope", zf, cf)
            rel(tool, "fbm", "slope", "shift", run(tool, "slope", zf + c, cf)[0], s0, dt, 1e-8, 0)
            s2 = run(tool, "slope", zf * k, cf)[0]
            rel(tool, "fbm", "slope", "scale", None if s2 is None else np.tan(np.radians(s2)),
                None if s0 is None else k * np.tan(np.radians(s0)), dt, 0, 1e-9)
            for name, (tf, _) in M.TRANSFORMS.items():
                rel(tool, "fbm", "slope", name, run(tool, "slope", tf(zf), cf)[0],
                    None if s0 is None else tf(s0), dt, 1e-9, 0)
        if "aspect" in algos:
            a0, dt = run(tool, "aspect", zf, cf)
            rel(tool, "fbm", "aspect", "shift", run(tool, "aspect", zf + c, cf)[0], a0, dt, 1e-7, 0, circular=True)
            rel(tool, "fbm", "aspect", "scale", run(tool, "aspect", zf * k, cf)[0], a0, dt, 1e-7, 0, circular=True)
            for name, (tf, vec) in M.TRANSFORMS.items():
                want = None if a0 is None else M.map_aspect(tf(a0), vec)
                rel(tool, "fbm", "aspect", name, run(tool, "aspect", tf(zf), cf)[0], want, dt, 1e-7, 0,
                    circular=True)
        if "hillshade" in algos:
            h0, dt = run(tool, "hillshade", zf, cf, 315.0)
            for name, (tf, vec) in M.TRANSFORMS.items():
                az = M.map_azimuth(315.0, vec)
                rel(tool, "fbm", "hillshade", name, run(tool, "hillshade", tf(zf), cf, az)[0],
                    None if h0 is None else tf(h0), dt, 1e-6, 0)
        if "fill" in algos:
            f0, dt = run(tool, "fill", zf, cf)
            got = run(tool, "fill", zf + c, cf)[0]
            rel(tool, "fbm", "fill", "shift", None if got is None else got - c, f0, dt, 1e-9, 0)
            g = lambda x: np.exp(x / 500.0)  # noqa: E731
            rel(tool, "fbm", "fill", "monotone", run(tool, "fill", g(zf), cf)[0],
                None if f0 is None else g(f0), dt, 0, 1e-12)
            for name, (tf, _) in M.TRANSFORMS.items():
                rel(tool, "fbm", "fill", name, run(tool, "fill", tf(zf), cf)[0],
                    None if f0 is None else tf(f0), dt, 0, 0)
        for dem, z, cell in (("cone", zc, cc), ("fbmf", zff, cf)):
            for algo in ("d8", "dinf", "mfd"):
                if algo not in algos:
                    continue
                b0, dt = run(tool, algo, z, cell)
                br = 0 if algo == "d8" else 1e-9
                rel(tool, dem, algo, "shift", run(tool, algo, z + c, cell)[0], b0, dt, 0, br)
                rel(tool, dem, algo, "scale", run(tool, algo, z * k, cell)[0], b0, dt, 0, br)
                for name, (tf, _) in M.TRANSFORMS.items():
                    rel(tool, dem, algo, name, run(tool, algo, tf(z), cell)[0],
                        None if b0 is None else tf(b0), dt, 0, br)

    with open(a.out / "metamorphic_tools.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["tool", "dem", "algo", "relation", "tolerance", "cells",
                                            "violations", "nan_mismatch", "max_abs_diff"])
        wr.writeheader()
        wr.writerows(rows)
    print(f"{len(rows)} relations, {sum(r['violations'] != 0 for r in rows)} with violations or errors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
