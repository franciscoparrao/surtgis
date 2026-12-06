#!/usr/bin/env python3
"""Independent 2026 performance benchmark: SurtGIS vs GDAL, GRASS, WhiteboxTools,
TauDEM and SAGA, every tool driven through its own command line.

Protocol
--------
* Every tool reads the same uncompressed Float32 GeoTIFF and writes a GeoTIFF,
  so each one pays its own I/O. Wall time is read -> compute -> write.
* Peak memory is the sum of RSS over the whole process tree (MPI ranks, GRASS
  modules), sampled every SAMPLE_S seconds with psutil.
* Flow accumulation starts from the same depression-filled DEM for every tool
  (prepared once per size with SurtGIS priority-flood; not timed).
* Threads: each tool's own knob (RAYON_NUM_THREADS, nprocs=, --max_procs,
  saga_cmd -c, mpiexec -n) plus OMP_NUM_THREADS. Tools or algorithms without a
  knob run only at 1 thread and are labelled threads=1.
* Results append to a CSV; finished (tool, algo, size, threads, rep) rows are
  skipped, so an interrupted run resumes where it stopped.

Run with the bench26 environment's Python (needs psutil only).
"""

import argparse
import csv
import datetime as dt
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import psutil

HOME = Path.home()
ENVS = HOME / "micromamba" / "envs"
BASE = HOME / "surtgis_bench26"
SURTGIS = BASE / "src" / "target" / "release" / "surtgis"
WBT = ENVS / "bench26" / "lib" / "python3.12" / "site-packages" / "whitebox" / "WBT" / "whitebox_tools"
DEMS = BASE / "dems"
FILLED = DEMS / "filled"

ENV_OF = {
    "surtgis": "bench26",
    "gdal": "bench26",
    "wbt": "bench26",
    "grass": "bench26-grass",
    "taudem": "bench26-taudem",
    "saga": "bench26-saga",
}

SAMPLE_S = 0.02
RSS_GUARD_MB = 20_000  # kill the tree above this (lidic has 23 GB)

ALGOS = ["slope", "aspect", "hillshade", "fill", "acc"]
TOOLS = ["surtgis", "gdal", "grass", "wbt", "taudem", "saga"]

# (tool, algo) pairs that honour a thread count; the rest run at 1 thread only.
THREADED = {
    ("surtgis", a) for a in ALGOS
} | {
    ("wbt", a) for a in ALGOS
} | {
    ("saga", a) for a in ALGOS
} | {
    ("taudem", "fill"), ("taudem", "acc"),
    ("grass", "slope"), ("grass", "aspect"),
}

SUPPORTED = {
    "surtgis": set(ALGOS),
    "gdal": {"slope", "aspect", "hillshade"},
    "grass": set(ALGOS),
    "wbt": set(ALGOS),
    "taudem": {"fill", "acc"},
    "saga": set(ALGOS),
}

FIELDS = ["timestamp", "tool", "algo", "size", "threads", "rep", "status",
          "wall_s", "peak_rss_mb", "load1_before", "busy_before", "n_steps", "note"]


def grass_cmd(dem: Path, work: Path, body: str) -> list[str]:
    """Run `body` inside a throw-away GRASS project created from the DEM.

    The DEM is linked with r.external (no import copy); the map `out` is
    exported with r.out.gdal as an uncompressed Float32 GeoTIFF. r.external.out
    cannot be used: in the conda-forge GRASS 8.5.0 build it carries the
    interface of r.external (checked 2026-12-05).
    """
    script = (
        f"r.external input={dem} output=dem --quiet --overwrite && "
        f"g.region raster=dem && "
        f"{body} && "
        f"r.out.gdal -c -m -f input=out output={work / 'out.tif'} format=GTiff "
        f"type=Float32 createopt=COMPRESS=NONE --quiet"
    )
    return [str(ENVS / "bench26-grass" / "bin" / "grass"), "--tmp-project", str(dem),
            "--exec", "sh", "-c", script]


def steps_for(tool: str, algo: str, dem: Path, filled: Path, work: Path,
              n: int) -> list[list[str]]:
    """Command list (one or more steps) for a tool/algorithm."""
    o = lambda name: str(work / name)  # noqa: E731
    S, d, f = str(SURTGIS), str(dem), str(filled)
    sg = str(ENVS / "bench26-saga" / "bin" / "saga_cmd")
    td = ENVS / "bench26-taudem" / "bin"
    mpi = [str(td / "mpiexec"), "-n", str(n)]

    if tool == "surtgis":
        f32 = ["--output-dtype", "f32"]
        return {
            "slope": [[S, "terrain", "slope", d, o("out.tif"), *f32]],
            "aspect": [[S, "terrain", "aspect", d, o("out.tif"), *f32]],
            "hillshade": [[S, "terrain", "hillshade", d, o("out.tif"), *f32]],
            "fill": [[S, "hydrology", "priority-flood", d, o("out.tif"), *f32]],
            "acc": [[S, "hydrology", "flow-direction", f, o("d8.tif")],
                    [S, "hydrology", "flow-accumulation", o("d8.tif"), o("out.tif"), *f32]],
        }[algo]
    if tool == "gdal":
        g = str(ENVS / "bench26" / "bin" / "gdaldem")
        return {
            "slope": [[g, "slope", d, o("out.tif"), "-compute_edges"]],
            "aspect": [[g, "aspect", d, o("out.tif"), "-compute_edges"]],
            "hillshade": [[g, "hillshade", d, o("out.tif"), "-compute_edges"]],
        }[algo]
    if tool == "grass":
        body = {
            "slope": f"r.slope.aspect elevation=dem slope=out nprocs={n} --quiet",
            "aspect": f"r.slope.aspect -n elevation=dem aspect=out nprocs={n} --quiet",
            "hillshade": "r.relief input=dem output=out --quiet",
            "fill": "r.fill.dir input=dem output=out direction=dir --quiet",
            "acc": "r.watershed -s elevation=dem accumulation=out memory=8000 --quiet",
        }[algo]
        src = filled if algo == "acc" else dem
        return [grass_cmd(src, work, body)]
    if tool == "wbt":
        w = [str(WBT), f"--max_procs={n}"]
        return {
            "slope": [[*w, "--run=Slope", f"--dem={d}", f"--output={o('out.tif')}"]],
            "aspect": [[*w, "--run=Aspect", f"--dem={d}", f"--output={o('out.tif')}"]],
            "hillshade": [[*w, "--run=Hillshade", f"--dem={d}", f"--output={o('out.tif')}"]],
            "fill": [[*w, "--run=FillDepressions", f"--dem={d}", f"--output={o('out.tif')}"]],
            "acc": [[*w, "--run=D8FlowAccumulation", f"--input={f}",
                     f"--output={o('out.tif')}", "--out_type=cells"]],
        }[algo]
    if tool == "taudem":
        return {
            "fill": [[*mpi, str(td / "pitremove"), "-z", d, "-fel", o("out.tif")]],
            "acc": [[*mpi, str(td / "d8flowdir"), "-fel", f, "-p", o("p.tif"), "-sd8", o("sd8.tif")],
                    [*mpi, str(td / "aread8"), "-p", o("p.tif"), "-ad8", o("out.tif"), "-nc"]],
        }[algo]
    if tool == "saga":
        c = [sg, f"-c={n}"]
        return {
            # METHOD 2 = least squares fitted plane (Horn 1981), the Horn
            # kernel used by GDAL, GRASS, WBT and SurtGIS.
            "slope": [[*c, "ta_morphometry", "0", "-ELEVATION", d, "-SLOPE", o("out.tif"),
                       "-METHOD", "2", "-UNIT_SLOPE", "1"]],
            # SAGA cannot skip SLOPE: aspect writes both grids.
            "aspect": [[*c, "ta_morphometry", "0", "-ELEVATION", d, "-SLOPE", o("slope.tif"),
                        "-ASPECT", o("out.tif"), "-METHOD", "2", "-UNIT_ASPECT", "1"]],
            "hillshade": [[*c, "ta_lighting", "0", "-ELEVATION", d, "-SHADE", o("out.tif")]],
            "fill": [[*c, "ta_preprocessor", "4", "-ELEV", d, "-FILLED", o("out.tif")]],
            "acc": [[*c, "ta_hydrology", "0", "-ELEVATION", f, "-FLOW", o("out.tif"),
                     "-METHOD", "0"]],
        }[algo]
    raise ValueError(tool)


def tool_env(tool: str, n: int) -> dict:
    env = dict(os.environ)
    prefix = ENVS / ENV_OF[tool]
    env["PATH"] = f"{prefix / 'bin'}:{env['PATH']}"
    env["CONDA_PREFIX"] = str(prefix)
    env["GDAL_DATA"] = str(prefix / "share" / "gdal")
    env["PROJ_DATA"] = str(prefix / "share" / "proj")
    for k in ("OMP_NUM_THREADS", "RAYON_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "MKL_NUM_THREADS"):
        env[k] = str(n)
    env["GRASS_VERBOSE"] = "0"
    env["LC_ALL"] = "C"
    return env


def tree_rss_mb(p: psutil.Process) -> float:
    total = 0
    try:
        procs = [p] + p.children(recursive=True)
    except psutil.NoSuchProcess:
        return 0.0
    for q in procs:
        try:
            total += q.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return total / 2**20


def kill_tree(p: psutil.Process):
    try:
        procs = p.children(recursive=True) + [p]
    except psutil.NoSuchProcess:
        return
    for q in procs:
        try:
            q.kill()
        except psutil.NoSuchProcess:
            pass


def run_step(cmd: list[str], env: dict, cwd: Path, timeout: float, log) -> tuple:
    """Run one command; return (status, wall_s, peak_mb).

    Peak memory is the larger of (a) the process-tree RSS sum sampled every
    SAMPLE_S, which counts concurrent MPI ranks, and (b) the kernel's
    ru_maxrss from wait4, which catches runs shorter than a sample.
    """
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, env=env, cwd=cwd, stdout=log, stderr=log,
                            start_new_session=True)
    ps = psutil.Process(proc.pid)
    peak = 0.0
    status = "ok"
    wstatus, ru = None, None
    while True:
        pid, wst, rus = os.wait4(proc.pid, os.WNOHANG)
        if pid != 0:
            wstatus, ru = wst, rus
            break
        peak = max(peak, tree_rss_mb(ps))
        if time.perf_counter() - t0 > timeout:
            status = "timeout"
        elif peak > RSS_GUARD_MB:
            status = "rss_guard"
        if status != "ok":
            kill_tree(ps)
            _, wstatus, ru = os.wait4(proc.pid, 0)
            break
        time.sleep(SAMPLE_S)
    wall = time.perf_counter() - t0
    proc.returncode = os.waitstatus_to_exitcode(wstatus)  # reaped by wait4
    peak = max(peak, ru.ru_maxrss / 1024)  # ru_maxrss is KiB on Linux
    if status == "ok" and proc.returncode != 0:
        status = f"exit{proc.returncode}"
    return status, wall, peak


def run_once(tool, algo, size, n, timeout, logdir) -> dict:
    dem = DEMS / f"fbm_{size}_raw.tif"
    filled = FILLED / f"fbm_{size}_filled.tif"
    work = BASE / "work" / f"{tool}_{algo}_{size}_{n}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    env = tool_env(tool, n)
    steps = steps_for(tool, algo, dem, filled, work, n)
    load1 = os.getloadavg()[0]
    wall_total, peak, status = 0.0, 0.0, "ok"
    logf = logdir / f"{tool}_{algo}_{size}_{n}.log"
    with open(logf, "ab") as log:
        log.write(f"\n### {dt.datetime.now().isoformat()}\n".encode())
        for cmd in steps:
            log.write(("$ " + " ".join(cmd) + "\n").encode())
            log.flush()
            status, wall, pk = run_step(cmd, env, work, timeout - wall_total, log)
            wall_total += wall
            peak = max(peak, pk)
            if status != "ok":
                break
    # Outputs must exist and be non-empty to count as a success.
    if status == "ok" and not (work / "out.tif").is_file():
        status = "no_output"
    return {"status": status, "wall_s": f"{wall_total:.4f}", "peak_rss_mb": f"{peak:.1f}",
            "load1_before": f"{load1:.2f}", "n_steps": len(steps), "work": work}


def done_rows(path: Path) -> set:
    if not path.exists():
        return set()
    with open(path) as fh:
        return {(r["tool"], r["algo"], r["size"], r["threads"], r["rep"])
                for r in csv.DictReader(fh)}


def prepare_filled(sizes, logdir):
    FILLED.mkdir(parents=True, exist_ok=True)
    for size in sizes:
        out = FILLED / f"fbm_{size}_filled.tif"
        if out.exists():
            continue
        print(f"[prep] filling fbm_{size} with SurtGIS priority-flood", flush=True)
        # epsilon 1e-3 m, not the default 1e-4: at ~2000 m the Float32 step is
        # 1.2e-4 m, so 1e-4 increments round away and leave ~2 % of the cells
        # without a lower neighbour (flats each tool resolves differently).
        # With 1e-3 every interior cell drains (checked on fbm_1000).
        cmd = [str(SURTGIS), "hydrology", "priority-flood", str(DEMS / f"fbm_{size}_raw.tif"),
               str(out), "--epsilon", "0.001", "--output-dtype", "f32", "--no-provenance"]
        with open(logdir / f"prep_{size}.log", "wb") as log:
            subprocess.run(cmd, check=True, stdout=log, stderr=log)


def busy_cores(interval: float = 2.0) -> float:
    """Cores in use right now, measured over `interval` seconds.

    Called between runs, when none of our processes is alive, so it measures
    other users only (unlike the 1-min load average, which still remembers our
    previous run).
    """
    return psutil.cpu_percent(interval=interval) / 100 * psutil.cpu_count()


def wait_quiet(max_busy: float) -> float:
    """Wait until fewer than max_busy cores are busy; return the last reading."""
    waited = 0
    while (b := busy_cores()) > max_busy:
        if waited % 300 == 0:
            print(f"[wait] {b:.1f} cores busy > {max_busy}", flush=True)
        time.sleep(10)
        waited += 12
    return b


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sizes", default="1000,5000,10000,20000")
    ap.add_argument("--tools", default=",".join(TOOLS))
    ap.add_argument("--algos", default=",".join(ALGOS))
    ap.add_argument("--threads", default="1,4,8,12")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--reps-large", type=int, default=3, help="reps for size >= 10000")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--max-busy", type=float, default=1.0,
                    help="wait before each config while more cores than this are busy")
    ap.add_argument("--out", default=str(BASE / "results" / "perf.csv"))
    ap.add_argument("--keep-outputs", default="1000",
                    help="sizes whose last output is kept for cross-checks")
    a = ap.parse_args()

    sizes = [int(s) for s in a.sizes.split(",")]
    tools = a.tools.split(",")
    algos = a.algos.split(",")
    threads = [int(t) for t in a.threads.split(",")]
    keep = {int(s) for s in a.keep_outputs.split(",") if s}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    logdir = out.parent / "logs"
    logdir.mkdir(exist_ok=True)
    keepdir = out.parent / "outputs"

    if "acc" in algos:
        prepare_filled(sizes, logdir)

    done = done_rows(out)
    new = not out.exists()
    fh = open(out, "a", newline="")
    wr = csv.DictWriter(fh, fieldnames=FIELDS)
    if new:
        wr.writeheader()
        fh.flush()

    failed = set()  # (tool, algo, threads): stop growing sizes after a failure
    for size in sizes:
        reps = a.reps if size < 10000 else a.reps_large
        for algo in algos:
            for tool in tools:
                if algo not in SUPPORTED[tool]:
                    continue
                tlist = threads if (tool, algo) in THREADED else [1]
                for n in tlist:
                    key = (tool, algo, n)
                    if key in failed:
                        continue
                    todo = [r for r in range(1, reps + 1)
                            if (tool, algo, str(size), str(n), str(r)) not in done]
                    if not todo:
                        continue
                    busy = wait_quiet(a.max_busy)
                    plan = ["warmup"] * a.warmup + todo
                    for rep in plan:
                        res = run_once(tool, algo, size, n, a.timeout, logdir)
                        row = {"timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                               "tool": tool, "algo": algo, "size": size, "threads": n,
                               "rep": rep, "note": "", "busy_before": f"{busy:.2f}"}
                        row.update({k: res[k] for k in ("status", "wall_s", "peak_rss_mb",
                                                        "load1_before", "n_steps")})
                        print(f"{tool:8s} {algo:9s} {size:6d} t={n:<2d} {rep!s:7s} "
                              f"{res['status']:9s} {float(res['wall_s']):9.3f}s "
                              f"{float(res['peak_rss_mb']):8.0f}MB", flush=True)
                        if rep != "warmup" or res["status"] != "ok":
                            wr.writerow(row)
                            fh.flush()
                        if res["status"] != "ok":
                            failed.add(key)
                            break
                    work = res["work"]
                    if size in keep and n == tlist[0] and res["status"] == "ok":
                        dst = keepdir / f"{tool}_{algo}_{size}.tif"
                        dst.parent.mkdir(exist_ok=True)
                        shutil.copy2(work / "out.tif", dst)
                    shutil.rmtree(work, ignore_errors=True)
    fh.close()
    print("DONE", out)


if __name__ == "__main__":
    sys.exit(main())
