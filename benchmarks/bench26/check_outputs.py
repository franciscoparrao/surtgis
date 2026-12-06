#!/usr/bin/env python3
"""Sanity check: do the tools compute the same thing? Compares each tool's
1K output with a reference tool on the interior (2-cell border dropped).

Not the accuracy study (that uses analytical surfaces); this only catches
adapters that compute a different quantity, unit or convention.
"""
import sys
from pathlib import Path

import numpy as np
from osgeo import gdal

gdal.UseExceptions()
D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "surtgis_bench26/pilot/outputs"
SIZE = 1000
REF = {"slope": "gdal", "aspect": "gdal", "hillshade": "gdal", "fill": "surtgis", "acc": "wbt"}


def read(p):
    ds = gdal.Open(str(p))
    b = ds.GetRasterBand(1)
    a = b.ReadAsArray().astype(np.float64)
    nd = b.GetNoDataValue()
    if nd is not None:
        a[a == nd] = np.nan
    return a[2:-2, 2:-2]


def stats(algo, a, r):
    m = np.isfinite(a) & np.isfinite(r)
    if algo == "aspect":
        m &= read_flat_mask
        d = (a[m] - r[m] + 180) % 360 - 180
    else:
        d = a[m] - r[m]
    corr = np.corrcoef(a[m], r[m])[0, 1] if algo != "aspect" else np.nan
    ratio = np.nanmedian(a[m] / np.where(r[m] == 0, np.nan, r[m]))
    return (f"n={m.sum():7d} rmse={np.sqrt(np.mean(d**2)):.3g} "
            f"max|d|={np.abs(d).max():.3g} r={corr:.6f} median_ratio={ratio:.4g}")


for algo, ref in REF.items():
    rp = D / f"{ref}_{algo}_{SIZE}.tif"
    if not rp.exists():
        continue
    r = read(rp)
    read_flat_mask = np.isfinite(r)
    if algo == "aspect":
        slope = read(D / f"gdal_slope_{SIZE}.tif")
        read_flat_mask = slope > 0.5  # aspect is undefined on flats
    print(f"== {algo} (ref {ref}, range {np.nanmin(r):.4g}..{np.nanmax(r):.4g})")
    for p in sorted(D.glob(f"*_{algo}_{SIZE}.tif")):
        tool = p.name.split("_")[0]
        if tool == ref:
            continue
        a = read(p)
        print(f"  {tool:8s} range {np.nanmin(a):.4g}..{np.nanmax(a):.4g}  {stats(algo, a, r)}")
