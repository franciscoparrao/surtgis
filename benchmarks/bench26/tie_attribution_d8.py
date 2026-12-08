#!/usr/bin/env python3
"""Attribute D8 direction changes under rot90/flipud/transpose of the
filled fbm crop to slope ties. Usage: tie_attribution_d8.py WORKDIR"""
import subprocess, sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path.home()/"proyectos/surtgis/benchmarks/bench26"))
import metamorphic as M
EXE = Path.home()/"proyectos/surtgis/target/release/surtgis"
W = Path(sys.argv[1]); W.mkdir(parents=True, exist_ok=True)
run = M.Runner(EXE, W/"w")
zf, cf = M.fbm_crop()
z = run(zf, cf, [["hydrology","priority-flood","{in}","{out}","--epsilon","0.001"]])
n = z.shape[0]
OFF = [(dr,dc) for dr in (-1,0,1) for dc in (-1,0,1) if dr or dc]
def receivers(z):
    """set of steepest-descent neighbours (row,col offsets) per cell, padded with +inf"""
    zp = np.pad(z, 1, constant_values=np.inf)
    S = np.stack([(z - zp[1+dr:n+1+dr, 1+dc:n+1+dc]) / np.hypot(dr,dc) for dr,dc in OFF])
    mx = S.max(0)
    return S, mx
S, mx = receivers(z)
tie = (mx > 0) & ((S == mx).sum(0) > 1)
print("celdas con empate en la pendiente maxima:", int(tie.sum()), f"({tie.mean():.1%})")
def d8(zz):
    return run(zz, cf, [["hydrology","flow-direction","{in}","{out}"]])
d0 = d8(z)
# empirical code -> offset map from non-tie cells
codes = {}
uniq = (mx > 0) & ~tie
k = S.argmax(0)
for code in np.unique(d0[uniq]):
    sel = uniq & (d0 == code)
    vals, cnt = np.unique(k[sel], return_counts=True)
    codes[code] = OFF[vals[cnt.argmax()]]
    assert cnt.max() == sel.sum(), f"code {code} not consistent on non-tie cells"
print("codigos D8 de SurtGIS coherentes con la pendiente maxima en todas las celdas sin empate:", {int(c): o for c, o in codes.items()})
inv = {o: c for c, o in codes.items()}
for name, (tf, _) in M.TRANSFORMS.items():
    if name not in ("rot90", "flipud", "transpose"): continue
    dt = d8(tf(z))
    # inverse transform of the direction raster: map offsets back
    if name == "rot90": back = lambda a: np.rot90(a, -1); omap = lambda dr, dc: (dc, -dr)
    if name == "flipud": back = np.flipud; omap = lambda dr, dc: (-dr, dc)
    if name == "transpose": back = lambda a: a.T; omap = lambda dr, dc: (dc, dr)
    db = back(dt)
    mapped = np.full(db.shape, np.nan)
    for c, (dr, dc) in codes.items():
        o = omap(dr, dc)
        if o in inv: mapped[db == c] = inv[o]
    diff = np.isfinite(mapped) & np.isfinite(d0) & (mapped != d0)
    print(f"{name}: direcciones distintas {int(diff.sum())}, de ellas en celdas con empate {int((diff & tie).sum())}, sin empate {int((diff & ~tie).sum())}")
