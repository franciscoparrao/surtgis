#!/usr/bin/env python3
"""Attribute D-infinity angle changes under flipud of the filled fbm crop
to ties between Tarboton facets. Usage: tie_attribution_dinf.py WORKDIR"""
import sys, math, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path.home()/"proyectos/surtgis/benchmarks/bench26"))
import metamorphic as M
EXE = Path.home()/"proyectos/surtgis/target/release/surtgis"
W = Path(sys.argv[1]); W.mkdir(parents=True, exist_ok=True)
run = M.Runner(EXE, W/"w")
zf, cf = M.fbm_crop()
z = run(zf, cf, [["hydrology","priority-flood","{in}","{out}","--epsilon","0.001"]])
n = z.shape[0]; d = cf
# Tarboton facets: (e1 cardinal offset, e2 diagonal offset, base angle, sign) in (row, col); angle CCW from east, north = -row
F = [((0,1),(-1,1),0,1), ((-1,0),(-1,1),math.pi/2,-1), ((-1,0),(-1,-1),math.pi/2,1), ((0,-1),(-1,-1),math.pi,-1),
     ((0,-1),(1,-1),math.pi,1), ((1,0),(1,-1),3*math.pi/2,-1), ((1,0),(1,1),3*math.pi/2,1), ((0,1),(1,1),2*math.pi,-1)]
zp = np.pad(z, 1, constant_values=np.inf)
sh = lambda o: zp[1+o[0]:n+1+o[0], 1+o[1]:n+1+o[1]]
S, A = [], []
for e1, e2, base, sg in F:
    s1 = (z - sh(e1)) / d; s2 = (sh(e1) - sh(e2)) / d
    r = np.arctan2(s2, s1); s = np.hypot(s1, s2)
    lo = r < 0; hi = r > math.atan(1)
    r = np.where(lo, 0, np.where(hi, math.atan(1), r))
    s = np.where(lo, s1, np.where(hi, (z - sh(e2)) / (d * math.sqrt(2)), s))
    S.append(s); A.append((base + sg * r) % (2 * math.pi))
S, A = np.stack(S), np.stack(A)
mx = S.max(0)
at_max = S >= mx - 1e-12 * np.abs(mx)
# a tie is two facets at the max slope pointing in different directions
amin = np.where(at_max, A, np.inf).min(0); amax = np.where(at_max, A, -np.inf).max(0)
spread = np.minimum(amax - amin, 2*math.pi - (amax - amin))
tie = (mx > 0) & (spread > 1e-9)
print("celdas con empate entre facetas D-inf:", int(tie.sum()))
ang = lambda zz: run(zz, cf, [["hydrology","flow-direction-dinf","{in}","{out}"]])
a0 = ang(z); a1 = np.flipud(ang(np.flipud(z)))
sentinel = (a0 < 0) | (np.flipud(ang(np.flipud(z))) < 0)
print('celdas con centinela -1 (sin direccion):', int((a0 < 0).sum()), 'iguales en ambas corridas:', bool(((a0 < 0) == (np.flipud(ang(np.flipud(z))) < 0)).all()))
a1 = (-a1) % (2 * math.pi)
dd = np.abs((a1 - a0 + math.pi) % (2 * math.pi) - math.pi)
diff = np.isfinite(dd) & (dd > 1e-6) & ~sentinel
print(f"flipud: angulos distintos {int(diff.sum())}, en celdas con empate {int((diff & tie).sum())}, sin empate {int((diff & ~tie).sum())}")
ok = np.isfinite(a0) & ~tie & (mx > 0)
e = np.abs((a0[ok] - np.where(at_max, A, np.nan)[S.argmax(0)[None], *np.indices((n,n))][0][ok] + math.pi) % (2*math.pi) - math.pi)
print(f"angulo SurtGIS vs faceta de maxima pendiente en celdas sin empate: max |dif| = {np.nanmax(e):.2e} rad en {ok.sum()} celdas")
