# Estimate the uncertainty of DEM derivatives

A slope, a stream network or a HAND map inherits the error of the DEM it
comes from. `surtgis uncertainty` measures how much, per cell, in two
ways:

- **Monte Carlo**: add many plausible error fields to one DEM and
  recompute the derivative each time.
- **Ensemble**: compute the derivative on several DEMs of the same area
  (Copernicus GLO-30, NASADEM, ALOS, FABDEM…) and compare them.

Both write `<derivative>_mean.tif`, `_sd.tif`, `_min.tif`, `_max.tif` and
`_count.tif` (number of realizations or DEMs with a value). For `streams`
the mean is written as `streams_probability.tif`: the fraction of
realizations in which the cell is a channel. Aspect is summarised on the
circle (circular mean and standard deviation, no min/max).

Derivatives: `elevation`, `slope`, `aspect`, `curvature-general`,
`curvature-profile`, `curvature-plan`, `flow-acc` (log10 of D8 cells),
`streams`, `twi`, `hand` (`--threshold` sets the stream threshold in cells
for the last two).

> **Experimental.** The command and its outputs may change in a minor
> release.

## Monte Carlo

The DEM error is described by a standard deviation (the vertical RMSE)
and a correlation range:

```bash
surtgis uncertainty monte-carlo dem_utm.tif -o out/ \
  --derivative slope --rmse 2 --range 300 -n 100 --seed 1
```

- `--rmse` is in metres; `--range` is the practical range in map units:
  the distance at which the error of two cells is correlated at 0.05
  (Gaussian covariance, the `Gau` model of gstat). `--range 0` is
  uncorrelated error.
- Several components add up: `--error sd=1.5,range=90 --error sd=1,range=2000`
  mimics a short- and a long-range variogram fit (as xDEM produces).
- Memory does not grow with `-n`: realizations are folded into running
  per-cell statistics. The same `--seed` gives the same rasters, bit for
  bit, with any number of threads.
- The DEM must be projected with square cells; reproject first
  (`surtgis reproject --to 32719`).

### Error that changes across the DEM

DEM error is rarely uniform: it grows on steep slopes, under canopy and
in shadowed or voided areas (Hugonnet et al. 2022). Give its standard
deviation per cell as a raster with `--rmse-raster`; `--range` (or the
`--error` components) then only sets how the error is correlated, not
its size:

```bash
# sd = 1 m on flat ground, + 4 m per unit of tan(slope)
surtgis terrain slope dem_utm.tif slope_pct.tif --units percent
surtgis imagery calc --expression "1 + 0.04 * S" --band S=slope_pct.tif sd.tif
surtgis uncertainty monte-carlo dem_utm.tif -o out/ -d hand \
  --rmse-raster sd.tif --range 150 -n 100
```

The raster is resampled onto the DEM grid if needed; NaN cells get no
value. A good sd raster comes from the differences between the DEM and
reference points (GNSS, LiDAR) binned by slope or land cover.

It changes where the uncertainty lands. On Copernicus GLO-30 over Macul,
with the sd map above against a uniform error of the same RMS (2.83 m),
both with a 150 m range and 100 realizations, the median slope sd is
1.01° instead of 1.99° on gentle ground (slope < 15 %) and 2.06° instead
of 1.52° on steep ground (> 60 %).

The correlation range matters as much as the RMSE. On a 10 m synthetic
DEM with a 2 m RMSE, the median slope standard deviation is 2.55° with
uncorrelated error and 0.48° with a 300 m range: smooth error tilts the
terrain much less than cell-to-cell noise. With uncorrelated error the
Monte Carlo agrees with the first-order formula of `surtgis terrain
uncertainty` (Florinsky 2025): per-cell correlation 0.97, medians within
4 % (Horn's and Evans-Young's stencils differ by 6 % in theory).

### Fit the error model from control data

`fit-error` estimates the inputs above from your DEM and reference data:
GNSS points with their elevation, or a better DEM such as LiDAR.

```bash
# GNSS points (attribute "z", same CRS as the DEM)
surtgis uncertainty fit-error dem_utm.tif --points gnss.gpkg --z-field z -o sd.tif

# A LiDAR DTM (resampled onto the DEM grid)
surtgis uncertainty fit-error dem_utm.tif --reference lidar.tif -o sd.tif --report model.json
```

It reports the bias (median DEM − reference), fits the robust dispersion
(NMAD) of the differences in slope classes as `sd = a + b·tan(slope)`,
writes that as the sd raster, fits the variogram of the standardized
differences with a nugget plus a Gaussian structure, and prints the
`monte-carlo` flags to use. Monte Carlo simulates zero-mean error: if the
bias is large, co-register or shift the DEM first.

Copernicus GLO-30 against the USGS 3DEP LiDAR DTM near Boulder,
Colorado (9,739 cells, 2026-12):

```text
Bias (median DEM − reference): +1.841 m
NMAD (bias removed): 1.844 m
sd = 1.198 + 4.675 · tan(slope)  [m]
    slope   0.9°  NMAD 1.307 m … slope  30.5°  NMAD 3.719 m
Standardized error: sill 1.33 = 76 % uncorrelated + 24 % correlated, range 896 m
```

The bias is that of a surface model (trees and roofs) against bare
ground plus the difference of vertical datums. A sill above 1 means the
differences have heavier tails than a Gaussian (vegetation, buildings):
the sd raster follows the robust NMAD, as xDEM does. With these flags,
200 realizations predict a median slope sd of 1.36°; the slope error
measured against the LiDAR has an NMAD of 1.44°, and the error divided
by the predicted sd has an NMAD of 0.99 (89 % within ±1.96, against 95 %
for a Gaussian: the same heavy tails).

### A second explanatory variable

Slope does not explain everything: radar and stereo DEMs err more under
trees and around buildings. `--bin-by` adds any raster as a second
variable, `sd = a + b·tan(slope) + c·x`, fitted on slope × x classes:

```bash
# Canopy and building height from GEM-15 (DSM − DTM)
surtgis gem15 fetch dsm.tif --bbox=… --layer dsm --to 32613
surtgis gem15 fetch dtm.tif --bbox=… --layer dtm --to 32613
surtgis imagery calc --expression "D - T" --band D=dsm.tif --band T=dtm.tif canopy.tif

surtgis uncertainty fit-error cop_utm.tif --reference lidar.tif --bin-by canopy.tif -o sd.tif
```

The output lists, for each class of x, the NMAD of `dh / sd` with and
without x. What matters is that it is even across classes. Values below
1 in every class are normal: each class still mixes calm and rough
cells. The fitted sd is rescaled so that `dh / sd` has NMAD 1 over all
points, which is what the Monte Carlo assumes.

Near Boulder, Copernicus GLO-30 against the 3DEP LiDAR with GEM-15
canopy height as x gives `sd = 0.92 + 3.69·tan(slope) + 0.16·h`. The slope
sd that the Monte Carlo then predicts calibrates evenly across canopy
classes: the measured slope error divided by the predicted sd has an
NMAD of 0.89–1.02 per class, against 0.76–1.24 with slope alone, and
91 % of cells fall within ±1.96 (89 % with slope alone).

## Ensemble

```bash
B=-70.56,-33.53,-70.44,-33.44
surtgis stac fetch-mosaic --catalog pc --collection cop-dem-glo-30 --bbox=$B cop.tif
surtgis stac fetch-mosaic --catalog pc --collection nasadem --asset elevation --bbox=$B nasadem.tif
surtgis stac fetch-mosaic --catalog pc --collection alos-dem --bbox=$B alos.tif
surtgis reproject cop.tif cop_utm.tif --to 32719

surtgis uncertainty ensemble cop_utm.tif nasadem.tif alos.tif -o out/ -d slope
surtgis uncertainty ensemble cop_utm.tif nasadem.tif alos.tif -o out/ -d streams --threshold 500
```

The first DEM sets the grid; the others are resampled onto it
(bilinear, reprojected if their CRS differs).

Over the Macul piedmont (Santiago, 2026-12), the three 1″ DEMs differ by
2.0 m in elevation at the median cell (11 m at the 99th percentile) and
by 1.1° in slope, but HAND differs by 10 m at the median cell and only
1,291 cells are a channel (500-cell threshold) in all three DEMs, against
7,861 in just one. Derivatives that depend on the flow network inherit
much more of the DEM choice than local ones.

## Large DEMs

When the in-memory Monte Carlo would not fit in the memory budget (about
120 bytes per cell, so ~12 GB for 100 million cells) SurtGIS switches to
blocks on its own, or when you pass `--streaming`; `--max-memory` sets
the budget. The DEM is read strip by strip with a one-row halo and the
outputs are written strip by strip, so memory follows the strip size:
a 10,000 × 10,000 DEM ran in 1.6 GB. The result is the same as in memory,
bit for bit, written as Float32.

```bash
surtgis --max-memory 2G uncertainty monte-carlo big_dem.tif -o out/ -d slope --rmse 2 --range 300
```

Blocks work for local derivatives (elevation, slope, aspect,
curvatures). Flow accumulation, streams, TWI and HAND depend on the whole
flow network: they run in memory, so clip a large DEM to the catchments
you need. In block mode, ensemble members and `--rmse-raster` must
already share the first DEM's grid: `surtgis resample in.tif out.tif
--reference first.tif`.

## From Python

```python
import numpy as np, rasterio, surtgis

with rasterio.open("dem_utm.tif") as src:
    dem = src.read(1).astype("float64")
    gt = list(src.transform.to_gdal())
    cell = src.res[0]

# Error model from control points (x, y in the DEM's CRS, z true heights)
fit = surtgis.fit_dem_error(dem, x, y, z, geotransform=gt)
mc = surtgis.uncertainty_monte_carlo(
    dem, cell, "slope", sd_map=fit["sd_map"], errors=fit["correlation"],
    realizations=100, seed=1,
)
slope_sd = mc["sd"]

ens = surtgis.uncertainty_ensemble([cop, fabdem, alos], cell, "hand", threshold=500)
```

`fit_dem_error` returns the bias, the sd model and its `sd_map`, and the
correlation as `[[relative_sd, range], ...]`, ready for
`uncertainty_monte_carlo`. The Monte Carlo from Python gives the same
values as the CLI.

## Which to use

- Use **Monte Carlo** when you know the error of your DEM (from a
  check against GNSS or LiDAR points, or a variogram of the
  differences) and want its consequence on one product.
- Use the **ensemble** when there is no single best global DEM for your
  area and you want to know whether a conclusion survives the choice.

`surtgis terrain uncertainty` remains the quickest option: an analytic
first-order RMSE of slope and aspect for uncorrelated error, with no
simulation.
