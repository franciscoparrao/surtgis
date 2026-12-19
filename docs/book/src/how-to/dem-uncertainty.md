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

## Which to use

- Use **Monte Carlo** when you know the error of your DEM (from a
  check against GNSS or LiDAR points, or a variogram of the
  differences) and want its consequence on one product.
- Use the **ensemble** when there is no single best global DEM for your
  area and you want to know whether a conclusion survives the choice.

`surtgis terrain uncertainty` remains the quickest option: an analytic
first-order RMSE of slope and aspect for uncorrelated error, with no
simulation.
