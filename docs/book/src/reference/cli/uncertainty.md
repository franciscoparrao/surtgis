# `surtgis uncertainty`

_Uncertainty of DEM derivatives: Monte Carlo over correlated error fields, or the spread over several DEMs (EXPERIMENTAL)_

## Overview

```text
Uncertainty of DEM derivatives: Monte Carlo over correlated error fields, or the spread over several DEMs (EXPERIMENTAL)

Usage: surtgis uncertainty [OPTIONS] <COMMAND>

Commands:
  monte-carlo  Monte Carlo: add N spatially correlated Gaussian error fields to the DEM, recompute the derivative each time and summarise per cell. Needs a projected DEM with square cells
  fit-error    Fit the DEM error model from control data (GNSS points or a reference DEM such as LiDAR): bias, sd = a + b·tan(slope) written as a raster for --rmse-raster, and the spatial correlation (nugget + Gaussian range) for --error. Prints the monte-carlo flags to use
  ensemble     Ensemble: the derivative on several DEMs of the same area (Copernicus, FABDEM, ALOS…), summarised per cell. Every DEM is resampled (bilinear) onto the grid of the first one
  help         Print this message or the help of the given subcommand(s)

Options:
  -v, --verbose                      Verbose output
      --compress                     Compress output GeoTIFFs (deflate)
      --streaming                    Force streaming mode (otherwise chosen automatically when the raster does not fit in the memory budget)
      --max-memory <MAX_MEMORY>      Memory budget (e.g., 4G, 1024MB, 500MiB). Commands that can stream switch to streaming when the raster would not fit in it; it can raise or lower the default, which for terrain commands is 70% of the available RAM
      --output-dtype <OUTPUT_DTYPE>  Sample type of Float64 outputs: `f64` (default) or `f32` (half the size; nodata stays NaN) [default: f64] [possible values: f32, f64]
      --no-provenance                Do not embed a provenance record (command, hashed inputs, output digest) in the written GeoTIFFs, and skip hashing the inputs. Also honoured as SURTGIS_NO_PROVENANCE=1
  -h, --help                         Print help
```

## `uncertainty monte-carlo` {#monte-carlo}

```text
Monte Carlo: add N spatially correlated Gaussian error fields to the DEM, recompute the derivative each time and summarise per cell. Needs a projected DEM with square cells

Usage: surtgis uncertainty monte-carlo [OPTIONS] --outdir <OUTDIR> <INPUT>

Arguments:
  <INPUT>  Input DEM

Options:
  -o, --outdir <OUTDIR>              Output directory
  -v, --verbose                      Verbose output
      --compress                     Compress output GeoTIFFs (deflate)
  -d, --derivative <DERIVATIVE>      Derivative to evaluate [default: slope]
      --streaming                    Force streaming mode (otherwise chosen automatically when the raster does not fit in the memory budget)
      --threshold <THRESHOLD>        Accumulation threshold in cells for streams and hand [default: 1000]
      --max-memory <MAX_MEMORY>      Memory budget (e.g., 4G, 1024MB, 500MiB). Commands that can stream switch to streaming when the raster would not fit in it; it can raise or lower the default, which for terrain commands is 70% of the available RAM
      --rmse <RMSE>                  DEM error standard deviation (vertical RMSE), metres
      --output-dtype <OUTPUT_DTYPE>  Sample type of Float64 outputs: `f64` (default) or `f32` (half the size; nodata stays NaN) [default: f64] [possible values: f32, f64]
      --range <RANGE>                Practical correlation range of that error, map units (0 = uncorrelated; correlation 0.05 at this distance, Gaussian model) [default: 0]
      --error <ERROR>                Extra error component `sd=<m>,range=<m>` (repeatable), e.g. a short- and a long-range component from a variogram fit
      --no-provenance                Do not embed a provenance record (command, hashed inputs, output digest) in the written GeoTIFFs, and skip hashing the inputs. Also honoured as SURTGIS_NO_PROVENANCE=1
      --rmse-raster <RMSE_RASTER>    Raster of the error standard deviation per cell, metres (heteroscedastic error: larger on steep slopes, under canopy…). With it, --rmse/--error only set the correlation structure (ranges and relative weights) and may be omitted (one component of range --range). Resampled onto the DEM grid if needed
  -n, --realizations <REALIZATIONS>  Number of realizations [default: 100]
      --seed <SEED>                  Random seed (same seed, same result, any thread count) [default: 0]
  -h, --help                         Print help
```

## `uncertainty fit-error` {#fit-error}

```text
Fit the DEM error model from control data (GNSS points or a reference DEM such as LiDAR): bias, sd = a + b·tan(slope) written as a raster for --rmse-raster, and the spatial correlation (nugget + Gaussian range) for --error. Prints the monte-carlo flags to use

Usage: surtgis uncertainty fit-error [OPTIONS] --output <OUTPUT> <INPUT>

Arguments:
  <INPUT>  DEM to evaluate (projected CRS)

Options:
  -o, --output <OUTPUT>              Output sd raster (per-cell error standard deviation, metres)
  -v, --verbose                      Verbose output
      --compress                     Compress output GeoTIFFs (deflate)
      --points <POINTS>              Control points (GeoPackage, GeoJSON, Shapefile…) in the DEM's CRS
      --streaming                    Force streaming mode (otherwise chosen automatically when the raster does not fit in the memory budget)
      --z-field <Z_FIELD>            Attribute of --points holding the reference elevation [default: z]
      --max-memory <MAX_MEMORY>      Memory budget (e.g., 4G, 1024MB, 500MiB). Commands that can stream switch to streaming when the raster would not fit in it; it can raise or lower the default, which for terrain commands is 70% of the available RAM
      --reference <REFERENCE>        Reference DEM (e.g. LiDAR), resampled onto the DEM grid
      --output-dtype <OUTPUT_DTYPE>  Sample type of Float64 outputs: `f64` (default) or `f32` (half the size; nodata stays NaN) [default: f64] [possible values: f32, f64]
      --slope-bins <SLOPE_BINS>      Slope classes for the NMAD-versus-slope fit [default: 10]
      --max-lag <MAX_LAG>            Largest variogram lag, map units (default: a third of the extent of the points)
      --no-provenance                Do not embed a provenance record (command, hashed inputs, output digest) in the written GeoTIFFs, and skip hashing the inputs. Also honoured as SURTGIS_NO_PROVENANCE=1
      --report <REPORT>              Write the fitted model (bins, variogram, fit) as JSON
      --bin-by <BIN_BY>              Second explanatory raster of the error sd (e.g. canopy or building height, GEM-15 dsm_std): sd = a + b·tan(slope) + c·x. Resampled onto the DEM grid if needed
      --by-bins <BY_BINS>            Classes of --bin-by within each slope class [default: 5]
  -h, --help                         Print help
```

## `uncertainty ensemble` {#ensemble}

```text
Ensemble: the derivative on several DEMs of the same area (Copernicus, FABDEM, ALOS…), summarised per cell. Every DEM is resampled (bilinear) onto the grid of the first one

Usage: surtgis uncertainty ensemble [OPTIONS] --outdir <OUTDIR> <INPUTS> <INPUTS>...

Arguments:
  <INPUTS> <INPUTS>...  Input DEMs (at least two); the first sets the grid

Options:
  -o, --outdir <OUTDIR>              Output directory
  -v, --verbose                      Verbose output
      --compress                     Compress output GeoTIFFs (deflate)
  -d, --derivative <DERIVATIVE>      Derivative to evaluate [default: slope]
      --streaming                    Force streaming mode (otherwise chosen automatically when the raster does not fit in the memory budget)
      --threshold <THRESHOLD>        Accumulation threshold in cells for streams and hand [default: 1000]
      --datums <DATUMS>              Vertical datum of each input, comma-separated in input order (ellipsoid, egm96, egm2008, navd88); every DEM is converted to the datum of the first. E.g. Copernicus,NASADEM,GEM-15 = egm2008,egm96,egm96
      --max-memory <MAX_MEMORY>      Memory budget (e.g., 4G, 1024MB, 500MiB). Commands that can stream switch to streaming when the raster would not fit in it; it can raise or lower the default, which for terrain commands is 70% of the available RAM
      --output-dtype <OUTPUT_DTYPE>  Sample type of Float64 outputs: `f64` (default) or `f32` (half the size; nodata stays NaN) [default: f64] [possible values: f32, f64]
      --no-provenance                Do not embed a provenance record (command, hashed inputs, output digest) in the written GeoTIFFs, and skip hashing the inputs. Also honoured as SURTGIS_NO_PROVENANCE=1
  -h, --help                         Print help
```

