# `surtgis gem15`

_GEM-15: Google's global 15 m surface and terrain models (CC BY 4.0), read by range from the public bucket and mosaicked across UTM zones_

## Overview

```text
GEM-15: Google's global 15 m surface and terrain models (CC BY 4.0), read by range from the public bucket and mosaicked across UTM zones

Usage: surtgis gem15 [OPTIONS] <COMMAND>

Commands:
  fetch  Fetch a layer over a lon/lat box into one GeoTIFF
  tiles  List the tiles a lon/lat box touches and whether they exist
  help   Print this message or the help of the given subcommand(s)

Options:
  -v, --verbose                      Verbose output
      --compress                     Compress output GeoTIFFs (deflate)
      --streaming                    Force streaming mode (otherwise chosen automatically when the raster does not fit in the memory budget)
      --max-memory <MAX_MEMORY>      Memory budget (e.g., 4G, 1024MB, 500MiB). Commands that can stream switch to streaming when the raster would not fit in it; it can raise or lower the default, which for terrain commands is 70% of the available RAM
      --output-dtype <OUTPUT_DTYPE>  Sample type of Float64 outputs: `f64` (default) or `f32` (half the size; nodata stays NaN) [default: f64] [possible values: f32, f64]
      --no-provenance                Do not embed a provenance record (command, hashed inputs, output digest) in the written GeoTIFFs, and skip hashing the inputs. Also honoured as SURTGIS_NO_PROVENANCE=1
  -h, --help                         Print help
```

## `gem15 fetch` {#fetch}

```text
Fetch a layer over a lon/lat box into one GeoTIFF

Usage: surtgis gem15 fetch [OPTIONS] --bbox <BBOX> <OUTPUT>

Arguments:
  <OUTPUT>  Output GeoTIFF

Options:
      --bbox <BBOX>                  Box in degrees: min_lon,min_lat,max_lon,max_lat
  -v, --verbose                      Verbose output
      --compress                     Compress output GeoTIFFs (deflate)
      --layer <LAYER>                Layer: dtm, dsm, dsm_p5, dsm_p50, dsm_p95, dsm_std [default: dtm]
      --streaming                    Force streaming mode (otherwise chosen automatically when the raster does not fit in the memory budget)
      --to <TO>                      Output CRS (EPSG code); default the UTM zone of the box centre
      --max-memory <MAX_MEMORY>      Memory budget (e.g., 4G, 1024MB, 500MiB). Commands that can stream switch to streaming when the raster would not fit in it; it can raise or lower the default, which for terrain commands is 70% of the available RAM
      --res <RES>                    Output cell size in output-CRS units (default 15 m)
      --output-dtype <OUTPUT_DTYPE>  Sample type of Float64 outputs: `f64` (default) or `f32` (half the size; nodata stays NaN) [default: f64] [possible values: f32, f64]
      --to-datum <TO_DATUM>          Convert heights from EGM96 to this datum (egm2008, ellipsoid)
      --no-provenance                Do not embed a provenance record (command, hashed inputs, output digest) in the written GeoTIFFs, and skip hashing the inputs. Also honoured as SURTGIS_NO_PROVENANCE=1
  -h, --help                         Print help
```

## `gem15 tiles` {#tiles}

```text
List the tiles a lon/lat box touches and whether they exist

Usage: surtgis gem15 tiles [OPTIONS] --bbox <BBOX>

Options:
      --bbox <BBOX>                  Box in degrees: min_lon,min_lat,max_lon,max_lat
  -v, --verbose                      Verbose output
      --compress                     Compress output GeoTIFFs (deflate)
      --layer <LAYER>                Layer whose files to list [default: dtm]
      --streaming                    Force streaming mode (otherwise chosen automatically when the raster does not fit in the memory budget)
      --max-memory <MAX_MEMORY>      Memory budget (e.g., 4G, 1024MB, 500MiB). Commands that can stream switch to streaming when the raster would not fit in it; it can raise or lower the default, which for terrain commands is 70% of the available RAM
      --output-dtype <OUTPUT_DTYPE>  Sample type of Float64 outputs: `f64` (default) or `f32` (half the size; nodata stays NaN) [default: f64] [possible values: f32, f64]
      --no-provenance                Do not embed a provenance record (command, hashed inputs, output digest) in the written GeoTIFFs, and skip hashing the inputs. Also honoured as SURTGIS_NO_PROVENANCE=1
  -h, --help                         Print help
```

