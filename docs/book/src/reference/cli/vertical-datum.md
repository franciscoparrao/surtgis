# `surtgis vertical-datum`

_Convert DEM heights between vertical datums (WGS 84 ellipsoid, EGM96, EGM2008, NAVD88 via GEOID18 and NAD83(2011)), with the geoid grids from the PROJ CDN read by range_

## Synopsis

```text
Convert DEM heights between vertical datums (WGS 84 ellipsoid, EGM96, EGM2008, NAVD88 via GEOID18 and NAD83(2011)), with the geoid grids from the PROJ CDN read by range

Usage: surtgis vertical-datum [OPTIONS] --from <FROM> --to <TO> <INPUT> <OUTPUT>

Arguments:
  <INPUT>   Input DEM
  <OUTPUT>  Output DEM

Options:
      --from <FROM>                  Datum of the input heights: ellipsoid, egm96, egm2008, navd88
  -v, --verbose                      Verbose output
      --compress                     Compress output GeoTIFFs (deflate)
      --to <TO>                      Datum of the output heights: ellipsoid, egm96, egm2008, navd88
      --streaming                    Force streaming mode (otherwise chosen automatically when the raster does not fit in the memory budget)
      --max-memory <MAX_MEMORY>      Memory budget (e.g., 4G, 1024MB, 500MiB). Commands that can stream switch to streaming when the raster would not fit in it; it can raise or lower the default, which for terrain commands is 70% of the available RAM
      --output-dtype <OUTPUT_DTYPE>  Sample type of Float64 outputs: `f64` (default) or `f32` (half the size; nodata stays NaN) [default: f64] [possible values: f32, f64]
      --no-provenance                Do not embed a provenance record (command, hashed inputs, output digest) in the written GeoTIFFs, and skip hashing the inputs. Also honoured as SURTGIS_NO_PROVENANCE=1
  -h, --help                         Print help
```
