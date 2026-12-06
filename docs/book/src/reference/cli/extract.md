# `surtgis extract`

_Extract raster values at point locations to CSV_

## Synopsis

```text
Extract raster values at point locations to CSV

Usage: surtgis extract [OPTIONS] --features-dir <FEATURES_DIR> --points <POINTS> --target <TARGET> <OUTPUT>

Arguments:
  <OUTPUT>  Output CSV file

Options:
      --features-dir <FEATURES_DIR>  Directory with features.json and feature rasters (from `pipeline features`)
  -v, --verbose                      Verbose output
      --compress                     Compress output GeoTIFFs (deflate)
      --points <POINTS>              Vector file with labeled points (.geojson, .shp, .gpkg)
      --streaming                    Force streaming mode (otherwise chosen automatically when the raster does not fit in the memory budget)
      --target <TARGET>              Property name containing the target label/value
      --max-memory <MAX_MEMORY>      Memory budget (e.g., 4G, 1024MB, 500MiB). Commands that can stream switch to streaming when the raster would not fit in it; it can raise or lower the default, which for terrain commands is 70% of the available RAM
      --output-dtype <OUTPUT_DTYPE>  Sample type of Float64 outputs: `f64` (default) or `f32` (half the size; nodata stays NaN) [default: f64] [possible values: f32, f64]
      --no-provenance                Do not embed a provenance record (command, hashed inputs, output digest) in the written GeoTIFFs, and skip hashing the inputs. Also honoured as SURTGIS_NO_PROVENANCE=1
  -h, --help                         Print help
```
