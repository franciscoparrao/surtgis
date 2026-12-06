# `surtgis rasterize`

_Rasterize a vector file to a raster grid (.geojson, .shp, .gpkg)_

## Synopsis

```text
Rasterize a vector file to a raster grid (.geojson, .shp, .gpkg)

Usage: surtgis rasterize [OPTIONS] --reference <REFERENCE> <INPUT> <OUTPUT>

Arguments:
  <INPUT>   Input vector file (.geojson, .shp, .gpkg)
  <OUTPUT>  Output raster file

Options:
      --reference <REFERENCE>        Reference raster for grid dimensions and transform
  -v, --verbose                      Verbose output
      --attribute <ATTRIBUTE>        Property to use as raster value (default: sequential 1..N)
      --compress                     Compress output GeoTIFFs (deflate)
      --streaming                    Force streaming mode (otherwise chosen automatically when the raster does not fit in the memory budget)
      --max-memory <MAX_MEMORY>      Memory budget (e.g., 4G, 1024MB, 500MiB). Commands that can stream switch to streaming when the raster would not fit in it; it can raise or lower the default, which for terrain commands is 70% of the available RAM
      --output-dtype <OUTPUT_DTYPE>  Sample type of Float64 outputs: `f64` (default) or `f32` (half the size; nodata stays NaN) [default: f64] [possible values: f32, f64]
      --no-provenance                Do not embed a provenance record (command, hashed inputs, output digest) in the written GeoTIFFs, and skip hashing the inputs. Also honoured as SURTGIS_NO_PROVENANCE=1
  -h, --help                         Print help
```
