# `surtgis rasterize`

_Rasterize a vector file to a raster grid (.geojson, .shp, .gpkg)_

## Synopsis

```text
Rasterize a vector file to a raster grid (.geojson, .shp, .gpkg)

The vector coordinates must be in the reference raster's CRS: nothing is reprojected. When both CRSs are known and differ, the command fails; reproject the vector first (e.g. `ogr2ogr -t_srs EPSG:32719`). When either CRS is unknown, no check is made and the coordinates are taken as raster coordinates. A .shp takes its CRS from the .prj sidecar and a .gpkg from its spatial reference table.

A GeoJSON without a "crs" member is WGS84 longitude/latitude (RFC 7946), so a GeoJSON in projected coordinates is rejected against a projected raster unless it declares its CRS with the legacy member at the top level: "crs": {"type": "name", "properties": {"name": "EPSG:32719"}} (the form "urn:ogc:def:crs:EPSG::32719" also works).

For a CRS without an EPSG code, such as the MODIS sinusoidal grid, the name can be a PROJ string ("+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R=6371007.181 +units=m +no_defs"), which is checked against the raster, or "EPSG:32767" (GeoTIFF's "user-defined" code), which marks the CRS as unknown and skips the check. A name that cannot be parsed also counts as unknown.

Usage: surtgis rasterize [OPTIONS] --reference <REFERENCE> <INPUT> <OUTPUT>

Arguments:
  <INPUT>
          Input vector file (.geojson, .shp, .gpkg)

  <OUTPUT>
          Output raster file

Options:
      --reference <REFERENCE>
          Reference raster for grid dimensions and transform

  -v, --verbose
          Verbose output

      --attribute <ATTRIBUTE>
          Property to use as raster value (default: sequential 1..N)

      --compress
          Compress output GeoTIFFs (deflate)

      --streaming
          Force streaming mode (otherwise chosen automatically when the raster does not fit in the memory budget)

      --max-memory <MAX_MEMORY>
          Memory budget (e.g., 4G, 1024MB, 500MiB). Commands that can stream switch to streaming when the raster would not fit in it; it can raise or lower the default, which for terrain commands is 70% of the available RAM

      --output-dtype <OUTPUT_DTYPE>
          Sample type of Float64 outputs: `f64` (default) or `f32` (half the size; nodata stays NaN)
          
          [default: f64]
          [possible values: f32, f64]

      --no-provenance
          Do not embed a provenance record (command, hashed inputs, output digest) in the written GeoTIFFs, and skip hashing the inputs. Also honoured as SURTGIS_NO_PROVENANCE=1

  -h, --help
          Print help (see a summary with '-h')
```
