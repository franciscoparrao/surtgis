# `surtgis cog`

_Read and process Cloud Optimized GeoTIFFs (COGs) via HTTP_

## Overview

```text
Read and process Cloud Optimized GeoTIFFs (COGs) via HTTP

Usage: surtgis cog [OPTIONS] <COMMAND>

Commands:
  info        Show metadata of a remote COG
  fetch       Read a bounding box from a remote COG and save to local file
  slope       Calculate slope from a remote COG DEM
  aspect      Calculate aspect from a remote COG DEM
  hillshade   Calculate hillshade from a remote COG DEM
  tpi         Calculate TPI from a remote COG DEM
  fill-sinks  Fill sinks from a remote COG DEM
  help        Print this message or the help of the given subcommand(s)

Options:
  -v, --verbose                      Verbose output
      --compress                     Compress output GeoTIFFs (deflate)
      --streaming                    Force streaming mode (otherwise chosen automatically when the raster does not fit in the memory budget)
      --max-memory <MAX_MEMORY>      Memory budget (e.g., 4G, 1024MB, 500MiB). Commands that can stream switch to streaming when the raster would not fit in it; it can raise or lower the default, which for terrain commands is 70% of the available RAM
      --output-dtype <OUTPUT_DTYPE>  Sample type of Float64 outputs: `f64` (default) or `f32` (half the size; nodata stays NaN) [default: f64] [possible values: f32, f64]
      --no-provenance                Do not embed a provenance record (command, hashed inputs, output digest) in the written GeoTIFFs, and skip hashing the inputs. Also honoured as SURTGIS_NO_PROVENANCE=1
  -h, --help                         Print help
```

## `cog info` {#info}

```text
Show metadata of a remote COG

Usage: surtgis cog info [OPTIONS] <URL>

Arguments:
  <URL>  URL of the COG file

Options:
  -v, --verbose                      Verbose output
      --compress                     Compress output GeoTIFFs (deflate)
      --streaming                    Force streaming mode (otherwise chosen automatically when the raster does not fit in the memory budget)
      --max-memory <MAX_MEMORY>      Memory budget (e.g., 4G, 1024MB, 500MiB). Commands that can stream switch to streaming when the raster would not fit in it; it can raise or lower the default, which for terrain commands is 70% of the available RAM
      --output-dtype <OUTPUT_DTYPE>  Sample type of Float64 outputs: `f64` (default) or `f32` (half the size; nodata stays NaN) [default: f64] [possible values: f32, f64]
      --no-provenance                Do not embed a provenance record (command, hashed inputs, output digest) in the written GeoTIFFs, and skip hashing the inputs. Also honoured as SURTGIS_NO_PROVENANCE=1
  -h, --help                         Print help
```

## `cog fetch` {#fetch}

```text
Read a bounding box from a remote COG and save to local file

Usage: surtgis cog fetch [OPTIONS] --bbox <BBOX> <URL> <OUTPUT>

Arguments:
  <URL>     URL of the COG file
  <OUTPUT>  Output GeoTIFF file

Options:
      --bbox <BBOX>                  Bounding box: min_x,min_y,max_x,max_y
  -v, --verbose                      Verbose output
      --bbox-crs <BBOX_CRS>          CRS of --bbox when it is not the raster's, e.g. 4326 or EPSG:4326 for lon/lat; the box is reprojected (edges densified) to the raster CRS
      --compress                     Compress output GeoTIFFs (deflate)
      --overview <OVERVIEW>          Overview level (0 = full resolution)
      --streaming                    Force streaming mode (otherwise chosen automatically when the raster does not fit in the memory budget)
      --max-memory <MAX_MEMORY>      Memory budget (e.g., 4G, 1024MB, 500MiB). Commands that can stream switch to streaming when the raster would not fit in it; it can raise or lower the default, which for terrain commands is 70% of the available RAM
      --output-dtype <OUTPUT_DTYPE>  Sample type of Float64 outputs: `f64` (default) or `f32` (half the size; nodata stays NaN) [default: f64] [possible values: f32, f64]
      --no-provenance                Do not embed a provenance record (command, hashed inputs, output digest) in the written GeoTIFFs, and skip hashing the inputs. Also honoured as SURTGIS_NO_PROVENANCE=1
  -h, --help                         Print help
```

## `cog slope` {#slope}

```text
Calculate slope from a remote COG DEM

Usage: surtgis cog slope [OPTIONS] --bbox <BBOX> <URL> <OUTPUT>

Arguments:
  <URL>     URL of the COG DEM
  <OUTPUT>  Output file

Options:
      --bbox <BBOX>                  Bounding box: min_x,min_y,max_x,max_y
  -v, --verbose                      Verbose output
      --bbox-crs <BBOX_CRS>          CRS of --bbox when it is not the raster's, e.g. 4326 or EPSG:4326 for lon/lat; the box is reprojected (edges densified) to the raster CRS
      --compress                     Compress output GeoTIFFs (deflate)
      --streaming                    Force streaming mode (otherwise chosen automatically when the raster does not fit in the memory budget)
  -u, --units <UNITS>                Output units: degrees, percent, radians [default: degrees]
      --max-memory <MAX_MEMORY>      Memory budget (e.g., 4G, 1024MB, 500MiB). Commands that can stream switch to streaming when the raster would not fit in it; it can raise or lower the default, which for terrain commands is 70% of the available RAM
  -z, --z-factor <Z_FACTOR>          Vertical exaggeration: z' = z_factor * z (GDAL convention) [default: 1.0]
      --output-dtype <OUTPUT_DTYPE>  Sample type of Float64 outputs: `f64` (default) or `f32` (half the size; nodata stays NaN) [default: f64] [possible values: f32, f64]
      --no-provenance                Do not embed a provenance record (command, hashed inputs, output digest) in the written GeoTIFFs, and skip hashing the inputs. Also honoured as SURTGIS_NO_PROVENANCE=1
  -h, --help                         Print help
```

## `cog aspect` {#aspect}

```text
Calculate aspect from a remote COG DEM

Usage: surtgis cog aspect [OPTIONS] --bbox <BBOX> <URL> <OUTPUT>

Arguments:
  <URL>     URL of the COG DEM
  <OUTPUT>  Output file

Options:
      --bbox <BBOX>                  Bounding box: min_x,min_y,max_x,max_y
  -v, --verbose                      Verbose output
      --bbox-crs <BBOX_CRS>          CRS of --bbox when it is not the raster's, e.g. 4326 or EPSG:4326 for lon/lat; the box is reprojected (edges densified) to the raster CRS
      --compress                     Compress output GeoTIFFs (deflate)
  -f, --format <FORMAT>              Output format: degrees, radians, compass [default: degrees]
      --streaming                    Force streaming mode (otherwise chosen automatically when the raster does not fit in the memory budget)
      --max-memory <MAX_MEMORY>      Memory budget (e.g., 4G, 1024MB, 500MiB). Commands that can stream switch to streaming when the raster would not fit in it; it can raise or lower the default, which for terrain commands is 70% of the available RAM
      --output-dtype <OUTPUT_DTYPE>  Sample type of Float64 outputs: `f64` (default) or `f32` (half the size; nodata stays NaN) [default: f64] [possible values: f32, f64]
      --no-provenance                Do not embed a provenance record (command, hashed inputs, output digest) in the written GeoTIFFs, and skip hashing the inputs. Also honoured as SURTGIS_NO_PROVENANCE=1
  -h, --help                         Print help
```

## `cog hillshade` {#hillshade}

```text
Calculate hillshade from a remote COG DEM

Usage: surtgis cog hillshade [OPTIONS] --bbox <BBOX> <URL> <OUTPUT>

Arguments:
  <URL>     URL of the COG DEM
  <OUTPUT>  Output file

Options:
      --bbox <BBOX>                  Bounding box: min_x,min_y,max_x,max_y
  -v, --verbose                      Verbose output
      --bbox-crs <BBOX_CRS>          CRS of --bbox when it is not the raster's, e.g. 4326 or EPSG:4326 for lon/lat; the box is reprojected (edges densified) to the raster CRS
      --compress                     Compress output GeoTIFFs (deflate)
  -a, --azimuth <AZIMUTH>            Sun azimuth in degrees (0=North, clockwise) [default: 315]
      --streaming                    Force streaming mode (otherwise chosen automatically when the raster does not fit in the memory budget)
  -l, --altitude <ALTITUDE>          Sun altitude in degrees above horizon [default: 45]
      --max-memory <MAX_MEMORY>      Memory budget (e.g., 4G, 1024MB, 500MiB). Commands that can stream switch to streaming when the raster would not fit in it; it can raise or lower the default, which for terrain commands is 70% of the available RAM
      --output-dtype <OUTPUT_DTYPE>  Sample type of Float64 outputs: `f64` (default) or `f32` (half the size; nodata stays NaN) [default: f64] [possible values: f32, f64]
  -z, --z-factor <Z_FACTOR>          Vertical exaggeration: z' = z_factor * z (GDAL convention) [default: 1.0]
      --no-provenance                Do not embed a provenance record (command, hashed inputs, output digest) in the written GeoTIFFs, and skip hashing the inputs. Also honoured as SURTGIS_NO_PROVENANCE=1
  -h, --help                         Print help
```

## `cog tpi` {#tpi}

```text
Calculate TPI from a remote COG DEM

Usage: surtgis cog tpi [OPTIONS] --bbox <BBOX> <URL> <OUTPUT>

Arguments:
  <URL>     URL of the COG DEM
  <OUTPUT>  Output file

Options:
      --bbox <BBOX>                  Bounding box: min_x,min_y,max_x,max_y
  -v, --verbose                      Verbose output
      --bbox-crs <BBOX_CRS>          CRS of --bbox when it is not the raster's, e.g. 4326 or EPSG:4326 for lon/lat; the box is reprojected (edges densified) to the raster CRS
      --compress                     Compress output GeoTIFFs (deflate)
  -r, --radius <RADIUS>              Neighborhood radius in cells [default: 1]
      --streaming                    Force streaming mode (otherwise chosen automatically when the raster does not fit in the memory budget)
      --max-memory <MAX_MEMORY>      Memory budget (e.g., 4G, 1024MB, 500MiB). Commands that can stream switch to streaming when the raster would not fit in it; it can raise or lower the default, which for terrain commands is 70% of the available RAM
      --output-dtype <OUTPUT_DTYPE>  Sample type of Float64 outputs: `f64` (default) or `f32` (half the size; nodata stays NaN) [default: f64] [possible values: f32, f64]
      --no-provenance                Do not embed a provenance record (command, hashed inputs, output digest) in the written GeoTIFFs, and skip hashing the inputs. Also honoured as SURTGIS_NO_PROVENANCE=1
  -h, --help                         Print help
```

## `cog fill-sinks` {#fill-sinks}

```text
Fill sinks from a remote COG DEM

Usage: surtgis cog fill-sinks [OPTIONS] --bbox <BBOX> <URL> <OUTPUT>

Arguments:
  <URL>     URL of the COG DEM
  <OUTPUT>  Output file

Options:
      --bbox <BBOX>                  Bounding box: min_x,min_y,max_x,max_y
  -v, --verbose                      Verbose output
      --bbox-crs <BBOX_CRS>          CRS of --bbox when it is not the raster's, e.g. 4326 or EPSG:4326 for lon/lat; the box is reprojected (edges densified) to the raster CRS
      --compress                     Compress output GeoTIFFs (deflate)
      --min-slope <MIN_SLOPE>        Minimum slope to enforce [default: 0.01]
      --streaming                    Force streaming mode (otherwise chosen automatically when the raster does not fit in the memory budget)
      --max-memory <MAX_MEMORY>      Memory budget (e.g., 4G, 1024MB, 500MiB). Commands that can stream switch to streaming when the raster would not fit in it; it can raise or lower the default, which for terrain commands is 70% of the available RAM
      --output-dtype <OUTPUT_DTYPE>  Sample type of Float64 outputs: `f64` (default) or `f32` (half the size; nodata stays NaN) [default: f64] [possible values: f32, f64]
      --no-provenance                Do not embed a provenance record (command, hashed inputs, output digest) in the written GeoTIFFs, and skip hashing the inputs. Also honoured as SURTGIS_NO_PROVENANCE=1
  -h, --help                         Print help
```

