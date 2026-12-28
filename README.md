# SurtGIS

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22970701.svg)](https://doi.org/10.5281/zenodo.22970701)

**High-performance geospatial analysis library and CLI in Rust.**

225 algorithms (a subset also runs in the browser through 58 WebAssembly functions), 209 CLI subcommands, streaming I/O for arbitrarily large DEMs, native CRS reprojection, and an end-to-end satellite composite pipeline — all from a single binary with no external dependencies.

**📖 [User guide](https://franciscoparrao.github.io/surtgis/book/)** · **[API reference (docs.rs)](https://docs.rs/surtgis-core)** · **[Release downloads](https://github.com/franciscoparrao/surtgis/releases/latest)** · **[CHANGELOG](CHANGELOG.md)**

> **Quickstart**: [Análisis de terreno de los Andes en 5 minutos](https://territorio-digital.cl/blog/surtgis-quickstart-analisis-terreno)
>
> **🌐 Try it now**: [SurtGIS Web Demo](surtgis-demo/) — No installation, run in your browser!

## Quick start

Install from crates.io (`--features server` adds `surtgis serve`):

```bash
cargo install surtgis
```

Or download a precompiled binary from the
[GitHub Releases](https://github.com/franciscoparrao/surtgis/releases) (Linux,
macOS, Windows), or install the Python package (`pip install surtgis`), or
build from git — name the `surtgis` package explicitly (the repo ships two
binaries, `surtgis` and `surtgis-gui`):

```bash
cargo install --git https://github.com/franciscoparrao/surtgis surtgis
```

> The crates.io release of the CLI has no `ecw` feature: the native ECW
> decoder crate is not published while its licensing review is open. The
> GitHub Release binaries include it, and so does a `--git` build with
> `--features ecw`.

The default feature set reads NetCDF/HDF5, so the system libraries must be
present (the `netcdf-sys` / `hdf5-metno-sys` build scripts need them):

```bash
# Debian / Ubuntu
sudo apt install libhdf5-dev libnetcdf-dev
# macOS (Homebrew)
brew install hdf5 netcdf
```

To skip those (and the C dependencies entirely), build without default
features: `cargo install surtgis --no-default-features --features cloud,projections`.

Some subcommands are opt-in features, **not** included by default —
installing without them yields `error: unrecognized subcommand`:

```bash
# `surtgis flow run` — debris-flow solver (EXPERIMENTAL API)
cargo install surtgis --features flow
# `surtgis relief-3d` — 3D rayshader-style renders (pulls a wgpu stack)
cargo install surtgis --features relief-3d
```

End-to-end: download a cloud-free Sentinel-2 composite over a small
Chilean bbox (5×5 km, one month) and compute NDVI. The example below
takes ~65 seconds on a warm connection against Microsoft Planetary
Computer and produces verifiable output.

```bash
# 1. Fetch red + NIR composite (3 cloud-free scenes, median, written as UTM EPSG:32719)
surtgis stac composite \
    --catalog pc \
    --collection sentinel-2-l2a \
    --asset "red,nir" \
    --bbox=-71.0,-35.1,-70.95,-35.05 \
    --datetime 2024-01-01/2024-01-31 \
    --max-scenes 3 \
    composite.tif

# Writes composite_red.tif + composite_nir.tif

# 2. Compute NDVI from the two bands
surtgis imagery ndvi \
    --red composite_red.tif \
    --nir composite_nir.tif \
    ndvi.tif

# 3. Verify
surtgis info ndvi.tif
# → Dimensions: 467 x 564, CRS: EPSG:32719, Min: 0.03, Max: 0.69, Mean: 0.40
```

Other common one-liners (assume you already have a projected DEM):

```bash
# Terrain factors in a single pass (slope, aspect, hillshade, curvature, TPI, TRI, ...)
surtgis terrain all dem.tif --outdir factors/ --compress

# Clip a raster by a polygon or bbox
surtgis clip factors/slope.tif --polygon watershed.gpkg slope_clipped.tif
surtgis clip factors/slope.tif --bbox 317000,6114000,322000,6119000 slope_bbox.tif

# Extract raster values at point locations (for tabular ML)
surtgis extract --features-dir factors/ --points wells.gpkg \
    --target water_depth samples.csv

# Extract image patches for CNN training (points or polygons)
surtgis extract-patches --features-dir factors/ --polygons land_use.gpkg \
    --label-col class --size 256 patches_dir/
```

See [CHANGELOG.md](CHANGELOG.md) for the full release history.

## Highlights

- **225 algorithms** — terrain, hydrology, imagery, temporal, fluvial, landscape, classification, statistics, morphology, interpolation, texture, pansharpening, segmentation; each one listed in [`docs/algorithms.csv`](docs/algorithms.csv) and counted by `scripts/count_algorithms.py`
- **90 CLI subcommands** — batch modes (`terrain all`, `hydrology all`), expression-based indices, landscape metrics
- **Streaming I/O** — 12 terrain algorithms process DEMs of any size with ~200MB RAM
- **STAC composite** — end-to-end satellite pipeline: search → mosaic → cloud-mask → median composite
- **Vector formats** — GeoJSON, Shapefile (.shp), GeoPackage (.gpkg) for clip and rasterize
- **Cloud native** — COG reader with HTTP range requests, STAC client for Planetary Computer / Earth Search
- **Cross-platform** — compiles to native (Rayon), WebAssembly (browser), Python (PyO3)
- **No external dependencies** — native GeoTIFF I/O with DEFLATE compression, no GDAL required
- **Verifiable outputs** — every file embeds its provenance (command, hashed inputs, output digest); `surtgis verify` checks it, and a CI contract keeps results bit-identical across thread counts and runs
- **Embeddings as rasters** — AlphaEarth/TESSERA-style stacks: similarity maps, PCA false colour and per-band features in the CLI, and `similarity`/`pca` tiles in `surtgis serve`; reads the AlphaEarth COGs as published (ZSTD, band-interleaved, bottom-up)

## Architecture

```
surtgis/
├── surtgis-core           # Raster<T>, GeoTransform, CRS, GeoTIFF I/O, streaming, mosaic, vector
├── surtgis-algorithms     # 216 algorithms in 17 modules
├── surtgis-parallel       # Rayon-based parallel strategies
├── surtgis-cli            # 90 CLI subcommands (14 modular files)
├── surtgis-cloud          # COG reader, STAC client, bbox reprojection
├── surtgis-wasm           # WebAssembly bindings (58 functions)
├── surtgis-python         # Python bindings (PyO3)
├── surtgis-gui            # egui desktop application
└── surtgis-colormap       # Color schemes and raster rendering
```

## Performance

Benchmarks on full GeoTIFF pipelines (read → compute → write), DEMs up to 20K² (400M cells):

| Algorithm | vs GDAL | vs GRASS GIS | vs WhiteboxTools |
|-----------|---------|-------------|-----------------|
| Slope | 1.7–1.8× faster | 4.5–4.9× | — |
| Aspect | 2.0× | 3.5–4.8× | 4.2–7.9× |
| Flow accumulation | — | 7.5–23.1× | 7.5–7.7× |
| Depression filling | — | — | 1.6–2.6× |

## Algorithms (105)

### Terrain Analysis (30)

Slope, aspect, hillshade, curvature (plan/profile/tangential), multiscale curvatures (Florinsky),
TPI, TRI, roughness, landform classification, geomorphons, TWI, SPI, STI, LS factor,
viewshed, sky view factor, openness, convergence index, wind exposure, solar radiation,
MRVBF/MRRTF, relative heights, feature-preserving smoothing, contour lines, cost distance.

### Imagery (22)

NDVI, NDWI, MNDWI, NBR, SAVI, EVI, BSI, NDSI, NDBI, NDMI, MSAVI, EVI2,
band math, reclassify, histogram equalize, normalize, threshold,
raster difference, change vector analysis.

### Hydrology (18)

Fill sinks, flow direction (D8), flow accumulation, watershed, stream network,
stream power index, topographic wetness, Strahler order, flow path length,
isobasins, flood fill simulation.

### Statistics (11)

Focal statistics (mean/min/max/range/stddev/median/majority/diversity/percentile),
zonal statistics, Global Moran's I, Local Getis-Ord Gi*.

### Morphology (7)

Erosion, dilation, opening, closing, gradient, top-hat, black-hat.
Structuring elements: square, cross, disk, custom.

### Interpolation (6)

IDW, nearest neighbor, TIN, natural neighbor, spline, kriging.

### Classification (5)

PCA, K-means, ISODATA, minimum distance, maximum likelihood.

### Landscape Ecology (3)

Shannon diversity, Simpson index, patch density.

### Texture (3)

Haralick GLCM (6 measures: contrast, correlation, energy, homogeneity, dissimilarity, entropy),
Sobel edge detection, Laplacian filter.

## Desktop GUI

The GUI provides a SAGA-style workspace:

- **Algorithm Tree** — browse 105 of the 225 algorithms by category (terrain, hydrology, imagery, morphology, statistics, interpolation, landscape, classification, texture; temporal, fluvial, pansharpening, segmentation and embeddings are CLI, library and Python only)
- **Property Panel** — configure parameters with type-appropriate widgets
- **Map Canvas** — raster visualization with zoom/pan and automatic colormap
- **Layers Panel** — manage loaded datasets
- **Basemap** — OpenStreetMap tile overlay via walkers
- **STAC Browser** — search Planetary Computer / Earth Search catalogs
- **3D View** — wireframe DEM visualization with adjustable azimuth/elevation

```bash
cargo run -p surtgis-gui --release
```

## Usage

### As a library

```rust
use surtgis_core::io::{read_geotiff, write_geotiff, GeoTiffOptions};
use surtgis_algorithms::terrain::{slope, SlopeParams, SlopeUnits};

fn main() -> anyhow::Result<()> {
    let dem = read_geotiff("dem.tif", None)?;

    let result = slope(&dem, SlopeParams {
        units: SlopeUnits::Degrees,
        z_factor: 1.0,
    })?;

    println!("Max slope: {:.1}", result.statistics().max.unwrap());
    write_geotiff(&result, "slope.tif", Some(GeoTiffOptions::default()))?;
    Ok(())
}
```

### As a CLI

```bash
# Raster info
surtgis info dem.tif

# Terrain
surtgis terrain slope dem.tif slope.tif --units degrees
surtgis terrain hillshade dem.tif hillshade.tif --azimuth 315 --altitude 45
surtgis terrain curvature dem.tif curv.tif --curvature-type profile

# Hydrology
surtgis hydrology fill-sinks dem.tif filled.tif
surtgis hydrology flow-direction dem.tif fdir.tif
surtgis hydrology flow-accumulation fdir.tif facc.tif

# Imagery
surtgis imagery ndvi --nir nir.tif --red red.tif ndvi.tif
surtgis imagery band-math -a band1.tif -b band2.tif result.tif --op subtract

# Morphology
surtgis morphology erode input.tif eroded.tif --shape disk --radius 2
```

### WASM (browser)

```javascript
import init, { slope, ndvi } from 'surtgis';
await init();

const result = slope(demData, rows, cols, { units: 'degrees', zFactor: 1.0 });
```

## Building

```bash
# Default (native TIFF I/O)
cargo build --release

# With cloud support (COG + STAC)
cargo build --release --features cloud

# Desktop GUI
cargo run -p surtgis-gui --release

# WASM package
cd crates/wasm && wasm-pack build --target web
```

## Testing

```bash
# Full test suite (637 tests)
cargo test --workspace

# Cross-validation against GDAL/GRASS
cargo test --test cross_validation
```

## Reproducibility

Each release is archived on Zenodo. Cite the software with the concept DOI
[10.5281/zenodo.22970701](https://doi.org/10.5281/zenodo.22970701) (always the
latest release) or a version DOI such as
[10.5281/zenodo.25723180](https://doi.org/10.5281/zenodo.25723180) for v1.18.0
(v1.17.0: [10.5281/zenodo.25549405](https://doi.org/10.5281/zenodo.25549405),
v1.16.0: [10.5281/zenodo.25508443](https://doi.org/10.5281/zenodo.25508443),
v1.15.0: [10.5281/zenodo.25476438](https://doi.org/10.5281/zenodo.25476438),
v1.14.0: [10.5281/zenodo.25473091](https://doi.org/10.5281/zenodo.25473091),
v1.13.0: [10.5281/zenodo.25471430](https://doi.org/10.5281/zenodo.25471430),
v1.12.0: [10.5281/zenodo.25429993](https://doi.org/10.5281/zenodo.25429993),
v1.11.2: [10.5281/zenodo.25316116](https://doi.org/10.5281/zenodo.25316116),
v1.11.1: [10.5281/zenodo.25315151](https://doi.org/10.5281/zenodo.25315151),
v1.11.0: [10.5281/zenodo.25291997](https://doi.org/10.5281/zenodo.25291997),
v1.10.9: [10.5281/zenodo.25260092](https://doi.org/10.5281/zenodo.25260092),
v1.10.8: [10.5281/zenodo.25074360](https://doi.org/10.5281/zenodo.25074360),
v1.10.7: [10.5281/zenodo.24992182](https://doi.org/10.5281/zenodo.24992182),
v1.10.6: [10.5281/zenodo.24918373](https://doi.org/10.5281/zenodo.24918373),
v1.10.5: [10.5281/zenodo.24909500](https://doi.org/10.5281/zenodo.24909500),
v1.10.4: [10.5281/zenodo.24848366](https://doi.org/10.5281/zenodo.24848366),
v1.10.3: [10.5281/zenodo.24840536](https://doi.org/10.5281/zenodo.24840536),
v1.10.2: [10.5281/zenodo.24764488](https://doi.org/10.5281/zenodo.24764488),
v1.10.1: [10.5281/zenodo.24757266](https://doi.org/10.5281/zenodo.24757266),
v1.10.0: [10.5281/zenodo.24603826](https://doi.org/10.5281/zenodo.24603826),
v1.9.1: [10.5281/zenodo.24575090](https://doi.org/10.5281/zenodo.24575090),
v1.9.0: [10.5281/zenodo.24544461](https://doi.org/10.5281/zenodo.24544461),
v1.8.1: [10.5281/zenodo.24025590](https://doi.org/10.5281/zenodo.24025590),
v1.8.0: [10.5281/zenodo.23994320](https://doi.org/10.5281/zenodo.23994320),
v1.7.0: [10.5281/zenodo.23986693](https://doi.org/10.5281/zenodo.23986693),
v1.6.0: [10.5281/zenodo.23645303](https://doi.org/10.5281/zenodo.23645303),
v1.5.2: [10.5281/zenodo.23050794](https://doi.org/10.5281/zenodo.23050794),
v1.5.1: [10.5281/zenodo.23047088](https://doi.org/10.5281/zenodo.23047088),
v1.5.0: [10.5281/zenodo.23042861](https://doi.org/10.5281/zenodo.23042861),
v1.4.0: [10.5281/zenodo.22970702](https://doi.org/10.5281/zenodo.22970702)); the
paper citation is in `CITATION.cff`.

```bash
cargo build --release
cargo test
```

Algorithms are deterministic; the same input and parameters produce identical output
across runs and platforms. Pin the toolchain via `Cargo.lock` for bit-level
reproducibility, and see the CHANGELOG for the version-to-result mapping.

## License

MIT OR Apache-2.0
