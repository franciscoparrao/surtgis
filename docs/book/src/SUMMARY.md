# Summary

[Introduction](introduction.md)
[Installation](installation.md)

# Tutorials

- [First terrain analysis from a Copernicus DEM](tutorials/first-terrain-analysis.md)
- [Sentinel-2 composite and NDVI from STAC](tutorials/s2-composite-ndvi.md)
- [Fluvial-tectonic morphometry from a DEM](tutorials/fluvial-from-dem.md)

# How-to guides

- [Reproject a raster between CRSes](how-to/reproject-utms.md)
- [Mosaic rasters in different CRSes](how-to/mosaic-crs.md)
- [Cache COG tiles for fast re-runs](how-to/cog-cache.md)
- [Tune the RAM budget](how-to/ram-budget.md)
- [Verify where a raster came from](how-to/provenance.md)
- [Estimate the uncertainty of DEM derivatives](how-to/dem-uncertainty.md)
- [Use GEM-15 and mix vertical datums](how-to/gem15.md)
- [Work with foundation-model embeddings](how-to/embeddings.md)
- [Delineate lake catchments](how-to/lake-catchments.md)
- [Debug a stac composite using too much RAM](how-to/debug-stac-ram.md)
- [Extract patches: points vs polygons](how-to/extract-patches.md)
- [Prepare training data for a Geospatial Foundation Model](how-to/gfm-prithvi-prep.md)

# Library

- [Using surtgis-core as a library](library/using-surtgis-core.md)
- [Extension contract](library/extension-contract.md)

# Reference

- [CLI reference](reference/cli/index.md)
  - [`surtgis info`](reference/cli/info.md)
  - [`surtgis provenance`](reference/cli/provenance.md)
  - [`surtgis verify`](reference/cli/verify.md)
  - [`surtgis terrain`](reference/cli/terrain.md)
  - [`surtgis hydrology`](reference/cli/hydrology.md)
  - [`surtgis fluvial`](reference/cli/fluvial.md)
  - [`surtgis imagery`](reference/cli/imagery.md)
  - [`surtgis morphology`](reference/cli/morphology.md)
  - [`surtgis landscape`](reference/cli/landscape.md)
  - [`surtgis extract`](reference/cli/extract.md)
  - [`surtgis extract-patches`](reference/cli/extract-patches.md)
  - [`surtgis relief`](reference/cli/relief.md)
  - [`surtgis clip`](reference/cli/clip.md)
  - [`surtgis reproject`](reference/cli/reproject.md)
  - [`surtgis rasterize`](reference/cli/rasterize.md)
  - [`surtgis resample`](reference/cli/resample.md)
  - [`surtgis mosaic`](reference/cli/mosaic.md)
  - [`surtgis gem15`](reference/cli/gem15.md)
  - [`surtgis vertical-datum`](reference/cli/vertical-datum.md)
  - [`surtgis cog`](reference/cli/cog.md)
  - [`surtgis stac`](reference/cli/stac.md)
  - [`surtgis pipeline`](reference/cli/pipeline.md)
  - [`surtgis vector`](reference/cli/vector.md)
  - [`surtgis interpolation`](reference/cli/interpolation.md)
  - [`surtgis temporal`](reference/cli/temporal.md)
  - [`surtgis classification`](reference/cli/classification.md)
  - [`surtgis texture`](reference/cli/texture.md)
  - [`surtgis uncertainty`](reference/cli/uncertainty.md)
  - [`surtgis embeddings`](reference/cli/embeddings.md)
  - [`surtgis segmentation`](reference/cli/segmentation.md)
  - [`surtgis statistics`](reference/cli/statistics.md)
- [Supported formats](reference/formats.md)
- [Environment variables](reference/env-vars.md)

# Explanation

- [Architecture](explanation/architecture.md)
- [Memory model](explanation/memory-model.md)
- [When to use SurtGIS vs alternatives](explanation/vs-alternatives.md)
- [STAC integration philosophy](explanation/stac-philosophy.md)
- [Tectonic geomorphology with the fluvial module](explanation/fluvial-tectonics.md)
