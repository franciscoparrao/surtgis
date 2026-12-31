# Changelog

All notable changes to SurtGIS are documented in this file.
Format follows [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/)
and versioning follows [SemVer 2.0.0](https://semver.org/): since 1.0.0,
breaking changes only ship in a major version and are called out under a
`Breaking` heading.

## [Unreleased]

## [1.19.0] - 2026-12-31

### Fixed

- `stac composite --scl-keep` is honoured again: it sets the Sentinel-2
  L2A SCL classes kept as valid (default 4,5,6,11, unchanged). Since the
  collection profiles took over masking it was ignored (1.18.0 printed a
  warning). Needed where the SCL mistakes a bright surface for cloud: on
  Salar de Uyuni (2026-09-24) the default mask emptied 0.95 % of the
  frame, salt flagged as cloud high/medium. Classes are checked (0-11)
  and the classes in use are printed; the `local` date selection uses the
  same mask. Ignored, with a warning, for collections other than
  Sentinel-2 L2A. `--scl-asset` stays ignored.

### Added

- Python: `surtgis.composite` takes `max_cloud`, `resolution` and
  `scl_keep`, as `--max-cloud`, `--resolution` and `--scl-keep` in the
  CLI. `scl_keep` is checked like the CLI's (classes 0-11, at least
  one) but raises `ValueError` for a collection other than
  `sentinel-2-l2a`, where the CLI only warns.
- `imagery true-color --red R --green G --blue B OUT.tif`: natural-colour
  8-bit RGB GeoTIFF (RGBA with `--alpha`) for print or screen. The tone
  curve acts on luminance only (black point at a low percentile, white
  at a high one, a gamma that puts the median at `--midtone`, opened
  shadows and an S-curve weighted by `--contrast`), so the proportions
  between the bands are kept; colour is damped over deep water
  (`--deep-water`), and a channel that would saturate lowers the
  saturation instead of clipping. The black and white points are printed
  and can be fixed with `--black`/`--white` to stretch a series alike.
  Ported from the almanac's print script (`satelite_revela.py`): on its
  30 Sentinel-2 scenes the output differs from that script's curve by at
  most 1 level, in under 1 % of the cells (float32 versus float64
  rounding). In the library: `imagery::true_color`, `TrueColorParams`.

## [1.18.0] - 2026-12-27

### Fixed

- `stac composite` / `stac time-series`: **whole strips came out empty,
  with exit code 0, when the bbox is covered by tiles of two UTM zones.**
  The tiles of each strip were unified to the CRS of the first tile that
  intersected *that strip* instead of the output grid's, and a single
  cross-zone tile was not reprojected at all; the mosaic then sat in the
  neighbouring zone and `resample_to_grid`, which only compares
  coordinates, found nothing. Every tile is now brought onto the grid CRS
  before mosaicking (bilinear for data, nearest neighbour for the cloud
  mask, which the old path interpolated). Vatnajökull (zones 27/28,
  4639 × 3014 cells, same six dates): 30.9 % valid with rows 0–2047 empty
  → 95.0 % valid, no empty strip. This is the "Cross-UTM STAC Composite"
  entry of `docs/KNOWN_ISSUES.md`. A tile that cannot be reprojected
  (non-UTM pair) or mosaicked is now counted and reported as a failed
  tile instead of being dropped.
- The output grid of a multi-zone composite no longer takes the CRS of
  whichever tile STAC lists first: it uses the zone that contains the
  centre of the bbox when a tile is in it, else the zone of most tiles.
- `--datetime`: a date without a time is the whole UTC day in every
  `stac` subcommand. `2026-08-10/2026-08-10` and a lone `2026-08-10` used
  to become the instant `00:00:00Z` and find nothing, and the end date of
  any range lost its last day (`…/2024-06-30` stopped at June 30 00:00).
  Parts that carry a time, and open ends (`..`), are sent as given.
  `stac time-series` windows still do not share a day; its last window
  now includes the end date.

### Changed

- `stac composite` chooses its dates by cloud cover. The rule up to
  1.17.0 ranked dates by number of STAC items — which also rewards
  duplicated items of one tile — and by earliest date on ties; over
  Vatnajökull it took six dates at 40–91 % cloud and never reached
  2026-08-10 (2 %). New `--date-selection`:
  `cloud` (**default**) ranks by `eo:cloud_cover` of the distinct tiles,
  weighted by how many tiles the date has, with no extra requests;
  `local` reads the cloud mask of the best candidate dates at a coarse
  overview and ranks by the share of the bbox the composite's own mask
  leaves valid (one small read per tile and date; at most
  `max(4 × max-scenes, 24)` dates are measured); `tiles` is the old rule.
  Collections without `eo:cloud_cover` fall back to `tiles`, and say so.
  **Outputs of `stac composite` and `stac time-series` change** for the
  same command line; pass `--date-selection tiles` to reproduce 1.17.0.
- Python: `surtgis.composite` takes the same new default (dates by
  `eo:cloud_cover`), so its output can change too. New parameter
  `date_selection="cloud" | "local" | "tiles"`, as in the CLI;
  `date_selection="tiles"` reproduces 1.17.0. The returned `meta` adds
  `date_selection` (the rule applied) and `dates` (the dates composited).
- `--scl-asset` and `--scl-keep` have been ignored since the collection
  profiles took over masking; passing a non-default value now prints a
  warning instead of being silently dropped.
- `-v/--verbose` no longer floods the terminal with the HTTP stack's
  DEBUG output (h2 frames, connection pooling): those crates stay at
  INFO. Bahamas, one band, five dates, 35 m: 1731 lines (1693 of them
  HTTP DEBUG) → 59. `RUST_LOG`, when set, takes precedence (e.g.
  `RUST_LOG=debug` to see the HTTP chatter again).

### Added

- `stac composite --max-cloud PERCENT`: skip dates cloudier than this
  (`eo:cloud_cover`, or the masked share of the bbox with
  `--date-selection local`). Fails, naming the clearest date, when no
  date passes.
- `stac composite --resolution METERS`: output pixel size. A coarser grid
  reads the COG overviews instead of the full-resolution level (35 m from
  the 10 m Sentinel-2 bands reads the 20 m overview). Vatnajökull, one
  band, six dates, 4 cores: 105.6 s at 10 m → 32.7 s at 35 m.
- `stac composite --min-coverage PERCENT`: non-zero exit when less of the
  output is valid (the files are still written).
- Coverage report at the end of `stac composite`: valid percentage in
  total, per band and per strip, scenes contributing per strip, the grid
  CRS and pixel size, and how many tile reads came from overviews. A
  strip with no valid cell prints a warning. The per-strip line (tiles
  read / outside / failed, scenes contributing) is printed for every
  strip; "N / M scenes contributed data" used to be printed for the first
  strip only, without saying so.
- `surtgis-cloud` (`composite`, unstable API): `DateSelection`,
  `DateCandidate`, `select_dates`, `pick_grid_epsg`, `StripStats`,
  `tile_to_grid_crs`, `mosaic_tiles_on_grid_crs`,
  `reproject_raster_utm_with`; `CompositeSpec` gains `date_selection`,
  `max_cloud`, `resolution`; `CompositeReport` gains the chosen dates and
  per-strip statistics; `CompositeProgress::band_contribution` is replaced
  by `strip_stats` and `dates_selected`. `normalise_datetime` is public.
- Offline end-to-end tests of the composite (`composite_offline.rs` in
  `surtgis-cloud`, `stac_composite_offline.rs` in the CLI): a local STAC
  server and synthetic COGs in UTM zones 27 and 28.
- `stac composite -v`: under each strip line, one line per date with the
  tile reads requested / read / outside / failed and the share of the
  strip each band of that date covers after the cloud mask (before
  compositing, so dates overlap). In the library, `StripStats::per_scene`
  (`SceneStripStats`).


## [1.17.0] - 2026-12-22

### Added

- `surtgis vertical-datum`, `uncertainty ensemble --datums` and the
  library accept `navd88` (USGS 3DEP and other conterminous-US data).
  NAVD88 is realised by GEOID18, which is relative to the NAD83(2011)
  ellipsoid, so the conversion adds the ellipsoidal-height shift of the
  NGS Helmert transformation ITRF2014 → NAD83(2011) (the EPSG parameters
  PROJ uses, epoch 2010.0): about −0.3 to −1.5 m across the US. The shift
  equals `cs2cs EPSG:6319 EPSG:7912` within 1 mm at four US sites; at
  Boulder, NAVD88 → EGM2008 is −0.685 m (GEOID18 −15.585, frame shift
  −0.865, EGM2008 −15.764). Outside GEOID18's coverage the result is NaN.
- LERC-compressed GeoTIFFs (compression 34887; GDAL `COMPRESS=LERC`,
  `LERC_DEFLATE`, `LERC_ZSTD`) in the COG reader, decoded in pure Rust by
  `lerc-reader` (MIT/Apache-2.0; allocations capped at 512 MiB). This
  opens the USGS 3DEP LiDAR DTMs on Planetary Computer (LERC v4 wrapped
  in ZSTD) to `stac fetch-mosaic`, `cog fetch`, `serve` and every remote
  read. The wrapper is recognised from the tile's own signature; cells
  outside the LERC mask become NaN (floats) or 0 (integers), as in
  libtiff. A 2001 × 2000 window of a 3DEP DTM equals GDAL's read bit for
  bit (4,000,634 cells, same NaN cells). New cargo feature `lerc` of
  `surtgis-cloud`, on by default.
- Local LERC GeoTIFFs: commands that read a DEM (`read_dem`) fall back to
  the COG reader when the native reader does not know the compression.
  The block (streaming) path and multi-band readers do not have this
  fallback yet.

## [1.16.0] - 2026-12-21

### Added

- `surtgis uncertainty monte-carlo` and `ensemble` process large DEMs by
  blocks (EXPERIMENTAL): when the in-memory working set (≈120 bytes per
  cell for Monte Carlo) exceeds the memory budget, or with `--streaming`,
  the DEM is read strip by strip with a halo and every output is written
  strip by strip. Results equal the in-memory path bit for bit (with
  `--output-dtype f32`; block outputs are Float32). A 10,000 × 10,000 DEM
  ran in 1.6 GB of RAM instead of ~12 GB. Flow-based derivatives (flow
  accumulation, streams, TWI, HAND) need the whole network and stay in
  memory. In block mode the ensemble members and `--rmse-raster` must
  already be on the first DEM's grid (`surtgis resample --reference`).
  Library: `monte_carlo_block`, `dem_ensemble_block`,
  `error_field_window`, `Derivative::halo`.
- Python (EXPERIMENTAL): `surtgis.uncertainty_monte_carlo`,
  `surtgis.uncertainty_ensemble` and `surtgis.fit_dem_error` (with a
  GDAL-order `geotransform` and optional `bin_by`), returning dicts of
  NumPy arrays and numbers. Monte Carlo from Python equals the CLI bit for
  bit.

### Changed

- The Monte Carlo error field is now a function of global cell
  coordinates (needed for exact block processing): the same `--seed`
  gives different realizations than in 1.12–1.15. Statistics are
  unchanged in distribution.

## [1.15.0] - 2026-12-21

### Added

- `surtgis uncertainty fit-error --bin-by <raster>` (EXPERIMENTAL): a
  second explanatory variable of the DEM error, such as canopy or
  building height (GEM-15 `dsm − dtm`) or roughness (`dsm_std`). The sd
  becomes `a + b·tan(slope) + c·x`, fitted by count-weighted least
  squares on slope × x classes (`--by-bins`, default 5) with `b, c ≥ 0`.
  It prints the calibration by class of x for both models (with and
  without x). Copernicus GLO-30 against the USGS 3DEP LiDAR near Boulder,
  with GEM-15 canopy height: sd = 0.92 + 3.69·tan(slope) + 0.16·h; the
  Monte Carlo slope sd then calibrates evenly across canopy classes
  (standardized NMAD 0.89–1.02, against 0.76–1.24 with slope alone; 91 %
  within ±1.96 against 89 %). Library: `ErrorFitParams::bin_by`.

### Changed

- `fit-error` rescales the fitted sd so that `dh / sd` has NMAD 1 over
  all control points (factor reported; 1.003 for the slope-only Boulder
  fit). Class NMADs understate the dispersion of the mixture they come
  from, so without it a finer model would understate the total error
  that Monte Carlo simulates (×1.31 with the canopy covariate).

## [1.14.0] - 2026-12-21

### Added

- `surtgis gem15 fetch` / `tiles`: GEM-15, Google's global 15 m DSM,
  sub-cell percentiles and roughness, and DTM (Batchu et al. 2026,
  EarthArXiv 16034, CC BY 4.0), read by range from the public bucket.
  Tiles are addressed by name from a lon/lat box (the dataset has a
  static STAC catalog, no search API), read window by window and
  mosaicked on one grid, across UTM zones; same-zone cells are copied
  unchanged (0 m difference with a direct read of the COG over 474,519
  cells at Macul). Missing tiles (outside the coverage) are reported.
  Library: `surtgis_cloud::gem15`.
- `surtgis vertical-datum --from/--to` (ellipsoid, egm96, egm2008):
  vertical datum conversion with the NGA geoid grids PROJ publishes as
  COGs on its CDN, read by range. Agrees with GDAL's bilinear sampling of
  the same grids to the millimetre. Also `gem15 fetch --to-datum` and
  `uncertainty ensemble --datums` (one datum per input; every DEM is
  converted to the first's). Library: `surtgis_cloud::geoid`.
- `--bbox-crs <EPSG>` on every `surtgis cog` subcommand: give the box in
  another CRS (e.g. 4326 for lon/lat); it is reprojected to the COG's CRS
  with densified edges.

## [1.13.0] - 2026-12-21

### Added

- `surtgis uncertainty monte-carlo --rmse-raster <sd.tif>`
  (EXPERIMENTAL): heteroscedastic DEM error. The raster gives the error
  standard deviation per cell (e.g. growing with slope or under
  canopy) and the error is `sd(x) · z(x)`, with `z` the correlated field
  of `--range`/`--error` rescaled to unit variance, as in xDEM. Library:
  `MonteCarloParams::sd_map`.
- `surtgis uncertainty fit-error` (EXPERIMENTAL): the DEM error model
  from control data, GNSS points (`--points`, `--z-field`) or a reference
  DEM such as LiDAR (`--reference`). It reports the bias (median DEM −
  reference), fits the NMAD of the differences in equal-count slope
  classes as `sd = a + b·tan(slope)` (written as the sd raster for
  `--rmse-raster`), and fits the variogram of the standardized
  differences with a nugget plus a Gaussian structure, the covariance of
  the Monte Carlo generator; it prints the ready-to-use `--error` flags
  and can write a JSON report. Library: `dem_uncertainty::fit_error_model`.
  Copernicus GLO-30 against the USGS 3DEP LiDAR DTM near Boulder
  (Colorado): bias +1.8 m, sd = 1.20 + 4.68·tan(slope), 76 % uncorrelated
  + 24 % correlated over 900 m; the Monte Carlo slope sd it predicts
  (median 1.36°) matches the slope error measured against the LiDAR
  (NMAD 1.44°; standardized NMAD 0.99).

## [1.12.0] - 2026-12-19

### Added

- `surtgis uncertainty monte-carlo` (EXPERIMENTAL): uncertainty of a DEM
  derivative by simulation. Each of N realizations adds a spatially
  correlated Gaussian error field to the DEM (`--rmse`/`--range`, or
  several `--error sd=<m>,range=<m>` components, e.g. short- and
  long-range from a variogram fit) and recomputes the derivative; per
  cell the result is mean, standard deviation, min, max and count, and
  for `streams` the probability that the cell is a channel. Derivatives:
  elevation, slope, aspect (circular statistics), general/profile/plan
  curvature, flow accumulation (log10), streams, TWI, HAND. Realizations
  are folded into per-cell accumulators (Welford), so memory does not grow
  with N, and a seed gives bit-identical results for any thread count.
  The correlated field is white noise convolved with a Gaussian kernel
  (Gaussian covariance, `range` is the practical range as in gstat).
- `surtgis uncertainty ensemble` (EXPERIMENTAL): the same summary over
  several DEMs of one area (Copernicus, FABDEM, ALOS, NASADEM…), each
  resampled bilinearly onto the grid of the first, reprojecting if needed.
- Library: `surtgis_algorithms::dem_uncertainty` (feature `unstable`):
  `monte_carlo`, `dem_ensemble`, `error_field`, `derive`, `Accumulator`.

### Fixed

- `surtgis terrain uncertainty` was described as "Monte Carlo" and took
  `--n-simulations`, but it is the analytic first-order propagation of
  Florinsky (2025) and never simulated. The help now says so and the flag
  is hidden (still accepted, still ignored).

## [1.11.2] - 2026-12-17

### Changed

- `surtgis serve`: with a token (`SURTGIS_SERVE_TOKEN`) and no
  `--cors-origin`, CORS is open to any origin again, as up to 1.11.0, so
  web viewers on other origins keep working without extra flags. A page
  on another origin can send requests but cannot present the token, so
  it still reads nothing. Without a token the 1.11.1 default stays:
  same-origin only unless `--cors-origin` names the viewers.
- `surtgis_server::access::cors_layer_for(origins, has_token)` builds
  that layer; `cors_layer` is unchanged.

## [1.11.1] - 2026-12-17

Fixes the 14 medium-severity findings of the December 2026 security audit
(`docs/auditoria_2026-12/seguridad_hallazgos.md`) and 8 low ones on the
same lines. Results of the algorithms do not change.

### Changed

- **`surtgis serve` (experimental): CORS is off by default.** Until 1.11.0
  every route answered with permissive CORS, so any web page the operator
  visited could read tiles, statistics and job listings from a server on
  `127.0.0.1` and submit jobs. Name the origins of the viewers that load
  tiles from another origin with `--cors-origin <origin>` (repeatable);
  `--cors-origin '*'` restores the old behaviour. Same-origin pages (the
  demo at `/`) and non-browser clients are unaffected.
- `surtgis serve`: optional bearer token from the `SURTGIS_SERVE_TOKEN`
  environment variable (never from argv, which `ps` and provenance would
  expose). With it, every route except `/healthz` and `/` needs
  `Authorization: Bearer <token>` or `?token=<token>`. Binding to a
  non-loopback address without a token prints a warning.
- `surtgis serve`: a server bound to loopback refuses requests whose
  `Host` is not `localhost`, `127.0.0.1` or `[::1]` (421), against DNS
  rebinding.

### Security

- `surtgis serve`: the `--allow` allowlist compares parsed URLs (scheme,
  host, port and path on segment boundaries) instead of a string prefix.
  `--allow https://data.example.cl` no longer admits
  `https://data.example.cl.evil.net/` or `https://data.example.cl@evil.net/`;
  URLs with credentials are refused and `--allow` entries are validated at
  startup. Redirects are re-checked against the allowlist on every hop.
- Remote reads (COG, STAC): redirects refuse `https` → `http` downgrades
  and IP-literal internal targets (loopback, private, link-local such as
  cloud metadata at 169.254.169.254, CGNAT). S3's regional 307 still
  works.
- COG reader: a crafted TIFF header can no longer hang or abort the
  process. The IFD chain is checked for cycles and capped at 1024 IFDs;
  each tiled IFD needs tile sides in 1..=65536, as many byte counts as
  offsets and a decoded tile of at most 1 GiB; IFD sizes and offsets use
  checked arithmetic; tag values are decoded only from the bytes
  received, and external tag values above 64 MiB are refused.
- Range responses are refused past the requested length while
  streaming; STAC API responses are capped at 64 MiB.
- `surtgis serve`: formulas over 2048 characters are refused, and the
  formula parser (also `index_builder`) refuses nesting deeper than 64
  levels or more than 4096 tokens instead of overflowing the stack. CPU
  work holds its concurrency permit until it actually finishes, so
  timed-out tiles cannot pile up; `/statistics` and the PCA fit share it.
  One request reads at most 2^26 values, so a low-zoom tile over a large
  file without overviews is refused instead of read in full. The metrics
  label is a catalogue name or `other`, escaped; a missing local source
  and one outside `--root` answer alike.
- Provenance: command-line arguments are redacted like input sources
  (query strings and `user:password@` removed, also inside
  `--flag=URL`), so a signed URL typed on the command line no longer
  ends up in the output GeoTIFF. `surtgis provenance` and `verify`
  redact records written by older versions before printing them.
- `fill_sinks` on a raster with fewer than 3 rows or columns returns the
  DEM instead of reading out of bounds; `slope_geographic` and `breach`
  use saturating loop bounds; `TiledProcessor::process` panics on an
  output of a different shape instead of writing out of bounds.

### Added

- `surtgis_cloud::http::HttpClient::with_redirect_guard` and
  `CogReader::open_with_client`, to read through a client whose
  redirects must satisfy a caller check.

## [1.11.0] - 2026-12-16

Fixes the 18 high-severity findings of the December 2026 fidelity audit
(code checked against its documentation and cited references). **Output
values change** for isobasins, breach, TFGA accumulation, sediment
connectivity, MAD/IR-MAD, curvature, MRVBF/MRRTF, openness (now 0–180°),
PDERL viewshed, Pennock, valley depth, VRM, streaming Theil-Sen,
wind exposure, pipeline indices and nested depressions. Minor version
because results change; the public API does not.

### Fixed

- `hydrology::nested_depressions` (also the GUI "Nested Depressions" tool)
  reported spill elevations that were not spill points. Every new cell that
  joined a basin counted as a "merge of two basins", so a depression was
  frozen at the elevation where it first reached `min_area` cells, one
  contour step above its bottom, instead of at its pour point. The DEM edge
  and nodata were not outlets either, so open hillslopes that drain off the
  grid were reported as depressions, with a parent covering most of the
  DEM. A cell now counts as a spill point only when it touches two or more
  basins that existed before it, or a basin and an outlet (the DEM edge or a
  cell next to nodata, as in Priority-Flood). Basins below `min_depth` or
  `min_area` at their spill point are absorbed as noise instead of cutting
  the larger depression. `labels` now holds the innermost depression of each
  cell (a compound depression for cells above its children), `depth` is the
  water depth when the reported depressions are filled (NaN on nodata
  cells), and compound depressions get their `volume`. Sentinel nodata
  values (not only NaN) are now honoured. **Values change**: depressions,
  spill elevations, depths, areas, volumes and both rasters. Evidence: on a
  7×7 DEM at 10 with a pit of 1 inside a cross of 5s, the old code gave
  spill 5, depth 4, area 3; it now gives spill 10, depth 9, area 5. On a
  21×21 cone (rim at 10) it gave depth 1 on 1 cell; the depth raster now
  equals the Priority-Flood fill depth on every cell. Ridges, tilted planes
  and tents that drain to the edge now give no depressions (before: 1-3).
  With `min_depth = 0` and `min_area = 1`, the depth raster equals
  `priority_flood_flat(dem) - dem` on 40 random DEMs (unit test). The module
  docs now cite Wu et al. (2019) correctly (JAWRA 55(2):354-368, not Water
  Resources Research 55(3)).

- CLI `pipeline temporal --index ndbi` passed NIR and SWIR1 to `ndbi` in
  the wrong order and returned (NIR − SWIR1)/(NIR + SWIR1), which is NDMI,
  the negated NDBI. Built-up land, positive in NDBI (Zha et al. 2003), came
  out negative and every trend or phenology result on it had its sign
  flipped. It now computes (SWIR1 − NIR)/(SWIR1 + NIR), as the library
  function, the susceptibility pipeline and its manifest already did.
  **Values change** (sign) for every `pipeline temporal --index ndbi` run.
  Evidence: with SWIR1 = 0.25 and NIR = 0.20, the temporal pipeline gave
  −0.111 before the fix and now gives +0.111, equal to −NDMI.

- `pipeline temporal` and the imagery step of `pipeline susceptibility`
  computed SAVI, EVI, EVI2 and MSAVI on the raw digital numbers served by
  STAC (Sentinel-2 L2A × 10 000), while their constants (L = 0.5, L = 1,
  `+ 1`) are defined on surface reflectance in 0–1 (Huete 1988; Huete et al.
  2002; Jiang et al. 2008; Qi et al. 1994). On DN the constants vanish and,
  for example, SAVI ≈ 1.5 × NDVI. Both pipelines now convert each scene to
  reflectance before the median composite: Sentinel-2 L2A as
  (DN + BOA_ADD_OFFSET)/10 000, with the processing-baseline offset rule of
  `stac composite`; other collections with the asset's STAC `raster:bands`
  scale/offset (Landsat C2 L2: 2.75e-5, −0.2). Scenes with no known
  conversion are dropped when others have one, and when none has, the band
  is used as served with a warning; `pipeline temporal` also warns when a
  scale-dependent index gets bands above 2. **Values change**: SAVI, EVI,
  EVI2 and MSAVI from both pipelines; for Sentinel-2 L2A scenes of
  baseline ≥ 04.00 (2022 on) on Planetary Computer, and for Landsat C2 L2,
  the normalised differences (NDVI, NDWI, NBR, …) change too, because the
  offset is now removed. The library functions were correct for
  reflectance input; their docs (Rust and Python) now state that unit
  requirement. Evidence: NIR = 0.30, Red = 0.05, Blue = 0.03 in DN × 10⁴
  gave SAVI 1.071, EVI 1.666, EVI2 1.488 and MSAVI 0.833; after conversion
  they give 0.441, 0.455, 0.440 and 0.426, the reflectance values; unit
  tests cover the baseline ≥ 04.00, pre-04.00, Earth Search
  (offset already applied), Landsat `raster:bands` and no-metadata cases.

- CLI `terrain wind-exposure --direction` converted the bearing to radians
  before passing it to `wind_exposure`, which compares it with azimuths in
  degrees. Every direction therefore collapsed to the N/NE sector (the
  default `--direction 270` used azimuths 0° and 45° instead of 225°, 270°
  and 315°), and the Topex shelter was computed for the wrong side. The
  bearing is now passed in degrees, as `--help` documents. **Values change**
  for every `terrain wind-exposure` run; the library function, Python
  `wind_exposure_compute`, the GUI and `pipeline` (all directions) were not
  affected. Evidence: on a flat DEM with a 50 m wall to the west, the centre
  cell gave Topex 0 for `--direction 270` before the fix and is now
  positive (sheltered), while `--direction 90` gives 0; 0 and 360 give the
  same value.

- CLI `temporal trend --method theil-sen` (alias `streaming`) with
  `--times` wrote a slope one million times too small. The handler scaled
  the times by 10⁶ to store them as integer cube ticks and never scaled the
  slope back, so `slope.tif` was in value units per 10⁻⁶ time units instead
  of per unit of `--times`, unlike `--method sens`, which the help describes
  as the same Theil-Sen slope. The slope is now rescaled and matches `sens`.
  **Values change** (×10⁶) whenever `--times` is given; runs without
  `--times` (times 0, 1, 2, …) are unchanged. Times closer together than
  10⁻⁶ units, non-finite or out-of-range times, and a `--times` count that
  differs from the number of inputs now fail with a clear message.
  Evidence: on a five-date stack with fractional-year times (2018.5 …
  2023.1) and a known rate of 0.5 units/year, `theil-sen` gave 5·10⁻⁷ before
  the fix and now gives 0.5, equal to `sens` within 1e-9 on every pixel; the
  same holds for Unix-second times.

- `terrain::vrm` (CLI `terrain vrm`, `terrain all` and `pipeline`
  `vrm.tif`, Python `vrm_compute`, GUI) built its surface normals from
  Horn's gradient sums without dividing them by `8 · cell_size`, so the
  slope behind every normal was `atan(8 · cell_size · |∇z|)` instead of
  `atan(|∇z|)`. Almost every non-flat cell was pushed towards 90°, the
  normals lay nearly horizontal, VRM mostly measured aspect scatter, and the
  cell size (and the Python `cell_size` argument) had no effect. The
  normals now use the true slope, as in the standard GIS slope/aspect grids
  of Sappington et al. (2007), with per-row metric cell sizes on geographic
  (EPSG:4326) rasters in both the batch and the streaming path. **Values
  change** on every non-planar surface, mostly downwards; flat and uniformly
  tilted terrain still give 0. Evidence: on a V-shaped valley with 45° sides
  and 10 m cells, the 3×3 VRM on the axis is now 0.1953, the analytic
  `2(1 − cos θ)/3`, where the old code gave 0.6583; scaling the cell size
  and the elevations by the same factor now leaves VRM unchanged, and
  streaming matches batch on a geographic DEM.

- `terrain::valley_depth` (CLI `terrain valley-depth`, `pipeline --extras`
  `valley_depth.tif`, Python `valley_depth_compute`) did not compute valley
  depth. It filled the depressions of the inverted DEM and subtracted, which
  measures the height of closed hills above their spill saddle: the output
  was 0 in every valley that drains to the grid edge and positive only on
  summits, the opposite of the documented "0 at ridges, increasing toward
  valley bottoms". It now follows SAGA's "Valley Depth" (Conrad et al.,
  2015): ridges are the channel network (Strahler order >= 4, or the highest
  order on small grids) of the inverted DEM, a ridge level is interpolated
  between them by Laplace interpolation solved coarse-to-fine and kept at or
  above the surface, and valley depth = ridge level - elevation. **Values
  change** everywhere; `terrain relative-slope-position` fed with this raster
  changes too. Evidence: on two parallel ridges 100 m above the valley floor
  the old code gave 0 on the floor (new: 100 ± 5, 0 on the ridges, rising
  monotonically between them); a 60 m hill standing in the valley no longer
  gets the largest depth of the grid.

- `terrain::pennock` (CLI `terrain pennock`) compared its curvature
  thresholds with profile and plan curvature in 1/m (rad/m), but the default
  0.1 is the Pennock et al. (1987) threshold in **degrees per metre**
  (0.1 °/m = 0.001745 1/m), the unit WhiteboxTools `PennockLandformClass`
  also uses. The default threshold was therefore about 57 times too wide:
  real terrain almost never reaches |profile curvature| > 0.1 1/m, so the
  shoulder (2, 3) and footslope (6, 7) classes were empty and every sloping
  cell became a backslope (4, 5). Curvatures are now converted to °/m before
  the comparison, and `PennockParams`, the module docs and
  `--curv-threshold --help` state the unit. **Values change**: shoulders and
  footslopes now appear with the defaults. A threshold passed explicitly in
  1/m must be multiplied by 180/π (57.2958) to keep its old meaning; for
  example, `--curv-threshold 5.7296` reproduces the old default. Evidence:
  on `tests/fixtures/andes_chile_30m_utm.tif` the old behaviour gave level
  2.74 %, shoulder 0.00 %, backslope 97.26 %, footslope 0.00 %; the default
  now gives level 2.74 %, shoulder 15.96 %, backslope 62.07 %, footslope
  19.23 %, which is the split an independent re-implementation found with
  0.1 °/m. New unit tests in `terrain/pennock.rs` place a 0.27 °/m convex
  cylinder in a shoulder class (it was a backslope) and a 0.054 °/m one in
  a backslope class, or in a shoulder class with a 0.03 °/m threshold.

- `terrain::viewshed_pderl` (CLI `terrain viewshed-pderl`) documented
  `max_radius = 0` as "unlimited", but replaced it with `max(rows, cols)`
  cells and analysed only cells within that Euclidean distance. With the
  observer near an edge or a corner, the farthest cells lie beyond that
  distance; they were never evaluated and came back as 0 (not visible), with
  no NoData marker. The CLI always passes `max_radius = 0`, so every CLI run
  with an off-centre observer was affected. `max_radius = 0` now analyses the
  whole grid; a positive radius still clips by Euclidean distance as before.
  **Values change** for cells farther than `max(rows, cols)` cells from the
  observer (previously always 0). Observers whose farthest cell is within
  that distance, such as a centred observer on a square DEM, are unchanged.
  The module citation is also corrected to Wu, C. et al. (2021), *Earth
  Science Informatics* 14:619-632. Evidence: new unit tests in
  `terrain/pderl_viewshed.rs` — on a flat 30x30 DEM with the observer at
  (0, 0), 166 cells were reported hidden (cell (29, 29) among them) and now
  none are; a 40x30 DEM with the observer at (0, 15) had cell (38, 0) hidden
  and now has every cell visible.

- `terrain::positive_openness` / `terrain::negative_openness` (CLI
  `terrain openness-positive` / `openness-negative`, Python
  `openness_positive` / `openness_negative`, WASM, GUI, `pipeline` features
  `openness_positive.tif` / `openness_negative.tif`) clamped the elevation
  angle of every direction at 0°, so each direction contributed at most 90°
  and both outputs stayed in [0, 90] although the documentation states
  0–180° (Yokoyama et al. 2002 use signed angles: `φ = 90° − β`,
  `ψ = 90° + δ`). Peaks and ridges therefore had the same positive openness
  as flat ground (90°), pits and valleys the same negative openness as flat
  ground, and inclined planes were biased low (78.8° instead of 90° on the
  plane `z = 0.5x + 0.2y`). The angle is now signed, as in the paper. Diagonal
  rays also divided the height difference of the rounded cell by the
  unrounded distance (1 instead of √2 at the first step), which inflated
  their angles; the distance is now measured to the cell actually sampled.
  Directions with no valid sample (DEM edge, NoData neighbour) are left out
  of the mean instead of counting as 90°, and a cell with no valid direction
  is NaN. **Values change**: convex cells now have positive openness above
  90° and concave cells negative openness above 90°; every cell on sloping
  terrain changes. Evidence: new unit tests in `terrain/openness.rs` — a cone
  with 30° flanks gives positive openness 120° at the peak (was 90°) and
  negative openness 120° at a pit (was 90°); an inclined plane gives 90°
  exactly in both outputs (was 78.80°).

- `terrain::mrvbf` (CLI `terrain mrvbf`, Python `mrvbf_compute`, WASM
  `mrvbf`, `pipeline` feature `mrvbf.tif`) cited Gallant & Dowling (2003)
  but computed a different index. Lowness was the linear `1 - PCTL` instead
  of the sigmoid `1/(1+(PCTL/0.4)^3)`; flatness and lowness were combined
  with `min` instead of the product; flatness was not carried across scales
  (no combined flatness `CF_L = CF_(L-1)·F_L`), so terrain rough at the input
  resolution could be flagged as a broad valley at coarse steps; and steps
  were merged with a hard `> 0.5` cut and `max(L - 0.5 + v)` instead of the
  soft weight `W_L = 1 - 1/(1+(VF_L/0.4)^p_L)` with
  `MRVBF_L = W_L·(L - 1 + VF_L) + (1 - W_L)·MRVBF_(L-1)`. Step L therefore
  wrote values in (L, L + 0.5], half a class above the paper's scale, so the
  published thresholds (MRVBF < 0.5 = not valley bottom, integer class
  boundaries) did not apply. The index now follows the paper: percentile
  radius 3 then 6 cells, DEM coarsened by 3 per step from step 3 on and
  interpolated back bilinearly, circular neighbourhood, and MRRTF built the
  same way from `1/(1+((1-PCTL)/0.35)^3)` (SAGA's ridge threshold). Nodata
  cells are now NaN in both outputs instead of 0. **Values change** for
  every DEM: the output never exceeds `steps` (it reached `steps + 0.5`
  before). Evidence: new tests in `terrain::mrvbf`; a flat plane gives
  MRVBF_1 = 1 (was 1.5) and MRVBF_2 = 1.9978 as the paper's formula gives
  (was 2.5); period-3 stripes 30 m high at 10 m cells, rough at the input
  resolution but flat once aggregated, now stay below 0.5 (they were 3.5).
  Remaining differences from the paper are documented in the module: a 3x3
  block mean instead of Gaussian smoothing before subsampling, and early stop
  when the coarse grid would be smaller than 3x3.

- `terrain::curvature` and `CurvatureStreaming` (CLI `terrain curvature`)
  used a single cell size, the pixel width in CRS units, for both axes. On
  a DEM in a geographic CRS (EPSG:4326, e.g. Copernicus GLO-30) that size is
  in degrees, so first derivatives came out ~1e5 times too large and second
  derivatives ~1e10 times too large, with no warning, although the
  `z_factor` documentation said geographic rasters got automatic metric cell
  sizes. No `z_factor` can compensate, because p, q scale with 1/cell and
  r, s, t with 1/cell². Curvature now uses the same per-row metric `(dx, dy)`
  as slope/aspect/hillshade on geographic CRSs, in both the batch and the
  streaming path, and on projected grids divides x derivatives by the pixel
  width, y derivatives by the pixel height and the twist term by dx·dy.
  **Values change** for geographic DEMs (from nonsense to metric 1/m) and
  for rectangular cells; square projected grids give bit-identical output.
  A DEM with no CRS whose transform looks like degrees now gets the same
  stderr warning slope prints. Evidence: new tests in `terrain::curvature`
  (a bowl at 45°S gave -2,000,000 1/m and now gives -2.4e-4 1/m, matching
  `-(1/dx² + 1/dy²)` to 1e-9; dx = 10, dy = 20 m gave -0.02 instead of
  -0.0125; a saddle checks the dx·dy twist term) for both Evans-Young and
  Zevenbergen-Thorne, and a streaming-vs-batch test on an EPSG:4326 DEM in
  `tests/streaming_geographic_reg1.rs`.

- `imagery::mad` and `imagery::ir_mad` (CLI `imagery ir-mad`) projected the
  MAD variates from the raw band values instead of the mean-centred ones
  (Nielsen et al. 1998; Nielsen 2007). The means were used only to build the
  covariances, so every MAD_i carried the constant a_i·μ1 − b_i·μ2 and the
  IR-MAD chi-square test, which assumes zero-mean MADs, saw an inflated T²
  at every pixel. Any gain or offset between the two dates made it worse:
  in a no-change scene with a per-band offset of 0.5 (less than 1 % of the
  signal) the first-pass mean no-change weight was 0.03 instead of the 0.5
  that χ²(B) gives, and with `T2 = 1.2·T1 + 30` every weight was 0 and the
  run failed with "MAD: total weight ≈ 0". The MADs are now
  `a_iᵀ(x − μ1) − b_iᵀ(y − μ2)`, centred on the (weighted, for IR-MAD) means
  of the CCA, which makes them invariant to a per-band gain/offset between
  dates as the method intends. **Values change**: the MAD rasters lose their
  constant bias (zero mean, variance 2(1 − ρ_i)) and the IR-MAD weights and
  canonical correlations change wherever the dates were not already
  identical; the canonical correlations of one-shot MAD do not change.
  Evidence: new tests in `imagery::mad` (zero-mean MADs with variance
  2(1 − ρ) under an offset, first-pass mean weight 0.45–0.55 under offsets
  of 0.5 and 30, and a gain-plus-offset scene with 25 % change that used to
  error and now separates changed from unchanged pixels).

- `hydrology::sediment_connectivity` (CLI `hydrology sediment-connectivity`)
  took the upslope contributing area A of Borselli et al. (2008) as
  `flow_acc × cell²`, but SurtGIS's `flow_accumulation` counts only the cells
  upstream of a cell (0 at a headwater). Every headwater cell that was not a
  channel therefore got D_up = 0, IC = log10(0) = -inf, which the output clamp
  turned silently into **-10**; every other cell's area was one cell short.
  A now includes the cell itself, `(flow_acc + 1) × cell²`, the same
  convention as TWI, SPI and chi. **Values change**: headwater cells get a
  finite IC instead of -10 (on a 10 m, 10° hillslope four cells above the
  channel: -2.12 instead of -10), and cells with small accumulation rise by
  up to log10(2)/2 ≈ 0.15 (acc = 1); the shift fades as accumulation grows.
  Stream cells and the stream threshold are unchanged. The `--flow-acc` help
  and the API docs now state the convention: pass an upstream-only count, not
  an accumulation that already includes the cell. Evidence: new unit tests
  build the flow accumulation with `flow_accumulation` and match a hand
  computation of Borselli's IC to 1e-9 on every hillslope cell (they gave -10
  at the headwater before the fix).

- `hydrology::flow_accumulation_tfga` (Python
  `flow_accumulation_tfga_compute`, GUI "Flow Accumulation (TFGA)") split each facet's flow between its two
  bounding neighbours the wrong way round: the neighbour farther from the
  facet's downslope direction received the larger share. The code compared
  the gradient with the lower angle of the facet, which is always the second
  neighbour, and gave that closeness to the first. On a plane falling due
  east no flow reached the east neighbour (half went to NE, half to SE); on a
  plane falling at 10 deg from east toward south-east, E got 0.222 and SE
  0.778. The split now follows the documented rule and D-infinity
  (Tarboton, 1997): each neighbour's share falls linearly with its angular
  distance from the gradient, so at 10 deg E gets 35/45 = 0.778 and SE 0.222,
  and a gradient aligned with a cardinal or diagonal neighbour sends all of
  the facet's flow to that neighbour. Totals per cell are unchanged (the
  shares still sum to one). **Values change** for every result on sloped
  terrain: accumulation concentrates along the steepest descent instead of
  spreading sideways. Evidence: new unit tests on planar 3x3 neighbourhoods
  (10, 35, 100 and 330 deg; eight aligned directions; shares sum to one every
  7.5 deg) and a due-east plane whose row accumulates 0, 1, 2, ... (the old
  code gave 2 at column 1).

- `hydrology::breach_depressions` (CLI `hydrology breach`, Python
  `breach_depressions`, GUI "Breach depressions") did not breach a depression
  whose least-cost outlet was the raster border at a higher elevation than
  the pit, which is the usual case for a closed depression. The channel was
  interpolated from the pit up towards the border elevation, so it rose
  away from the pit: the pit kept no lower neighbour, and the border cell
  was cut down part of the way for no hydrological reason. With the CLI
  default (`--fill-remaining` off) the DEM was modified but the pit was not
  drained. With the library, Python and GUI default (`fill_remaining` on)
  the final Priority-Flood then filled the depression up to the lowered
  border cell, so the result was a fill, not a breach. The channel to a
  border outlet now descends strictly from the pit to the edge (Lindsay,
  2016): every channel cell, border cell included, is set just below the
  pit, 1e-5 lower per cell. Channels towards an interior cell lower than the
  pit are unchanged. **Values change** for every depression breached to the
  border: channel cells drop below the pit elevation and the depression is
  no longer filled. Evidence: on the module's 7x7 test DEM (pit 3, rims 7
  and 8, border 9) the old code set the channel to 4.5, 6.0 and 7.5 and,
  with defaults, raised the pit to 7.50003; now the pit stays at 3 and
  drains to the edge through three cells below 3. New tests check the
  descending path with and without `fill_remaining`, the unchanged ramp
  towards a lower interior cell, and that a pit next to a lower border cell
  is left untouched.

- `hydrology::isobasins` (GUI tool "Isobasins") did not produce
  approximately equal-area sub-basins. Pour points were taken only where the
  accumulation was an exact multiple of the target and were processed in
  row-major order, so a downstream pour point scanned first swallowed every
  basin upstream of it; cells below the last pour point, including the
  outlet, were left as nodata (0). The result depended on how the raster was
  oriented: a 1x20 channel with a 5-cell target gave basins of 6, 5 and 5
  cells (plus 4 unassigned) flowing east, and a single 16-cell basin (plus 4
  unassigned) when mirrored to flow west. It now sweeps the D8 network
  downstream and cuts a basin when the unassigned upstream area reaches the
  target, cutting a tributary at its mouth first when that is closer to the
  target; basin sizes are below twice the target, every cell that drains is
  assigned, and the area next to an outlet forms its own smaller basin.
  **Values change**: basin IDs and boundaries differ for most inputs. The
  `flow_acc` argument is now only a validity mask (non-finite cells are
  excluded). Evidence: new tests check that the mirrored 1x20 channel gives
  four 5-cell basins in both directions, that all eight rotations/mirrors of
  a 9x9 grid give nine 9-cell basins (before: one 81-cell basin, since no
  accumulation was an exact multiple of the target), and that a DEM run
  through fill, flow direction and accumulation labels every valid cell.

## [1.10.9] - 2026-12-15

Fixes from country-scale zonal work over Chile: MODIS sinusoidal tiles,
EPSG:6933, fast `clip --polygon`, NaN zones, and a per-zone class histogram.

### Added

- `statistics zonal --histogram`: per-zone class histogram of a categorical
  raster (land cover, soil units, burn classes) in a single run. For each zone
  it counts the cells of every distinct input value; JSON lists them per zone
  as `{value, count}` pairs, and CSV gives one row per zone and one column per
  value (0 where a zone has no cell of that value). Before, a class count per
  zone took one `reclassify` plus one `zonal` run per class: 10 land-cover
  classes over 2 years were 40 runs. NaN/nodata input cells, NaN zones and
  zone 0 (unless `--include-zero`) are skipped, as in the summary mode, whose
  output is unchanged. Inputs with more than 65,536 distinct values are
  refused as not categorical. The library function is
  `surtgis_algorithms::statistics::zonal_histogram`.

### Fixed

- `stac fetch-mosaic`, `stac fetch` and the other STAC readers can now clip
  MODIS tiles. MODIS land products (every `modis-*` collection on Planetary
  Computer) use the MODIS sinusoidal grid, which has no EPSG code: the
  GeoTIFF stores it as "user-defined" (code 32767) plus projection
  parameters. SurtGIS took 32767 for an EPSG code, could not transform the
  WGS84 `--bbox` into it ("unsupported target CRS EPSG:32767"), and every
  tile failed with "bbox does not intersect raster extent". The GeoTIFF
  readers now decode the user-defined sinusoidal CRS (`+proj=sinu +lon_0=0
  +x_0=0 +y_0=0 +R=6371007.181 +units=m +no_defs`) and the bbox is projected
  into it. The issue's command (Chile, `modis-64A1-061`, February 2025,
  `--bbox=-76,-56,-66,-17`) now mosaics 11 of 11 tiles into an 8,586 x 9,361
  grid in 15 s (1.6 GB RAM); a 1 x 1 degree box in central Chile is
  pixel-identical to GDAL's window of the same tile. The writers store the
  sinusoidal CRS with the same GeoKeys GDAL writes, so GDAL and QGIS read the
  output as sinusoidal (before, it carried a bare, meaningless 32767). Any
  other user-defined CRS now reads as unknown instead of "EPSG:32767". A
  GeoTIFF naming both a projected and a geographic EPSG code now reads as the
  projected one.
- GeoJSON `crs` member: a PROJ string (`"name": "+proj=sinu ..."`) is
  accepted, so a vector in MODIS sinusoidal coordinates matches a MODIS
  raster in `rasterize`. `"EPSG:32767"` is read as an unknown CRS, which is
  not compared, so GeoJSON files written for the old behaviour still
  rasterize against MODIS tiles.
- `rasterize --help` now states the CRS rule that 1.10 started enforcing,
  which users only discovered from the error message: the vector must be in
  the reference raster's CRS (nothing is reprojected), and the command fails
  when both CRSs are known and differ. It explains that a GeoJSON without a
  `crs` member is WGS84 lon/lat (RFC 7946), so a GeoJSON in projected
  coordinates must declare the legacy member, `"crs": {"type": "name",
  "properties": {"name": "EPSG:32719"}}`; that a CRS without an EPSG code
  (MODIS sinusoidal) can be given as a PROJ string, which is checked, or as
  `EPSG:32767` (user-defined), which skips the check; and where .shp and
  .gpkg take their CRS from. A smoke test runs each of the 7 documented
  cases against the binary so the help and the behaviour cannot drift apart.
- `statistics zonal` and `statistics zonal-raster` treated the NaN cells of a
  floating-point zone raster (for example a Float32 country mask written by
  GDAL or rasterio) as a zone. `zonal` reported them as an extra entry with
  `zone_id` -2147483648 and counted their values in it; `zonal-raster` gave
  those cells that fake zone's statistic. On a 4 x 4 test grid with 4 NaN
  zone cells, the output had 4 zones instead of 3. NaN zone cells, cells equal
  to the zone raster's nodata value and zone values outside the 32-bit integer
  range now belong to no zone: they are skipped, as the help text already
  said, and `zonal-raster` writes NaN there. Integer zone rasters are
  unaffected.
- `reproject` (and every other command that reprojects: STAC bbox
  reprojection, `extract-patches`, fluvial and STAC GeoJSON output) failed on
  EPSG:6933, WGS 84 / NSIDC EASE-Grid 2.0 Global, with `proj4rs failed to
  load EPSG:6933: ProjectionNotFound`, so there was no global equal-area CRS
  for area statistics. The definition was there; the cylindrical equal-area
  projection (`+proj=cea`) was not compiled in. It now is, which also enables
  EPSG:3410 (EASE-Grid 1.0 Global). Lon 10°, lat 45° maps to
  (964 862.80 m, 5 180 102.33 m), equal to the closed form and to pyproj
  within 1 mm. A 200 x 780 cell 0.05° grid over Chile (lon -76 to -66,
  lat -56 to -17) reprojects in 0.01 s onto the same 200 x 817 cells as
  `gdalwarp -r near`, with 0 cells different, and its area comes out
  3,802,973 km², 0.02 % above the exact ellipsoidal area of that box.
- `reproject --to EPSG:3973` (EASE-Grid 2.0 North) and EPSG:3974 (South)
  wrote silently wrong rasters: these codes are defined on a `+R_A` authalic
  sphere, and proj4rs 0.1.10 builds that sphere with a radius of about 1 m
  instead of 6,371 km. A grid at lon 10°, lat 70° got its origin at
  (0.06 m, -0.33 m) instead of (384 219 m, -2 179 013 m). These codes, and
  EPSG:3975 and 9311 (same definition style), are now refused with a message
  pointing to the ellipsoidal equivalents EPSG:6931, 6932 and 6933. EPSG
  codes above 65,535 are now refused instead of being truncated onto an
  unrelated code.
- `clip --polygon` was very slow with complex multipolygons: it tested every
  cell of the polygons' bounding box against every polygon, so a country
  outline with thousands of island rings (Natural Earth 1:10m Chile on a
  3,600 x 14,041 grid) did not finish in 10 minutes, while `rasterize` took
  0.8 s on the same inputs. The mask is now built with the same scanline fill
  `rasterize` uses. On a synthetic Chile-like multipolygon (3,002 rings,
  95,009 vertices) over a 2,000 x 6,000 grid, `clip` went from more than
  300 s (stopped) to 0.8 s; with 302 rings it went from 240 s to 0.5 s and
  wrote the same raster, cell for cell. Cells are still kept when their
  centre is inside a polygon, so results only change for a cell centre lying
  exactly on a polygon edge: the left and bottom edges now keep it, as
  `rasterize` (and GDAL) already did. `clip` and `rasterize` now produce the
  same mask. Rotated grids keep the per-cell test. The crop to the polygons'
  extent is unchanged.

## [1.10.8] - 2026-12-10

The adaptive MFD implements MFD-md of Qin et al. (2007) and reproduces the
paper's Figure 3.

### Fixed

- The adaptive MFD (`flow_accumulation_mfd_adaptive`; Python
  `flow_accumulation_adaptive_mfd`) did not implement MFD-md of Qin et al.
  (2007, IJGIS 21(4), 443-458, doi:10.1080/13658810601073240), which it
  cites. It used the exponent `8.9 × e` clamped to [0.5, 20] and the weight
  `(tan β · L)^β`; with the contour length inside the power the cardinal
  and diagonal terms of a planar slope become equal, so the paper's three
  Figure 3 examples split almost uniformly (≈ 33 %) instead of 9.0/82.1 %,
  27.8/44.5 % and 31.5/37.1 %. It now uses the paper's Eq. 4 and 5:
  `f(e) = 8.9 × min(e, 1) + 1.1` and `tan β^f(e) × L` (L = 0.5 cardinal,
  0.354 diagonal, outside the power), and reproduces Figure 3 within the
  paper's 0.1 % rounding. **Adaptive MFD values change.** Defaults of
  `AdaptiveMfdParams`: `min_exponent` 0.5 → 1.1 (now the lower bound p_l
  added to the slope term), `max_exponent` 20 → 10. On the analytical
  cases of Prescott et al. (2025) the mean absolute error drops from 6.90
  to 3.64 (outward cone), 20.67 to 8.00 (inward cone) and 12.78 to 5.52
  (plane). The documentation cited the paper as 2011.

## [1.10.7] - 2026-12-09

Security update of a dependency; no change in SurtGIS code.

### Security

- `serde_json` 1.0.157 in the lockfile (was 1.0.149):
  [RUSTSEC-2026-0649](https://rustsec.org/advisories/RUSTSEC-2026-0649),
  deserializing a `RawValue` from a map skipped JSON validation. It reached
  `surtgis serve` through `axum`. The GitHub Release binaries and the
  Python wheels are built from the lockfile; `cargo install surtgis`
  without `--locked` resolves the newest compatible `serde_json` itself.

### Added

- `benchmarks/bench26/metamorphic.py`: metamorphic tests (vertical shift
  and scale, rotations, reflections, transpose, monotone transform) of
  slope, aspect, hillshade, fill, D8, D-infinity and MFD. 66 of 78
  relations hold to rounding; the other 12 (D8 and D-infinity under
  rotation of a filled DEM) are all at cells with tied steepest slopes.

## [1.10.6] - 2026-12-07

MFD flow accumulation uses the slope-power weights it documented, and
matches WhiteboxTools on the analytical cases of Prescott et al. (2025).

### Fixed

- `hydrology flow-accumulation-mfd` (and the Python, WASM and pipeline
  callers of `flow_accumulation_mfd`) weighted each downslope neighbour by
  `(tan β · L)^p`, with the contour lengths of Quinn et al. (1991)
  (L = 0.5 cardinal, 0.354 diagonal), while its documentation gave
  `tan β^p`. The contour term pushed flow towards cardinal neighbours. The
  weights are now `tan β^p` (Freeman 1991; Holmgren 1994), as in
  WhiteboxTools `FD8FlowAccumulation` and SAGA's MFD. **MFD accumulation
  values change.** On the analytical cases of Prescott et al. (2025,
  Earth Surf. Dynam. 13, 239-256), the mean absolute error of the
  specific contributing area drops from 0.85 to 0.33 m²/m (outward cone),
  3.40 to 2.25 (inward cone) and 7.76 to 6.94 (plane), equal to
  WhiteboxTools 2.4.0 on all three and to SAGA 9.14.3 on the cones
  (`benchmarks/bench26/accuracy_prescott.py`). The adaptive MFD
  (`flow_direction_mfd_adaptive`) is unchanged.

## [1.10.5] - 2026-12-06

Terrain commands on large DEMs use the in-memory path whenever the RAM
allows it, and streaming uses every thread.

### Fixed

- Terrain commands streamed every file larger than 500 MB, whatever the
  free RAM, and the streaming path ran on one thread, so a 20,000 x 20,000
  DEM took the same time with 1 or 12 threads. They now stream only when
  the in-memory path would not fit: its working set (24 B per cell) is
  compared with `--max-memory` when given, which can now raise the limit
  as well as lower it, or else with 70 % of the available RAM (on Linux,
  `MemAvailable` capped by the process's cgroup v2 limit, so a job under
  systemd-run, Docker or Slurm is not killed). On a 20K DEM with 12
  threads (Ryzen 7 1700X, 23 GB): slope 21.6 s -> 7.4 s, aspect
  25.1 s -> 7.7 s, hillshade 14.0 s -> 6.6 s, at 9 GB of RAM instead of
  0.13 GB. Found by the independent 2026 benchmark
  (`benchmarks/bench26/`).
- The streaming path (`StripProcessor`) now splits each strip into row
  blocks processed in parallel; the output is bit-identical to the
  single-call result. The gain is small (20K slope with `--streaming`:
  20-31 s -> 19.9 s with 12 threads) because that path is bound by its
  sequential read and write.

## [1.10.4] - 2026-12-04

Streaming commands read tiled GeoTIFFs, and `terrain all` no longer runs
out of memory on large DEMs.

### Fixed

- Streaming commands and the `--max-memory` size estimate failed on tiled
  GeoTIFFs (COG, `TILED=YES`) with "Cannot get strip count ... got Tile":
  `StripReader` only read striped files. It now reads a tiled file one row
  of tiles at a time, so `terrain tpi --max-memory 3G` and the other
  streaming commands work on it; the result equals the in-memory one.
  Reported from gem15-salado on a 8692 x 6508 DEM.
- `terrain all` kept every product it had written in memory until the end,
  so MRVBF started with ~15 rasters still allocated and the run was killed
  under an 8 GB cap. Each product is now dropped once written: on a
  5000 x 5000 DEM the peak went from 4.96 GB to 2.11 GB, with identical
  outputs. The `pipeline` commands share the same code.

### Changed

- `terrain mrvbf` and `terrain all` have no streaming implementation and
  now say so when `--streaming` or `--max-memory` is given, instead of
  ignoring them silently.
- `terrain tpi --help` states the window: the square (2r+1) x (2r+1)
  neighbourhood minus the centre (r = 2 is 5 x 5).

## [1.10.3] - 2026-12-04

Cast shadows are the exact shadow of the bilinear DEM surface: grazing
ridges between ray samples are no longer missed.

### Fixed

- Cast shadows are now the exact shadow of the bilinear DEM surface.
  Between two row / column crossings the surface along a ray is a
  parabola whose top can rise above the ray where neither crossing does;
  `cast_shadow_ray_mask` tests that top in closed form, and
  `horizon_tan_map` the stationary point of the tangent and the initial
  slope as the ray leaves the cell. On a 267 x 267 Copernicus DEM (Pedra
  Azul, sun 315°/30°) shadowed cells went from 2,704 to 3,189 against
  3,185 for a 0.01-cell march (Jaccard 0.85 → 0.999; the 4 left are ties
  within 0.01 mm). A global bound on the surface's twist skips the
  closed-form test wherever the ray is clearly above the terrain: 15–35 %
  slower than 1.10.2 on oblique suns (2000 x 2000, sun at 315°: 3.4–4.1 s,
  against 4.0–4.6 s for 1.10.1).

### Changed

- README: the GUI's algorithm tree offers 105 of the 221 algorithms; the
  newer families are CLI, library and Python only.

## [1.10.2] - 2026-12-02

Cast shadows no longer miss narrow occluders beside the ray, and are
faster on diagonal suns.

### Fixed

- `ray_shade`, `cast_shadow_ray_mask` and `horizon_tan_map` sample the
  terrain where the ray crosses each row and column line instead of every
  whole cell of distance, so an occluder one cell beside the ray is no
  longer stepped over (#153 follow-up): a 5 x 5 tower under a 30° sun at
  20° lost 8 of its 101 shadow cells and now loses 1, and the shadows
  found are all confirmed by a 0.01-cell march. It is also faster on
  diagonal suns (2000 x 2000, sun at 315°: 3.1 s instead of 4.0–4.6 s).

## [1.10.1] - 2026-12-02

Cast shadows (`ray_shade`, `surtgis relief --shadows`) are no longer
overestimated on diagonal sun azimuths, the default 315° included.

### Fixed

- `ray_shade`, `cast_shadow_ray_mask` and `horizon_tan_map` read the DEM
  at a truncated position while counting one cell of distance per step:
  on diagonal azimuths the first step landed on the diagonal cell, 1.41
  cells away, so slopes facing away from the sun shaded themselves from
  about 22° under a 30° sun (sun at 315°, the default) instead of 30°
  (#153, reported with a reproduction). The terrain is now sampled
  bilinearly at the ray's real position, with each step's stencil
  precomputed once per call, at the same speed as before. On a 267 x 267
  Copernicus DEM (Pedra Azul, sun 315°/30°) shadowed cells went from
  9,159 to 2,698 against 3,136 for an independent 0.1-cell ray march
  (Jaccard 0.34 → 0.86, no false shadows left). Narrow occluders between
  two steps can still be missed.

## [1.10.0] - 2026-11-27

Lake catchments from point lakes no longer lose the part of a lake beyond
a narrows (new `--max-neck-cells`).

### Fixed

- `lake-catchment` (point lakes) and `hydrology::water_body_at` kept only
  the part of a lake on the point's side of any narrows: the opening that
  cuts the outflow river also cut lakes with narrow arms. On Arctic test
  lakes the kept area was 0.85 of 14.2 km² and 8.1 of 21.6 km². Parts
  joined across at most `max_neck_cells` cells removed by the opening
  (new `WaterBodyParams` field and `--max-neck-cells`, default 5) now
  belong to the lake; a longer channel to another lake still separates
  them, and 0 restores the previous behaviour.

### Changed

- Note on 1.9.0: Copernicus GLO-30 (Planetary Computer) and FABDEM tiles
  are tagged PixelIsPoint, so since 1.9.0 they are read on GDAL's grid,
  half a pixel (about 15 m) from 1.8.x. Results computed on them with
  1.8.x or earlier differ: two Arctic test catchments changed by 5 % and
  12 % with the lake unchanged. ALOS AW3D30 is PixelIsArea and unchanged.

## [1.9.1] - 2026-11-26

The Python wheels move to pyo3 0.30, which closes two advisories, and the
algorithm count becomes reproducible: 221, not 127.

### Changed

- The algorithm count is now reproducible: `docs/algorithms.csv` lists
  each distinct operation with the function that implements it,
  `docs/algorithms_excluded.csv` gives the reason for every other public
  function, and `scripts/count_algorithms.py` counts them and fails in CI
  when a new public function is left unclassified. With the rule of the
  EMS paper's Table S1 SurtGIS has 221 algorithms (127 in that table, 32
  that already existed but were not listed, 62 added since March 2026),
  plus 16 vector geoprocessing operations; README, user guide and Zenodo
  metadata said 127.

### Security

- Python bindings: `pyo3` 0.23 → 0.30 and `numpy` 0.23 → 0.30, closing
  RUSTSEC-2025-0020 (buffer overflow in `PyString::from_object`) and
  RUSTSEC-2026-0177 (missing `Sync` bound on `PyCFunction` closures),
  which had been ignored in `deny.toml` pending this bump. The Python API
  is unchanged.

## [1.9.0] - 2026-11-25

GeoTIFFs tagged PixelIsPoint (every Landsat Collection 2 band) are read
on the right grid instead of half a pixel off, complex rasters can be
built from amplitude and phase, and four dependency advisories are fixed.

### Fixed

- **GeoTIFFs tagged PixelIsPoint were read half a pixel off.** The
  readers ignored `GTRasterTypeGeoKey` (1025) and took the tiepoint of a
  `RasterPixelIsPoint` file, which marks the centre of the first pixel, as
  its corner: every Landsat Collection 2 band (Planetary Computer, USGS)
  came out shifted half a pixel north-west, with window origins on pixel
  centres, and was then written tagged PixelIsArea. The local readers
  (`read_geotiff*`, `geotiff_info`, `StripReader`) and the COG reader now
  move the tiepoint to the corner as GDAL does by default; `GeoTransform`
  is always in the corner convention. Files without the key, or
  PixelIsArea (e.g. Sentinel-2), read as before. Checked on
  `LC08_L2SP_200029_20130827_02_T1`: same origin as GDAL (x ≡ 15 mod 30)
  and identical values. Reported from strandline.

### Added

- `raster::complex_from_amp_phase` (feature `complex`): a complex raster
  from amplitude and phase rasters, `z = amp·(cos φ + i·sin φ)`, the
  counterpart of `complex_from_parts`. Same grid checks; a non-finite
  amplitude or phase gives complex nodata.
- Example `insar_conjugate_product` (`cargo run -p surtgis-core --example
  insar_conjugate_product --features complex`): read → conjugate product
  → write an interferogram with core's public API only.

### Changed

- `SPEC_SURTGIS_COMPLEX_INSAR.md` now describes what shipped in 0.15.4
  (split real/imaginary GeoTIFFs rather than native `CFloat32`) and marks
  the divergences from the original proposal as closed decisions.

### Security

- RUSTSEC-2026-0459 (CVE-2026-119375): the SQLite bundled for GeoPackage
  I/O could return uninitialised page-cache memory when a `.gpkg` was
  opened with a crafted sibling `-wal` file. `rusqlite` 0.39 → 0.41
  (`libsqlite3-sys` 0.39.1, SQLite 3.54.1). `rusqlite` is internal to
  `surtgis-core`, so no public API changes.
- RUSTSEC-2026-0544: zlib heap buffer overflow in `gzwrite` paths of the
  bundled `libz-sys` (via the NetCDF and Blosc builds), `libz-sys`
  1.1.31 → 1.1.33.
- RUSTSEC-2026-0592: stack overflow in `Url::origin()` on nested `blob:`
  URLs, `url` 2.5.8 → 2.5.9.
- RUSTSEC-2026-0595: `parquet` wrote Bloom filters in plaintext in
  encrypted Parquet files, `parquet` 59.0.0 → 59.3.3. SurtGIS writes
  GeoParquet without encryption, so its output was not affected.

## [1.8.1] - 2026-11-06

Every Earth Search query fetched its first page up to 1000 times, the COG
reader failed on windows larger than its tile cache, and lake catchments
take point lakes from several water masks in order.

### Added

- **`lake-catchment` water masks**: `--water-mask` is repeatable and
  tried in order, and a spec may carry its rule
  (`stac:pc:jrc-gsw:occurrence>=50`, `stac:pc:esa-worldcover:map=80`), so
  JRC GSW can be used to 78°N with WorldCover above it. New statuses
  `review` (an elongated or trimmed water body: possibly a river or merged
  lakes; `--min-compactness`) and `point_only` (no water near the point;
  `--min-lake-cells`), new columns `lake_source` and `lake_compactness`;
  `dem_spread` now also counts `review` and `point_only` rows.

### Changed

- `lake-catchment` reads each water mask and DEM from the coarsest COG
  overview still at least as fine as the working grid: WorldCover (10 m)
  is read at 20 m for the 30 m grid. Peak RAM on a 22-lake Arctic test
  went from 4.6 GB to 1.2 GB.

### Fixed

- STAC search on Earth Search fetched the first page over and over: the
  `next` cursor in the POST body of its `next` link was dropped when the
  body was parsed into `StacSearchParams`, so `search_all` collected up to
  `max_items` copies of the same items (1000 for a query with 6). Earth
  Search sends a `next` link even on the last page, so every `--catalog
  es` search was affected: slow, and many repeated tile requests. The link
  body is now sent as-is, and pagination stops on a page with no new item.
- The nightly STAC composite RAM job had never run: the CLI build lacked
  the HDF5, NetCDF and ecCodes system libraries. Its leak check compared
  two single RSS samples on a per-strip sawtooth and failed on noise; it
  now compares window peaks and ignores growth under `LEAK_MIN_MB` (64).
- The COG reader failed with "tile … was requested but never fetched or
  decoded" on any window spanning more tiles than its tile cache holds
  (256 by default): the first decoded tiles were evicted before the
  window was assembled. They are now held until assembly.

## [1.8.0] - 2026-11-06

Lake catchments for permafrost lake districts, built for an Arctic lake
chemistry study, and the COG reader can read ALOS AW3D30 on Planetary
Computer again.

### Added

- **`surtgis hydrology lake-catchment`**: catchments of many lakes at
  once, with each lake as the outlet. Lakes come as polygons (or points
  plus a water mask such as ESA WorldCover), DEMs as STAC collections or
  local tiles (e.g. FABDEM); per lake a UTM window grows until the
  catchment fits. One CSV row per lake and DEM; with several DEMs
  `dem_spread` flags flat terrain where the catchment is uncertain.
  `catchment_area_km2` is the connected (fill-and-spill) catchment;
  `--sink-depth <m>` adds `local_catchment_area_km2`, where depressions
  at least that deep keep their own drainage.
  Library: `hydrology::lake_catchment` (the lake drains the depression
  filling like the sea, so a lake in a closed basin keeps its basin) and
  `hydrology::water_body_at`. Guide: *Delineate lake catchments*.

### Fixed

- **The COG reader could not read any tile of `alos-dem` (ALOS AW3D30)
  on Planetary Computer**: its LZW tiles encode slightly more than the
  tile holds, and the decompression-bomb guard rejected them as
  malformed. LZW now keeps the first tile-size bytes and ignores the
  rest, as libtiff does (the cap still bounds the allocation), and
  decodes in a loop: a single `decode_bytes` call can stop after a
  prefix. Checked against GDAL on the same COG window: 78,554 of 78,554
  cells identical.

## [1.7.0] - 2026-11-05

Provenance that can answer "did this output use the items my provider
served wrong?", a fix for signed URLs leaking into every remote-input
record since 1.5.0, and eleven RUSTSEC patches.

### Added

- **STAC items in the provenance record.** `stac composite`,
  `time-series`, `fetch` and `fetch-mosaic` record every STAC item they
  read (catalog, collection, id, item datetime, assets, access time) in
  the new `stac_items` field. `surtgis provenance` lists them.
  Library: `provenance::StacItemRecord`, `Provenance::push_stac_item`,
  `set_stac_item_observer` / `observe_stac_item`.
- **`surtgis verify --against <list>`** checks an output against a list
  of affected STAC item ids, with `--affected-from` / `--affected-to` on
  the access time, and exits non-zero on a hit. Tested against the
  26,116-item list Planetary Computer published for its October 2026
  Sentinel-2 L2A incident (issue #516).
- **`surtgis provenance --stac`** prints the record as STAC Processing
  extension v1.3 fields (`processing:software`, `processing:datetime`,
  `processing:lineage`) and `derived_from` links to the items read;
  library `Provenance::to_stac_processing`.

### Security

- **Signed URLs no longer reach the provenance record.** Since 1.5.0 the
  record stored the URLs of remote inputs verbatim; for Planetary
  Computer that included the SAS token (read access to the whole
  container for about a day). Planetary Computer hands those tokens to
  anyone, but the same path would have embedded real credentials from a
  private catalog or an S3 presigned URL into files that get shared.
  Every URL now loses its query string before it is recorded
  (`provenance::redact_source`, applied in `observe_input` and
  `push_input`), and `surtgis provenance` / `verify` redact records
  written by 1.5.0–1.6.0 when printing them. The tokens already inside
  older files remain there: rewrite or strip the `SURTGIS_PROVENANCE`
  metadata item before sharing a 1.5–1.6 composite outside your team.
- Patched six RUSTSEC advisories published after 1.6.0:
  `zstd` 0.13.4 (RUSTSEC-2026-0391), `zstd-safe` 7.4.0
  (RUSTSEC-2026-0398/0403), `zstd-sys` 2.1.2 (RUSTSEC-2026-0410),
  `libz-sys` 1.1.31 (RUSTSEC-2026-0418), and `hyper` 1.12.0, which drops
  the unmaintained `pin-utils` (RUSTSEC-2026-0441).

### Fixed

- `cargo install surtgis --no-default-features --features
  cloud,projections`, the README's install path without C libraries,
  did not compile since 1.5.0 (`parse_aggregate` used a type that only
  exists with `zarr`). CI now builds that feature set.

## [1.6.0] - 2026-10-25

Weighted flow accumulation and the fixes reported from the Tal_Tal risk
project (issues_surtgis.md #10–#12); six silent failures found while
preparing course material on 1.5.2 (each finished, wrote a file and
reported success), two half-cell georeferencing slips found while
testing them; and patches for eight RUSTSEC advisories.

### Added

- **Weighted flow accumulation**: `surtgis hydrology flow-accumulation
  --weights <raster>` gives each cell the sum of the weights of every
  cell upstream of it — susceptible source area routed downstream
  (source → propagation), runoff, sediment or pollutant loads.
  `--include-self` adds the cell's own weight (1 without weights), the
  convention of `terra::flowAccumulation` and WhiteboxTools. Weights must
  share the flow-direction grid (checked); NaN/nodata weights contribute
  nothing but still pass flow through — unlike terra, which turns every
  cell downstream of an NA weight into NA. Validated against terra
  1.8.60 on 1 M cells: the count is identical cell by cell, the weighted
  sum agrees to 6e-8 relative (f32 weights). Library:
  `hydrology::flow_accumulation_weighted`. (issues_surtgis.md #12)

- `terrain::cost_distance_map_units` / `surtgis terrain cost-distance
  --map-units`: steps scaled by the pixel size (`|pixel_width|`,
  `|pixel_height|`, their hypotenuse on diagonals), so a uniform cost of
  1 gives the distance in map units. `cost_distance` keeps cell steps.
- `statistics::zonal_statistics_with` / `zonal_statistics_raster_with`
  with an explicit background zone; `statistics zonal|zonal-raster
  --include-zero` in the CLI.
- `statistics zonal --format json|csv`.

### Changed

- D8 flow accumulation needs about half the memory (one byte of
  in-degree per cell, 4-byte queue indices): 877 MB → 478 MB peak on
  25 M cells, output identical cell by cell.

### Fixed

- **Any command writing a GeoTIFF failed when an input or output path
  had a non-ASCII character** (`chañaral/dem.tif`: `Cannot write
  GDAL_METADATA tag: format error: image contains invalid tag`). The
  provenance record and the other `GDAL_METADATA` items live in a TIFF
  ASCII tag; the record is now serialised as pure-ASCII JSON (`\u00f1`
  escapes, which every JSON reader — GDAL, Python, R — decodes back to
  `ñ`) and any other non-ASCII item text (band descriptions) as XML
  numeric character references, decoded by `read_gdal_metadata`. The
  payload is ASCII by construction, so this can no longer abort a
  write. (issues_surtgis.md #10)
- **`--bbox` with negative coordinates needed the `--bbox=` form** in
  `clip`, `stac` and most other commands (`unexpected argument '-7'`).
  Negative values are now accepted by rule over the whole command tree:
  every `--bbox` and every comma-list option takes values starting with
  `-`, and every subcommand accepts negative numbers (clap does not
  propagate that setting). A test walks all options so a new command
  cannot miss it. (issues_surtgis.md #11)

- **`resample` wrote an all-NaN raster and exited 0 when input and
  reference CRSs differed.** It sampled the source with coordinates of
  the other CRS. Different EPSG codes are now reprojected on the fly
  onto the reference grid (verified against `gdalwarp` on the same grid:
  same coverage, 96 % of nearest-neighbour cells identical, the rest at
  projection-library ties). A CRS pair that cannot be reprojected fails
  and says to run `surtgis reproject`; an output with no valid cell is an
  error and no file is left.
- **`statistics zonal` wrote CSV although the help promised JSON.** The
  output is JSON unless the file ends in `.csv` (or `--format csv`).
  Zone 0 is still background by default, now documented in the help
  and in the run line.
- **`clip --polygon` masked but did not crop.** The output is cropped to
  the polygons' extent, as `gdalwarp -crop_to_cutline` does;
  `--keep-extent` keeps the old masking on the full grid. A clip that
  leaves no valid cell (polygon in another CRS, or outside the raster)
  fails instead of writing an empty raster.
- **`clip --bbox` placed its output half a cell off**: the new origin
  was the centre of the first cell instead of its corner (all versions
  up to 1.5.2). Re-run clips made with `--bbox` if sub-pixel
  georeferencing matters.
- **`extract-patches` polygon mode tested cell corners, not centres,**
  and wrote corner coordinates to `center_x`/`center_y` of the
  manifest (half a cell south-east of the true centre).
- **Python `twi_compute` returned ~45 % NaN** (and WASM `twi_compute`
  too): the slope was passed in degrees to a formula that takes
  radians. Both now use the CLI pipeline (priority-flood fill, slope in
  radians on the filled DEM) and give the same result as `hydrology twi`
  cell by cell; only the one-cell border is NaN. `terrain twi` refuses a
  slope raster whose values exceed π/2.
- **Python `cost_distance_compute` ignored `cell_size`**: distances are
  now in the units of `cell_size` (300 at ten 30 m cells).
- **Python `extract_at_points` rejected every NumPy array**: its
  coordinate arguments were typed as 2-D arrays. They now take any 1-D
  array-like of any numeric dtype (or a list); fractional indices are
  floored, so -0.5 is outside. The docstring now names the real
  arguments (`points_col`, `points_row`) and its rasterio example no
  longer swaps rows and columns (`rowcol` returns `(rows, cols)`).
- Python IDW, nearest-neighbour, natural-neighbour and kriging
  interpolation accept `values` as `(N,)`, as documented, not only
  `(N, 1)`.
- Zonal statistics skip cells equal to the zone raster's nodata value;
  before, a nodata value such as -9999 was reported as a zone.

### Security

- Patched eight RUSTSEC advisories published after 1.5.2.
  RUSTSEC-2026-0344 is the one that matters most here: a decompression
  bomb in `ruzstd`, which decodes ZSTD tiles in the COG reader for
  remote files (0.8.3 → 0.9.1). Also `rustls` 0.23.46
  (RUSTSEC-2026-0346/0347/0348/0349), `rustls-webpki` 0.103.16
  (RUSTSEC-2026-0382), `webpki-roots` 1.0.11 (RUSTSEC-2026-0381) and
  `tokio` 1.54.1 (RUSTSEC-2026-0386).

### Notes

- `fill_sinks` (Python `fill_depressions`, WASM `fill_depressions`) has
  been unchanged since 0.18.0, so 1.2.5 builds already have the current
  behaviour. Older builds (≤ 0.17) used `min_slope = 0.01`, which raised
  filled depressions far more than SAGA or WhiteboxTools; rebuild
  anything made with them.


## [1.5.2] - 2026-09-30

### Fixed

- **`stac composite` returned raw Sentinel-2 L2A digital numbers from
  2022 on.** Processing baseline 04.00 (2022-01-25) introduced
  `BOA_ADD_OFFSET = -1000` (`reflectance = (DN + offset) / 10000`);
  Planetary Computer serves those DN as produced, so every composite of
  a post-2022 scene sat 1000 DN too high (ocean at ~1100 instead of
  ~100) and every normalised index or reflectance-scaled constant was
  biased. The engine now adds the offset per tile before compositing
  when the item's `s2:processing_baseline` is ≥ 04.00 and the catalog
  has not applied it (Earth Search marks
  `earthsearch:boa_offset_applied: true`), so all scenes are on the
  pre-2022 scale (`reflectance = DN / 10000`, as GEE's HARMONIZED
  collection). `--no-harmonize` keeps DN as served;
  `CompositeEngine::set_harmonize` in the library; the run log says how
  many tiles were offset, and the flag is part of the embedded
  provenance record. (issues_surtgis.md #9)
- **`imagery calc` and `imagery reclassify` loaded every band whole**
  (~55 B per cell for five bands; ~16 GB for 293 M cells, and
  `--streaming` changed nothing). Both now run strip by strip over the
  aligned inputs — one strip is ~64 MB of f64 across all bands — and stream the
  result as Float32. Inputs must share one grid (checked; resample
  first otherwise). `SURTGIS_STRIP_ROWS` overrides the strip height.
  (issues_surtgis.md #8)

## [1.5.1] - 2026-09-29

### Added

- **The CLI is back on crates.io.** `cargo install surtgis` resolves a
  current version again. `surtgis-flow`, `surtgis-server` and
  `surtgis-relief-3d` are published (marked experimental: their library
  APIs may change in minor releases; the CLI subcommands are the stable
  surface). The crates.io release of the CLI and of `surtgis-server` has
  no `ecw` feature — `surtgis-ecw` stays unpublished while its licensing
  review is open — so `scripts/publish-crates.sh` strips the lines marked
  `# @ecw-only` from the two manifests for the publish; the GitHub
  Release binaries keep ECW. Every 0.x version of the CLI on crates.io
  was yanked (they predate 1.0 and `cargo install` fell back to them).

### Fixed

- **`resample` loaded the source and the reference whole** (~12 B per
  cell; 3.4 GB to bring a 293 M-cell 10 m raster to a 121 m grid, and
  `--streaming` changed nothing). It now reads only the two grids'
  metadata, streams the output in Float32 strips and reads, per strip,
  the source window under it plus a kernel margin — strips are sized so
  that window is about 512 source rows. Same values as the in-memory
  path. (issues_surtgis.md #7)

## [1.5.0] - 2026-09-29

### Added

- **Foundation-model embeddings as first-class rasters.** New module
  `surtgis_algorithms::embeddings`: a multi-band stack is a field of
  vectors (bands = dimensions). `similarity` (cosine, dot, Euclidean) to
  a reference vector, `vector_at` / `mean_vector` references, `norm`,
  and `PcaModel` — fitted once on a regular sample, projected anywhere,
  JSON-serialisable so colours match across tiles and years — plus
  `Dequantize` for stored codes (`alphaearth`: `sign(v)·(v/127.5)²`
  restoring unit-norm vectors; `linear:scale,offset`). CLI `surtgis
  embeddings info | similarity | pca | norm | locate` with `--bbox`,
  `--dequantize`, `--ref-lonlat/--ref-cell/--ref-vec`, `--save-model` /
  `--model`; `locate` finds the AlphaEarth tile for a lon/lat in the
  product's GeoParquet index. `surtgis extract` / `extract-patches`
  expand a multi-band feature raster into one feature per band
  (`name:b1`…). Server operators `alg=similarity` (`ref=lon,lat` resolved
  once per source and cached, or `vec=…`; `params=metric:…,dequantize:…`)
  and `alg=pca` (RGB from the first three components, fitted once per
  source on a coarse sample with a per-component 2–98 % stretch);
  `/statistics` works for similarity. Book: how-to/embeddings.md.
- **COG reader: ZSTD, planar and bottom-up files, local backend.** The
  layout the AlphaEarth tiles are published in — `Int8` × 64 bands,
  `COMPRESS=ZSTD`, `INTERLEAVE=BAND`, positive pixel height — now reads
  through `surtgis_cloud::CogReader`: ZSTD tiles decode in pure Rust
  (`ruzstd`, feature `zstd`, default), planar files read one tile per
  band plane, and bottom-up files are presented north-up (rows mirrored
  on read, transform normalised; `CogReader::is_bottom_up`). A plain path
  or `file://` URL is read from disk with the same tile machinery, so the
  CLI (`embeddings`) and `surtgis serve` (local sources) fall back to it
  when the `tiff`-crate readers decline a layout. **BigTIFF** (magic 43:
  64-bit offsets and counts, 20-byte IFD entries) is parsed too — the
  published tiles are 3.6 GB BigTIFFs. Validated on a real AlphaEarth
  tile (2024, UTM 19S, Santiago): a 2 km window de-quantises to unit-norm
  vectors (median 1.0001), and the classic/BigTIFF planar fixtures match
  the same window rewritten north-up and pixel-interleaved by GDAL,
  decoded by the independent `tiff`-crate reader.
- `imagery calc` / `index_builder` grammar: comparisons (`<`, `<=`, `>`,
  `>=`, `==`, `!=` → 1/0, NaN when a side is NaN) and the functions
  `min`, `max`, `abs`, `sqrt`, `exp`, `ln`/`log`, `log10`, `isnan(x)`
  and `if(cond, a, b)`; a formula that calls `isnan` sees nodata cells as
  NaN instead of yielding NaN, so `if(isnan(A), 0, A)` fills nodata.
  Band names that coincide with a function name still work when not
  followed by `(`.
- `imagery reclassify --fill-nodata` gives nodata cells the `--default`
  value; `--class` and `--default` accept negative numbers without `=`.
- Global `--output-dtype f32`: Float64 outputs written through the common
  writer are stored as Float32 (half the size; nodata stays NaN).
- **Embedded, verifiable provenance in every output.** Each GeoTIFF/COG
  SurtGIS writes now carries a `SURTGIS_PROVENANCE` item in its
  `GDAL_METADATA` tag (42112, so `gdalinfo`, rasterio and QGIS show it as
  ordinary metadata): engine version, operation, command line, working
  directory, thread count, every input with its BLAKE3 digest and size,
  and a BLAKE3 digest of the pixel array as written. `surtgis provenance
  <file>` prints it (`--json` for the raw record); `surtgis verify
  <file>` recomputes the array digest and re-hashes the inputs, exiting
  non-zero on any mismatch. `--no-provenance` / `SURTGIS_NO_PROVENANCE=1`
  writes plain files. Library: `surtgis_core::provenance` (record,
  digests, opt-in process hooks), `io::write_geotiff_with_provenance`,
  `io::write_cog_with_provenance`, `io::read_provenance`,
  `io::read_gdal_metadata`, `io::raster_data_hash`. Without hooks or an
  explicit record the writers are unchanged. Server jobs embed the
  request (url, pipeline, params) and the hashed source. Pixels are never
  affected by the tag.
- **Determinism contract.** `crates/algorithms/tests/determinism.rs`
  runs 24 algorithms (terrain, hydrology, focal/zonal/Moran, diversity,
  k-means, SLIC, Felzenszwalb, GLCM) under 1 and 4 worker threads and
  twice in one process, and requires bit-identical outputs through the
  same digest `surtgis verify` uses. Passes; see Fixed for what had to
  change to get there.
- **SurtGIS Server M1.5, materialisation jobs.** Global operators cannot be
  tiled on the fly (a cell depends on the whole basin upstream), so they
  run as jobs: `POST /jobs {"url", "pipeline", "output", "params"}` runs a
  pipeline over the whole source — `fill_sinks`, `flow_direction`,
  `flow_accumulation`, `stream_network`, `hand`, `twi`, each deriving the
  stages it needs — and writes the last product as a tiled, deflate
  compressed COG with overviews under `<root>/_jobs/` (or `--jobs-dir`,
  which must lie under the root), where it is served by the ordinary tile
  endpoints as `?url=_jobs/<output>.tif`. `GET /jobs/{id}` reports
  queued/running/done/failed with per-step timings, `GET /jobs` lists
  everything; one job runs at a time and the rest queue; `/metrics` gains
  job gauges. Sources: local GeoTIFFs and allow-listed COGs (ECW is
  imagery, rejected). The job's `fill_sinks` fills to exact flats
  (`min_slope` 0, as TauDEM's `pitremove`) so that `flow_direction` routes
  each filled depression with Garbrecht–Martz towards its spill; the
  library/CLI ramp default (1e-5) made D8 drain filled depressions as
  parallel lines leaving through several rim cells. Pass `min_slope` to
  get the ramp back.

### Changed

- `info` prints the file's GDAL_NODATA next to the in-memory NaN
  ("NoData: -9999 (file tag; NaN in memory)") instead of only "NaN".
- Low-level `surtgis_cloud::ifd` types widened for BigTIFF:
  `RawTagEntry::{count, value_or_offset}`, `TiffHeader::first_ifd_offset`
  and `RawIfd::next_ifd_offset` are `u64`; `RawTagEntry` gains
  `value_bytes` (the raw value field) and `TiffHeader` gains `bigtiff`;
  `parse_ifd_with` takes the flag (`parse_ifd` keeps the classic
  behaviour). Code that only reads these through `CogReader` is
  unaffected.

### Fixed

- `read_geoparquet` skips nested columns (a GeoParquet 1.1 `*_bbox`
  covering struct, lists, maps) instead of failing the whole file; the
  scalar columns are still read.
- **Float32 nodata written as an f64 decimal was never matched.** terra
  / raster write `GDAL_NODATA="-3.39999999999999996e+38"` for FLT4S
  files; the pixels hold the nearest f32, and SurtGIS compared after
  widening to f64, so every nodata cell entered computations (a bilinear
  `reproject` smeared −3.4e38 over borders). The native readers now
  compare in the file's sample type before casting, and the COG reader
  casts the tag through the sample type. (issues_surtgis.md #1)
- **CRS compared by string.** An ESRI `.prj` (`WGS_1984_UTM_Zone_19S`)
  was rejected against a raster in EPSG:32719. `CRS::epsg()` now infers
  the code from WKT — trailing `AUTHORITY["EPSG",…]`, or the WGS 84 /
  UTM / Web Mercator names in ESRI and OGC spelling — and
  `is_equivalent` compares resolved codes. (#4)
- **`rasterize` loaded the whole grid.** It read the reference raster's
  pixels as f64 and held the full output plus the writer's copy: ~26 B
  per cell, 7.6 GB for a 293 M-cell grid. It now takes only the
  reference's grid (`geotiff_info`) and writes Float32 strips of 512
  rows through the streaming writer, rasterizing each strip on its own
  sub-grid; memory is one strip. (#3)
- **Results that depended on `HashMap` iteration order** (randomised per
  instance, so they differed run to run by the last ULPs or, for
  categorical outputs, by whole classes): Shannon and Simpson diversity
  rasters and the SHDI/SIDI of `landscape_metrics` now sum in class
  order; zonal `majority`/`minority` break frequency ties towards the
  smallest class value; SLIC's small-segment reassignment breaks vote
  ties towards the smallest label; the `index_builder` fallback
  georeference comes from the smallest band key; `first_cog_asset` /
  `first_zarr_asset` scan STAC assets in key order and the composite
  asset resolver's case-insensitive match picks the smallest key.
- **Bootstrap confidence intervals of `concavity_index` and `ksn`** used
  `std`'s `DefaultHasher` as the resampling PRNG, whose algorithm is not
  guaranteed stable across Rust releases. They now use a fixed SplitMix64
  mix of `(seed, group, boot, k)`; CI values change once, then stay
  reproducible on any toolchain.
- Felzenszwalb sorts edges with a stable sort so equal weights keep
  raster order (labels no longer depend on the sort algorithm's
  tie order). `KmeansParams::seed` is documented as currently unused
  (initial centroids are data quantiles).

## [1.4.0] - 2026-09-25

### Added

- **SurtGIS Server M0 — `surtgis serve`** (new crate `surtgis-server`,
  `publish = false`, behind the opt-in `server` feature of the CLI): an
  analysis-first dynamic tile server. A tile is computed at request time
  from a remote COG or a local GeoTIFF; the operator is a URL parameter.
  `GET /tiles/{z}/{x}/{y}.png?url=…&alg=hillshade|slope|value` or
  `&formula=(N-R)/(N+R)&bands=N:4,R:3` (Awesome Spectral Indices grammar),
  `&cmap=` (any `surtgis_colormap` scheme), `&rescale=min,max`,
  `&params=azimuth:135,…`; plus `/tilejson` (TileJSON 3.0, drop-in for
  MapLibre/Leaflet/QGIS-XYZ), `/info`, `/algorithms`, `/healthz` and a
  MapLibre demo page at `/`. Pipeline per tile: WebMercatorQuad tile →
  target grid plus the operator's gutter → `surtgis_core::warp` from the
  source CRS at the overview closest to the tile resolution → operator →
  crop → colormap → PNG. Sources are gated by an allowlist of URL prefixes
  (`--allow`) and a root directory for local files (`--root`); anything
  else is refused, since `?url=` is a request-forgery vector. Only local
  and focal operators are served on the fly by design
  (`docs/surtgis_server_design.md` §3); global ones are materialised
  offline and served as sources. M0 limit: remote COGs are single-band
  (formulas need a local multi-band file).

- **SurtGIS Server M1, L2 disk cache.** `surtgis serve --cache-dir <dir>`
  keeps rendered tiles on disk as `{layer}/{z}/{x}/{y}.png`, where `layer`
  hashes everything in the request except the tile address, so each
  folder is a plain XYZ pyramid any static host can serve (the seed the
  design document wanted). Lookup order is L1 memory, L2 disk, render;
  `X-Cache` reports `hit`, `disk` or `miss`; writes are atomic and off the
  response path; `/metrics` gains disk hit/miss/write/error counters. No
  size bound on disk — prune the folder externally. Verified: tiles
  survive a server restart and are served from disk, bit-identical to a
  fresh render; a different colormap lands in a different layer folder.

- **Multi-band COGs in `surtgis_cloud::CogReader`.** Pixel-interleaved
  COGs with several samples per pixel used to fail the tile-size check
  (the decoder expected one sample per pixel); RGB imagery and multi-band
  products now read correctly. New `read_bbox_bands` (every band from one
  tile fetch and decode), `read_bbox_band(bbox, overview, band)` and
  `bands()`, with blocking wrappers; `read_bbox` keeps returning band 0.
  TIFF predictor 2 is undone with the pixel stride
  (`undo_horizontal_differencing_multi`) and predictor 3 with its
  multi-sample variant. Planar (`PlanarConfiguration = 2`) files are
  rejected with a clear message. Integration tests read u8 RGB
  (predictor 2) and f32 two-band (predictor 3, nodata, overview) fixtures
  through a local range server and compare every cell with the values
  written. The tile server reads every band of a remote COG, so
  `?alg=rgb` and `?formula=` now work on remote imagery too.

- **Windowed GeoTIFF reads: `surtgis_core::io::window`.** `geotiff_info`
  describes a file once (size, bands, georeferencing, and the strip/tile
  chunking of the full-resolution IFD and every overview), and
  `read_geotiff_window` / `read_geotiff_window_bands` decode only the
  chunks a pixel window touches, at any level, through the native `tiff`
  decoder — no GDAL, memory bounded by the window. `level_for_scale` and
  `window_for_bounds` do the overview and world-to-pixel arithmetic.
  Verified against full reads on tiled COGs (windows crossing tile borders,
  edge tiles) and stripped GeoTIFFs. The tile server's local sources now
  use it: a 10 000 × 10 000 local COG with five overviews serves hillshade
  tiles at every zoom in 13–26 ms with the process at 63 MB RSS, where M0
  loaded the whole file (800 MB as f64); tiles of the benchmark DEM are
  bit-identical to M0's.

- **SurtGIS Server M1, ECW sources and true-colour tiles.** With the
  CLI built with `--features server,ecw`, a `.ecw` file under `--root` is a
  source like any other: the native decoder reads just the window a tile
  needs at the pyramid level matching its resolution, so a 1.3-gigapixel
  4-band orthomosaic (31 666 × 41 817, 4 cm) serves tiles from zoom 14 to
  22 in 20–55 ms uncached, without the vendor SDK. New operator
  `?alg=rgb` (`&bands=1,2,3` default, `&rescale=` optional) packs three
  bands straight into an RGBA PNG — alpha 0 outside the footprint — for
  orthomosaics and imagery; formulas and `value` work on ECW bands too.

- **SurtGIS Server M1, operational core.** Remote readers are pooled per
  URL (`--pool-per-url`, default 4, idle TTL 5 min) instead of re-opened
  per request: neighbouring uncached tiles of a remote COG went from
  0.4–2.4 s to 7–55 ms. Rendered tiles go to a byte-bounded L1 LRU
  (`--cache-mb`, default 256; `X-Cache: hit|miss`), and a request whose
  `If-None-Match` carries the tile's ETag gets 304. Limits: per-tile deadline
  (`--timeout-ms`, default 30 s → 504) and a render concurrency cap
  (`--max-inflight`, default 64 → 503 with `Retry-After`). New endpoints:
  `/statistics?url=…&alg=…[&size=512]` evaluates the operator on a coarse
  grid over the whole source and returns count/min/max/mean/std/p2/p50/p98
  plus the `rescale` they suggest; `/metrics` exposes Prometheus text
  (tiles by operator and outcome, render-time histogram per operator,
  cache hits/misses, rejections, timeouts, cache/pool gauges). 5xx
  responses are logged at WARN, not ERROR.

- **`surtgis_core::warp`** (feature `projections`, pulls in proj4rs — pure
  Rust, so it builds natively, in WASM and in a server): the inverse-mapping
  warp kernel that `surtgis reproject` used to keep to itself. `Transformer`
  (EPSG → EPSG with the degrees/radians convention handled), `GridSpec`,
  `grid_for` (whole-raster target grid), `source_window` (which source
  bounds to read for a target window plus a margin) and `warp` (nearest or
  bilinear, parallel across rows). The CLI now calls it, and its output is
  bit-identical to the previous release on the benchmark DEM (UTM 19S →
  WGS84 nearest and bilinear, → Web Mercator bilinear). First building
  block of the tile server (`docs/surtgis_server_design.md`).

- `ZarrReader::read_bbox_partials(bbox, windows)` and the blocking wrapper:
  partial statistics for several time windows from one fetch of their
  union, aligned with the input windows (`None` where the store has no step
  in a window).

### Changed

- **`stac download-climate` is 5–7× faster** (measured on ERA5-pds from
  Chile, bbox of 5×5 cells): the 2020 annual precipitation sum went from
  289 s to 51–61 s, the annual tmax mean from 420 s to 61–95 s, and twelve
  daily sums across a month boundary from 124 s to 15 s. Outputs are
  bit-identical to the previous release. Two changes drive it:
  - **Stores are read concurrently** (`--concurrency N`, default 4; 8 was
    faster still in our runs). Each store costs a handful of latency-bound
    requests (~270 ms each from Chile to the Azure West Europe region), so
    reading them one after another was the bottleneck.
  - **Each store is fetched once for every interval that overlaps it** and
    bucketed in memory (`ZarrReader::read_bbox_partials`). Daily intervals
    against a monthly store used to re-download the same 3 MB time chunk
    once per day.
- **`stac download-climate --variable` accepts a comma-separated list.**
  The STAC search and the collection auth run once; each variable is
  written to its own `<output>/<variable>/` folder (a single variable keeps
  the flat layout). Verified on precipitation, tmax and 10 m wind — the last
  one lives in the `-an` items, which the asset filter now selects.
- **`ZarrReader::open` probes Zarr v2 first** (the default probe asked for
  `zarr.json` first, one 404 per open on climate stores) and no longer lists
  every array in the store on open — that listing costs one request per
  array and was only used to explain a failure, where it is still fetched.
  `ZarrMetadata::available_variables` is therefore empty after a successful
  open; use `ZarrReader::list_variables` to enumerate.

## [1.3.0] - 2026-09-23

### Fixed

- **`stac download-climate` aggregates over every store in the range**
  (`daily-sum`/`monthly-sum`/`yearly-sum` and the `*-mean` variants).
  Climate collections publish one STAC item, hence one Zarr store, per
  period — ERA5-pds on Planetary Computer is monthly — and the command took
  only the first search hit, so `yearly-sum` returned the sum of a single
  month (the newest, PC sorts descending) and `yearly-mean` the mean of
  that same month. Every item whose extent overlaps an interval now
  contributes the time steps it holds inside it, as mergeable partial
  statistics; sums and counts merge exactly, so
  `yearly-sum == Σ monthly-sum` and a mean is the mean over every step
  read, never a mean of per-store means. Each written interval reports how
  many time steps and stores it came from. Validated on ERA5-pds
  precipitation over the Altiplano: the 2020 annual sum equals the sum of
  the twelve monthly sums exactly, and the January sum is bit-identical to
  an independent `zarr`/NumPy read of the same store.

- **`stac download-climate` explains an empty date range.** When no item
  matches, the error now names the first item the catalogue returns without
  a date filter and when it ends, because a collection can declare an
  open-ended extent while its items stop earlier (era5-pds on Planetary
  Computer declares 1979–present but its last item is 2020-12).

- **Zarr time aggregation selects steps by membership, not nearest
  neighbour.** `TimeReduction::Aggregate { start, end }` used to clamp both
  ends to the nearest coordinate, which could pull in a step outside the
  window; it now reads exactly the steps with `start <= t <= end`, and
  fails with `ZarrTimeOutOfRange` when the store has none.

- **Zarr time aggregation unpacks before accumulating.** Packed variables
  (`scale_factor`/`add_offset`) are unpacked per value before summing, so a
  sum is a sum of physical values rather than `scale·Σraw + offset`.

- **`surtgis reproject` is now multi-band aware** (issue #123). It used to
  read only the first band of the input, so a regular RGB GeoTIFF came out
  as a single grey band — the "wrong output" reported. Every band is now
  reprojected onto one shared output grid (the per-pixel coordinate
  transform runs once, not once per band) and written as a single
  multi-band GeoTIFF; the input's sample type is preserved (u8 RGB in,
  u8 RGB out; u16/i16/f32 likewise). Validated against `gdalwarp` on a
  synthetic RGB: MAE 0.0/0.46/0.0 DN per band.

- **`write_geotiff_multiband` preserves u8 and u16 sample types**
  (`Gray8`/`RGB8`/`RGBA8`, `Gray16`/`RGB16`/`RGBA16`) instead of promoting
  everything to Float32. Other element types keep the previous
  Float32 behaviour, so existing f32/f64 callers are unchanged.

### Added

- `surtgis_cloud::TimeAggPartial` (per-pixel sum/count/min/max over a time
  range, with `merge` and `finish`) plus `ZarrReader::read_bbox_partial` and
  `ZarrReaderBlocking::read_bbox_partial`, for aggregates that span several
  stores.

- **New crate `surtgis-ecw`: native ECW v2 decoder** — reads ER Mapper
  Enhanced Compressed Wavelet orthomosaics in pure safe Rust, with no GDAL
  and no Hexagon/ERDAS SDK. Full-image, windowed and reduced-resolution
  reads (the wavelet pyramid makes overviews first-class: opening a
  gigapixel mosaic at 1:32 takes ~300 ms); all six sideband encodings
  (RAW, Huffman, range, range-8, zeros, run-zero); greyscale, YUV→RGB and
  multiband colour spaces; georeferencing with EPSG mapping for the common
  ER Mapper datum/projection pairs. Line-streamed reconstruction: memory
  scales with image width, not area. Validated against a real 1.3-gigapixel
  4-band drone orthomosaic (31666×41817 @ 4 cm GSD). The format knowledge
  was extracted from the libecwj2-3.3 sources used strictly as a specification
  (no code ported; the three ER Mapper patents are verified expired) — the
  full format write-up and licensing review live in `docs/ecw_format.md`.
  The crate is `publish = false` until that review is signed off.

- **CLI: `surtgis ecw info` / `surtgis ecw convert`** (behind the opt-in
  `ecw` feature, same path-only pattern as `flow`): header/pyramid
  inspection and decode-to-GeoTIFF with `--reduction` (1:2^N overviews)
  and `--window` (crops in full-resolution cell coordinates).

- **The formula evaluator now covers the full Awesome Spectral Indices
  grammar** (Montero et al., 2023, *Scientific Data* 10, 197). The
  `index_builder` expression engine — behind `surtgis imagery calc` and the
  new WASM entry point — gained the `**` power operator (right-associative,
  Python semantics: `-x ** 2` is `-(x ** 2)`, `x ** -2` is legal). With it,
  every parameter-free formula in the catalogue (197 of the 245
  Sentinel-2-compatible indices) evaluates verbatim; indices with tunable
  parameters run by substituting the numeric values into the formula string.
  The evaluator also learned to honour each band's declared nodata value
  (previously only NaN) and to reject formulas with trailing tokens
  (`"N R"` used to silently evaluate as `"N"`). Per-pixel evaluation now
  resolves band names at parse time instead of building a per-pixel hash
  map, removing per-pixel allocations from the hot loop.

- **WASM: `spectral_index(formula, band_names, band_tiffs)`** — evaluates an
  arbitrary band formula in the browser over parallel arrays of GeoTIFF
  buffers, one per named band. All bands must share dimensions; nodata and
  division by zero propagate as NaN. Verified bit-identical against the
  hand-written `ndvi`, `nbr`, `mndwi`, `ndmi`, `gndvi` and `savi`.

### Security

- Lockfile bump: `rustls` 0.23.41 → 0.23.45 (RUSTSEC-2026-0285, TLS 1.3
  handshake messages accepted at the wrong encryption level) and the
  yanked `chacha20` 0.10.0 → 0.10.2. No manifest changes.

## [1.2.5] - 2026-08-20

### Fixed

- **`multidirectional_hillshade` produced a degenerate raster** (reported
  from the WASM bindings, 2026-08). The blend averaged six azimuths spread
  over the full compass, whose directional terms cancel exactly
  (`Σ sin az = Σ cos az = 0`): every cell collapsed to
  `cos θz · 1/√(1+g²)`, i.e. an output capped at `cos(45°)·255 = 180` and
  nearly constant — on gentle terrain literally every percentile came out
  as 180. The weighting compounded it: `1 + cross²/g²` is both the
  complement of the intended weight and carries a constant term that
  flattens it toward a plain mean.

  It now implements Mark (1992) as `gdaldem hillshade -multidirectional`
  does — four azimuths over a half-circle (225°, 270°, 315°, 360°) with
  the aspect-dependent weights `x²/g²`, `y²/g²`, `½ ∓ xy/g²`. Validated
  against GDAL on a 1000×1000 DEM: **RMSE 0.68, r = 0.99999**, the same
  agreement the single-direction `hillshade` already had (RMSE 0.69) — the
  residual is GDAL's `1 + 254·x` versus SurtGIS's `255·x` scaling, present
  in both. Output values change for every input; that is the point.

- **Terrain algorithms warn when a DEM has no CRS but degree-sized cells.**
  With a geographic CRS the cell size has been converted to metres per row
  since 0.17.0, but a DEM whose CRS was stripped still had its ~2.8e-4°
  cells used as metres, saturating slope near 90° everywhere and poisoning
  TWI and everything else downstream — silently. Such rasters now get a
  stderr warning naming the symptom and the two fixes (set the CRS, or
  reproject). The heuristic requires both degree-sized cells and an extent
  inside the lon/lat domain, so projected centimetre-resolution grids
  (drone/LiDAR, coordinates in the hundreds of thousands) are unaffected.

### Security

- `h2` bumped 0.4.13 → 0.4.17 (RUSTSEC-2026-0258: empty DATA frames were
  accepted and queued without limit). Transitive via `hyper`; lockfile
  only, no direct dependency change.

## [1.2.4] - 2026-08-17

### Fixed

Three silent-wrong-data findings open since audit R2/R3, closed in audit
R4's third round:

- **Zarr/NetCDF time decoding now rejects non-gregorian CF calendars**
  (`noleap`/`365_day`, `360_day`, `julian`, `all_leap`, …) with an explicit
  error instead of decoding them with real-calendar arithmetic — which
  silently mis-dated the series (a noleap axis, common in climate-model
  output, drifts ~1 day per 4 years; a 360-day one ~5 days per year).
  Gregorian-family calendars (`gregorian`, `standard`,
  `proleptic_gregorian`, or no calendar attribute) behave as before.

- **Sen's slope can now use real acquisition times.** `mann_kendall` and
  `sens_slope` divided by the *index* separation `(j − i)`, which is wrong
  whenever the series is irregularly spaced — the normal case for
  Landsat/Sentinel stacks. New `mann_kendall_with_times` /
  `sens_slope_with_times` (validated against `scipy.stats.theilslopes`)
  divide by the actual time separation; the Mann-Kendall statistic itself
  (S/tau/p) is rank-based and unaffected. The existing functions keep
  index spacing (units: per time step) for compatibility. The CLI's
  `temporal trend --times` now feeds Mann-Kendall and Sen's slope (it
  previously only reached the linear trend), and Python's
  `mann_kendall_compute` gains an optional `times=` argument.

- **The native GeoTIFF reader warns when a file declares band
  scale/offset it does not apply.** Packed products (HLS/MODIS int16
  reflectance or temperature) carry `SCALE`/`OFFSET` in `GDAL_METADATA`;
  GDAL unpacks them on read, and SurtGIS's own Zarr/NetCDF readers unpack
  their CF equivalents — but the GeoTIFF reader returns raw packed values.
  Until it unpacks, it now says so on stderr (with the unpacking formula)
  instead of silently handing back values off by orders of magnitude.

### Documentation

- The 1.0.0 release notes overclaimed that the byte-budgeted decode
  "bounds the composite's whole memory footprint by construction"; a
  correction note in that entry now states what the code actually bounds
  (concurrent decode + output buffers, not the accumulated mosaic tiles).

### Fixed — `surtgis-flow` (unpublished crate)

- **`surtgis-flow` (audit R4 sprint 2 — solver correctness
  ahead of the N4-Macul calibration):**
  - **Open (transmissive) borders are now on the mass books.** The
    transmissive ghost mirrors the edge cell including its velocity, so a
    release near the edge of a cropped DEM legitimately draws mass in from
    the ghost — previously that was silent mass creation without
    entrainment, and with entrainment it tripped `MassBudgetViolated`
    almost immediately with an error message blaming the solver. The net
    border exchange is tracked per substep (deterministically, per band)
    and included on the budget side of the invariant; a new
    `Simulation::boundary_volume()` exposes the running ledger and the CLI
    "% through open borders" now reports it directly (the plain mass
    difference wrongly counted eroded volume as border flux).
  - **The bed is now derived, `z = z₀ − e`, instead of a running
    `z -= Δe`.** In f32 with bed elevations of 500-900 m the ulp is
    3-6e-5 m, so sub-ulp erosion increments were credited to the flow and
    the erosion ledger but never actually left the bed — mass appeared
    from nowhere. The derived form rounds once, keeping bed and ledger in
    exact agreement (pinned bitwise by a new test; the legacy path
    deviated ~2 mm in 20 steps).
  - Cumulative erosion is clamped to `e_max` at commit (the f64→f32
    double rounding could overshoot by ~1 ulp).
  - `update_dem` with entrainment active now re-applies accumulated
    erosion on top of the new DEM (`z = z₀_new − e`) — raising a live
    barrier no longer silently un-erodes the channel. The live-barrier
    path, sold to GEODEO, gains its first tests.
  - New `SimGrid::bed()` accessor (current, possibly eroded, bed).

### Documentation

- `surtgis-flow`: the horizontal-coordinate (g·tanθ) formulation and its
  calibration consequences are now documented at the crate root — μ/ξ
  calibrated with this solver absorb the ~33%-at-30° driving-force bias
  versus slope-aligned solvers (RAMMS, r.avaflow) and are not
  interchangeable with values calibrated there.

## [1.2.3] - 2026-08-13

### Fixed

- **Every read path now converges on the NaN nodata convention** (audit
  R4, the class behind the v1.2.x "ring of ~90° slopes around nodata"
  user report). Four lateral entry points still leaked a literal float
  sentinel (e.g. `-9999`) into buffers whose masking looks for NaN:
  - `--features gdal` builds substituted `read_geotiff` with a
    non-normalizing version — float sentinel pixels now become NaN and
    the raster's nodata metadata says NaN, matching the native backend.
  - The COG/cloud reader kept the sentinel literal and, on sparse COGs,
    mixed NaN-filled missing tiles with sentinel-valued data tiles in
    the same raster; it now normalizes on assembly.
  - The streaming processor's **output** declared the input's finite
    sentinel as `GDAL_NODATA` while its masked pixels are NaN, so
    QGIS/GDAL/rasterio read every NaN as valid data; the tag is now NaN.
  - Zarr/NetCDF reads replaced fill values with NaN but declared the
    original finite fill as nodata metadata — same external-tools
    mismatch on any subsequent write; the metadata now says NaN.
  - The dtype-preserving read's normalization excluded ±inf sentinels
    (`is_finite` guard); it now rewrites any non-NaN sentinel, matching
    the typed path.

- **`surtgis flow run` frame grid vs manifest** (GEODEO contract): with
  `--duration` not a multiple of `--output-interval`, the last frame was
  clamped to the requested duration while the manifest declared
  `duration = dt_output·(n_frames−1)` — consumers that place frame *i*
  at `i·dt_output` (GEODEO) stretched the animation. The run now extends
  to the full uniform frame grid (with a warning), so the manifest's
  `duration` equals the span the frames actually cover.

- **`surtgis flow run` argument validation**: `--duration inf` (or a
  denormal `--output-interval`) passed the `> 0.0` check, saturated the
  frame count and filled the disk; both must now be finite and the
  implied frame count is capped at 1,000,000. `--entrainment-k` without
  `--erodible` is now rejected by the CLI instead of silently ignored.

- **`surtgis-flow` C ABI**: the shipped header now declares
  `SF_ERR_MASS_BUDGET = 5` (the v2 binary already returned it with
  entrainment active, but the enum ended at `SF_ERR_INTERNAL = 4`, so a
  C `switch` could not name it), and `sf_time`/`sf_destroy` gained the
  `catch_unwind` guard every other entry point already had — no panic
  can cross the FFI boundary through them.

### Security

- `lru` bumped 0.16 → 0.18.2 (RUSTSEC-2026-0253: `LruCache::pop()` was
  not panic-safe — potential use-after-free if a stored key's `Drop`
  panics under `catch_unwind`). The transitive copy via `zarrs`
  resolves to the patched 0.16.4 backport.

## [1.2.2] - 2026-08-10

### Fixed

- **Cloud reads no longer lose tiles under load.** `stac fetch-mosaic` (and
  every cloud read: composite, fetch, pipeline) fired all of a COG's byte
  ranges at once, a self-inflicted burst that trips bandwidth throttling on
  shared catalogs (Planetary Computer) — bodies aborted mid-transfer,
  failing whole tiles even after v1.2.1's per-tile retry (a 20-tile
  Patagonia run lost 5 tiles persistently). Range concurrency is now
  bounded (6 in flight), and the body read is retried on transient
  transfer failures instead of surfacing reqwest's opaque "error decoding
  response body". Verified against the live catalog: the same run now
  completes 20/20 with negligible time cost. When a body still fails after
  all attempts, the error names the likely cause (server-side throttling)
  instead of the opaque message.

- **Malformed TIFFs no longer panic the decoder.** A GeoTIFF declaring
  `SampleFormat` (tag 339) with count 0 made the `tiff` decoder index an
  empty vector and panic — a denial of service on a path that decodes
  untrusted bytes (COGs from arbitrary STAC catalog hrefs), found by the
  nightly fuzzer. The `tiff` dependency is bumped 0.10 → 0.11 (returns an
  error for the bad tag) and the shared decoder is wrapped in
  `catch_unwind`, so any other decoder panic on hostile input also becomes
  an error rather than unwinding out of the library.

### Note

- When downloading DEM tiles individually and merging with `surtgis
  mosaic` (a workaround for older versions), give each tile's bounding box
  a small **overlap** with its neighbours. A bbox pulled slightly inward
  leaves thin NoData seams along tile edges — invisible in aggregate
  coverage statistics but a systematic, spatially-structured exclusion.
  `stac fetch-mosaic` handles this correctly on its own.

## [1.2.1] - 2026-08-08

### Fixed

- **`stac fetch-mosaic` no longer saves incomplete mosaics silently.** A
  transient HTTP error while fetching a tile was warned, skipped, and the
  partial mosaic saved with exit 0 — leaving tile-sized NoData holes
  indistinguishable from legitimate NoData (reported from a real
  Patagonia workflow: 2 of 20 `cop-dem-glo-30` tiles lost, 25% of the
  area, detected many pipeline steps later). Now each tile is retried
  with exponential backoff (`--retries`, default 3 — the reported error
  succeeds on the second attempt), and if any found tile still cannot be
  fetched the command **fails by default** listing the missing ids.
  `--allow-partial` restores the old behaviour, loudly: a WARNING plus a
  `<output>.partial.json` sidecar listing the missing tiles, and the
  summary line now prints `N of M tiles`. A missing asset counts as a
  missing tile instead of a silent skip.

## [1.2.0] - 2026-08-06

### Added

- **`read_geoparquet` accepts nullable (OPTIONAL) attribute columns** —
  the GeoPandas/pyarrow default when properties are not uniform across
  features. A missing value becomes `AttributeValue::Null` on that
  feature (including nulls in the first rows and all-null columns);
  boolean columns are now read too (`AttributeValue::Bool`). The
  strictly-columnar `read_geoparquet_points` path still rejects nulls by
  design — `PointTable` has no missing-value representation — and its
  error message now points to `read_geoparquet` for nullable data.
- `AttributeValue` implements `PartialEq`, so consumers can compare
  property values directly.

## [1.1.0] - 2026-08-06

### Added

- **GeoParquet reader now parses every standard WKB geometry type** (feature
  `parquet`). `read_geoparquet` was points-only; it now returns a
  `FeatureCollection` with Point, LineString, Polygon, MultiPoint,
  MultiLineString and MultiPolygon geometries, decoded by a general WKB
  cursor that accepts both byte orders and EWKB flags (SRID honoured; Z/M
  ordinates parsed and dropped). The CRS is resolved from `surtgis:epsg`
  first and then from the standard `geo.columns.<geom>.crs` field (PROJJSON
  `id` or OGC URI). Malformed, truncated or unknown-type WKB is rejected
  with explicit errors instead of silently skipped.

### Fixed

- **`surtgis info` (and the dtype-preserving read path used by WASM/Python)
  masks finite float NoData sentinels again** (e.g. the rasterio/GDAL
  `-9999` convention). The `read_geotiff_any` path kept the literal
  sentinel in float buffers while recording NoData as NaN, so fill cells
  were counted as valid — `info` reported 100% valid cells and a
  fill-contaminated Min/Mean on any float product with finite fill.
  Reported from a real workflow (paleo-lake reconstruction); regression
  tests cover f32/f64 with `-9999`/`0`/`-1` sentinels end-to-end.

## [1.0.0] - 2026-07-23

First stable release. It promotes the 0.18.0 candidate surface unchanged, now
that the accompanying paper is published:

> Parra, F. (2026). SurtGIS: A high-performance raster geospatial analysis
> library in Rust with WebAssembly and Python support. *Environmental
> Modelling & Software*, 204, 107102.
> <https://doi.org/10.1016/j.envsoft.2026.107102>

The public API of the seven published crates is now under semantic versioning.
The curated prelude is `#[non_exhaustive]` throughout, so new fields and enum
variants ship as minor releases rather than breaking ones; anything still
evolving (`algorithms::inference`, `fluvial::divide_migration`, the
`surtgis_cloud::composite` module) stays behind the `unstable` feature and is
exempt from the 1.x guarantee. There are no API changes relative to 0.18.0
beyond the additions and fixes listed here.

### Changed

- **CLI `stac composite` streams output to disk instead of buffering it in
  RAM** (audit R9, step 3 of 3). The persistent output buffers
  (`n_bands × rows × cols × 8` bytes held until the end — the dominant
  memory term for large composites) are retired: each composited band strip
  is streamed to a per-band scratch file on arrival, and the final GeoTIFFs
  are assembled with the bounded-memory strip writer. Peak RAM is now
  independent of the output size, so a composite can produce rasters larger
  than RAM (trading the in-memory buffers for transient scratch on disk).
  **The output GeoTIFFs are now `float32` instead of `float64`** — the
  standard, ample precision for reflectance/index composites (files roughly
  halve; real-data pixels are unchanged, interpolated gap-fill pixels differ
  by at most ~5e-4, i.e. f32 rounding). Together with R9-PR2's byte-budgeted
  decode this bounds the composite's whole memory footprint by construction.
  *[Correction, 2026-08-16 — audit R4]*: "whole memory footprint by
  construction" overclaims. The byte budget bounds **concurrent tile
  decode** (the permit is released when a tile's decoded raster is
  returned), and this change bounds the **output buffers** — but the tiles
  subsequently accumulated for each mosaic strip remain an unbounded
  resident set (the mosaic's inherent floor; the engine's own docs say so).
  Tying permits to raster lifetime (`TrackedRaster`) is tracked follow-up
  work.

- **Composite RAM is now bounded by the byte budget, and the calibrated
  strip-sizing model is retired** (feature `unstable`) — audit R9, step 2
  of 3. Concurrent tile decode is bounded at runtime by a
  [`MemoryBudget`](crate) (each tile acquires its nominal decoded size
  before opening the COG and holds it through decode; all tiles spawn at
  once, so the number decoding concurrently emerges from the budget and the
  fixed-size chunk-drain "convoy" is gone). `plan_strips` now sizes strips
  from honest byte accounting — the empirical constants `MASK_INFLATION_CALIB`
  (1.8), `ALLOC_OVERHEAD_FRAC` (0.10), the per-catalog band/mask inflation
  factors and the fixed `tile_concurrency` are deleted; strip height follows
  the true held working set (one mask mosaic + `k` band strips per scene at
  `out_cols × 8` bytes/row) and the byte budget is the runtime backstop, so
  RAM can't overshoot however wrong the estimate is. Output is bit-for-bit
  unchanged (verified end-to-end against Planetary Computer); the decode
  budget scales with the RAM budget (498 MB at 2 GB, 1074 MB at 16 GB).

- **Single-band `stac composite` and `stac time-series` now run through the
  `CompositeEngine`**, and the ~1175-line legacy code path is deleted. Both
  modes inherit the R8/R9 memory budget and robustness work that previously
  only covered the multi-band path. Cloud masking for these two modes is now
  driven by the collection profile (Sentinel-2 SCL, Landsat QA, Sentinel-1
  none) instead of the old ad-hoc masking; NDVI/Sentinel-2 outputs are
  equivalent. (audit R3 S2.5)

- **The `surtgis-algorithms` prelude is `#[non_exhaustive]`** across its
  `Params`, result structs and enums (31 types). Build them with `Default` +
  field mutation (`let mut p = SlopeParams::default(); p.z_factor = 2.0;`)
  rather than struct literals or exhaustive matches. This is what lets the 1.x
  line add options and variants as minor releases.

- **`fluvial::divide_migration` and `algorithms::inference` are now behind the
  `unstable` feature** — the first because its χ/relief sampling at ridge
  pixels is not yet scientifically sound (audit CR-2), the second because its
  nodata/normalization contract is still unwritten. The shipped CLI, Python and
  WASM builds enable `unstable`, so no shipped command changes.

- **Composite memory robustness** (audit R3 Sprint 2): the tile decompressor is
  capped, so a corrupt or hostile DEFLATE/LZW tile can no longer inflate past
  its byte budget; decode permits are sized by the real output window rather
  than the server's nominal tile size (closing a 6–22× RAM under-count); and
  the Python binding now surfaces failed-tile/‑date counts in its `meta` dict
  instead of silently degrading the result.

### Added

- **`surtgis flow` — a 2D debris-flow solver** (opt-in `flow` feature, new
  `surtgis-flow` crate). An HLL finite-volume shallow-flow solver with Rayon
  parallelism and static-yield detention, bed entrainment bounded by
  construction, and a Chen & Noelle thin-layer reconstruction that restores the
  driving force at the flow front. Validated against the T1–T13 analytical gate
  suite (Ritter dam-break, thin-layer step, radial symmetry). Ships with a C
  ABI (`surtgis-ffi`) and a checkpoint/resume manifest (v2) for real-time
  integration such as game-engine coupling. Opt-in and off by default; existing
  commands are unchanged.

- **`surtgis_cloud::composite::MemoryBudget` / `TrackedRaster`** (feature
  `unstable`) — audit R9, step 1 of 3. A byte budget backed by a counting
  semaphore: a caller acquires a permit for the bytes it is about to
  allocate and the acquisition waits until that much is free, so peak RAM is
  bounded *by construction* regardless of any size estimate (and concurrency
  self-throttles). `TrackedRaster` ties a permit to a raster's lifetime.
  This is the foundation that will retire the calibrated strip-sizing model
  (`plan_strips` and its empirical inflation constants) in the next step;
  it is not wired into the composite yet.

- **Experimental `surtgis_cloud::composite` module** (feature `unstable`,
  exempt from the 1.x stability guarantee) — audit R8, step 1 of 3. The
  pure planning, per-tile and per-pixel logic of the STAC multiband
  composite is extracted from the CLI into `surtgis-cloud` with its own
  test suite (26 tests where there were none): search sizing and
  coverage-based scene-date selection, the calibrated memory-budget model
  that caps `strip_rows` (`plan_strips`), per-strip geometry, tile-outcome
  classification / retry jitter / overview selection / CRS unification /
  mosaicking / cache keys, and the median → coverage-fill → neighbor-mean
  gap-fill compositing kernel (`composite_scene_strips`). The CLI now calls
  these instead of carrying private copies (net −520 lines in the handler);
  behaviour is unchanged, verified end-to-end against Planetary Computer.
  Later R8 steps add a `CompositeEngine`/`StripSink` orchestrator and a
  serializable checkpoint/resume manifest on top.
- **`surtgis_cloud::composite::CompositeEngine`** (feature `unstable`) —
  audit R8, step 2 of 3. The whole composite pipeline (STAC search → asset
  resolution → output-grid determination → strip loop → sink) now lives in
  the library, driven by a declarative `CompositeSpec`. Everything the
  engine can't own is injected as a trait, keeping `surtgis-cloud`
  decoupled from `surtgis-algorithms`, the CLI and the output medium:
  `AssetResolver` (band→href), `MaskApplier` (cloud masking),
  `StripSink` (where composited strips go — in-memory buffers today,
  streaming COG tiles in a later step) and `CompositeProgress` (progress
  and RAM-diagnostic hooks; the caller owns allocator control such as
  `mi_collect`). The RAM-critical strip structure is preserved verbatim.
  The CLI `stac composite` handler is now a thin caller (−970 lines net in
  `stac.rs`); output is bit-for-bit unchanged, verified end-to-end against
  Planetary Computer. This unblocks driving composites from Python. New
  `CloudError::Composite` variant for engine-level failures.
- **`surtgis.composite(...)` Python binding** (extra `cloud`) — audit R8,
  step 3 of 3, and the payoff: STAC multiband composites can now be built
  directly from Python, returning a dict of band → 2D `float64` numpy array
  (NaN = no data) plus a georeferencing `meta` dict (GDAL transform + CRS),
  ready for `rasterio`. Wraps the `CompositeEngine` with a numpy-collecting
  sink and the collection's cloud-mask strategy; cloud masking and band
  aliasing (`"red"` → `B04`/`SR_B4`) are handled automatically. Output
  matches `surtgis stac composite` bit-for-bit (verified end-to-end against
  Planetary Computer). Also adds `surtgis_cloud::composite::DefaultAssetResolver`
  (the shared band-alias table) and `Default` for the `StacItem` /
  `StacItemProperties` / `StacAsset` models. The serializable
  checkpoint/resume manifest that R8 also envisioned is deferred to land
  with R9's streaming sink, where a persistent output medium makes resume
  meaningful (resuming into in-memory buffers saves nothing).
- **Tiled ONNX inference and a temporal streaming reducer** (feature
  `unstable`) — scaffolds for on-raster model inference and memory-bounded
  temporal aggregation. Halo handling and per-cell parity are tested, but the
  nodata/normalization contract is still being finalized, hence `unstable`.

### Fixed

- **Panic on planar TIFFs.** `surtgis info` and the native readers crashed with
  an index-out-of-bounds on `PlanarConfiguration=2` / `INTERLEAVE=BAND` files
  (valid GDAL output); they now return an explicit error naming the planar
  layout. (audit R3 Sprint 2)

- **Zarr/NetCDF/GRIB bbox reads mirrored latitude to the opposite hemisphere.**
  A southern-hemisphere bounding box could return northern-hemisphere data (and
  vice versa). Affects every climate-data spatial subset; re-run any Zarr/NetCDF
  bbox extraction made with 0.18.0 or earlier. (#94)

- **`extract` masked away the majority value** of `stream_network`, `viewshed`
  and `lineament` outputs when that value coincided with the nodata sentinel,
  turning valid cells into "no data". (#93)

- **Solar radiation, Perez sky model.** The clearness coefficient used the
  degrees form (`5.535e-6·θz³`) with `θz` in radians, selecting the wrong sky
  bin almost always. Corrected to the radians form (`1.041·θz³`). Opt-in path
  only — the default isotropic model was unaffected. (audit R3 Sprint 1)

- **Phenology label.** The smoother documented as "Savitzky-Golay" is a moving
  average; the docstring now says so. (audit R3 Sprint 1)

## [0.18.0] - 2026-07-10

Scientific-parity release (engine audit R2, "Horizonte v1.0+" package):
D8 flat resolution, geomorphons/solar/viewshed brought to reference-tool
parity, each validated against GRASS/WhiteboxTools. **This is the
1.0-candidate surface**: barring issues found in real-world use, 1.0.0 will
promote this release unchanged once the EMS paper is published.
**Contains breaking changes** — see below.

> ⚠️ **Geomorphons, solar radiation and viewshed results change** relative
> to ≤0.17.0 — in all three cases the old outputs were scientifically
> divergent (ad-hoc classification, unattenuated diffuse, target-inflated
> occlusion), not differently-conventioned. See the `Changed` entries.

### Breaking

#### API 1.0 breaking window (engine audit R2, Sprint 5, #76)

This release batches the API-shape changes deferred through the earlier
sprints, since 0.18.0 is the 1.0 candidate.

- **`Algorithm` / `ParallelAlgorithm` traits removed** (20 impls, 20 empty
  marker structs, zero real consumers — the CLI, Python, WASM and GUI all
  call free functions or their own registry). Call the free functions
  directly (e.g. `slope(&dem, params)`), which is what every interface
  already did.
- **`algorithms` prelude curated 260 → ~70 symbols** (core prelude stays
  ~13). Everything dropped from the prelude remains reachable via its
  module path (`crate::<module>::*`); only the glob convenience set
  shrank. See the documented admission criterion in the prelude module doc.
- **New `unstable` feature gates the volatile modules** — the v0.16 hazard
  family (`energy_cone`, `laharz`, `excess_topography`, `sar`) and the
  exotic terrain algorithms (`msv`, `pderl_viewshed`, `rea`, `ssa_2d`,
  `chebyshev_spectral`, `gaussian_scale_space`). They are exempt from the
  1.x stability guarantee. Off by default for external consumers of the
  `algorithms` crate; the CLI/Python/WASM enable it, so their shipped
  commands are unchanged.
- **`default_nodata()` for unsigned types changed from `MIN` (0) to `MAX`**
  (`u8`→255, `u16`→65535, `u32`/`u64`→their MAX). `0` is frequently valid
  data (counts, class 0, masks), so `MAX` is a safer default sentinel.
  6 call sites audited.
- **`CloudError` no longer exposes `reqwest::Error` / `StatusCode`** in its
  public shape: HTTP failures are now the opaque
  `Http { status: Option<u16>, msg: String }` (with a hand-written `From`
  so `?` keeps working). Prevents a `reqwest` major from forcing a SurtGIS
  major.
- **`ndarray` / `geo` / `geo-types` are re-exported with a written policy**:
  a major bump of any of them is now a documented major bump of this crate.
- **Python: `abi3-py39` wheels** — one wheel per platform instead of five.
  Requires Python ≥ 3.9.
- **CLI: differentiated exit codes** (0 success, 1 generic, 2 usage/clap,
  3 not-found) instead of a single generic failure code.

#### Scientific-parity breaking changes (audit D2/D3/D4, #79–#81)

- `ViewshedParams` is now `#[non_exhaustive]` with two new fields
  (`earth_curvature`, `refraction_coeff`): construct it via
  `ViewshedParams::default()` and set fields.
- `SolarParams` and `DiffuseModel` are now `#[non_exhaustive]` (pre-1.0
  extensibility policy): construct the params via `SolarParams::default()`
  and set fields.
- `GeomorphonParams` gains `skip` and `flatness_distance` fields (GRASS
  `skip`/`dist`) and is now `#[non_exhaustive]` (pre-1.0 extensibility
  policy): construct it via `GeomorphonParams::default()` and set fields.

### Changed

- **Viewshed: occlusion no longer includes `target_height`, and Earth
  curvature / refraction correction added** (audit divergence D4). The
  occlusion horizon was updated with `z + target_height`, making every
  intermediate cell block the line of sight as if it carried a raised
  target on top — with `target_height > 0`, cells that are plainly
  visible (a 2 m antenna behind a 1 m bump) were reported hidden.
  Visibility now tests the raised target against a horizon built from the
  bare terrain only, in both the Bresenham (`viewshed`) and XDraw
  (`viewshed_xdraw`) algorithms. New opt-in correction `earth_curvature`
  (with `refraction_coeff`, default 1/7 like GRASS r.viewshed; ArcGIS
  uses 0.13) lowers each cell by `(1 − k)·d²/(2R)` — on a flat plain the
  horizon of a 1.7 m observer now falls at the physical ~5 km. CLI:
  `--curvature` / `--refraction` on `viewshed` and `viewshed-xdraw`;
  Python: kwargs `earth_curvature=False`, `refraction_coeff=0.14286`.
- **Solar radiation: diffuse now derives from the attenuated global
  irradiance, plus the E₀ eccentricity correction** (audit divergence D3).
  The diffuse component was computed as a fixed proportion of the
  *top-of-atmosphere* irradiance — unattenuated, independent of
  transmittance/Linke turbidity and inconsistent with the attenuated beam
  (Perez received a TOA-based DNI different from the beam actually used).
  Now `ghi = beam_horizontal / (1 − diffuse_proportion)`,
  `dhi = diffuse_proportion × ghi`, and the DNI seen by Perez is exactly
  the attenuated beam normal. The Spencer (1971) eccentricity correction
  E₀ (±3.3% over the year) is applied to the extraterrestrial irradiance.
  Affects `solar_radiation`, `solar_radiation_shadowed` and both annual
  variants (which delegate). Diffuse (and slightly, total) values drop
  relative to previous releases — the old diffuse was systematically
  overestimated, most strongly at low sun angles.
  `diffuse_proportion` is now validated to `[0, 1)`.
- **Geomorphons rewritten for GRASS `r.geomorphon` parity** (audit
  divergence D2). The previous classification was an ad-hoc heuristic
  (segment counting); it now implements Jasiewicz & Stepinski (2013)
  exactly as the reference implementation does in its default mode
  (`comparison=anglev1`, basic correction): circular distance-based search,
  inner `skip` ring, `dist` flatness-threshold relaxation, the exact
  zenith/nadir ternary rule (tie → 0), the canonical 9×9 form matrix, and
  the nulled border ring of width `skip+1`. Output codes are unchanged
  (1–10, matching the GRASS category values). CLI gains `--skip` and
  `--flat-dist`; Python `geomorphons(...)` gains `skip=0` and
  `flatness_distance=0.0` keyword arguments. Validated cell by cell against
  GRASS (`benchmarks/validate_geomorphons_grass.py`).

#### Internal (engine audit R2, Sprints 2–5, #73/#77)

- **The five hot terrain kernels (slope, aspect, hillshade, multidirectional
  hillshade, curvature) are unified between the batch and streaming paths**,
  removing the divergence class that produced the C1 hillshade bug; a
  batch/streaming parity test suite (17 algorithms) guards them (#73).
- **Real bounded-memory DEFLATE GeoTIFF streaming**: the compressed write
  path streams one strip at a time via a hand-driven `DirectoryEncoder`
  instead of buffering the whole image (#77).
- WASM export-count CI guard corrected (stale threshold 29 vs an actual 57),
  plus `wasm-pack test --node` and CLI `assert_cmd` smoke tests added (#76).

### Added

#### I/O capabilities (engine audit R2, Sprint 4, #75)

- **Native COG writer** (`surtgis_core::io::write_cog`): tiled GeoTIFF with
  internal overviews, nodata-aware 2×2 downsampling, and optional DEFLATE.
  (Available in the library; a CLI/Python entry point is still pending — see
  the R3 audit follow-up.)
- **`AnyRaster` + `read_geotiff_any`**: a 7-variant enum (U8/U16/I16/U32/
  I32/F32/F64) that preserves a GeoTIFF's native dtype instead of collapsing
  every type to `f64` (up to 4× less memory for a u16 DEM the caller only
  inspects). `AnyRaster::to_f64()` is the explicit opt-in back to the old
  behaviour. The CLI `info` command is the first caller. Native types
  without an exact variant are widened losslessly (i8→i16, f16→f32,
  u64/i64→f64).
- **`Average` and `Cubic` resampling** (`ResampleMethod`): area-weighted
  mean (exact overlap fraction, nodata-excluded, falls back to bilinear when
  upsampling) and Catmull-Rom bicubic (a=-0.5, GDAL's default, falls back to
  bilinear on a nodata window). Fixes aliasing when downsampling to a coarser
  composite grid. `Average` cross-validated against `gdal_translate -r
  average`.

#### Performance (engine audit R2, Sprint 3, #74)

- **Focal statistics are now O(1)/O(r) per cell** instead of O(k²): a
  summed-area table for mean/std/sum/count over square windows (centered on
  the global mean to avoid catastrophic cancellation in the variance), van
  Herk–Gil-Werman separable min/max, and an exact Huang/Fenwick sliding
  window for median/percentile (no histogram quantization). Every fast path
  is tested against the brute-force reference (square and circular, with
  NaN). Inverts the one benchmark 0.17.0 lost (TPI-family focal cost).
- **Shared HTTP client + URL-keyed IFD cache** for COG access: a STAC
  composite reopening the same COG dozens of times now pays the
  `reqwest::Client` build, TLS handshake and IFD parse once. The cache key
  strips the query string so re-signed SAS/presigned URLs for the same asset
  still hit.

#### Python (engine audit R2, Sprint 5, #76)

- **7 new Python functions (124 total)** binding categories the audit found
  present in Rust but unbound: zonal statistics, kriging (auto-fit
  variogram), temporal trend / Mann-Kendall, SLIC and Felzenszwalb
  segmentation, and pansharpening.
- **`py.typed` + `surtgis.pyi` type stubs** (generated from the
  `#[pyfunction]` signatures via `gen_stubs.py`), so `mypy`/IDEs see the API.
- **Output-buffer copy eliminated** on every raster-returning binding
  (`Raster::into_array()` moves instead of cloning, 102 call sites).
- pytest coverage grew 17 → 75 cases across the previously untested
  categories.

#### Cloud / parity

- **Honest `SigV4 not implemented` error** (audit A2-cloud): signing an S3
  request with `AwsAuth` used to emit half-signed headers (no
  `Authorization: AWS4-HMAC-SHA256`), so private buckets answered 403 with
  valid credentials. It now returns an explicit `CloudError::Auth` pointing
  to presigned URLs / VPC endpoints / public HTTPS access. Real SigV4 is
  deferred until there is a concrete private-bucket use case.

- **D8 flow direction now resolves flat surfaces** with the Garbrecht &
  Martz (1997) double-gradient method, in the O(n) formulation of Barnes,
  Lehman & Mulla (2014) — closing audit divergence D6 and matching the
  behaviour of GRASS, WhiteboxTools and TauDEM. Flats (filled depressions,
  lake surfaces, plains in integer-quantized DEMs) previously came out as
  regions of code `0` that silently swallowed the drainage of every
  downstream algorithm (flow accumulation, watershed, stream network, HAND).
  Flats draining to the raster edge or to nodata (e.g. a coastal plain
  against a masked sea) are routed toward it; the boundary-touching cells
  themselves keep code `0` as terminal sinks — SurtGIS directions never
  point off-grid or into nodata. Fully enclosed flats and true pits keep
  code `0` as before. New public API:
  `hydrology::resolve_flats(&dem, &mut directions) -> FlatResolutionStats`
  for composing with custom D8 rasters; `flow_direction()` applies it
  automatically (no signature change — CLI, Python and WASM inherit the
  fix). Validated against WhiteboxTools and GRASS on quantized fractal
  DEMs (`benchmarks/validate_flats_gm.py`): flat coverage 99.8% (WBT:
  99.9%), and SurtGIS↔WBT agreement meets or exceeds the WBT↔GRASS
  reference baseline on direction agreement, log-accumulation correlation
  and stream-network IoU.

### Fixed

#### 10 silent-wrong-data bugs (engine audit R2, Sprint 1, #72)

Correctness fixes across modules the R2 audit read for the first time.
Each produced plausible-but-wrong output with no error — **outputs from
≤0.17.0 for the affected algorithms should be regenerated**:

- **Vector `clip`** now handles `MultiPolygon`/`MultiLineString`/
  `MultiPoint`/`GeometryCollection` (the shapefile reader converts every
  ESRI polygon to a `MultiPolygon`, so real shapefiles were passed through
  unclipped, CR-5), preserves and clips interior rings/holes instead of
  filling them in (CR-6), and emits a `MultiLineString` for a line that
  exits and re-enters the window instead of bridging it with a fabricated
  segment (CR-9).
- **Vector `overlay`**: `difference`/`union`/`symmetric_difference` with an
  empty operand now return the non-empty side instead of silently emptying
  (CR-7); `union`/`symmetric_difference` merge A and B once each instead of
  looping per A-polygon and inflating area (CR-8). `overlay.rs` gained its
  first test suite.
- **Fluvial geometry**: removed a systematic ½-pixel shift in every
  exported coordinate (ksn segments, long-profile nodes, divide midpoints,
  χ CSV — CR-1); drainage area is now `(flow_acc + 1)·cell²` so headwaters
  no longer get area 0 → χ=NaN (A-1); χ integration switched to the
  trapezoidal rule it claimed to use (A-3). This module feeds the Ñuble
  hazard maps.
- **Zonal `Majority`/`Minority`/`Variety`** now compute real categorical
  statistics instead of silently returning the zone mean (CR-4).
- **`KdTree::within_radius`** near/far pruning branches were swapped
  (explored the far side, pruned the near) — restored (CR-3).
- **SLIC** default compactness (`m=10`, calibrated for CIELAB ~100) is now
  `0.1` for the `[0,1]`-normalized bands SurtGIS uses, so superpixels
  follow the image instead of a geometric grid (CR-10).
- **Kriging**: ordinary/universal kriging deduplicate near-coincident
  samples instead of silently falling back to IDW on the resulting singular
  matrix (A-8), and universal kriging evaluates drift at sample-centroid-
  centered coordinates instead of absolute ones (condition number
  ~1e28 → ~1e9, A-9).
- **Mann-Kendall** now uses tau-b with the tie-corrected variance (A-4/A-5),
  and **Moran's I** uses the standard Cliff & Ord randomization variance
  instead of a hardcoded kurtosis (A-6).
- **Vector readers propagate CRS** through `FeatureCollection`, and
  `rasterize` validates a CRS mismatch instead of silently producing an
  empty raster (A-13).
- **REG-1 regression**: the spheroidal latitude correction for geographic
  DEMs, added to the batch path in 0.17.0, was missing from the streaming
  path the CLI actually uses — so the same EPSG:4326 DEM gave correct slopes
  by one route and wrong by the other. The streaming kernels now receive
  per-row cell sizes; a batch/streaming parity test suite guards it.

#### Loose correctness findings (#73, #77)

- **`aspect()` batch used `-1.0` for flat/invalid cells while streaming
  used `NaN`** (#77). Since `solar_radiation()` only filters invalid aspect
  via `is_nan()`, the `-1.0` (~-57.3°) leaked in as a real aspect on every
  flat cell wherever slope+aspect+solar were computed together. Unified to
  `NaN`.
- **~113 approximate nodata comparisons** (`(v - nd).abs() < EPSILON`)
  across terrain/hydrology/imagery/landscape/morphology tightened to exact
  bit equality (#73), consistent with `RasterElement::is_nodata` — the
  tolerance form both false-positived valid values near the sentinel and
  false-negatived sentinels 1 ULP off after a round-trip.
- **`check_aligned` gap closed** in the multi-raster algorithms that combine
  different element types (zonal, watershed_parallel, hand,
  sediment_connectivity): they checked shape but not geotransform/CRS (#73).

#### Other fixes (audit D7, parity sprint)

- `fill_sinks` default `min_slope` lowered from `0.01` to `1e-5` (audit
  D7), matching `priority_flood`. This changes the output of the library,
  the Python `fill_depressions` and the WASM `fill_depressions`, which
  raised filled depressions far more than SAGA or WhiteboxTools before
  (entry added after 1.5.2; the change itself shipped here).
- CLI `hydrology fill-sinks --min-slope` default aligned with the library
  default (`0.01` → `1e-5`, audit D7 — the library was fixed in the
  Sprint-1 round but the CLI kept the old value, giving different results
  by the two routes).
- CLI `hydrology flow-direction` help no longer claims ESRI-style
  power-of-two direction codes (`1,2,4,…,128`); SurtGIS writes `0` = no
  outflow, `1`–`8` counter-clockwise from East.

## [0.17.0] - 2026-07-02

Engine-audit release: Sprints 2–4 (performance, structural debt, process
hardening). **Contains breaking changes** — see below.

> ⚠️ **`z_factor` changed to the GDAL/ArcGIS convention.** If you passed a
> non-default `z_factor` (especially the `111320` lat/lon hack), read the
> Breaking section. Geographic DEMs are now corrected automatically.

### Added

- **Nightly fuzzing** (`cargo-fuzz`) of the hand-rolled binary parsers:
  `read_geotiff_from_buffer`, the COG IFD/header parser (both byte
  orders) and tile decompression + TIFF predictors with overflow checks —
  the input of the COG reader arrives from the network. Seed corpus
  committed; crashes upload as CI artifacts.
- **CI hardening**: tests now run on macOS and Windows (core crates);
  the real-DEM integration fixtures download from the `test-fixtures-v1`
  release with sha256 verification, so the integration and GDAL/GRASS
  cross-validation suites actually run in CI (previously the fixture was
  absent and both suites silently never executed); `cargo-deny`
  (advisories/licenses/sources) with a documented ignore list; MSRV
  declared (`rust-version = "1.88"`) and verified by a pinned job.

### Fixed

- **Unbounded allocation in the native TIFF reader (OOM/DoS)** — found by
  the new fuzzer on its first run: a 338-byte file declaring ~63000²
  dimensions forced a single ~32 GB allocation because the reader used
  `Limits::unlimited()`. Decode buffers are now capped at
  `max(1 GiB, source_len · 4096)` — proportional to the input, still far
  above any real DEM. Regression test + corpus seed committed.
- **Cloud async hygiene**: the retry backoff used `std::thread::sleep`
  inside async code (two concurrent retries could freeze all I/O on the
  2-worker blocking runtime) — now `tokio::time::sleep`; `HttpClient`
  retries 429/500/502/503/504 honouring `Retry-After` (previously only
  transport errors retried, and the CLI re-opened the whole COG on 429);
  new structured `CloudError::HttpStatus`; the Zarr V2 metadata fallback
  no longer calls `block_on` inside an async fn (deadlock risk); blocking
  wrappers share one global runtime instead of one per reader.

### Breaking

- **`z_factor` now follows the GDAL/ArcGIS convention** in `slope`,
  `hillshade`, `multi-hillshade` and `curvature` (batch and streaming): it
  scales the **elevations** (`z' = z_factor · z`). The previous semantics
  scaled the *cell size* — the reciprocal — so a user coming from GDAL who
  passed `0.00000898` got slopes inflated by ~10¹⁰. Code that used the
  default `1.0` is unaffected. The legacy `z_factor = 111320` hack for
  lat/lon DEMs must be removed: geographic rasters are now handled
  automatically (below). For curvature the old scheme was additionally
  wrong for second derivatives (the cell size enters squared); elevations
  are now scaled exactly.
- **Geographic rasters get automatic per-row metric cell sizes** in
  `slope`, `aspect`, `hillshade` and `multi-hillshade`. When the raster's
  CRS is geographic (EPSG 4000–4999, `GEOGCS`/`GEOGCRS` WKT, or
  `+proj=longlat`), the gradient uses spheroidal per-row `dx`/`dy`
  (`terrain::spheroidal_grid::cell_dimensions`) — at 53°S one degree of
  longitude is ~40% shorter than at the equator, so the flat-earth
  computation was up to ~30% off in the E–W component. Rasters without a
  CRS keep the raw units (we cannot assume degrees).
- **Rectangular cells (dx ≠ dy) are now honoured** by the same four
  algorithms: each gradient component divides by its own cell size.
  `aspect` previously did not divide by cell size at all (implicit square
  assumption). Square-cell outputs are unchanged.

### Added

- **Multi-raster alignment validation** (`surtgis_core::raster::validate`):
  new `check_aligned` / `check_same_shape` helpers (shape + geotransform
  with relative tolerance + CRS compared only when both sides expose an
  EPSG code, avoiding the EPSG-vs-WKT false-mismatch footgun). Wired into
  every multi-raster entry point: the 15+ spectral indices, `composite`
  (whose pixel-wise fast path previously combined same-shape rasters with
  shifted origins silently), `mad`/`ir_mad`, pansharpening, `spi`/`sti`/
  `twi`. New structured error variants `Error::ShapeMismatch` and
  `Error::Misaligned`.
- **Canonical D8 module** (`hydrology::d8`): single source of truth for
  the D8 offset tables, distances, `encode`/`decode`, `opposite` and
  `downstream` — 19 files previously redefined these with three different
  conventions. The direction encoding written to rasters is unchanged.
  The row-major scan order used by fill/breach tie-breaking is now a
  separate, documented table (`SCAN_OFFSETS`). New integration test pins
  the fill → flow-direction → accumulation pipeline contract.
- `CRS::is_geographic()` heuristic (EPSG 4000–4999 block, `GEOGCS`/
  `GEOGCRS` WKT, `+proj=longlat`).

### Fixed

- **Streaming `normal-vector-deviation` and `spherical-std-dev` ignored
  the cell size** (gradients divided by 8 instead of 8·cellsize): for any
  DEM with cells ≠ 1 unit the streaming outputs were wrong. Found while
  unifying batch/streaming kernels; both now share one kernel with the
  batch (correct) semantics.
- `CRS::identifier()` no longer panics on WKT with multi-byte characters.

### Changed

- **Batch and streaming now share one kernel per algorithm** in the 11
  window algorithms (tpi, tri, dev, diff-from-mean, percent-elev-range,
  circular-variance, convergence, normal-vector-deviation,
  spherical-std-dev, vrm, northness/eastness) — previously each
  `process_chunk` re-implemented its batch kernel verbatim (the N–S
  mirrored hillshade lived in both copies for that reason). A new
  `streaming_batch_parity` test suite demands exact equality across strip
  seams and NaN holes.
- **`process_chunk` is now parallel** in those 11 algorithms: the
  streaming path (the recommended mode for large DEMs) was the only
  sequential one.
- **Hillshade is now transcendental-free per cell.** The classic
  slope/aspect formulation (atan, cos, sin, atan2, cos per cell) collapses
  algebraically to one sqrt and one division —
  `shade = (cosθz + sinθz·(dz_dy·sin az − dz_dx·cos az)) / √(1+|∇z|²)` —
  the same formulation gdaldem uses. Applies to `hillshade`,
  `multi-hillshade` (weights included: `w = 1 + (x·sin az + y·cos az)²/|∇z|²`)
  and both streaming variants. Numerical equivalence with the trigonometric
  form is pinned by tests to 1e-12.
- **`slope` percent output no longer computes `tan(atan(g))`** — it is `g`
  by identity; degrees/radians keep the single `atan`.
- **New `par_map_rows` row harness** (`maybe_rayon`): writes rows directly
  into the final `Array2` via `par_chunks_mut` instead of the
  `flat_map(|row| vec![...]).collect()` pattern (one allocation per row plus
  a fold/reduce merge). `slope`, `aspect`, `hillshade` and
  `multi-hillshade` migrated; their 3×3 inner loops now read through three
  row slices instead of per-access 2-D indexing (stride arithmetic + bounds
  checks), which also unlocks autovectorization.
- **Release profile: `lto = "fat"`** (was `thin`) for cross-crate inlining
  between core and algorithms.
- **Release binaries: new `x86_64-unknown-linux-gnu-v3` artifact** built
  with `-C target-cpu=x86-64-v3` (AVX2+FMA, CPUs ≥ ~2015). The baseline
  x86-64 artifact remains fully portable.

## [0.16.4] - 2026-07-02

Correctness release: Sprint 1 of the July 2026 engine audit. Every fix below
targets the same bug class — incorrect results returned as success.

> ⚠️ **Hillshades produced by SurtGIS ≤ 0.16.3 have inverted North–South
> lighting.** Regenerate any figure or derived product that used them.

### Fixed

- **Hillshade illumination was mirrored North–South** (`hillshade`,
  `multi-hillshade`, `hypsometric-hillshade`). The internal aspect used
  `atan2(-dz_dy, -dz_dx)` instead of `atan2(dz_dy, -dz_dx)`, so a north-facing
  slope was shaded as if it faced south — with the default NW sun (az 315°) the
  result was equivalent to lighting from the SW. Now matches `gdaldem hillshade`
  bit-exactly on synthetic slopes (218 vs the previous 104 for a north-facing
  tan=0.5 slope) and within ±1 DN (rounding) on real terrain. Every hillshade
  produced by previous versions has inverted N–S lighting. New directional
  regression test pins the GDAL value.
- **Priority-Flood lost valid data enclosed by a NaN collar.** Only
  physical-border cells seeded the queue, so the valid interior of a
  reprojected DEM (WGS84→UTM leaves a NaN curtain) was unreachable and came out
  all-NaN. Valid cells adjacent to nodata now seed the queue as drainage
  outlets (Barnes et al. 2014), matching `fill_sinks`. Ported the nodata-curtain
  regression test.
- **`GeoTransform::geo_to_pixel` returned NaN for fine-resolution geographic
  rasters.** The degeneracy check used an absolute determinant threshold
  (`1e-10`); a 1 m pixel in EPSG:4326 gives det ≈ 8e-11, so valid drone-imagery
  transforms were declared degenerate — silently breaking `rasterize` and
  `geo_to_pixel`. The threshold is now relative to the transform's scale.
- **Float nodata matching corrupted small valid values.** `is_nodata` used an
  absolute epsilon (`EPSILON * 100`), so with `nodata = 0.0` any value below
  ~1.2e-5 (NDVI ≈ 0, low reflectances) was classified nodata and rewritten to
  NaN on read — irreversible corruption. Matching is now exact (as GDAL and
  rasterio do), which also fixes large sentinels missed when off by 1 ULP.
- **`read_geotiff` band index differed between backends.** The native backend
  was 0-based while the GDAL feature was 1-based, so `Some(1)` read a different
  band depending on compile flags. Both are now 0-based; the GDAL backend
  converts internally.
- **Zarr reader read the wrong columns for western-hemisphere bboxes on 0–360
  grids (ERA5).** Longitudes were converted to −180..180 *and sorted*, breaking
  the mapping between coordinate positions and physical array indices; any
  Chilean bbox read columns from the wrong hemisphere. The reader now keeps the
  dataset's physical coordinate order and converts the bbox to the dataset
  convention instead (as the NetCDF reader always did). Bboxes crossing the
  0/360 seam are rejected with an explicit error instead of returning wrong
  data. Regression tests cover western, eastern and seam-crossing cases.
- **COG reader returned an all-nodata raster as success for striped TIFFs.**
  A TIFF without `TileOffsets` never fetched anything and every tile was
  silently "skipped". Striped (non-tiled) TIFFs are now rejected at open with a
  clear error, and any non-sparse tile that fails to fetch/decode aborts the
  read instead of returning a partially-empty raster. Sparse COGs (byte count
  0 = intentionally missing tile) still fill with nodata as before.
- **Sentinel nodata round-trip was incoherent for external tools.** Reading a
  file with `GDAL_NODATA = -9999` normalized pixels to NaN but kept the
  sentinel in metadata, so a subsequent write emitted `GDAL_NODATA = -9999`
  over NaN pixels — GDAL/QGIS then treated the NaNs as valid data. Metadata now
  follows the pixels to NaN.
- **`GDAL_NODATA` was written as a BYTE-typed tag** (via `as_bytes()`), which
  SurtGIS's own reader rejected (`InvalidTypeForTag`) — the nodata of
  SurtGIS-written files was invisible to SurtGIS itself. The tag is now written
  as a proper ASCII tag; reading falls back to BYTE for files written by
  ≤ 0.16.3.
- **`hillshade` declared `nodata = 0.0`**, but 0 is a valid shade (full
  shadow) — masking nodata erased real cast shadows. Edges and nodata cells are
  now NaN, consistent with the rest of the terrain algorithms.
- `hypsometric_hillshade` multiplied a 0–255 hillshade by the normalized
  elevation while documenting output in [0, 1]; it now forces the internal
  hillshade to normalized mode, honouring the documented contract.
- Removed leftover debug `eprintln!` lines from `resample_to_grid` that
  polluted stderr of every consumer.

## [0.16.3] - 2026-07-01

### Fixed

- **`rasterize` now preserves the reference CRS.** The command built the mask
  with the reference geotransform but never copied its CRS, so the output
  GeoTIFF was written without one and downstream tools (rasterio/GDAL/QGIS) read
  it as `LOCAL_CS[metre]` — mislabelling geographic (degree) grids as metres and
  breaking alignment, area, and reprojection. `handle_rasterize` now inherits
  `--reference`'s CRS onto the result (as `clip` already did); the GeoTIFF writer
  already encoded geographic CRS via `ModelTypeGeographic` GeoKeys. Reported by a
  glacier-mapping study rasterizing the IPG 2022 inventory onto EPSG:4326
  Sentinel-2 tiles.

### Changed

- **`rasterize` fill is now a scanline algorithm** instead of a per-cell
  point-in-polygon test over each polygon's bounding box. For north-up
  transforms it intersects each row's pixel-centre latitude with every ring edge
  (exterior and holes) and fills the columns between even-odd crossing pairs —
  the same centre-based half-open rule GDAL/`rasterio` use, so real geographic
  polygons rasterize identically (0-px discrepancy). Complexity drops from
  `O(bbox_cells · vertices)` to `O(edges · rows + filled_cells)`; the reporting
  study measured ~1000× on a 6912² grid. Rotated transforms fall back to the
  exact per-cell test.

## [0.16.2] - 2026-06-29

### Added

- **Refined Lee speckle filter** (`imagery::refined_lee_filter`, Lee 1981) — the
  edge-aligned refinement of the classic Lee filter: it estimates the local
  statistics from the half-window on the homogeneous side of the dominant edge
  (chosen among 4 orientations), so it preserves edges and linear features
  instead of blurring across them. CLI `imagery sar-lee --refined`; Python
  `sar_lee_filter(..., refined=True)`. Closes the SAR speckle follow-up from the
  v0.16.0 A3 work. 3 unit tests (incl. edge-preservation vs the classic Lee).

## [0.16.1] - 2026-06-28

LAHARZ hardening from the Nevados de Chillán (Ñuble) field validation: physical
small-volume runout, multi-source seeding, and build-doc fixes. Note: the
`LaharzParams` API changed (`source` → `sources`, new `spread_aspect`); the
type is days old (0.16.0) and the project is pre-1.0.

### Fixed

- **LAHARZ small-volume runout is now physical** (the Ñuble calibration target).
  Two changes, fitted against the Diguillín fixture (documented 2020/2021
  Nevados de Chillán lahars):
  1. The valley-perpendicular cross-section is now **confined to the valley** —
     an arm stops when it drops below the thalweg (an open downslope), not just
     at a wall. This alone removes most of the artefact: a 1e6 m³ lahar's runout
     drops from ~65 km to ~20 km.
  2. A calibrated **lateral-spread** term (`LaharzParams.spread_aspect`, the
     minimum width-to-depth aspect ratio; CLI `--spread-aspect`, Python
     `spread_aspect=`) mantles the valley floor up to `w = sqrt(aspect·A)`
     instead of incising a 1-cell thread. The lahar preset now defaults to
     `aspect = 1000`, bringing 1e6 m³ runout to ~6 km (observed: deposits within
     1–5 km) and 1e7 to ~12 km (observed ~15). The largest volumes (≥1e8) remain
     ~30 % long where the valley confines the spread; spatial IoU against an
     independent HAND-based model stays modest as the two schemes distribute
     inundation differently — runout is the robust cross-comparable quantity.

### Changed

- **LAHARZ now takes multiple sources** (`LaharzParams.source: (usize,usize)` →
  `sources: Vec<(usize,usize)>`; CLI `hydrology laharz --source "r,c;r,c"`;
  Python `laharz_compute(..., sources=[(r,c), ...])`). Each source routes as an
  independent flow and the footprint is their union. Driven by Ñuble validation
  feedback: seeding a multi-drainage edifice at the summit sends the single D8
  path down the wrong drainage. Docs and `--source` help now state explicitly:
  **seed proximal channel cells, not the summit**, and note that small-volume
  runout (a near-thalweg ribbon in confined valleys) is the least trustworthy
  output, pending cross-section/coefficient calibration against documented events.

### Fixed

- **README build notes** for `cargo install --git`: name the package explicitly
  (`cargo install --git <url> surtgis`, since the repo ships two binaries) and
  document the `libhdf5-dev` / `libnetcdf-dev` system dependencies.

## [0.16.0] - 2026-06-28

Multi-hazard release: a full set of geomorphic-hazard algorithms and Python
parity, driven by a multi-hazard susceptibility study in Ñuble, Chile (volcanic
/ lahar, landslide, wildfire, flood around Nevados de Chillán).

### Added

- **LAHARZ inundation** (`hydrology::laharz`) — the Iverson, Schilling &
  Vallance (1998) semi-empirical lahar / debris-flow hazard-zone model. From a
  source it marches down the D8 flow path, filling the valley-perpendicular
  transect to the volume-scaled cross-section `A = c_A·V^(2/3)` at each step and
  stopping when the planimetric area reaches `B = c_B·V^(2/3)`. Flow-type
  presets (lahar / debris-flow / rock-avalanche; Griswold & Iverson 2008). CLI
  `hydrology laharz --flow-dir --source "r,c" --volume --flow-type`; Python
  `laharz_compute`. 4 unit tests incl. an analytic prismatic-V-valley case.
  Completes the A2 lahar request alongside the energy cone and Melton ratio.
- **Fluvial toolkit in the Python bindings** — `chi_compute` and `ksn_compute`
  return per-cell rasters; `knickpoints_compute`, `concavity_compute` and
  `divide_migration_compute` return lists of dicts (with coordinates / basin
  ids / metrics). Closes the last Python-parity gap from the Ñuble requests so a
  full channel-profile analysis can run in one process without shelling out to
  the CLI.
- **Energy-cone inundation** (`hydrology::energy_cone`) — the Malin & Sheridan
  (1982) energy-line model for volcanic mass-flow / lahar runout. From one or
  more sources an energy line descends at angle `φ` (`H/L = tan φ`); a cell is
  reached where the line lies above the ground, and the output is the energy
  height above ground `max(0, E − z)`. CLI `hydrology energy-cone --source
  "r,c" --cone-angle --collapse-height`; Python `energy_cone_compute`. 5 unit
  tests incl. an analytic flat-disc case. Pairs with the Melton ruggedness
  ratio; a valley-confined LAHARZ (Iverson et al. 1998) model remains a
  follow-up.
- **Excess topography** (`terrain::excess_topography`) — the height of terrain
  above a threshold hillslope angle (Blöthe, Korup & Schwanghart 2015), a
  first-rate landslide conditioning factor. Reconstructs the maximal
  slope-limited surface `S ≤ z` with `|∇S| ≤ tan θ` via the fast sweeping
  method (Zhao 2005, as in TopoToolbox's `fsm2d`) and reports `z − S ≥ 0`.
  CLI `terrain excess-topography --threshold <deg>`; Python
  `excess_topography_compute`. Validated against an analytic ramp. 4 unit tests.
- **Lee speckle filter** (`imagery::lee_filter`) — the classic Lee (1980)
  adaptive MMSE filter for SAR multiplicative speckle. Smooths homogeneous
  areas toward the local mean while preserving edges and point targets, with an
  `ENL` (equivalent number of looks) parameter. Completes the SAR water-mapping
  path (run it before `sar_water_mask`). CLI `imagery sar-lee --window-size
  --looks`; Python `sar_lee_filter`. 4 unit tests. The directional *refined*
  Lee remains a possible follow-up.
- **Melton ruggedness ratio** (`hydrology::melton_ruggedness`) — per-basin
  relief energy `(H_max − H_min) / √area`, a first-order debris-flow / lahar
  screening metric (Melton 1965; classes after Wilford et al. 2004). New CLI
  `hydrology melton <watersheds> --dem <dem> --cell-size <m> [--output <ratio.tif>]`
  prints a per-basin table with a geomorphic class and can write the ratio back
  as a per-basin raster for use as a susceptibility conditioning factor.
- **Cloud module in the Python bindings** (`cloud` feature, on by default) — the
  PyPI wheel now exposes remote I/O so a full pipeline can live in one process:
  `cog_fetch(url, bbox)`, `cog_fetch_full(url)`, `cog_info(url)`,
  `stac_search(catalog, bbox=, datetime=, collections=, limit=)` and
  `stac_sign_href(href, collection)` (Planetary Computer SAS signing). Fetches
  return `(numpy_f64_array, meta)` where `meta["transform"]` is GDAL-order
  (`rasterio.transform.Affine.from_gdal(*meta["transform"])`). Datetimes are
  normalised to RFC 3339 so strict catalogs (Earth Search) accept bare dates.
  Disable with `--no-default-features` for pure-compute wheels.
- **SAR water / flood primitives** (`imagery::sar`) — `linear_to_db` /
  `db_to_linear` backscatter unit conversion, `dual_pol_water_index`
  ((VV − VH)/(VV + VH)), and `sar_water_mask` (threshold → binary u8 water mask,
  1=water / 0=land / 255=nodata). New CLI `imagery sar-db`, `imagery
  sar-water-index --co-pol --cross-pol`, and `imagery sar-water-mask --threshold
  [--water-above]`. Multi-temporal backscatter compositing and amplitude change
  detection reuse the existing `temporal_min` / `median_composite` and
  `raster_difference` / `ir_mad`. A Lee / refined-Lee speckle filter is a
  tracked follow-up.

  All three were requested by a multi-hazard susceptibility study in Ñuble,
  Chile (volcanic/lahar, landslide, wildfire, flood around Nevados de Chillán).

### Changed

- **Verbose COG tile-decode diagnostics are now opt-in.** The `[cog]` / `[pred]`
  per-read tile logging (added while fixing the `bps=15` striping bug) is
  silenced by default and re-enabled with `SURTGIS_COG_DEBUG=1`. FATAL decode
  errors are still always printed. Keeps the Python `cog_fetch` output clean.

## [0.15.5] - 2026-06-24

### Added

- **Multi-band GeoTIFF reading in `surtgis-core`** — `io::read_geotiff_bands`
  and `io::read_geotiff_bands_from_buffer` read every band of a multi-band
  GeoTIFF into a `Vec<Raster<T>>` (the read-side counterpart of the
  `write_geotiff_multiband` writer added in v0.14.8), preserving per-band
  georeferencing and nodata.
- **Line and MultiPoint GeoJSON geometries** are now read by the GeoJSON
  reader (previously points and polygons only), broadening vector ingestion.
- **`mimalloc` is now an optional CLI feature** (on by default). It compiles C,
  which blocked builds on minimal toolchains (no system C compiler) and
  complicated musl/static targets. Build with `--no-default-features` (plus the
  features you want) to fall back to the system allocator and a pure-Rust /
  no-cc build. Reported from a multi-hazard study in Ñuble, Chile.
- **`stac fetch-mosaic --max-scenes`** — visible alias for `--max-items`, and a
  cap-hit notice plus per-scene progress lines that remain visible in non-TTY
  pipelines (the spinner auto-hides off a terminal). Helps users scope wide
  datetime/bbox queries before they grow RAM.

### Fixed

- **STAC collection flag is now spelled consistently.** `stac search` took
  `--collections` (plural) while `stac fetch` / `fetch-mosaic` took
  `--collection` (singular); both spellings are now accepted on all three via
  visible aliases. No more failed runs from the mismatch.

## [0.15.4] - 2026-06-10

### Added

- **Complex rasters in `surtgis-core`** (new feature `complex`) —
  `Raster<Complex<f32>>` / `Raster<Complex<f64>>` for interferometric
  phase data, plus the minimal InSAR helpers in `raster::complex`:
  `complex_from_parts` / `complex_to_parts` (assemble/split via
  real+imaginary band rasters — also the persistence path: complex
  rasters travel as `(re, im)` GeoTIFF pairs through the existing
  writers) and `magnitude` / `phase` (wrapped phase via
  `atan2(im, re)`). Nodata convention: a complex cell is nodata when
  both parts are NaN. FFT helpers deliberately left to insar-rs.
  Implements SPEC_SURTGIS_ECOSYSTEM_FOUNDATION P2.1; trigger:
  insar-rs starting.

### Changed

- **`RasterElement` split into `RasterCell` + `RasterElement`** to
  admit unordered cell types. `RasterCell` (new) is the minimum a
  type needs to live in a `Raster` — copy, zero, nodata convention —
  and is now the bound on `Raster<T>` itself. `RasterElement` is now
  a subtrait (`RasterCell + PartialOrd + NumCast` + min/max/f64
  casts) and remains the bound for statistics, resampling, I/O and
  the algorithm crates. **Source-compatible for all consumers**:
  every numeric type still implements both traits, and generic code
  bounding on `RasterElement` compiles unchanged (the entire
  workspace needed zero downstream edits). Only a hand-written
  external `impl RasterElement for CustomType` would need to split
  its impl in two — no such implementor is known.

## [0.15.3] - 2026-06-10

### Added

- **Zarr write in `surtgis-cloud`** (feature `zarr`) —
  `zarr_writer::write_cube_zarr` persists a `Cube<f64>` as a Zarr v2
  directory store (one `[time, y, x]` f64 variable per band, chunked
  one time step per chunk, plus `time`/`y`/`x` coordinate arrays with
  CF time units), and `write_raster_zarr` does the 2-D single-raster
  case. Hand-rolled v2 writer following the xarray
  `_ARRAY_DIMENSIONS` convention — validated against two independent
  readers: `zarrs` (exact round-trip) and xarray (dims, CF-decoded
  datetimes, values, lazy dask chunks aligned). CRS/transform travel
  as `surtgis:epsg` / `surtgis:geotransform` group attributes.
  Completes the write half of SPEC_SURTGIS_ECOSYSTEM_FOUNDATION
  P1.3 (read existed since v0.6.0); trigger: datacube-rs as ARD
  backing store. v1 scope: uncompressed chunks, f64; compression and
  tuned chunking once datacube-rs profiles real loads.

## [0.15.2] - 2026-06-10

### Added

- **`cube::Cube` in `surtgis-core`** — aligned `(time, band)` raster
  stacks for data-cube workflows. Holds `n_times × n_bands`
  single-band rasters verified at construction to share one grid
  (shape, transform, CRS; strictly increasing Unix-epoch timestamps,
  unique band names). Aligned iteration: `pixel_series(row, col,
  band)` (per-pixel time series), `band_values(row, col, t)`, and
  `chunks(chunk_rows)` yielding one 2-D view per slice over the same
  rows — the bounded-memory access pattern for temporal algebra.
  Deliberately a **container only**: temporal analysis lives in
  consumer engines (datacube-rs, unmix-rs). Implements
  SPEC_SURTGIS_ECOSYSTEM_FOUNDATION P1.2, triggered by datacube-rs
  starting. End-to-end test: three dated GeoTIFFs from disk →
  Cube → aligned series and chunk iteration.

## [0.15.1] - 2026-06-10

### Added

- **GeoParquet point I/O in `surtgis-core`** (new feature `parquet`,
  off by default — pure-Rust via the `parquet` crate, no Arrow):
  `vector::geoparquet` with the columnar `PointTable` type (one f32
  column per embedding dimension scales without per-feature
  HashMaps), `write_geoparquet_points` / `read_geoparquet_points`,
  and `FeatureCollection` bridges `write_geoparquet` /
  `read_geoparquet`. Output is GeoParquet 1.0 (WKB geometry +
  `geo` file metadata, Snappy): DuckDB spatial auto-detects the
  geometry column as native GEOMETRY and GeoPandas reads it
  directly (both validated). Implements
  SPEC_SURTGIS_ECOSYSTEM_FOUNDATION P1.1, triggered by geoembed-rs
  starting. v1 scope: Point geometry, f64/f32/i64/string columns,
  no nulls; CRS travels as a `surtgis:epsg` metadata key (the
  GeoParquet `crs` field is `null` — PROJJSON generation is out of
  scope), so non-SurtGIS readers see correct geometry but must be
  told the CRS out-of-band.

## [0.15.0] - 2026-06-10 — "Ecosystem Foundation"

Minor release consolidating SurtGIS as the base of the Rust
geoscience engine family (datacube-rs, geoembed-rs, insar-rs,
rainflow, sedlink, …). Implements P0 of
`SPEC_SURTGIS_ECOSYSTEM_FOUNDATION`: the public API of
`surtgis-core` is now **declared stable under SemVer** (breaking
changes pre-announced one release ahead), sampling and 2-D tiling
are library APIs, and the D∞ pipeline is complete and
cross-validated. No breaking changes vs v0.14.10.

New documentation: book chapters *Using surtgis-core as a library*
and *Extension contract* (the four rules a sibling engine signs:
depend on core only, exchange `Raster<T>` + `GeoTransform` + `CRS`,
stay autonomous, pin the 0.15 baseline).

### Added

- **`sampling` module in `surtgis-algorithms`** — the library-level
  primitives behind `surtgis extract` / `extract-patches`, exposed
  for sibling crates (geoembed-rs, roam, pointproc):
  - `sample_at_points(rasters, points)` — multi-raster values at
    world-coordinate points; `None` for out-of-bounds or non-finite.
  - `extract_patches(bands, centers, params)` — fixed-size
    multi-band windows as a flat `[n, bands, size, size]` f32 tensor
    with NaN-fraction filtering and a `kept` index for label
    alignment. Same window semantics as the CLI.
  - `grid_points_in_polygon(polygon, reference, stride, margin)` —
    regular grid of cell-centre points inside a polygon; pass
    `margin = size / 2` to guarantee valid patch centres.
  The `extract` CLI handler now delegates its sampling loop to
  `sample_at_points`.
- **`tiling::TileGrid` in `surtgis-core`** — 2-D tile iteration with
  overlap. Each `Tile` carries a core extent (cores tile the grid
  exactly) and a read extent (core + clamped halo), the standard
  pattern for seam-free tiled kernels and embedding inference. The
  2-D counterpart of `StripProcessor`.
- **`hydrology::flow_accumulation_dinf`** — D-infinity flow
  accumulation as a standalone function taking only the D∞ angle
  raster (output of `flow_direction_dinf`; TauDEM `ang` rasters use
  the same convention). Flow from each cell splits between the two
  D8 neighbors bracketing its angle, proportional to the angular
  offset (Tarboton 1997, eq. 6). Processing is a dependency-driven
  topological sort (Kahn), matching the D8 `flow_accumulation`
  structure — no DEM or elevation sort needed. Headwater cells have
  accumulation 0 (same convention as D8). `flow_dinf` is now a thin
  wrapper over `flow_direction_dinf` + `flow_accumulation_dinf`.
- **CLI `hydrology flow-accumulation-dinf <angles> <output>`** —
  closes the D∞ pipeline gap (direction existed since v0.10.x,
  accumulation was library-only inside `flow_dinf`).
- **CLI `hydrology twi --method d8|dinf|mfd`** — the TWI pipeline
  accumulation step can now use D-infinity or MFD routing instead
  of D8. Default remains `d8` (no behaviour change).
- **`benchmarks/validate_dinf_accumulation.py`** — cross-validation
  of D∞ accumulation against WhiteboxTools 2.4.0 on the Andes 30 m
  fixture: log-accumulation Pearson r = 0.9796, median relative
  error 0.000%, 96.8% of cells within 10%, and identical
  contributing area at the main outlet (251,222 cells). Residual
  differences are confined to flats, where WBT applies its own
  flat-routing and SurtGIS marks flats as pits.

### Changed

- `flow_dinf` accumulation no longer sorts cells by elevation
  (O(n log n) + 24 B/cell) — the dependency-driven pass is O(n)
  with 4 B/cell. Results are unchanged for Tarboton-conformant
  angles (receivers are always strictly downslope). Nodata cells in
  the accumulation output are now NaN (previously 0.0), consistent
  with the raster's NaN nodata metadata.

## [0.14.10] - 2026-06-08

Patch release. Closes **ROADMAP item O** ("Mosaic seams + colour
balance") from the 2026-06-08 OTB-survey backlog. **The
2026-06-06 survey backlog is now entirely shipped or
trigger-driven** — items G–H, J–O all done; only I (3D Tiles
export) remains, gated on a Cesium-user request.

### Added

- **`imagery::histogram_match`** — empirical CDF (rank-based)
  matching. For every source pixel `v`, computes its rank in the
  sorted finite source values, looks up the value at the same
  rank in the sorted reference, and emits a linearly-interpolated
  value between adjacent reference samples. Non-linear; matches
  the full distribution shape, not just `(μ, σ)`. Use when
  source and reference were captured under noticeably different
  conditions (different sun angle, atmosphere, sensor gain).

- **`imagery::moment_match`** — linear `(μ, σ)` matching:
  `v' = (v − μ_src) · (σ_ref / σ_src) + μ_ref`. Cheap and
  monotonic. Fits Gaussian-shaped reflectance distributions
  well. Rejects sources with zero variance.

- **`imagery::feather_mosaic`** — distance-weighted blend of
  aligned rasters. For each input raster, computes the Chamfer
  3-4 distance transform from each valid pixel to the nearest
  invalid cell *or* raster boundary; pixels deep inside a tile
  get a high weight, pixels at edges fade to zero. Output is
  the distance-weighted average across inputs:
  `out(p) = Σᵢ d_i(p) · v_i(p) / Σᵢ d_i(p)`. Hides hard tile
  seams without the cost of solving the full min-cost-path seam
  problem. All-NaN positions propagate to NaN.

### Internal numerical kernel

- **`chamfer_distance_to_invalid`** — two-pass Chamfer 3-4
  distance transform on a `Raster<f64>`. Initialises invalid
  cells *and* the raster border to distance 0 so the feather
  fades naturally at tile edges. Returns `Vec<f32>` in
  raster-pixel units scaled by 3 (irrelevant for the feather
  weight ratio).

### CLI

- **`surtgis imagery color-balance histogram <SOURCE> <REFERENCE>
  <OUTPUT>`** — full CDF matching, single band.
- **`surtgis imagery color-balance moments <SOURCE> <REFERENCE>
  <OUTPUT>`** — linear (μ, σ) matching.
- **`surtgis imagery mosaic-feather <OUTPUT> --input PATH
  [--input ...]`** — distance-weighted feather blend, ≥ 2
  aligned inputs.

### Tests

10/10 new tests pass:

- **Histogram-match invariants**: `src == ref` produces output
  ≈ source bit-for-bit; remapping `[0..100)` to `[200..300)`
  recovers the reference's `(μ, σ)` within 0.5; NaN
  passthrough.
- **Moment-match invariants**: output `(μ, σ)` equal reference's
  to 1e-9; zero-variance source rejected; NaN passthrough.
- **Feather-mosaic invariants**: two identical-value rasters
  preserve the value (interior cells); two non-overlapping
  halves with mid-stripe overlap give monotonically-increasing
  blend across the overlap zone; all-NaN positions produce NaN;
  mismatched-shape error.

### Backlog status

Survey 2026-06-06 status after this release: G ✓ (Martini RTIN),
H ✓ (TopoToolbox depth), I 📋 trigger-driven (3D Tiles export
pending Cesium user), J ✓ (texture deepening, v0.14.4), K ✓
(SLIC + Felzenszwalb, v0.14.5), L ✓ (radiometric calibration,
v0.14.6), M ✓ (pansharpening, v0.14.7), N ✓ (MAD/IR-MAD,
v0.14.9), **O ✓** (this release). Plus the v0.14.8 stack
utility surfaced during the M validation.

**Net: 7 patch releases this cycle, every non-trigger-driven
backlog item shipped.**

## [0.14.9] - 2026-06-08

Patch release. Advances **ROADMAP item N** ("MAD / IR-MAD change
detection") from the 2026-06-08 OTB-survey backlog. After this
release: G ✓, H ✓, I trigger-driven, J ✓, K ✓, L ✓, M ✓,
**N ✓**. Only O (mosaic seams + color balance) remains as a
non-trigger-driven backlog item.

### Added

- **`imagery::mad`** — Multivariate Alteration Detection
  (Nielsen, Conradsen & Simpson 1998). Solves the canonical
  correlation analysis (CCA) between two `B`-band timestamps and
  returns the `B` MAD variates `MAD_i = U_i − V_i` plus the
  canonical correlations `ρ_i ∈ [0, 1]`. MAD_1 captures the
  strongest change signal, with decreasing magnitude as `i` grows.

- **`imagery::ir_mad`** — Iteratively Reweighted MAD (Nielsen
  2007). Re-estimates the joint covariance over pixels weighted
  by `1 − F_χ²(T², B)` where T² is the standardised squared norm
  of the MAD vector. Pixels that look "unchanged" get higher
  weights, so the covariance is increasingly estimated on the
  no-change population — the canonical signal-to-noise regime.
  Returns the MAD variates, the canonical correlations, a
  per-pixel **no-change probability** raster (the χ² weight),
  and the iteration count. Supports diagonal regularisation
  (Nielsen 2007 §IV.B) for near-singular covariance.

- **CLI: `surtgis imagery change-detection`** with two subcommands:
  - `mad --output-dir DIR --t1 PATH [--t1 ...] --t2 PATH [--t2 ...]`
    — repeated `--t1` / `--t2` for multi-band inputs; outputs
    `mad_variate{NN}.tif` and prints the canonical correlations.
  - `ir-mad --output-dir DIR --t1 ... --t2 ... [--max-iter 25]
    [--tol 0.001] [--regularisation 0.0]` — same plus
    `irmad_nochange_prob.tif`.

### Internal numerical kernels

The CCA solver needed Cholesky factorisation and triangular
solves on small `B × B` matrices (typically `B ≤ 10`). All three
are implemented in-module without pulling in BLAS / LAPACK:

- **`cholesky_lower`** — Cholesky-Banachiewicz. Rejects
  non-positive-definite input with a clear error pointing to the
  problematic diagonal.
- **`solve_lower_tri`** / **`solve_upper_tri_transposed`** —
  forward / back substitution.
- **`lower_incomplete_gamma`** — series + continued-fraction
  expansion (Numerical Recipes pattern) for χ²(k) CDF.
- **`gamma_ln`** — Lanczos approximation, ~1e-14 precision.

The symmetric eigenproblem on `MᵀM` reuses the existing Jacobi
solver from `classification::pca::jacobi_eigen` (made
`pub(crate)` in v0.14.7) — single source of truth for the
algorithms-crate symmetric eigensolver across PCA, PCA
pansharpening, and now MAD.

### Tests

11/11 tests in `imagery::mad::tests` pass:

- **Numerical-kernel tests**: Cholesky roundtrip on a 2×2 SPD
  matrix, Cholesky rejection on a non-positive-definite matrix,
  triangular-solve roundtrip, χ²(k) CDF at known values
  (`χ²(2)` at `x=2` matches `1 − e⁻¹`).
- **MAD invariants**: `T1 == T2` yields MAD variates `< 1e-9`
  and all canonical correlations `≈ 1.0`; the planted-change
  test plants a 4×4 high-DN block into T2's band 1 (on a
  20×20 two-band scene with linearly independent bands) and
  asserts the mean `|MAD_1|` inside the block is more than 3×
  the outside mean.
- **Validity**: canonical correlations stay in `[0, 1]` under
  deterministic noise; NaN in any input propagates to NaN in
  every MAD variate.
- **IR-MAD**: converges within 15 iterations on the planted-
  change scenario and the per-pixel no-change probability is
  significantly lower inside the change block than outside.
- **Error paths**: mismatched band counts and empty inputs
  reject cleanly.

### Backlog status

The 2026-06-06 OTB-deepening survey is now substantively
complete: J, K, L, M, N all shipped. **Remaining backlog**: O
(mosaic seams + color balance — polish on the existing
composite pipeline). I (3D Tiles export) remains trigger-driven
pending a Cesium-user request.

## [0.14.8] - 2026-06-08

Patch release. Closes a gap surfaced during the v0.14.7 pansharpening
validation: there was no native way to package multiple
single-band outputs as a single multi-band GeoTIFF for visualization
in QGIS / ArcGIS. Until now the workaround was an external
`rasterio` / `gdal_translate` round-trip.

### Added

- **`core::io::write_geotiff_multiband`** — new native writer for
  multi-band GeoTIFFs. Generic over `RasterElement`. Supports 1, 3
  or 4 bands (`Gray32Float`, `RGB32Float`, `RGBA32Float`); for
  `N > 4` the function returns a clear error pointing to the
  GDAL backend. All band rasters must share shape; GeoTIFF metadata
  (CRS, transform, nodata) is inherited from `bands[0]`. Per-band
  values are cast to `f32` and interleaved pixel-by-pixel
  (chunky planar config).

- **`encode_multiband_image::<CT>`** — internal generic helper
  parameterised over the tiff crate's `ColorType` trait, so the
  same GeoTIFF-tag plumbing (scale, tiepoint, geokey, nodata)
  serves Gray / RGB / RGBA. Single source of truth for the tag
  emission across band counts.

- **CLI: `surtgis imagery stack <OUTPUT> --band <PATH> [--band ...]`**
  — stacks 1, 3 or 4 single-band rasters into a multi-band
  GeoTIFF. Order of `--band` flags determines band order in the
  output (e.g. pass R, G, B for a standard RGB stack).

### Performance note

The validation pipeline (which previously used `rasterio` to
stack the per-band pansharpening outputs) now uses the native
`stack` command. Wall time for a 1.93 M-cell 3-band stack:
**~90 ms** end-to-end (read 3 single-band TIFFs + interleave +
write 3-band TIFF), comparable to the `rasterio` round-trip
within measurement noise.

### Tests

5 new tests in `core::io::native::tests`:
- `multiband_rgb_roundtrip` — round-trip 3 ramp bands, decode the
  written file with the `tiff` crate directly, assert
  `SamplesPerPixel == 3`.
- `multiband_rgba_writes_four_samples` — same for 4 bands.
- `multiband_rejects_unsupported_band_count` — passing 2 bands
  produces a clear error message mentioning the allowed counts.
- `multiband_rejects_mismatched_shapes` — bands with different
  dimensions error out.
- `multiband_preserves_crs_and_transform` — write a 3-band RGB
  stack with `EPSG:32719` and a UTM-like geotransform; inspect the
  raw GeoTIFF tags (33550 scale, 33922 tiepoint, 34735 geokey
  directory) and assert each round-trips.

### Backlog status

Survey 2026-06-06 remains: G ✓, H ✓, I trigger-driven, J ✓, K ✓,
L ✓, M ✓. The stack writer is a foundation-layer enabler — not a
ROADMAP item by itself, but a precondition for cleaner CLI demos
of every multi-band algorithm shipped in J–M.

## [0.14.7] - 2026-06-08

Patch release. Advances **ROADMAP item M** ("Pansharpening") from
the 2026-06-08 OTB-survey backlog. Ships three classical
pansharpening algorithms covering the practical spread: a
spectral-ratio method (Brovey), a covariance-based method (PCA),
and a Gram-Schmidt orthogonalisation method (Laben & Brower 2000).
All operate on arbitrary band counts and follow a common contract.

### Added

- **`pansharpening::brovey`** — Brovey transform (Gillespie et al.
  1987). `out_b = MS_b · pan / mean(MS)`. Fast, simple, can
  oversaturate radiometric values when synthetic and real pan
  differ strongly.

- **`pansharpening::pca_pansharpen`** — PCA pansharpening (Chavez
  et al. 1991). Builds the covariance matrix of the MS bands,
  diagonalises it with the shared Jacobi solver from
  `classification::pca::jacobi_eigen` (now `pub(crate)`),
  histogram-matches the pan to the first PC, and back-projects.
  Works for any number of bands.

- **`pansharpening::gram_schmidt`** — Gram-Schmidt pansharpening
  (Laben & Brower 2000, US patent 6,011,875 expired January 2018,
  now public domain). Builds the centred Gram-Schmidt sequence
  `(P_lr, MS_1, ..., MS_B)`, records the regression coefficients
  `φ_{k,i}`, substitutes the histogram-matched pan into the first
  GS slot, and inverts. The same `φ` coefficients are used in
  the forward and inverse passes — that's the elegant property
  that makes the substitution clean.

- **CLI: `surtgis imagery pansharpen`** with three subcommands:
  - `brovey --pan PATH --band PATH [--band ...] --output-dir DIR`
  - `pca --pan PATH --band PATH [--band ...] --output-dir DIR`
  - `gram-schmidt --pan PATH --band PATH [--band ...] --output-dir DIR`
  Each writes one `<prefix>_band<NN>.tif` per output band into
  `output-dir`.

### Contract

All three functions take `pan: &Raster<f64>` and `ms: &[&Raster<f64>]`
with **the MS bands already upsampled to pan resolution** (upstream
caller's responsibility — use `vector::resample` or any other
bilinear/cubic upsampler). They return `Vec<Raster<f64>>` of the
same length as `ms`. Pixels where any input is NaN propagate to
NaN in every output band; output `nodata` is set to `Some(NaN)`.

### Internal change

`classification::pca::jacobi_eigen` is now `pub(crate)`. PCA
pansharpening reuses it instead of duplicating the symmetric-matrix
eigensolver — single source of truth for the numerical kernel.
Public API of `classification::pca` is unchanged.

### Tests

- **Brovey**: pan-equal-synth preserves MS bit-for-bit, pan-doubled
  doubles every output, NaN propagation, zero-synth guard,
  empty-bands and mismatched-shape errors.

- **PCA**: pan-matching-PC1 yields near-lossless reconstruction
  (≤ 5 units mean-abs drift on a 4×4 gradient test), NaN
  propagation, empty/mismatched-shape errors.

- **Gram-Schmidt**: pan-equal-synth recovers MS at 1e-9 tolerance
  (the deepest correctness check — pins the orthogonalisation +
  inversion math), per-band mean preservation property
  (centred-pan injection has zero mean by construction), NaN
  propagation, empty/mismatched-shape errors.

15/15 pansharpening tests pass.

### Backlog status

Survey 2026-06-06 status after this release: G ✓, H ✓, I
trigger-driven, J ✓ (v0.14.4), K ✓ (v0.14.5), L ✓ (v0.14.6),
**M ✓** (this release). Remaining: N (MAD / IR-MAD), O (mosaic
seams + color balance).

## [0.14.6] - 2026-06-08

Patch release. Advances **ROADMAP item L** ("Radiometric
calibration chain") from the 2026-06-08 OTB-survey backlog. Ships
the pure-math primitives for DN → reflectance conversion of
Landsat 8/9 and Sentinel-2, plus a simplified DOS1 atmospheric
correction. Metadata parsing (`MTL.txt`, `MTD_MSIL1C.xml`) is
intentionally out of scope — the existing STAC pipeline already
exposes the calibration coefficients in item properties and can
pass them straight through.

### Added

- **`imagery::dn_to_toa_landsat`** — Landsat 8/9 Collection 2
  Level-1: `ρ_TOA = (M_p · DN + A_p) / sin(SUN_ELEVATION)`. Caller
  supplies `M_p`, `A_p`, `sun_elevation_deg` from the MTL file.
  USGS Landsat 8/9 C2 L1 Data Format Control Book reference.

- **`imagery::dn_to_surface_reflectance_landsat_c2`** — Landsat
  Collection 2 Level-2 with the fixed USGS coefficients
  (`ρ = 2.75e-5 · DN − 0.2`). `DN == 0` is treated as "fill" per
  USGS spec and emitted as NaN.

- **`imagery::dn_to_reflectance_s2`** — Sentinel-2 L1C TOA or
  L2A BOA: `ρ = (DN + offset) / quantification_value`. Default
  params (`quantification = 10000`, `offset = 0`) work for
  pre-baseline products. For PSD baseline 04.00+ (post
  2022-01-25) harmonised products pass `offset = −1000`.

- **`imagery::dos1`** — simplified per-band dark-object
  subtraction (Chavez 1988). Estimates path radiance as the
  configurable quantile of finite cells (default `0.001` — the
  0.1 % darkest pixel, robust to sensor artefacts), subtracts it,
  clamps to non-negative. Full Chavez 1988 DOS1 with `E_SUN`
  rescaling is out of scope — chain with `dn_to_toa_landsat` /
  `dn_to_reflectance_s2` for an equivalent effect.

- **CLI: `surtgis imagery calibrate`** with four subcommands:
  - `landsat-toa --mult M --add A --sun-elevation DEG`
  - `landsat-sr-c2` (no params — fixed C2 coefficients)
  - `s2 [--quantification 10000] [--offset 0]`
  - `dos1 [--quantile 0.001]`

All calibrators preserve NaN cells, set output `nodata` to
`Some(NaN)`, and use the rayon-parallel per-pixel pattern shared
across the imagery module.

### Tests

- **3 hand-computed reference values**:
  - Landsat TOA: `M=2e-5, A=-0.1, elev=60°, DN=10000 →
    ρ = 0.1 / sin(60°) ≈ 0.11547` (1e-12 tolerance)
  - Landsat C2 SR: `DN=20000 → ρ = 0.35` (1e-12 tolerance)
  - S2 TOA: `DN=2500, q=10000 → ρ = 0.25` (1e-12 tolerance)
  - S2 post-baseline: `DN=2500, q=10000, offset=-1000 → ρ = 0.15`
    (1e-12 tolerance)
- NaN passthrough on all four calibrators.
- Sun-elevation domain check, quantification > 0 check.
- DOS1 invariants: dark cell → 0, monotonicity preserved across
  the raster, NaN passthrough, all-NaN raster errors cleanly.

12/12 calibration tests pass.

### Backlog status

Survey 2026-06-06 status after this release: G ✓, H ✓, I
trigger-driven, J ✓ (v0.14.4), K ✓ (v0.14.5), **L ✓** (this
release). Remaining: M (pansharpening), N (MAD / IR-MAD), O
(mosaic seams + color balance).

## [0.14.5] - 2026-06-08

Patch release. Advances **ROADMAP item K** ("Image segmentation —
SLIC + Felzenszwalb-Huttenlocher") from the 2026-06-08 OTB-survey
backlog. Ships both algorithms with multi-band support and chains
cleanly into the existing zonal-statistics pipeline.

### Added

- **`segmentation::slic`** — new module. SLIC superpixels
  (Achanta et al. 2012). Multi-band input (`&[&Raster<f64>]`),
  per-band [0, 1] normalisation so the conventional `compactness`
  range (m ≈ 10) works regardless of input units. Each cluster
  centre searches only its `2S × 2S` window, keeping the algorithm
  linear in pixel count. Optional 4-connectivity post-pass merges
  small disconnected islands into the largest adjacent component.
  Output: dense `1..=N` labels in `Raster<i32>`; NaN pixels and
  output nodata sentinel = `0`.

- **`segmentation::felzenszwalb`** — new module. Graph-based
  segmentation (Felzenszwalb & Huttenlocher 2004) over an
  8-connected pixel graph with edge weight = Euclidean distance
  between multi-band feature vectors. Union-Find with size + Int(C)
  tracking; merge condition `w ≤ min(Int(C₁) + k/|C₁|, Int(C₂) +
  k/|C₂|)`. Optional `min_size` post-pass merges components below
  threshold into their cheapest neighbour. Output convention
  matches SLIC.

- **CLI: `surtgis segmentation slic <OUTPUT> --band <PATH>
  [--band ...] [-n N] [-m M] [--max-iter N] [--no-connectivity]`**
  — repeated `--band` flag for multi-band input.

- **CLI: `surtgis segmentation felzenszwalb <OUTPUT> --band <PATH>
  [--band ...] [-k SCALE] [--min-size N]`** — same multi-band
  convention as `slic`.

### Tests

- **`integration_tests::slic_then_zonal_statistics_recovers_per_segment_means`**
  — chains `slic` → `statistics::zonal_statistics` on a
  half-bright/half-dark raster and asserts every per-segment mean
  lands at one of the two underlying values (no boundary-straddling
  segments). Validates the label-convention contract (`1..=N`,
  zone 0 = nodata) between segmentation and downstream tools.

- **`integration_tests::felzenszwalb_then_zonal_statistics_recovers_two_zones`**
  — same chain for Felzenszwalb; asserts exactly two zones with
  per-segment means `{0, 100}`.

- **SLIC tests** (6 new): uniform-raster grid recovery, two-blob
  separation at low compactness, multi-band shape preservation,
  NaN sentinel propagation, mismatched-shape error, empty-bands
  error.

- **Felzenszwalb tests** (6 new): flat raster → single segment,
  two distinct regions → exactly two segments, `min_size`
  post-pass absorbs singletons, NaN sentinel propagation,
  multi-band sanity check, mismatched-shape error.

14/14 segmentation tests pass.

### Label-convention contract

Both segmentation algorithms emit `1..=N` labels with `0` as
nodata, matching `landscape::connected_components` and the
`statistics::zonal_statistics` contract (which treats zone `0` as
nodata). This makes the chain `segmentation → zonal_statistics →
per-segment band statistics` a one-liner.

### Backlog status

Survey 2026-06-06 status after this release: G ✓, H ✓, I
trigger-driven, J ✓ (v0.14.4), **K ✓** (this release).
Remaining: L (radiometric calibration), M (pansharpening), N
(MAD / IR-MAD), O (mosaic seams + color balance).

## [0.14.4] - 2026-06-08

Patch release. Opens **ROADMAP item J** ("Texture/imagery deepening
toward Orfeo ToolBox parity"). Adds Local Binary Patterns (Ojala
2002), a single-pass multi-feature GLCM, an analytical reference
test that pins the GLCM math to hand-computed values, and the
matching CLI surface.

### Added

- **`texture::lbp`** — new module. Local Binary Patterns (Ojala,
  Pietikäinen & Mäenpää 2002) over the 3×3 ring of each pixel
  (P=8, R=1). Two variants:
  - `LbpVariant::Standard` — raw 8-bit code (0..=255), neighbours
    ordered clockwise from the top-left. Bit i is set when
    neighbour i ≥ centre.
  - `LbpVariant::RotationInvariantUniform` — Ojala riu2. For
    uniform patterns (≤2 circular bit transitions): the popcount
    of the code (0..=8). For non-uniform patterns: P+1 = 9.
    Collapses all rotations of a uniform pattern to a single
    value, the canonical feature for rotation-invariant
    classification.
  Border pixels and pixels with any NaN in the 3×3 neighbourhood
  are written as NaN. Output `nodata` metadata is set to NaN.
  Public API: `lbp(&Raster<f64>, LbpParams) -> Result<Raster<f64>>`.

- **`texture::haralick_glcm_multi`** — new entry point. Computes
  N GLCM features in a single pass by building the co-occurrence
  matrix once per pixel window and evaluating every requested
  feature on it. The GLCM construction dominates per-pixel cost,
  so requesting all 6 features runs ~6× faster than calling
  `haralick_glcm` six times. The existing `haralick_glcm` is a
  thin wrapper around the multi-pass entry point — behaviour is
  unchanged.

- **CLI: `surtgis texture lbp <INPUT> <OUTPUT> [--variant
  standard|riu2]`** — exposes LBP from the command line.

- **CLI: `surtgis texture glcm-all <INPUT> <OUTPUT_DIR> [--radius
  N] [--levels N]`** — computes all 6 Haralick textures in one
  pass and writes them as `glcm_{energy,contrast,homogeneity,
  correlation,entropy,dissimilarity}.tif` under `OUTPUT_DIR`.

### Tests

- **GLCM analytical reference**: hand-computed normalised GLCM on
  a 3×3 binary raster (`reference_binary_3x3`) pinning all 6
  Haralick features against analytical values (closed-form
  features at 1e-12 tolerance, entropy and correlation at 1e-4).
  This is the first regression test that catches subtle math
  drift independently of cross-pixel consistency checks.

- **GLCM multi vs per-feature equivalence**: asserts the
  multi-pass output equals `haralick_glcm` cell-by-cell on a
  gradient raster at 1e-12 tolerance.

- **LBP tests** (8 new): all-brighter / all-darker neighbourhoods,
  known clockwise pattern, riu2 uniform/non-uniform / rotation
  invariance, NaN propagation, border-NaN output, raster-size
  error, and a unit test on the circular bit-transition helper.

20/20 texture tests pass. The new `multi` entry point is the
single source of truth for the GLCM math; `haralick_glcm` and
`haralick_glcm_multi` share it.

### Backlog status

Survey 2026-06-06 status after this release: G ✓, H ✓, I backlog
(3D Tiles, trigger-driven), **J in progress** (texture +
multi-feature + LBP shipped; still to land in later patches:
GLCM-vs-scikit-image cross-validation, more texture features —
LBP-TOP, GLRLM, GLSZM — as user demand surfaces).

## [0.14.3] - 2026-06-07

Patch release. Closes **ROADMAP item G** ("Martini RTIN terrain
mesher", backlog with pickup-trigger "paper figure has flat regions
wasting triangles"). After this release the original 2026-06-06
survey backlog is down to one item: I (3D Tiles export), still
backlog pending a Cesium-user trigger.

### Added

- **`relief_3d::martini`** — new module. Port of the Mapbox Martini
  algorithm (Agafonkin 2019, <https://github.com/mapbox/martini>).
  Adaptive triangulation of heightmaps by curvature: more triangles
  where the surface bends, fewer on flat regions. Three building
  blocks:

  - `Martini::new(grid_size)` — precompute the per-triangle
    coordinate table for a `(2^n + 1) × (2^n + 1)` grid. `O(N²)`.
    Reuse across many tiles of the same grid size.
  - `Martini::tile(heights)` — build the error pyramid in `O(N²)`,
    bottom-up.
  - `Tile::mesh(max_error)` — extract a triangle mesh whose
    worst-case vertical error is bounded by `max_error`. Smaller
    error → more triangles; larger → fewer.

- **`relief_3d::lod::MartiniMeshParams`** + **`QuadtreeMesh::from_dem_martini`**
  — drop-in alternative to `from_dem` that emits one Martini-meshed
  `ChunkLod` per chunk instead of stride-decimated LOD levels. Same
  skirts, vertex compression (`VertexC`), and `LodPool` lazy upload
  as the quadtree path; the render pipeline is unchanged. `lod_levels`
  is set to 1 on the returned mesh (Martini's error metric is
  already curvature-adaptive — distance-band LOD on top of it would
  be redundant).

  Default `MartiniMeshParams { chunk_cells: 64, max_error: 0.002 }`
  — same chunk size as the quadtree default, error tuned for DEMs
  normalised to `[0, 0.45]` scene units (≈ 0.5 % of the vertical
  range).

### Changed

- **`QuadtreeMesh::select()`** now clamps the chosen LOD index to
  `chunk.lod_data.len() - 1`. The quadtree path was unaffected
  because every chunk had the same `lod_levels`; the Martini path
  needs the clamp so a `select_lod` choice of band 2 or 3 doesn't
  panic when the chunk only owns LOD 0.

### Verified

- `cargo test --release -p surtgis-relief-3d`: 22/22 green (was 15
  pre-sprint; +5 Martini core + 2 integration).
- `cargo build --release -p surtgis-relief-3d` clean.
- Flat 129² DEM, 4 chunks: quadtree LOD 0 = 32 768 triangles vs
  Martini = ≤ 3 200 triangles. **>10× reduction on flat regions**
  — exactly the use case documented in the ROADMAP pickup trigger.
- Bumpy DEM at `max_error = 0`: Martini reproduces the quadtree
  LOD 0 grid within ±50 %.

### Constraints / known limits

- `chunk_cells` must be a power of two (Martini RTIN requirement).
  Default 64 is the natural fit.
- DEMs whose side isn't a multiple of `chunk_cells` have their rim
  chunks fall back to the stride-1 quadtree surface mesh. Internal
  chunks Martini-adaptive.
- Build time slower than `from_dem` — the error pyramid + tree walk
  is `O(N²)` per chunk. Acceptable for static-camera paper figures
  and headless renders; not ideal for very large DEMs where stream-
  load time dominates.

### ROADMAP status after v0.14.3

  - ~~G. Martini RTIN~~ — **done** with this release.
  - ~~H. TopoToolbox channel network depth~~ — done in v0.14.2.
  - I. 3D Tiles export — backlog, pickup trigger: a user with a
    Cesium pipeline asks for it.

## [0.14.2] - 2026-06-07

Patch release. Closes **ROADMAP item H** ("TopoToolbox-style channel
network depth") which was marked *partially done* in the 2026-06-06
survey. Two additive phases land in `surtgis-algorithms::fluvial`;
no breaking changes; existing API surface preserved.

### Added — Phase 1 (PR #22)

- **`KsnSegment.ksn_ci: (f64, f64)`** — 95 % CI on `ksn_mean` from
  a deterministic percentile bootstrap over the segment's per-cell
  ksn values.
- **`KsnParams.bootstrap_n: usize`** (default 200) and
  **`KsnParams.seed: u64`** (default 42). Mirrors the
  `concavity_index` recipe — `hash(seed, segment_id, boot_k, cell_k)`
  generates resampling indices. `bootstrap_n = 0` disables the CI;
  it then equals `(ksn_mean, ksn_mean)`, preserving legacy behaviour.
- **`fluvial::long_profile`** — new module. Walks each outlet
  upstream along the largest-area path at every confluence, emits
  per-node `(coord, distance_from_outlet_m, elevation, area_m2,
  chi, ksn)`. χ and ksn are passed in as **optional rasters** —
  caller computes them with whatever θ_ref / smoothing-window choices
  they want; the extractor stays agnostic.
  
  New types: `LongProfile`, `LongProfileNode`, `LongProfileParams`,
  `LongProfileError`. Re-exported at `fluvial::`.

### Added — Phase 2 (PR #23)

- **`fluvial::swath_profile`** — new module. Standard TopoToolbox
  swath: densify a polyline baseline to `step_along_m` spacing,
  cast perpendiculars at every vertex, sample the raster within
  `±half_width_m` at `step_cross_m` steps, emit per-bin
  `min / max / mean / median / p25 / p75 / n_samples`.

  Baseline is caller-supplied — works equally for `LongProfile`
  nodes (`.iter().map(|n| n.coord).collect()`), fault traces, hand-
  picked transects, etc.

  New types: `SwathProfile`, `SwathStats`, `SwathParams`,
  `SwathError`. Re-exported at `fluvial::`.

- **`fluvial::export`** — new module. CSV / JSON writers for the
  four data products:

  | Product | CSV | JSON |
  |---------|-----|------|
  | `LongProfile` | row per node, `profile_id` groups outlets | hierarchical, nested `nodes` array |
  | `SwathProfile` | row per bin | row array |
  | `KsnResult` segments | row per segment + `geometry_wkt` LINESTRING | row array with nested coords |
  | χ raster | row per finite cell | (use the CSV) |

  The core types stay free of `serde` derives — wrapper structs in
  `export.rs` own the serialisation. Adds `serde_json` and `csv`
  to `surtgis-algorithms` dependencies.

  Free functions: `write_long_profiles_csv`, `write_long_profiles_json`,
  `write_swath_csv`, `write_swath_json`, `write_ksn_segments_csv`,
  `write_ksn_segments_json`, `write_chi_csv`. All take any
  `impl Write` so callers can stream to files, buffers, gz wrappers,
  whatever.

### Verified

- `cargo test --release -p surtgis-algorithms fluvial`: 42/42 green
  (was 34 pre-sprint; +8 new tests across Phase 1 and Phase 2).
- `cargo build --release --workspace`: clean.

### Deferred and rule-outs

The 2026-06-06 ROADMAP survey listed several follow-up items under
H. Status now:

  - **Bootstrap CI on ksn** — done (Phase 1).
  - **Long-profile extractor** — done (Phase 1).
  - **Swath profiles** — done (Phase 2).
  - **CSV/JSON export** — done (Phase 2).
  - **Knickpoint detection** — already shipped pre-sprint
    (Neely et al. 2017 KZP variant).
  - **Divide migration** — already shipped pre-sprint
    (Whipple/Forte/Willett 2017).
  - **Per-tributary profile walker convenience helper** —
    deferred. Callers can iterate confluences and call
    `long_profile` themselves; the convenience wrapper isn't a
    blocker.
  - **In-Rust figure generators** — **out of scope**. Users will
    re-plot the data in matplotlib / ggplot2 / R for paper-grade
    figures anyway; the CSV / JSON export is what they actually
    need.

After this release ROADMAP item H moves from *partially done* to
**done**. See `ROADMAP.md` for the updated entry.

## [0.14.1] - 2026-06-06

Patch release. Closes **M4** of `SPEC_SURTGIS_RELIEF_P4.md` — the
CLI `relief-3d` headless command gains a `--lod` flag that routes
through the quadtree + `LodPool` pipeline established by M1–M3.
Default path unchanged; opt-in for big DEMs.

After this release P4 is complete: M0 (spec) + M1 (native spike) +
M2 (skirts) + M3 (WASM browser) + M4 (CLI headless).

### Added

- **`surtgis-relief-3d::headless::render_to_rgba_lod(dem, texture, cfg)`**.
  Public entry mirroring `render_to_rgba`. Builds a `QuadtreeMesh`
  from the DEM (using `LodParams::default`) and renders via a 768 MB
  GPU pool (384 MB vertex + 384 MB index). Browser still uses 192 MB
  because the WebGL2 single-buffer cap binds there; headless has no
  such cap so we size aggressively to handle 10 K DEMs without
  overflow.

- **`surtgis relief-3d --lod`**. New CLI flag, default `false`. Help
  text points users at the use case: DEMs ≥ 3 K side where the
  default single-buffer upload would blow the adapter's max buffer
  size.

  ```bash
  # 10 K × 10 K DEM (100 M cells), default path is infeasible
  surtgis relief-3d big_dem.tif out.png \
      --width 1280 --height 720 --colormap imhof1 --lod
  ```

### Verified

- 1 K DEM (1000×1000): non-LOD 0.35 s, LOD 0.67 s. The LOD path is
  slower on small DEMs because of the quadtree build + per-chunk
  batching overhead, which is the expected trade-off. The output
  is visually identical.
- 10 K DEM (10000×10000, 100 M cells): non-LOD path infeasible
  (~3.2 GB single vertex buffer would blow every consumer GPU's
  `max_buffer_size`). LOD path produces a 1280×720 PNG in 30 s —
  most of which is the 2D `sphere_shade` recipe on 100 M cells in
  a single thread, not the LOD render itself.

### Deferred to a later patch

- CLI knobs for `chunk_cells` / `distance_bands`. 20 K+ DEMs may
  hit the 768 MB pool ceiling and need tighter bands or smaller
  chunks; if anyone trips it in practice we add the flags then.
- Auto-sized pool based on `mesh.cpu_bytes()` worst case.
- Screen-space-error LOD metric (polish; the distance-band metric
  is well-tuned in practice).

## [0.14.0] - 2026-06-06

Minor release. **Quadtree LOD lands in `surtgis-relief-3d`**, closing
the last named rayshader-gap that had measurable user impact:
production-scale DEMs (4 K × 4 K = 16 M cells) now render fluidly on
native ≥60 FPS, and load + render in WebGL2 browsers without
exceeding the 256 MB single-buffer cap. After this release the only
honest "rayshader wins" line is path-tracing (out of scope, will
stay out — use `rayrender` for that figure).

Implements M0–M3 of `SPEC_SURTGIS_RELIEF_P4.md`. M4 (CLI headless
path with LOD) is deferred to v0.14.1.

### Added

- **`surtgis_relief_3d::lod`** — quadtree LOD pipeline:
  - `QuadtreeMesh::from_dem(dem, vertical_exaggeration, params)`
    subdivides a DEM into `chunk_cells × chunk_cells` chunks and
    builds per-chunk per-LOD self-contained vertex + index buffers.
    LOD k uses stride `2^k`.
  - `LodParams { chunk_cells: 64, lod_levels: 4,
    distance_bands: [0.6, 1.8, 5.0] }` (tuned on a synthetic 4 K
    spike; a screen-space-error metric would be a polish follow-up).
  - `Aabb` + Gribb–Hartmann frustum extraction + 8-corners-vs-6-planes
    culling.
  - `QuadtreeMesh::batch_visible(view_proj, camera_pos, params, frame)`
    culls, selects a LOD per chunk, and fills a `FrameUpload` (vertex
    + index scratch vecs + draw commands). Cache hit when the visible
    set is identical to the previous frame; the upload is skipped
    entirely.
  - Skirts at every LOD edge — vertical strips dropping below the
    chunk's lowest vertex by `1.5 × chunk_y_span` so cracks at
    transitions between different LOD levels stay hidden.

- **`crate::VertexC`** — 16-byte compressed vertex (snorm16x4 position,
  unorm16x2 UV, snorm8x4 normal). Halves GPU memory for the same mesh;
  `pipeline::build_pipeline` converts `Vertex` → `VertexC` once at
  upload time. The WGSL shader takes the snorm/unorm formats as
  decoded vec4<f32> and extracts `.xyz` from the packed inputs.

- **`LodPool`** — fixed-size ring buffers (96 MB vertex + 96 MB index)
  for lazy GPU upload. Per frame the pool's vertex + index buffers are
  refreshed via a single `write_buffer` call each, the visible-chunks'
  data pre-batched into scratch vecs by `batch_visible`. The GPU side
  never exceeds 192 MB regardless of DEM size; the full mesh
  (~990 MB for a 4 K DEM) lives in the WASM heap, which has a 4 GB
  budget.

- **Native viewer paths**:
  - `native::run_lod_viewer(mesh, params, texture, label)` and
    `native::run_lod_viewer_with_mode(..., mode)` accept a
    `QuadtreeMesh`. Mouse controls + damping + screenshot + help key
    work unchanged.
  - `crates/relief-3d/examples/spike_lod_4k.rs` generates a 4096²
    procedural DEM (16.78 M cells) and renders it via the LOD path.
    The §12.6 lesson at the spec level: the M1 acceptance must be
    measured at production-workload size, not `dem_filled.tif` which
    already passes at 60 FPS without any LOD work.

- **Browser viewer paths**:
  - `#[wasm_bindgen] fn run_relief3d_synthetic_lod_canvas(canvas_id,
    side, colormap, sun_az, sun_alt, shadows, ambient,
    vertical_exaggeration)` generates a procedural DEM in-WASM and
    runs the LOD pipeline. Avoids the GeoTIFF round-trip from JS for
    big synthetic test meshes.
  - `surtgis-demo/relief3d-wgpu.html` gains "Synthetic 2K + LOD" and
    "Synthetic 4K + LOD" buttons. The 4 K button forces
    `shadows = false, ambient = false` because those 2D recipes block
    the single-threaded WASM event loop for several minutes on 16 M
    cells; the 4 K path exists to validate the 3D rendering pipeline
    + memory budget, not the 2D recipe quality. The 2 K button keeps
    the full recipe.

### Acceptance

  - **Native** (M1+M2 bar): the 4 K spike sustains 58–60 FPS across a
    full orbit cycle, all 4096 chunks visible. The cache hit rate is
    ~95 %; rebuild frames stay sub-10 ms.
  - **Browser** (M3 bar): a 4 K DEM loads + renders in Chrome (ANGLE +
    WebGL2) under the 256 MB single-buffer cap. Frame rate scales
    with the visible-chunk count; on default camera the GPU pool
    consumption hovers around ~30 MB.

### Changed

- Workspace bump 0.13.1 → 0.14.0; inter-crate deps swept from `"0.13.1"`
  to `"0.14"` across `surtgis-core`, `surtgis-algorithms`,
  `surtgis-parallel`, `surtgis-cloud`, `surtgis-colormap`,
  `surtgis-relief`, `surtgis-relief-3d`.
- `pipeline::build_pipeline` now compresses incoming `Vec<Vertex>` to
  `Vec<VertexC>` before upload. Public API surface unchanged — the
  conversion is internal.
- `crates/relief-3d/shaders/relief.wgsl` vertex stage inputs change
  from `vec3<f32>` / `vec2<f32>` / `vec3<f32>` to `vec4<f32>` /
  `vec2<f32>` / `vec4<f32>` (snorm16x4 / unorm16x2 / snorm8x4 from
  Rust), with `.xyz` extraction on the packed inputs. Output and the
  fragment stage unchanged.

### Fixed

- **WebGL2 `drawElementsInstancedBaseVertex` panic**. The LOD path
  initially issued `pass.draw_indexed(range, base_vertex, ...)` with
  per-chunk non-zero `base_vertex`. WebGL2 doesn't expose
  `drawElementsInstancedBaseVertexBaseInstance`, so the GL backend
  panics. Fix: in `QuadtreeMesh::batch_visible`, rebase chunk-local
  indices to pool-absolute by adding the chunk's vertex offset at
  copy time, then call `draw_indexed` with `base_vertex = 0` always.
  Native (Vulkan/Metal/DX12) supports the base-vertex draw natively;
  the rebase costs ~few-ns per index on rebuild frames and is
  free on cache hits.

### Deferred to v0.14.1

- **M4 — CLI headless path** (`surtgis relief-3d --lod`). Same wgpu
  pipeline rendered offscreen via the existing headless path; needs
  the LOD pool sized aggressively for single-frame renders. ~2 days.
- **Screen-space-error LOD metric** instead of camera-distance bands.
  Polish.

## [0.13.1] - 2026-06-05

Patch release with a single, focused perf improvement: **5.66× faster
sky-view factor**, which propagates to ~5× faster `ambient_shade` in
the relief composite pipeline. Bit-equivalent to within f64 rounding
(max delta 2.9e-15 over 363090 cells on `dem_filled.tif`); no
behavioural change for downstream callers.

### Added

- `surtgis_algorithms::terrain::sky_view_factor_fast(dem, params)` — a
  hot-loop-optimised SVF that keeps the same `SvfParams`, output
  format, and NaN semantics as `sky_view_factor`. Three optimisations:
  - **Pre-computed integer step offsets** per direction. The Bresenham-
    style `.round()` that the reference implementation runs every
    iteration is hoisted out once per direction × step; the inner
    march becomes pure integer index arithmetic, which lets the
    autovectorisator keep up.
  - **`inv_dist[k]` table** for `1 / (k * cell_size)` — replaces a
    division in the hot loop with one multiplication, shared across
    every cell × direction.
  - **`sin²(atan(t)) = t² / (1 + t²)`** algebraic identity at the
    direction summary — skips one `atan` and one `sin` per
    direction per cell (5.8 M trig calls saved on `dem_filled.tif`
    with 16 directions).

  Four new unit tests cover endpoint behaviour, pit-vs-open
  ordering, bit-equivalence against the reference SVF on a synthetic
  bumpy DEM, and zero-radius / zero-directions rejection.

- `crates/algorithms/examples/bench_svf.rs` — head-to-head benchmark
  used to validate the ≥3× acceptance bar before committing the swap.

### Changed

- `surtgis_relief::ambient_shade` now calls `sky_view_factor_fast`.
  No public API change. Pipeline benchmark
  (`crates/relief/examples/render_relief.rs` on `dem_filled.tif`,
  radius=30):
  - `ambient_shade`: 6.36 s → 1.12 s (**5.7×**)
  - relief composite total: 6.6 s → 1.35 s (**4.9×**)

## [0.13.0] - 2026-06-05

Polish release bringing `surtgis-relief` / `surtgis-relief-3d` to a
"rayshader peer" on every axis except path-tracing and LOD adaptativo.
Closes M1, M2, M3 of `SPEC_SURTGIS_RELIEF_P3.md`; M4 (R wrapper) was
skipped mid-sprint with a documented post-mortem in spec §6.

This release jumps from 0.11.0 over 0.12.0. P2 (the `surtgis-relief-3d`
crate — native wgpu viewer + WebGL2 browser viewer + headless CLI
screenshot) shipped on `main` between the two but was never tagged.
Both P2 and P3 changes are included below.

### Added — `surtgis-relief-3d` (P2, retroactively v0.12.0)

- New workspace crate `crates/relief-3d` exposing a single wgpu
  pipeline (mesh + textured fragment + Lambertian per-fragment light)
  reachable from three frontends with one cfg-split layer:
  - **Native** — winit window via `run_viewer(vertices, indices,
    rgba_pixels, width, height, label)`. Mouse-drag rotate,
    right-drag pan, wheel zoom. Keyboard controls for sun azimuth /
    altitude, vertical exaggeration, and ambient term.
  - **Browser** — `run_relief3d_canvas(canvas_id, tiff_bytes,
    colormap, sun_az, sun_alt, shadows, ambient, vertical_exag)`
    `#[wasm_bindgen]` entry point. WebGL2 only (WebGPU is too
    unreliable on Firefox today). 2.6 MB WASM bundle. Demo page at
    `surtgis-demo/relief3d-wgpu.html`. Returns a `ReliefHandle` so
    JS sliders can retune the sun and exaggeration without
    re-running the 2D composite.
  - **Headless** — `surtgis relief-3d DEM.tif --output PNG` (CLI
    feature `relief-3d`) renders a 1920×1080 PNG without opening a
    window. Same wgpu pipeline; the surface target is a
    `wgpu::Texture` instead of a `Surface`. Output is copied through
    a row-aligned staging buffer and channel-swapped if the format
    requires it.

- Mesh primitives in `crates/relief-3d/src/mesh.rs`:
  - `from_dem(dem, vertical_exaggeration)` — grid mesh with normals
    computed from neighbour heights via central differences (one-
    sided at borders). Up-facing `(-dh/dx, 1, -dh/dz)` convention.
    NaN cells map to flat (zero height + up-pointing normal).
  - `grid_mesh(rows, cols, extent, height_fn)` + the M1-spike
    `cosine_test_heights` so the 1 M-vertex perf validation can run
    without a real DEM.

- Orbit camera with mouse-driven control in
  `crates/relief-3d/src/camera.rs`.

- Acceptance: 1024×1024 grid (1,048,576 vertices) renders at vsync-
  capped 60 FPS in the native spike. `dem_filled.tif` (570×637,
  363090 vertices) renders at 60 FPS sustained through the full
  pipeline (sphere shade + ray shade + ambient + texture upload +
  mesh upload), confirming the architecture scales to production
  workloads (spec §M1 explicit application of §12.6 lesson from
  the 2D spec).

### Added — P3 polish (this release)

- **Imhof-style palettes.** Eight new `ColorScheme` variants in
  `surtgis-colormap::scheme`: `Imhof1` (greens → straw → ochre →
  snow), `Imhof2` (alpine cool), `Imhof3` (desert-leaning), `Imhof4`
  (twilight purples), `Bw1` (smooth grayscale), `Bw2` (high-contrast
  grayscale with sharp mid-ridge), `DesertDry`, `Pastel`. All
  curated against `dem_filled.tif`; not bit-equivalent to rayshader's
  imhof1..4 (rayshader does not publish source values). `ALL` grows
  from 8 to 16; CLI parsers and WASM string parsers accept the new
  names (`imhof1`..`imhof4`, `bw1`, `bw2`, `desert`, `pastel`).

- **Atmospheric haze in the 3D shader.** Vertex shader passes a
  `linear_depth` varying (clip-space `w` under standard
  perspective). Fragment shader applies
  `mix(shaded, fog_color, density * smoothstep(near, far, depth))`.
  `Uniforms` grew to 144 B (added `fog_color: vec4` and
  `fog_range: vec4`). Density defaults to 0 so the output is bit-
  equivalent to pre-P3 unless turned on. New CLI flag
  `--haze <0..1>`. Native viewer keys: `H` toggles, `F`/`G`
  fine-tune. WASM gains `ReliefHandle.set_haze(density)`.

- **Water depth shading.**
  `surtgis-relief::water_depth(mask: &Raster<u8>) -> Raster<f32>` —
  8-connected Chebyshev distance transform via multi-source BFS,
  O(N), with the implicit off-grid border seeded as land so lakes
  touching the raster edge read depth 1 at the edge instead of
  measuring against the opposite shore. New
  `ReliefBuilder.add_water_depth(mask, scheme)` samples the scheme
  at `t = depth / max_depth`. Shore → light end (t ≈ 0); centre →
  dark end (t = 1). With `ColorScheme::Water` (white → cyan →
  navy), a synthetic 200 × 200 lake renders centre `(8, 48, 107)`,
  shore `(204, 235, 252)` — continuous gradient. The CLI
  `surtgis relief --water` now uses depth shading by default; the
  old binary `add_water` stays in the public API.

- **Native viewer UX polish.**
  - Camera damping with `τ = 80 ms` exponential smoothing. Mouse
    handlers still write to `camera`; `camera_smooth` lerps each
    frame with `factor = 1 - exp(-dt/τ)`. Azimuth wraps through the
    short arc so 5°→355° does not animate the long way around.
  - `?` (slash) prints a formatted keybindings table to stderr.
    Visual on-window overlay deferred behind a font dep.
  - `S` saves a timestamped PNG to cwd
    (`relief3d-<unix_secs>.png`). Surface usage gains COPY_SRC; the
    just-rendered frame is copied via `copy_texture_to_buffer` into
    a staging buffer before submit/present, then mapped, row-
    padding-stripped, and channel-swapped if the surface format is
    BGRA before going through `surtgis_colormap::rgba_to_png_bytes`.

### Skipped — P3 deliberate omissions

- **M3.4 GLB export.** `gltf` crate is ~50 KLOC of dep weight for a
  feature only a handful of users would touch. Deferred.
- **M4 R wrapper (`surtgisr`).** Skipped mid-sprint, see
  `SPEC_SURTGIS_RELIEF_P3.md` §6 for the ROI post-mortem. Short
  version: R users we'd capture already have rayshader working,
  and where we differentiate (browser, headless CI, Python) does
  not overlap with R.
- **Path-tracing (P3 non-goal).** Stays out. Use rayshader for
  photorealistic figures.
- **LOD adaptativo for DEMs ≥ 2K side.** P4 sprint candidate, not
  P3.

### Changed

- Workspace version bumped 0.11.0 → 0.13.0 (jumps 0.12.0).
- Inter-crate dependency declarations swept from
  `version = "0.11"` to `version = "0.13"` across `surtgis-core`,
  `surtgis-algorithms`, `surtgis-parallel`, `surtgis-cloud`,
  `surtgis-colormap`, `surtgis-relief`, `surtgis-relief-3d`.
- `surtgis-cli` gains a new `relief-3d` feature gate. `surtgis`
  CLI binary built without that feature lacks the `relief-3d`
  subcommand but is otherwise unchanged.
- `crates/relief-3d/src/shadow_ray.rs` and friends gain a cfg-split
  `map_rows()` helper so the WASM target builds without rayon
  (mirrors the `maybe_rayon` pattern from `surtgis-algorithms`).
- `crates/colormap/src/scheme.rs` depth-changed
  `wgpu::TextureFormat::Depth32Float` → `Depth24Plus` in the 3D
  pipeline to match the WebGL2 baseline.

## [0.11.0] - 2026-06-04

Minor release introducing **`surtgis-relief`** — a rayshader-style 2D
shaded-relief composite layer on top of the existing terrain primitives.
Single binary on the CLI, browser-runnable via WASM (categorically
unique vs rayshader, which is desktop R only), and importable from
Python as a numpy `(H, W, 4) uint8` array.

This release closes M1–M5 of the `SPEC_SURTGIS_RELIEF.md` handoff.
3D (P2) is intentionally out of scope and will land in a later minor.
A working Three.js + WASM preview lives in `surtgis-demo/relief3d.html`
to validate that the 2D textures hold up under 3D mesh display.

### Added

- **`surtgis-relief`** workspace crate. Public API:
  - `ray_shade(dem, &RayShadeParams)` — ray-traced cast shadows.
    `RayShadeParams::with_soft_shadow_altitude(azimuth_deg,
    low_alt_deg, high_alt_deg, n_samples)` matches rayshader's
    `anglebreaks = seq(low, high, by=1)` recipe. When every sun sample
    shares an azimuth, the implementation routes through an amortised
    fast path; with differing azimuths it falls back to per-sun
    ray-marches transparently.
  - `sphere_shade(dem, HillshadeParams)` — normal-based intensity
    layer, thin wrapper over `hillshade` forcing `normalized = true`.
  - `ambient_shade(dem, radius)` — sky-view-factor wrapper for ambient
    occlusion in `[0, 1]`.
  - `detect_water(dem, &WaterParams)` — heuristic water mask via
    flat-area connected components (8-neighbour flatness test, 4-CC
    union-find, min-area filter), returning `Raster<u8>`.
  - `ReliefBuilder` fluent compositor — `.base_colormap(scheme)` +
    `.add_shade()` / `.add_shadow()` / `.add_ambient()` (multiply
    blend) + `.add_water()` (alpha-over with scheme-sampled colour) +
    `.add_rgba_over()` (alpha-over arbitrary RGBA) → `.render()` →
    `RgbaImage`.

- **Two new ray-march primitives** in `surtgis-relief::shadow_ray`:
  - `cast_shadow_ray_mask` — per-cell early-exit ray-march, binary
    lit/shadow mask. Incremental position state (no per-step
    multiplications) + `unsafe get_unchecked`. ~3× faster per call
    than `horizon_angle_map`.
  - `horizon_tan_map` — full-radius march tracking
    `max_k (z(k) - z0) / dist(k)`. With pre-computed `inv_dist[k]` so
    the inner-loop tan is one multiply (no division). Shared-azimuth
    amortisation primitive: one call serves every altitude; each
    altitude is then an O(N) thresholding.

- **CLI `surtgis relief DEM.tif OUT.png`** — full composite to PNG.
  Flags: `--colormap`, `--sun-azimuth`, `--sun-altitude`, `--shadows`,
  `--soft N`, `--ambient`, `--water`, `--z-factor`, `--radius`.

- **WASM binding `relief_compute`** in `surtgis-wasm` — returns a raw
  RGBA `Vec<u8>` for direct canvas/WebGL upload.

- **Python binding `surtgis.relief_compute`** — returns an
  `(H, W, 4) uint8` numpy array.

- `crates/relief/examples/render_relief.rs` — end-to-end example.
- `crates/relief/examples/bench_vs_rayshader.rs` — M2 acceptance
  benchmark mirroring `benchmarks/rayshader_baseline.R`.
- `benchmarks/rayshader_baseline.R` — 5-rep + warmup R baseline on
  `dem_filled.tif`; results in `benchmarks/results/rayshader_baseline.csv`.
- `surtgis-demo/relief.html` and `surtgis-demo/relief3d.html` — 2D and
  3D in-browser demos.

### Performance

On `dem_filled.tif` (637×570, Andes, EPSG:32719) with the rayshader
anglebreaks recipe (azimuth 315°, 11 altitudes 40°–50°, radius 850):

| Component | Before amortisation | After amortisation |
|---|---|---|
| `ray_shade` median | 1.98 s | **0.19 s** (10.4×) |
| `sphere_shade` median | 0.06 s | 0.06 s |
| **TOTAL median** | 2.04 s | **0.26 s** |
| **vs rayshader 1.80 s** | 0.88× FAIL | **6.99× PASS** |

The amortisation insight (single-azimuth `horizon_tan_map` + N cheap
thresholdings) is what makes the WASM and Python `relief_compute`
calls interactive on real DEMs.

### Spec deltas

`SPEC_SURTGIS_RELIEF.md` claimed "no new terrain math". After
implementation that was wrong — three new primitives shipped
(`cast_shadow_ray_mask`, `horizon_tan_map`, `detect_water`). The
spec's §11 was preserved verbatim with a "this paragraph was wrong"
prefix; new §12 Reality check documents the perf trap with
`horizon_angle_map`, the outstanding `ambient_shade` follow-up
(~6.4 s, SVF-dominated), and the meta-lesson for the next handoff
spec: measure the production-workload configuration in the spike,
not the cheapest one.

### Changed

- Workspace version bump 0.10.4 → 0.11.0.
- Inter-crate dependency declarations swept from `version = "0.10"` to
  `version = "0.11"` across `surtgis-core`, `surtgis-algorithms`,
  `surtgis-parallel`, `surtgis-cloud`, `surtgis-colormap`,
  `surtgis-relief`.
- `surtgis-cli` and the `surtgis-wasm` / `surtgis-python` frontends
  pick up direct dependencies on `surtgis-relief`.
- `crates/relief/src/shadow_ray.rs` cfg-gates the `rayon` import on
  `cfg(not(target_arch = "wasm32"))` and routes through an internal
  `map_rows()` helper that is parallel on native and sequential on
  WASM. Mirrors the `maybe_rayon` pattern from `surtgis-algorithms`.

## [0.10.4] - 2026-06-02

Patch release that adds in-tree PNG output. Pre-M1 for the
`surtgis-relief` crate (see `SPEC_SURTGIS_RELIEF.md`); doing this in
`surtgis-colormap` rather than `surtgis-relief` so every crate that
produces an RGBA buffer (curvature previews, hypsometric maps, fluvial
GeoJSON-paired rasters, future relief composites) can save PNG without
pulling its own dependency.

### Added

- `RgbaImage` struct in `surtgis_colormap::encode` with the row-major
  RGBA pixel layout that `raster_to_rgba` already produces. Methods:
  `from_rgba`, `from_intensity` (single-channel `[0, 1]` raster →
  greyscale), `over` (alpha-over composite), `multiply` (multiply blend
  for shadows on a colored base).
- `RgbaImage::to_png_bytes()` and `RgbaImage::save_png(path)` for
  native PNG output. Standalone helpers `rgba_to_png_bytes(width,
  height, &[u8])` and `save_png(path, …)` are also re-exported at the
  crate root.
- `EncodeError` typed via `thiserror`; includes shape-mismatch,
  `image::ImageError`, and `std::io::Error` variants.

### Notes

- All PNG paths are gated on `cfg(not(target_arch = "wasm32"))`. The
  `image` crate is added as a workspace-target dependency under the
  same gate, so WASM builds stay lightweight. On WASM, consumers are
  expected to pass the raw RGBA buffer back to JS, where the canvas or
  Blob path encodes the image.
- No algorithm changes elsewhere; `surtgis-core`, `surtgis-algorithms`,
  `surtgis-parallel`, `surtgis-cloud`, `surtgis` (CLI) ship unchanged
  but bump in lockstep with the workspace version.

## [0.10.3] - 2026-05-26

Patch release that adds the benchmark suite for the `extract-patches`
subcommand. Companion-paper submission to *Computers & Geosciences*
("Compute-efficient preparation of training data for geospatial
foundation models in native Rust") cites this version as the
reproducibility anchor for §6 of the manuscript.

### Added

- `benchmarks/measure_memory_gfm_prep.sh` — peak resident-set
  measurement via `/usr/bin/time -v`. Writes
  `benchmarks/results/gfm_prep/memory.csv`.
- `benchmarks/verify_outputs_gfm_prep.sh` — SHA-256 hashes plus
  element-wise diff statistics on the single-timestamp comparable
  workload. Writes `output_verification.txt`.
- `benchmarks/run_gfm_prep_sweeps.sh` — scaling sweeps over point
  count, patch size, and timestamp count. Forces `LC_ALL=C` for
  locale-independent printf. Writes
  `benchmarks/results/gfm_prep/scaling.csv`.
- `benchmarks/run_gfm_prep_3way.sh` — 3-way comparison harness
  (SurtGIS vs naive Python vs InstaGeo-style xarray+rioxarray
  proxy). Writes `three_way.csv`.
- `benchmarks/bench_gfm_prep_instageo_style.py` — InstaGeo-style
  chip-extraction proxy that reproduces the
  `RasterDataPipeline.process_tile` inner loop on local data
  without installing the CC-BY-NC-SA-licensed `instageo` package.
- `benchmarks/measure_stac_latency.py` — one-off STAC query
  latency probe against Element 84 Earth Search v1.

### Notes

- All five new bench scripts and their committed result files
  (memory.csv, scaling.csv, three_way.csv, output_verification.txt)
  are the reproducibility anchors cited in the paper-gfm-prep
  submission. The paper's repository
  ([github.com/franciscoparrao/paper-gfm-prep](https://github.com/franciscoparrao/paper-gfm-prep))
  references these files by path; the v0.10.3 tag ensures the
  cited paths resolve.
- No algorithm changes vs v0.10.2. Same library functionality;
  only the benchmark suite expands.

## [0.10.2] - 2026-05-24

Patch release that fixes a silent-corruption bug in
`surtgis hydrology fill-sinks` when the input DEM contains NaN
cells that form a barrier between the physical raster border and a
valid interior region. This is the typical post-reprojection pattern:
WGS84 → UTM leaves the rotated corners as NaN, and earlier versions
of `fill-sinks` could not find drainage paths around the NaN
curtains, leaving interior valid cells stuck at `f64::MAX / 2.0 ≈
8.99e307`. Every downstream stage (flow-direction, flow-accumulation,
χ, ksn, knickpoints) then operated on garbage. The defensive
workaround — `surtgis clip --bbox` to a NaN-free interior — is no
longer required.

Surfaced during the Sprint 7 Smugglers Notch validation against
Perron & Royden (2013); the validation example now runs without the
clip step and produces R² = 0.82 on the main catchment as before.

### Fixed

- **`surtgis hydrology fill-sinks`** now treats NaN / nodata cells as
  drainage exits in the Planchon-Darboux init, matching the GIS
  convention (and the `priority_flood` implementation in the same
  crate). Concretely: interior cells 8-adjacent to a NaN/nodata
  neighbour are initialised to their DEM value, so they can act as
  drains for cells further in. NaN cells themselves are preserved in
  the output (no `inf` propagation, no `big_value` leak).
- **`fill-sinks` output nodata metadata** is now uniformly
  `Some(f64::NAN)` regardless of input sentinel. Explicit sentinel
  values (e.g. `-9999.0`) in the input are converted to NaN in the
  output for consistency with `priority_flood`.

### Added

- Three new unit tests for `fill-sinks` covering: interior NaN
  preservation with adjacent sink, NaN curtain at all four corners
  (synthetic analogue of reprojected UTM), and explicit
  sentinel-nodata-to-NaN conversion.
- Debug assertion that catches `big_value` leaks before they reach
  the output raster; no cost in release builds.

### Changed

- **`examples/smugglers_notch_validation/run_validation.sh`** drops
  the defensive `clip` step (steps renumbered 1–7 instead of 1–8).
  README updated to reflect the v0.10.2 fix.

## [0.10.1] - 2026-05-24

Patch release that fixes a real bug surfaced by the first external use
of the v0.10.0 fluvial module (Frente Puerto Aysén / Pangal AOI
analysis): the three vector outputs of `surtgis fluvial *` were
writing coordinates in the source projected CRS but omitting any CRS
declaration. Per RFC 7946 the absence of a `crs` member means WGS84,
so every standards-compliant client (geopandas, MapLibre, deck.gl,
QGIS via modern OGR) interpreted UTM metres as lat/lon and produced
garbage values.

### Fixed

- **`surtgis fluvial ksn --segments`**, **`fluvial knickpoints`**,
  **`fluvial divide-migration`** now reproject coordinates to WGS84
  (EPSG:4326) before serialisation by default. Output is RFC 7946
  strict — no `crs` member, coordinates interpreted as lat/lon. Works
  unmodified with `geopandas.read_file()`, MapLibre, deck.gl, and
  modern QGIS workflows.

### Added

- **`--keep-crs` flag** on the three vector-output subcommands
  preserves the source raster's CRS in the GeoJSON output and declares
  it via a legacy GeoJSON 2008 `crs` member naming the EPSG. Use this
  when you need submetre precision preserved (scientific analysis,
  cross-tool comparison against QGIS / R sf / OGR-modern). Non-strict
  RFC 7946 but understood by all real GIS tooling.

### Implementation notes

Shared helpers `to_wgs84`, `project_coord`, `crs_member`,
`feature_collection_json`, `raster_epsg` at the top of
`crates/cli/src/handlers/fluvial.rs` (mirrors the pattern from
`stac_writer.rs` shipped in v0.9.0). Same proj4rs path under the
`projections` feature flag; fallback when projection fails preserves
source coordinates rather than failing the command.

Validated end-to-end on `fbm_1000_raw.tif` (EPSG:32719): same 3037
knickpoints in both modes; default emits valid Patagonia lon/lat,
`--keep-crs` emits UTM metres with explicit `urn:ogc:def:crs:EPSG::32719`.
geopandas roundtrip confirms `crs=EPSG:4326` with sensible bbox.

## [0.10.0] - 2026-05-23

Headline: closes the **fluvial-tectonic morphometry spec** —
`docs/SPEC_morfometria_fluvial_tectonica.md` — that Dr. Paulo Quezada
(LAMIR/UFPR + UDD) contributed for the Frente Puerto Aysén project.
Adds the five canonical metrics of tectonic geomorphology as a new
`crates/algorithms/src/fluvial/` submodule, all reachable from a single
binary as `surtgis fluvial <sub>`.

### Added — `crates/algorithms/src/fluvial/`

- **`chi-transform`** (Perron & Royden 2013): base-level reference
  distance χ, the path integral of `(A₀/A(x))^θref`. BFS upstream from
  every outlet on a `StreamGraph` built from the binary stream raster +
  D8 flow_dir. Riemann-sum convention matching TopoToolbox 2 for
  bit-for-bit parity.
- **`channel-steepness` (`ksn`)** (Wobus 2006): channel-following slope
  `S = (z_up − z_down)/dx_along_channel`, raw `ksn = S · A^θref`,
  smoothed over a moving window (default 500 m) along the network with
  main-stem traversal at confluences. Optional `--segments` flag emits a
  LineString GeoJSON of per-segment averages.
- **`knickpoints`** (Neely 2017): per-segment χ–z profile + 1-D TVD
  denoising (inline Condat 2013, ~80 LOC; the `tvr` crate that the spec
  recommended doesn't exist on crates.io) + non-uniform 3-point
  curvature stencil + magnitude / polarity classification (concave =
  decreasing slope downstream → likely lithology; convex = increasing
  slope downstream → likely transient/tectonic). Confluence buffer to
  suppress edge artefacts. GeoJSON Points + optional categorical raster.
- **`concavity`** (Perron & Royden 2013): per-basin θ estimation via
  grid search minimising elevation~χ scatter, with deterministic seeded
  bootstrap (default n=200) for 95 % CI. CSV output with `theta_opt`,
  `theta_ci_low`, `theta_ci_high`, `n_cells`, `rmse`.
- **`divide-migration`** (Willett 2014, Whipple 2017): scan 4-connected
  basin boundaries, group by sorted basin-id pair, compute median Δχ +
  Gilbert Δelev + Δrelief (local 3×3 max−min). Greedy nearest-neighbour
  polyline geometry per divide. LineString GeoJSON output.

Foundation primitive used by all five: `StreamGraph` +
`build_stream_graph(stream, flow_dir)` in `fluvial/stream_traversal.rs`.

29 unit tests, including the five `§7.2` headline golden tests from
the spec (all pass).

### Added — CLI

Five new subcommands under `surtgis fluvial`:

  - `fluvial chi STREAM FLOW_DIR FLOW_ACC OUTPUT [--theta-ref 0.45] [--a-0-m2 1e6]`
  - `fluvial ksn STREAM FLOW_DIR FLOW_ACC DEM OUTPUT [--segment-length-m 500] [--segments GEOJSON]`
  - `fluvial knickpoints STREAM FLOW_DIR FLOW_ACC DEM OUTPUT [--tvd-lambda 0.5] [--raster RASTER]`
  - `fluvial concavity STREAM FLOW_DIR FLOW_ACC DEM BASINS OUTPUT [--bootstrap-n 200]`
  - `fluvial divide-migration BASINS DEM FLOW_ACC OUTPUT [--chi CHI] [--min-divide-length-m 500]`

All handlers share a CRS-validation heuristic: reject inputs with
pixel size `< 1.0` unit (likely degrees) unless `--cell-size-m` is
supplied explicitly. Warns when cell size `> 30 m` per spec §8 pitfall
#1 (ksn / knickpoint sensitivity).

### Added — `hydrology stream-network --from-facc`

Optional flag to interpret the input as a pre-computed flow_accumulation
raster (skipping the DEM-side recomputation). Required for composable
workflows where stream-network must be topologically consistent with an
externally-computed flow_dir. Backward-compatible (default behaviour
unchanged).

### Notes

- Versioning is minor (0.9 → 0.10) because all additions are
  non-breaking; the existing public API surface is untouched. No
  `Breaking` heading required this release.
- Inter-crate path-deps bumped 0.9 → 0.10 across all 8 crates.
- Sprints 7-9 of the spec (TopoToolbox / pyTopoToolbox parity
  validation against published Smugglers Notch case + the Quezada
  Pangal AOI cross-check + mdBook chapter) are deferred to a follow-up
  release. They validate the algorithms against the literature but do
  not block usability for early adopters.

## [0.9.0] - 2026-05-22

Headline: closes the **G2 axis** of the roadmap — Geospatial Foundation
Model preprocessing pipeline. SurtGIS is now the first end-to-end
preparation tool for Prithvi-EO-2.0 / Clay v1.5 training data,
addressing the gap identified by InstaGeo (arxiv 2510.05617):
*"no published GFM includes its preprocessing pipeline."*

This is also the first release with **green CI on every job** after
several days of red — see commit `47f65ea` for the rebaseline (cargo
fmt + system libs + cfg gates + clippy correctness-only enforcement).

### Added — Geospatial Foundation Model (GFM) preprocessing

- **`extract-patches --profile <name>`** preset that targets a specific
  pre-trained foundation model. When set, the handler validates band
  count, applies the model's published per-band z-score normalization
  in place, and records full provenance (model target, band order, mean
  and std arrays, source URL, unit convention) in `meta.json` under the
  `gfm_profile` key. Supported profiles:
  - `prithvi-v2` → `ibm-nasa-geospatial/Prithvi-EO-2.0-300M`. 6 bands
    (B02, B03, B04, B05, B06, B07), tile 224×224, DN units (SR ×10000).
  - `clay-v1.5` → `made-with-clay/Clay/v1.5`. 10 Sentinel-2 bands
    (B02–B12 less B09, B10), tile 256×256, reflectance [0, 1].
- **Multi-timestamp input** for temporal foundation models like Prithvi.
  When `--features-dir` contains subdirectories (each with the same set
  of band rasters), each subdir is treated as a timestamp and the output
  tensor becomes `[N, C, T, H, W]` instead of `[N, C, H, W]`. Timestamp
  order follows lexicographic sort of subdir names (use ISO dates for
  natural ordering). Per-band z-score normalization runs across the full
  T·H·W block of each band. `meta.json` reports `n_timestamps`,
  `timestamps`, `tensor_layout`, and `tensor_shape`. Mixed mode (both
  top-level .tifs and subdirs with .tifs) is rejected with a clear error.
  Single-timestamp mode (top-level .tifs only) is preserved bit-for-bit
  for backward compatibility.
- New module `crates/cli/src/handlers/gfm_profiles.rs` with six unit
  tests covering name aliases, spec consistency, z-score correctness,
  NaN preservation, and the temporal-block normalization helper.
- **`extract-patches --output-format {npy,zarr}`** chooses the tensor
  serialisation. `npy` (default) is the existing single-file path; `zarr`
  emits a chunked Zarr v2 directory at `patches.zarr/` with one chunk per
  chip (`[1, C, (T,) H, W]`). Hand-written Zarr v2 writer at
  `crates/cli/src/handlers/zarr_writer.rs` — no new crate dependencies.
  `.zattrs` mirrors the meta.json keys so a Zarr-only consumer has full
  context. Output is bit-for-bit readable by `zarr` Python (`zarr.open()`)
  without any post-processing. Labels and manifest remain `.npy` / `.csv`.
- **`extract-patches --emit-stac`** writes STAC ML-AOI Collection + Items
  describing the chips as labelled training data. Output structure:
  `<output>/stac/collection.json` + `<output>/stac/items/chip_NNNNNN.json`.
  Each item declares `ml-aoi:role: label`, `ml-aoi:label_class` (int) or
  `ml-aoi:label_value` (float), bbox + Polygon geometry, and asset href
  pointing at the chip data. When a `--profile` is set, the Collection
  embeds the [STAC MLM extension](https://github.com/stac-extensions/mlm)
  declaring the target foundation model (e.g. `mlm:model_target:
  ibm-nasa-geospatial/Prithvi-EO-2.0-300M`) plus a full `mlm:input`
  descriptor with band order, tensor shape `[-1, C, T, H, W]`, dim_order,
  data_type, and per-channel normalization statistics. Coords are
  reprojected to WGS84 via proj4rs when the `projections` feature is
  compiled (default precompiled binaries); when not, items fall back to
  source-CRS coords stamped with `proj:epsg`. Hand-written STAC writer at
  `crates/cli/src/handlers/stac_writer.rs` with one unit test; smoke
  tested end-to-end with EPSG:32719 input verifying correct lon/lat
  output.

- **HLS Fmask cloud-mask strategy** for the Harmonized Landsat-Sentinel
  collection — the canonical input for NASA/IBM's Prithvi-EO-2.0. HLS
  Fmask is a 16-bit bitmask with HLS-specific bit assignments (cloud is
  bit 1, vs Landsat C2 QA_PIXEL where cloud is bit 3), so it needs its
  own strategy rather than reusing `LandsatQaMask`.
  - Default `HlsFmask::new()`: excludes cloud (bit 1), adjacent-to-cloud
    (bit 2), and cloud shadow (bit 3). Keeps clear, cirrus, snow, water.
  - `HlsFmask::strict()`: also excludes cirrus (bit 0) and snow (bit 4)
    for downstream uses sensitive to cirrus contamination.
  - `HlsFmask::with_bits(u16)`: arbitrary bit-set override.
  - Auto-routing: `stac::create_cloud_mask_strategy()` now inspects the
    asset name on a `CloudMaskType::Bitmask` and routes to `HlsFmask`
    when it contains "fmask" (case-insensitive), else `LandsatQaMask`.
    Existing Sentinel-2 SCL and SAR no-mask paths unchanged.
  - 2 new unit tests in `crates/algorithms/src/imagery/cloud_mask.rs`.

- **New how-to guide**: `docs/book/src/how-to/gfm-prithvi-prep.md`
  walks through the full pipeline from STAC bbox to a tensor ready to
  fine-tune Prithvi-EO-2.0 or Clay v1.5. Frames the work against
  InstaGeo's identified gap (no GFM ships preprocessing). Added to the
  user-guide nav.

- **GFM-prep benchmark harness** under `benchmarks/`:
  - `gfm_prep_make_dataset.py` generates a synthetic Prithvi-shaped
    dataset (6 HLS bands × T timestamps × G×G grid + N point labels).
  - `bench_gfm_prep_py.py` is a reference Python implementation of
    extract-patches (rasterio + numpy) with the same per-band z-score
    convention. Used as the "stay in Python" baseline.
  - `run_gfm_prep_bench.sh` orchestrates dataset generation, runs both
    implementations BENCH_REPS times per --size, writes a tidy CSV at
    `benchmarks/results/gfm_prep/timings.csv`.
  - `plot_gfm_prep.R` renders a paper-grade figure to
    `paper/figures/gfm_prep_throughput.pdf`.
  - First reference run (grid=1024, T=3, N=200, tile=224, 3 reps):
    SurtGIS mean 4.14s vs Python mean 6.36s — 1.54x speedup while
    SurtGIS additionally processes 3 timestamps per chip (output
    [N,C,T,H,W] vs Python's single-timestamp [N,C,H,W]). A like-for-like
    single-timestamp comparison would widen the gap further.
  - InstaGeo and raster-vision hooks intentionally out-of-scope: those
    add STAC + cloud-fetch overhead that's orthogonal to the local hot
    loop measured here. Documented in the script headers.

- **Auto-reprojection of vector input** in `extract-patches`. New
  `--points-crs <EPSG>` flag declares the EPSG of the points/polygons
  file (default 4326 — the GeoJSON spec mandates WGS84 lon/lat). When
  the raster's CRS differs, SurtGIS reprojects each point on the fly
  via proj4rs; polygons are reprojected vertex-by-vertex (exterior +
  interior rings). Before this fix, users passing a standard WGS84
  GeoJSON against a UTM raster got "No patch candidates produced"
  because lon/lat coords were being treated as projected meters.
  Validated end-to-end on the Maule mini example: 20/20 patches
  extracted from WGS84 GeoJSON against EPSG:32718 rasters, bit-exact
  match against the prior pyproj-preprocessed workflow. 3 unit tests
  added (identity, WGS84→UTM 18S sanity, round-trip).

This completes axis G2 of the roadmap (GFM preprocessing pipeline).

## [0.8.1] - 2026-05-17

Web demo expansion (roadmap axis A2.b). Closes the loop on v0.8.0:
the 23 new WASM functions that shipped in v0.8.0 are now exposed in
the live demo at https://franciscoparrao.github.io/surtgis/. Users
can now invoke Florinsky's 14 curvatures, MFD/D-∞ hydrology, and the
expanded spectral-index suite directly from a browser without
writing JavaScript.

### Added — web demo (`web/`)

- **Algorithm groups expanded** in `AlgoPanel.svelte` — 56 buttons
  organised into Terrain (21), Hydrology (8), Imagery (14),
  Morphology (4), Statistics (9). Headline new button:
  *Curvature (Florinsky 14)* with a dropdown for the 14 types.
- **Multi-band uploaders** in `App.svelte` — algorithms that need
  more than two bands (EVI: 3, BSI: 4) now render extra `FileUpload`
  slots automatically based on a `MULTI_BAND_LABELS` map. The
  primary uploader label changes too (e.g. "NIR Band" for NDVI,
  "SWIR Band" for BSI).
- **New parameter controls**: Florinsky type selector (14 options),
  openness directions + radius, focal percentile Q.
- **`SCHEME_MAP` updated** with reasonable colour schemes for all
  56 algorithms.

### Changed

- `runAlgorithm(name, demBytes, params, extraBands)` signature: the
  4th argument is now an array of additional band buffers (was a
  single optional `secondBand`). Lets EVI/BSI receive 2/3 extra
  bands cleanly. App.svelte's caller updated to pass the array.

### Notes

- No binary change vs v0.8.0; the WASM `.wasm` produced by
  `wasm-pack build` is bit-identical. Only the JS/CSS bundle changes.
- The `pkg/` artifacts (wasm + JS wrappers) include all 56 exports
  as a single TypeScript-typed surface.

## [0.8.0] - 2026-05-17

WASM expansion release. The browser-deployable surface grows from 33 to
**56 algorithms** (70 % expansion), substantially strengthening SurtGIS's
core differentiator: no other comprehensive terrain library runs
client-side in a web browser. This is the WASM-side counterpart to
roadmap axis A (see `ROADMAP.md`).

Minor version bump because the public binding surface for
`surtgis-wasm` grew incompatibly (new functions added; existing
functions unchanged). Inter-crate version pins moved from `0.7` to
`0.8` across the workspace; downstream Rust users who pin SurtGIS
sub-crates will need to bump the requirement.

### Added — Terrain (+5 new WASM bindings)

- **`advanced_curvature`** — exposes all 14 Florinsky curvatures
  (mean H, Gaussian K, unsphericity M, difference E, kmin, kmax, kh,
  kv, khe, kve, ka, kr, rotor, Laplacian) in the browser. The paper's
  headline contribution is now invocable from JavaScript. Aliases
  accepted (`mean`/`H`, `gaussian`/`K`, etc.).
- **`openness_positive`**, **`openness_negative`** — visibility-based
  terrain indices for ridge/valley discrimination.
- **`mrvbf`** — Multi-Resolution Valley Bottom Flatness (Gallant &
  Dowling 2003).

### Added — Hydrology (+3)

- **`flow_accumulation_mfd_compute`** — MFD accumulation in one pass
  from a DEM, with `MfdParams::default()`.
- **`flow_direction_dinf_compute`** — D-infinity flow angle raster.
- **`flow_accumulation_dinf_compute`** — D-infinity accumulation
  (computed alongside the directions via `flow_dinf`).

### Added — Imagery (+10)

- **`mndwi`**, **`nbr`**, **`ndre`**, **`gndvi`**, **`ndbi`**, **`ndmi`**,
  **`msavi`**, **`evi2`** — two-band spectral indices.
- **`evi`** — three-band Enhanced Vegetation Index (NIR + Red + Blue).
- **`bsi`** — four-band Bare Soil Index (SWIR + Red + NIR + Blue).

### Added — Focal Statistics (+6)

- **`focal_min`**, **`focal_max`**, **`focal_sum`**, **`focal_median`**,
  **`focal_majority`**, **`focal_percentile`** complete the window-based
  statistics suite (joining the existing mean, std, range).

### Notes for users

- Calling convention unchanged: GeoTIFF bytes in, GeoTIFF bytes out.
- Solar radiation is intentionally not exposed via WASM in this
  release: the native API requires pre-computed slope and aspect
  rasters, which is awkward for the single-buffer in / single-buffer
  out browser contract. Will revisit if there is demand.
- The web demo at `https://franciscoparrao.github.io/surtgis/` does
  not yet exercise all 56 functions; expanding the demo is the next
  follow-up (axis A2 in `ROADMAP.md`).

## [0.7.5] - 2026-05-16

**Critical correctness fix** for `stac composite` against Planetary
Computer Sentinel-2 L2A. Previous releases produced silently striped
outputs on basins where PC's COGs used `BitsPerSample=15` packed
encoding (`BUG_TILE_DECODE_BPS15_STRIPING.md`). Outputs from v0.7.0–
v0.7.4 should be re-validated against this release if Planetary Computer
was the source.

### Fixed
- **COG decoder now correctly unpacks `bps=15` tiles.** Previously the
  `(15, UNSIGNED_INT)` branch in `crates/cloud/src/decompress.rs` cast
  the raw buffer as if samples were padded `u16`, which is the wrong
  assumption — PC writes Sentinel-2 L2A red-edge bands (B05–B08, B8A,
  B11, B12) at *packed* 15 bits/sample for ~6.25 % disk savings. The
  cast produced only 245 760 samples per 512×512 tile (raw_len /
  sizeof(u16)) instead of the required 262 144, silently dropping the
  last 16 384 samples and producing rectangular striping when the
  median composite couldn't wash out the pattern across scenes. New
  `unpack_packed_to_u16` does proper MSB-first bit unpacking for any
  `bps ∈ 9..=16` packed stream.
- **Tile size mismatch is now a hard error** in `cog_reader.rs`. The
  pre-fix code logged a warning ("expected N px, got M") and copied the
  partial buffer into the output, producing the striping artefacts.
  Now any decode that produces a different sample count than the tile
  dimensions imply aborts the run with a clear error message pointing
  to the bug report.

### Added
- Three unit tests in `decompress.rs`:
  - Pack-then-unpack roundtrip with 16 hand-chosen 15-bit values.
  - Tile-size invariant (491 520 bytes ⇒ 262 144 samples).
  - Truncated buffer (not a clean multiple of bps bits) ⇒ error.

### Notes for users
- This is a correctness fix; v0.7.0–v0.7.4 outputs from Planetary
  Computer composites have systematic 6.25 % decoding losses on
  affected bands. Earth Search is unaffected (different COG encoding
  pipeline that does not use `bps=15`).
- The new hard-abort on size mismatch is intentional: silent partial
  decode is far worse than a loud failure for scientific workflows.
- Recommendation for the postdoc 15-cuencas pipeline: re-run any
  basins previously processed with PC under v0.7.0–v0.7.4 once v0.7.5
  wheels are published.

## [0.7.4] - 2026-05-16

Closes the last operational gap that forced users to fall back to
`gdalwarp` for raster reprojection. With `surtgis reproject`, the full
SurtGIS pipeline (STAC composite → reproject → terrain analysis →
output) now runs end-to-end without any system GDAL dependency.
Roadmap axis B (see `ROADMAP.md`).

### Added
- **New `surtgis reproject` command** (under `projections` feature):
  reprojects a GeoTIFF from any EPSG to any EPSG using proj4rs for the
  coordinate transform and a Rayon-parallelised inverse-mapping for
  per-pixel sampling.
  - `--to EPSG:XXXX` (required): target CRS.
  - `--from EPSG:XXXX` (optional): override the source CRS when the
    input GeoTIFF doesn't carry one.
  - `--method nearest|bilinear` (default bilinear): resampling kernel.
  - `--pixel-size <X>` (optional): output pixel size in target CRS
    units. Defaults to an auto-inferred value that preserves
    approximate resolution.
  - Smoke test reprojecting a 1000×1000 UTM 19S DEM → WGS84 takes
    0.13 s on the i7-1270P benchmark machine; → Web Mercator
    (1546×1550 output) takes 0.59 s.

### Notes for users
- The same-CRS case is short-circuited (input is copied to output
  without resampling).
- Cubic interpolation is not yet supported; nearest and bilinear cover
  the common cases.
- The output extent is computed from the source raster's corners plus
  edge midpoints, which handles most projection deformations but may
  underestimate for highly curved projections. Use `--pixel-size` and
  ensure the extent fits if working with extreme cases.

## [0.7.3] - 2026-05-16

Fixes the strip-pair even/odd peak-RAM pattern observed on the postdoc's
15-cuencas pipeline (`BUG_RAM_V070_BUDGET_VS_REAL_MAULE_PC.md` item #6),
where even-numbered strips (2, 4, ...) reached +2.5 GB transient peak vs
odd strips (1, 3, ...) at floor. Root cause confirmed by direct
measurement (see `crates/cli/examples/test_mi_collect.rs`): mimalloc
retains free'd pages in its per-thread free list and does not return
them to the OS until a decay tick or until pressure triggers cleanup.
`drop(scene_masks)` therefore appears as zero RSS reduction in
`/proc/self/status`, and the next strip's allocations pile on top of the
retained pages — producing the alternating pattern.

### Fixed
- **`stac composite`** now calls `mi_collect(true)` at the end of every
  strip iteration, immediately after the explicit `drop(scene_masks)`.
  This forces mimalloc to return abandoned segments to the OS so each
  strip's baseline RSS is the true working set, not the working set plus
  retained free pages. Expected peak reduction on Maule PC: ~13 GB →
  ~10 GB (−23%). A new `[ram] mi_collect(true): RSS=X MB → Y MB` log
  line at strip end reports the delta so users can verify the cleanup.

### Added
- `crates/cli/examples/test_mi_collect.rs`: reproducible 30-line test
  that demonstrates the mimalloc retain-vs-collect behaviour outside
  of the STAC composite codepath. Useful for future debugging if the
  pattern reappears under different load.

### Notes for users
- This is purely a RAM-behaviour fix; outputs are bit-identical to
  v0.7.2.
- The next strip's Phase A re-allocates from the OS rather than reusing
  warm mimalloc segments, costing a small amount of `mmap`/`madvise`
  overhead on each strip boundary. On a multi-hour-per-strip workload
  this is negligible compared to the peak-RAM benefit.
- WASM target unaffected (the fix is gated with `cfg(not(wasm32))`).

## [0.7.2] - 2026-05-15

Network-layer optimisation pass for `stac composite`. First step toward
closing the throughput gap with Planetary-Computer-Hub-native tooling
(`stackstac + dask`) when running SurtGIS from a workstation that is *not*
co-located with the data. On a Chile→Azure run the dominant cost is HTTP
latency × number of tile fetches; bigger gains come from running the binary
on the Hub itself, but this patch picks up the available headroom on the
client side.

### Changed
- **HTTP client retuned** in `crates/cloud/src/http.rs` and
  `stac_client.rs` for high-concurrency parallel fetches: 64 idle
  connections per host with a 60 s pool idle timeout, TCP_NODELAY, TCP
  keepalive at 30 s, HTTP/2 keepalive PINGs every 30 s with a 10 s timeout,
  HTTP/2 adaptive flow-control window. Together they cut the per-tile
  setup cost (TLS handshake, slow-start) for the long-running tile-fetch
  pattern. Required adding `"http2"` to the workspace `reqwest` features.
- **`tile_concurrency` defaults raised** to take advantage of HTTP/2
  multiplexing over the kept-alive connections: Earth Search 8 → 32,
  Planetary Computer 16 → 48, Custom 8 → 32. The pool size (64 per host)
  leaves headroom over the new caps.

### Notes for users
- Wider tile_concurrency increases the transient `decode` budget term
  (Planetary Computer: ~64 MB → ~192 MB worst case). Comfortably within
  the recalibrated peak introduced by v0.7.1; the budget print accounts
  for the new value automatically.
- Outputs remain bit-identical to v0.7.1; this is purely a network-layer
  patch.
- The biggest single-machine speedup for the cross-continent deployment
  remains running SurtGIS inside Planetary Computer Hub (compute next to
  data); the changes here are the available improvement when that is not
  possible.

## [0.7.1] - 2026-05-15

Diagnostic and budget-calibration patch for `stac composite`, addressing the
items raised in `BUG_RAM_V070_BUDGET_VS_REAL_MAULE_PC.md` from the postdoc's
15-cuencas pipeline. The structural refactor and allocator change from
v0.6.24 / v0.6.26 are unchanged; this release is purely about making the
budget print honest and the in-flight observability good enough to plan
capacity on memory-pressured systems.

### Changed
- **STAC composite budget formula recalibrated.** The mask-cache term now
  carries an empirical 1.8× inflation (postdoc observed real footprint of
  ~5–6 GB on Maule PC vs the previously-modelled 3 GB), and a 10% allocator-
  overhead term has been added on top of the variable working set. Both are
  fed into the auto-cap calculation and into the printed peak so users get
  a realistic figure (previously the print under-predicted observed peak by
  ~56% on Maule PC).
- **Budget print** now shows `allocator overhead: X.X GB` as a separate
  component and closes with a note that actual peak may be ±10% of estimate
  depending on system memory pressure.

### Added
- **Intra-chunk RSS watchdog.** A background thread samples `/proc/self/status`
  every 2 s and tracks the maximum RSS since the last chunk boundary; chunk-
  end log lines now include `peak_intra=NNNN MB (Δ=±M MB)` alongside the
  point-in-time RSS. This catches transient peaks (postdoc observed +815 MB
  undersample on Maule v0.7.0 — log reported 12.3 GB while real-time RSS
  reached 13.1 GB during the same chunk).
- **Phase A teardown log line.** Per-strip mask cache is now dropped
  explicitly at the end of each strip iteration and bracketed by RSS reads,
  emitting `phase A teardown: RSS=X MB → Y MB (Δ=±N MB)`. Together with the
  renamed `phase A masks loaded` line this lets users separate the strip→
  strip transition cost from the masks-loaded cost.

### Notes for users
- No algorithmic change; outputs are bit-identical to v0.7.0.
- The recalibrated budget will produce smaller `auto_strip_rows` on tight
  budgets (e.g. `SURTGIS_RAM_BUDGET_GB=8`), erring on the side of safety.
  If a previous v0.7.0 run completed without OOM at strip_rows=N, that
  configuration is still safe under v0.7.1 with the same budget.

## [0.7.0] - 2026-04-23

First release with precompiled binaries and a consolidation pass over docs
and distribution. Functionally identical to v0.6.28 — no new algorithms, no
API changes — but polished for evaluation by users outside the original
developer/postdoc feedback loop.

### Added
- **Precompiled binaries on GitHub Releases** for Linux x86_64, macOS arm64
  (Apple Silicon), and Windows x86_64. Produced by
  `.github/workflows/release.yml` on every `v*` tag push. Feature set:
  `cloud,zarr,projections` (STAC, COG, climate-data zarr readers, UTM
  reprojection). Users needing `netcdf` or `grib` can still
  `cargo install surtgis --all-features`.
- **Validated `Quick start` section** in README with a working end-to-end
  command (STAC composite → NDVI, ~65 s against Microsoft Planetary
  Computer) that a reader can paste verbatim.
- **Full v0.6.x CHANGELOG** with Keep-a-Changelog-formatted Added / Changed /
  Fixed sections for every release since 0.6.0.

### Policy
- From here on we pre-announce breaking changes one release before they
  land, flagged under a `Breaking` heading in the CHANGELOG entry.

## [0.6.28] - 2026-04-23
### Added
- COG reader now supports `s3://bucket/key` URLs by rewriting them to
  `https://bucket.s3.amazonaws.com/key` at the HTTP boundary. Earth Search
  returns raw `s3://` hrefs for several collections (notably
  `cop-dem-glo-30`), which previously failed with a "builder error" because
  reqwest doesn't handle the `s3://` scheme directly. Anonymous public-bucket
  reads now work through the default `--catalog es` path, and reqwest
  auto-follows the 307 redirect to the bucket's regional endpoint so no
  region config is needed.
### Internal
- New `Quick start` section in README with a validated end-to-end example
  (STAC composite → NDVI, ~65s against Planetary Computer).
- CHANGELOG.md rewritten with proper Keep-a-Changelog-formatted version
  history for the full v0.6.x series.

## [0.6.27] - 2026-04-23
### Added
- `extract-patches` top-level CLI command for CNN training sets. Reads a
  directory of aligned feature rasters (same discovery rules as `extract`) and
  a vector of either points or polygons, writes `patches.npy`
  (`[N, bands, H, W]` f32) + `labels.npy` (i64 or f32, auto-detected) +
  `manifest.csv` + `meta.json`. Points mode: one patch centred on each point.
  Polygons mode: grid sampling at `--stride` pixels with point-in-polygon test.
  No new crate deps — NPY header hand-rolled, subsample via seeded
  `DefaultHasher`.

## [0.6.26] - 2026-04-22
### Fixed
- STAC composite long-run RSS leak on Earth Search. Root cause: glibc malloc
  heap fragmentation under the mixed-size alloc/free pattern of decoded tile
  rasters — live data was bounded but RSS grew ~1.3 GB/min indefinitely.
  Resolved by switching to `mimalloc` as the global allocator for the CLI.
### Added
- `[ram]` diagnostic log lines at strip / phase / band-chunk transitions with
  a cumulative tile counter, so future RAM issues self-localise to a phase
  without requiring a rebuild with extra instrumentation.

## [0.6.25] - 2026-04-22
### Added
- `--band-chunk-size K` flag for `stac composite`: RAM↔HTTP dial. K=1 is the
  minimum-RAM default; higher K reduces HTTP request count at proportional RAM
  cost. Budget model updated to account for K.
- Exponential backoff with jitter in COG tile downloads: 4 attempts, base
  500 ms × 2^attempt, differentiates 429 (extra 2 s) / 503 / 404.
- Nightly CI job `stac-ram-bench` running `benchmarks/bench_stac_ram.sh`
  against real Earth Search. Asserts peak RSS below threshold and checks for
  monotonic-growth leak signature.
- `docs/postmortems/2026-04-stac-composite-ram.md` documenting the full
  v0.6.19 → v0.6.26 debugging arc.

## [0.6.24] - 2026-04-22
### Changed (structural)
- `stac composite` refactored from scene-outer to band-outer loop. Cloud masks
  (SCL / QA_PIXEL) are precomputed once per scene and reused across all bands;
  each band then iterates scenes independently. Peak RAM no longer scales with
  `n_bands`. Measured on Maule 7274×5725 × 10 bands × 42 dates: ~5 GB steady
  state vs >30 GB on v0.6.19.
### Fixed
- The v0.6.19–23 empirical RAM budgets underestimated real peak by 50–700%.
  v0.6.24 replaces them with a 5-component model (output + mask cache + scene
  strips + band working + decode) that matches observed behaviour.

## [0.6.23] - 2026-04-22
### Changed
- STAC composite RAM accounting adds a `per_scene_cache` term linear in
  `strip_rows`. **Partial fix** — real peak still underestimated by ~53%
  because the cache is near-constant in `strip_rows` (see v0.6.24).

## [0.6.22] - 2026-04-22
### Fixed
- STAC composite RAM spike on Earth Search. ES uses 1024² COG internal tiles
  vs 512² on Planetary Computer, producing ~4× larger decoded tile buffers.
  Auto-capped `strip_rows` + chunked tile downloads. **Partial fix** — see
  v0.6.24 for the structural resolution.

## [0.6.21] - 2026-04-20
### Added
- TIFF floating-point predictor (`predictor=3`) support in COG reader. Enables
  correct reads of Copernicus DEM GLO-30 and other float-predicted COGs.
  Verified bit-exact against GDAL.
- `pipeline susceptibility` auto-downloads DEM from STAC when given a
  collection ID (`cop-dem-glo-30`, `cop-dem-glo-90`, `nasadem`, `3dep-seamless`).

## [0.6.20] - 2026-04-20
### Changed (performance)
- `solar-radiation-annual` 7× faster in wall clock and 5× lower RAM.
  Copiapó 45 M cells went from OOM on v0.6.19 to 67 s / 3.5 GB. Pre-computed
  sun geometry outside the cell loop plus an `annual_only` path that drops
  per-month buffers after accumulating into the annual total.
### Fixed
- CLI parser accepts negative latitudes: `--latitude -27.5` now parses
  correctly (`allow_hyphen_values` on the argument).

## [0.6.19] - 2026-04-17
### Added
- Top-level `extract` command (moved out from behind `--features ml`; no
  longer requires `smelt-ml`).
- `clip --bbox xmin,ymin,xmax,ymax` as an alternative to `--polygon`.
- `terrain neighbours --stat <name>` for single-variable output (keeps the
  previous directory-of-five-files behaviour when `--stat` is not given).
- Python bindings: `extract_at_points` and `predict_raster` for integration
  with XGBoost / scikit-learn / numpy pipelines.
### Changed
- `extract` auto-discovers `.tif` files not listed in `features.json`.
- `--compress` flag unified across `pipeline` subcommands (removed per-command
  override that silently conflicted).
- `advanced-curvature --help` shows long-name aliases (`horizontal`,
  `vertical`, `accumulation`, etc.) alongside the short codes.

## [0.6.18] - 2026-04-17
### Fixed
- GDAL_NODATA TIFF tag (42113) is now read and written in the native GeoTIFF
  I/O path. Prior versions silently ignored it and treated nodata values as
  real data, corrupting downstream algorithms that depended on NaN propagation.
### Changed (performance)
- Gaussian smoothing: separable 1D row+column passes replace direct 2D
  convolution. Complexity drops from O(n·k²) to O(n·k). ~150× speedup for
  `sigma=50`.

## [0.6.17] - 2026-04-15
### Fixed
- Per-catalog STAC page-size limits: Planetary Computer accepts 1000, Earth
  Search caps at 250. Fixes 502 errors against ES when page > 250.

## [0.6.16] - 2026-04-15
### Changed
- Shared tokio runtime across all strips (was one per tile). Eliminates
  ~3,200 runtime creations per composite run and preserves HTTP connection
  pools across tiles.
- `--strip-rows` exposed as a CLI flag (was hardcoded).

## [0.6.15] - 2026-04-14
### Changed
- Multi-orbit Sentinel-2 composite: dates are now selected by coverage-aware
  ranking instead of pure chronological order, which produces denser coverage
  for small `--max-scenes`.

## [0.6.14] - 2026-04-14
### Fixed
- Landsat `QA_PIXEL`: fill pixels (bit 0) are now correctly excluded from
  composites. Previously they were treated as valid, producing edge artefacts.

## [0.6.13] - 2026-04-14
### Added
- 39 algorithms newly exposed in the CLI (coverage 55% → 78%). New command
  groups: `classification`, `texture`, `statistics`, `interpolation` (with 5
  methods: IDW, nearest, natural-neighbour, TPS, TIN), plus expansions to
  existing terrain / hydrology / morphology groups.

## [0.6.12] - 2026-04-14
### Changed
- HTTP retry in composites now operates at the per-band level rather than
  per-tile. Reduces redundant retries and preserves scene-level consistency
  when only one band of a scene fails.

## [0.6.11] - 2026-04-13
### Added
- Error logging restored in the async download path (was silently swallowed
  earlier). Per-strip diagnostic lines for OK / outside / partial / mask
  counts.

## [0.6.10] - 2026-04-13
### Fixed
- Planetary Computer STAC API 400 error when page size > 1000. Capped at 1000.

## [0.6.9] - 2026-04-13
### Fixed
- `search_limit` cap in multi-band composite was ignored. User-supplied
  values are now honoured.

## [0.6.8] - 2026-04-13
### Added
- Generic STAC collection support. Any collection with appropriate asset keys
  works (tested on WorldCover, custom DEMs, etc.) — previously restricted to
  Sentinel-2 L2A and Landsat C2 L2.

## [0.6.7] - 2026-04-13
### Added
- `tokio::spawn` parallelism for COG tile reads.
- Local disk cache for COG tiles at `~/.cache/surtgis/cog/` (enable with
  `--cache`). Fast re-runs across strips.

## [0.6.6] - 2026-04-12
### Changed
- Multi-band composite: concurrent band downloads (was serial per tile).

## [0.6.5] - 2026-04-12
### Added
- `--naming=asset` option for multi-band output files — writes `{band}.tif`
  instead of `{stem}_{band}.tif`.
### Changed
- Reduced log verbosity for `BBoxOutside` tiles. Typical runs see hundreds of
  these and the volume drowned out meaningful output.

## [0.6.4] - 2026-04-12
### Fixed
- Empty strip in multi-band composite when every tile of a given strip
  returned `BBoxOutside` for a band. Now handled without crashing.

## [0.6.3] - 2026-04-11
### Changed
- Multi-band composite refactored to single-pass: shared STAC search + shared
  cloud mask across bands. `N` bands is ~N× faster than running `N`
  single-band composites back-to-back.

## [0.6.2] - 2026-04-11
### Fixed
- SAS token expiration on long-running composites. Tokens are now re-signed
  when within 30 minutes of expiry.
- RFC 3339 datetime normalisation in STAC queries (trailing `Z` handling).

## [0.6.1] - 2026-04-10
### Fixed
- Multi-UTM composite coverage: bbox is reprojected to each tile's native CRS
  before the COG read. Previously, tiles in non-reference UTM zones returned
  `BBoxOutside` and were silently dropped.

## [0.6.0] - 2026-04-09
### Added
- Zarr reader (ERA5, TerraClimate) with Azure Blob + Planetary Computer auth.
- NetCDF reader (CMIP6) with CF Conventions support.
- GRIB2 reader (HRRR, ECMWF, GFS).
- `CloudRasterReader` trait for format-agnostic access across COG / Zarr /
  NetCDF / GRIB2.
- `stac download-climate` CLI with temporal aggregation.
- Atomic file writes for the write path (prevents corrupt partials on crash).
- Index-parameter reproducibility via `indices_metadata.json` companion files.
### Validated
- 15 Chilean watersheds (3800 km span, Arica → Punta Arenas) on real ERA5,
  CMIP6, and GFS data.
- ~100% STAC format coverage: COG + Zarr + NetCDF + GRIB2.

## [0.5.0] and earlier

Release history before v0.6.0 covers the initial workspace bring-up
(core, algorithms, parallel, cli, wasm, python, colormap, gui crates),
the first ~100 algorithms across terrain / hydrology / imagery / morphology /
landscape / classification / texture / statistics / interpolation /
temporal / vector, the native GeoTIFF I/O path, WASM bindings, Python
bindings via PyO3, the desktop GUI (`surtgis-gui`), and the first wave of
cross-validation tests against GDAL 3.11 and GRASS 8.3.

## [0.0.1] - 2024-12-01
### Added
- Initial project structure with workspace layout.
- Basic `Raster<T>` type and GeoTIFF support.
- First terrain algorithms (slope, aspect, hillshade).
- Hydrology module (fill sinks, flow direction, flow accumulation).
