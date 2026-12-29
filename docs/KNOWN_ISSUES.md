
## Cross-UTM STAC Composite (Fixed, unreleased — after 1.17.0)

**Status:** Fixed and covered by offline tests. Verified on Vatnajökull
(zones 27/28): with the 44 km frame centred at −16.35, 64.10 (tiles 27VXL,
27WXM, 28VDR, 28WDS; red, green, blue; 6 dates of 2026-07-01/2026-09-15)
the output is 99.98 % valid, no empty row, 0 failed tiles.

**Huasco / Copiapó were not cross-zone cases.** The old diagnosis
("zones 19S/20S") is wrong: Earth Search lists only EPSG:32719 tiles over
both basins (Huasco 6 tiles, 19JBH–19JDJ; Copiapó 12 tiles, 19JBJ–19JEL);
zone-20 tiles end near 66° W. The original bboxes and dates were not kept,
so the cases were re-run on reconstructed frames (whole-basin rectangles,
`red`, `--resolution 30`, 9 dates of 2026-01-01/2026-03-31, after 1.17.0):
Huasco `-71.35,-29.65,-69.75,-28.35` and Copiapó
`-70.95,-28.65,-68.30,-26.85` both came out 100 % valid with 9/9 scenes in
every strip and 0 failed tiles. The 16.5 % of the old report had another
cause, not identified; the cross-UTM fix does not explain it.

**Problem:** A composite whose bbox is covered by tiles of two UTM zones
lost whole strips (30.9 % valid over Vatnajökull, rows 0–2047 empty, exit
code 0, "0 / 6 scenes contributed data").

**Root cause:** `mosaic_tile_rasters` unified the tiles of a strip to the
CRS of *the first tile that intersected that strip*, not to the output
grid's CRS, and returned a single tile untouched. Where the first tile of
a strip was in the neighbouring zone, the mosaic was built ~290 km away
from the grid; `resample_to_grid` compares coordinates only, so the strip
came out empty. Which strips were lost depended on the order STAC listed
the tiles in. The earlier fixes (per-tile EPSG, `reproject_raster_utm`,
strip bbox per tile CRS) were correct but never chose the grid CRS as the
target. Clouds and download failures were ruled out: one clear date
(2026-08-10, 0–4 % cloud) reproduced it with no failed tile.

**Fix:** the engine brings every tile onto the grid CRS before mosaicking
(`mosaic_tiles_on_grid_crs`), with nearest neighbour for the mask. The
grid CRS is the zone of the bbox centre when a tile is in it, else the
zone of most tiles. Regression tests: `crates/cloud/tests/composite_offline.rs`
(fails on 1.17.0: "strip 1/8 is only 0.0% valid").

**Remaining limits:**
- Only UTM↔UTM pairs are reprojected. A tile in another projection than
  the grid's is reported as a failed tile ("cannot reproject tile from
  EPSG:x …"), not composited.
- A cross-zone tile is resampled twice (zone → zone, then onto the grid),
  both bilinear: slightly smoother than a same-zone tile.
- A scene whose mask tiles all fail is composited unmasked (unchanged
  behaviour); the failures are counted and printed.

## STAC composite: things to know (after 1.17.0)

- Date selection changed default (`--date-selection cloud`); the old rule
  is `--date-selection tiles`. `eo:cloud_cover` describes whole tiles
  (110 km for Sentinel-2): for a bbox much smaller than a tile prefer
  `--date-selection local`.
- `--date-selection local` measures at most `max(4 × max-scenes, 24)`
  dates, pre-ranked by `eo:cloud_cover`.
- `--scl-keep` sets the Sentinel-2 SCL classes kept (default 4, 5, 6,
  11). It was ignored up to 1.18.0 and is honoured again after it. Over salt
  flats the SCL can call bright salt cloud: on Salar de Uyuni,
  2026-09-24, 0.95 % of the frame was classes 9/8/7 although it was salt,
  and the default mask left it empty; keep 8, 9 (and 10) there.
  `--scl-asset` is still ignored (a warning says so).
- `--resolution` picks the coarsest overview not coarser than the output
  pixel and then resamples bilinearly; it does not area-average. The SCL
  mask (20 m) is still read at full resolution below a 40 m output.
- The valid percentage of the coverage report counts cells filled by the
  neighbour-mean gap fill as valid.
- Over water a multi-date median leaves glint, swell and cloud remnants;
  there is no best-pixel / single-date mode yet.
