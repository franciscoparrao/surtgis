# Use GEM-15 and mix DEMs on different vertical datums

**GEM-15** (Batchu et al. 2026, [EarthArXiv 16034](https://eartharxiv.org/repository/view/16034/);
CC BY 4.0) is Google's global elevation dataset at 15 m from sub-metre
optical stereo acquired through 2024. It has a surface model (`dsm`), its
within-cell 5th/50th/95th percentiles (`dsm_p5`, `dsm_p50`, `dsm_p95`)
and standard deviation (`dsm_std`, surface roughness), and a bare-earth
terrain model (`dtm`). It covers most ice-free land except Russia,
China, Mongolia and Greenland; water and stereo failures are masked
(NaN). Heights are on the **EGM96** geoid. Cite the paper when you use it.

## Fetch a layer for an area

```bash
surtgis gem15 fetch macul_dtm.tif --bbox=-70.56,-33.53,-70.44,-33.44
surtgis gem15 fetch macul_dsm_std.tif --bbox=-70.56,-33.53,-70.44,-33.44 --layer dsm_std
```

`--bbox` is in degrees. SurtGIS reads only the window it needs from each
1° tile of the public bucket and mosaics them on one grid: by default the
UTM zone of the box centre at 15 m, aligned with the tiles, so values in
that zone are copied unchanged (tiles in another zone are warped
bilinearly). `--to <EPSG>` and `--res <m>` choose another grid.
`surtgis gem15 tiles --bbox=…` lists the tiles a box touches and whether
they exist.

## Vertical datums

Global DEMs do not share a vertical reference:

| DEM | Heights |
|---|---|
| Copernicus GLO-30, FABDEM | EGM2008 |
| SRTM, NASADEM, ALOS AW3D30, GEM-15 | EGM96 |
| USGS 3DEP (LiDAR DTMs) | NAVD88 (GEOID18) |
| GNSS, ICESat-2 | WGS 84 ellipsoid |

The difference is smooth and usually below a metre (−0.08 to −0.35 m
around Santiago), but it reaches several metres in some mountain ranges
and it biases any comparison. NAVD88 needs one more step: GEOID18 is
relative to the NAD83(2011) ellipsoid, which sits about a metre from
WGS 84 in the US, so SurtGIS adds the official NGS frame shift (as PROJ
does). Near Boulder, NAVD88 → EGM2008 is −0.69 m. SurtGIS converts with the NGA geoid grids
that PROJ publishes on its CDN, reading only the window around the
raster:

```bash
surtgis vertical-datum nasadem.tif nasadem_egm2008.tif --from egm96 --to egm2008
surtgis vertical-datum lidar_3dep.tif lidar_egm2008.tif --from navd88 --to egm2008
surtgis gem15 fetch dtm_egm2008.tif --bbox=… --to-datum egm2008
surtgis uncertainty ensemble cop.tif nasadem.tif alos.tif gem15.tif -o out/ -d slope \
  --datums egm2008,egm96,egm96,egm96
```

In an ensemble, `--datums` lists one datum per input and converts every
DEM to the datum of the first. The shifts agree with GDAL's bilinear
sampling of the same grids to the millimetre.

## Read any remote COG with a lon/lat box

Every `surtgis cog` subcommand takes `--bbox-crs`, so the box can be in
degrees whatever the COG's CRS:

```bash
surtgis cog fetch https://…/mosaic.tif out.tif --bbox=-70.56,-33.53,-70.44,-33.44 --bbox-crs 4326
```

The box is reprojected with densified edges, so the result covers the
whole requested area.
