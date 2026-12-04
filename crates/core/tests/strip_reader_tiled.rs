//! `StripReader` on a tiled GeoTIFF: each strip is a row of tiles.
//!
//! Before, `StripReader::open` called `strip_count()`, which the `tiff`
//! crate rejects for tiled files, so every streaming command and the
//! `--max-memory` size estimate failed on COG / `TILED=YES` input
//! ("Cannot get strip count ... got Tile"; reported from gem15-salado on a
//! 8692 x 6508 DEM with `terrain tpi --max-memory 3G`).
//!
//! Fixture: 37 x 23 Float32, 16 x 16 tiles (edge tiles cut in both axes),
//! DEFLATE + PREDICTOR=3, written by GDAL 3.11 — the layout of the report.

use std::path::PathBuf;

use surtgis_core::io::StripReader;
use surtgis_core::io::read_geotiff;
use surtgis_core::raster::Raster;

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiled_deflate_pred3.tif")
}

#[test]
fn tiled_file_reads_like_the_whole_image() {
    let whole: Raster<f64> = read_geotiff(fixture(), None).unwrap();
    let mut reader = StripReader::open(&fixture()).unwrap();
    assert_eq!((reader.rows(), reader.cols()), (23, 37));
    assert_eq!(reader.rows_per_strip(), 16);
    assert_eq!(reader.num_strips(), 2);
    assert_eq!(reader.transform(), whole.transform());

    let all = reader.read_rows(0, 23).unwrap();
    assert_eq!(all.dim(), (23, 37));
    for r in 0..23 {
        for c in 0..37 {
            assert_eq!(all[[r, c]], whole.get(r, c).unwrap(), "({r},{c})");
        }
    }
    // A window across the tile-row boundary, as the streaming halo reads.
    let part = reader.read_rows(10, 9).unwrap();
    for r in 0..9 {
        for c in 0..37 {
            assert_eq!(part[[r, c]], whole.get(r + 10, c).unwrap());
        }
    }
}
