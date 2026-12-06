//! The real `StripProcessor` splits every strip into row blocks processed in
//! parallel (v1.10.5). This test checks that the split changes nothing: its
//! output must equal, bit for bit, one `process_chunk_geo` call per strip
//! with the same NaN halo padding, the behaviour up to v1.10.4.
//!
//! Strips of 100 rows over 300 rows give several blocks per strip for every
//! kernel tested (radius 1 -> blocks of 16 rows, TPI radius 10 -> blocks of
//! 20 rows), and the geographic DEM exercises the per-block `row_offset`.

use ndarray::{Array2, s};
use surtgis_algorithms::terrain::{
    CurvatureStreaming, HillshadeStreaming, SlopeStreaming, TpiStreaming,
};
use surtgis_core::crs::CRS;
use surtgis_core::io::{read_geotiff_from_buffer, write_geotiff_to_buffer};
use surtgis_core::raster::Raster;
use surtgis_core::{GeoRowContext, GeoTransform, StripProcessor, WindowAlgorithm};

const ROWS: usize = 300;
const COLS: usize = 53;
const CHUNK_ROWS: usize = 100;

fn dem(geographic: bool) -> Raster<f64> {
    let mut dem = Raster::new(ROWS, COLS);
    if geographic {
        dem.set_transform(GeoTransform::new(-71.0, -40.0, 0.001, -0.001));
        dem.set_crs(Some(CRS::from_epsg(4326)));
    } else {
        dem.set_transform(GeoTransform::new(0.0, ROWS as f64 * 5.0, 5.0, -5.0));
    }
    for r in 0..ROWS {
        for c in 0..COLS {
            let (x, y) = (c as f64, r as f64);
            let z = 300.0
                + 30.0 * (x * 0.31).sin()
                + 22.0 * (y * 0.07).cos()
                + 0.4 * x * y / 10.0
                + ((r * 7 + c * 13) % 17) as f64 * 1.5;
            dem.set(r, c, z).unwrap();
        }
    }
    dem.set(150, 20, f64::NAN).unwrap(); // nodata hole on a block seam region
    dem
}

/// One `process_chunk_geo` call per strip: the pre-1.10.5 behaviour.
fn reference<A: WindowAlgorithm>(input: &Raster<f64>, algo: &A, geographic: bool) -> Array2<f64> {
    let data = input.data();
    let radius = algo.kernel_radius();
    let t = input.transform();
    let mut out = Array2::<f64>::from_elem((ROWS, COLS), f64::NAN);
    let mut start = 0;
    while start < ROWS {
        let end = (start + CHUNK_ROWS).min(ROWS);
        let n = end - start;
        let mut padded = Array2::<f64>::from_elem((n + 2 * radius, COLS), f64::NAN);
        let in_start = start.saturating_sub(radius);
        let in_end = (end + radius).min(ROWS);
        let top_pad = radius.saturating_sub(start);
        padded
            .slice_mut(s![top_pad..top_pad + (in_end - in_start), ..])
            .assign(&data.slice(s![in_start..in_end, ..]));
        let mut strip = Array2::<f64>::from_elem((n, COLS), f64::NAN);
        let geo = geographic.then_some(GeoRowContext {
            row_offset: start,
            origin_y: t.origin_y,
            pixel_height: t.pixel_height,
        });
        algo.process_chunk_geo(
            &padded,
            &mut strip,
            input.nodata(),
            t.pixel_width.abs(),
            t.pixel_height.abs(),
            geo,
        );
        out.slice_mut(s![start..end, ..]).assign(&strip);
        start = end;
    }
    out
}

fn check<A: WindowAlgorithm>(algo: &A, label: &str) {
    for geographic in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let in_path = dir.path().join("in.tif");
        let out_path = dir.path().join("out.tif");
        std::fs::write(
            &in_path,
            write_geotiff_to_buffer(&dem(geographic), None).unwrap(),
        )
        .unwrap();
        // The reference reads the same file, so both see identical inputs.
        let input =
            read_geotiff_from_buffer::<f64>(&std::fs::read(&in_path).unwrap(), None).unwrap();

        StripProcessor::new(CHUNK_ROWS)
            .process(&in_path, &out_path, algo, false)
            .unwrap();
        let got =
            read_geotiff_from_buffer::<f64>(&std::fs::read(&out_path).unwrap(), None).unwrap();
        let want = reference(&input, algo, geographic);

        let mut finite = 0;
        for r in 0..ROWS {
            for c in 0..COLS {
                // The streaming writer stores f32: compare at that precision.
                let g = got.get(r, c).unwrap() as f32;
                let w = want[[r, c]] as f32;
                assert!(
                    g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()),
                    "{label} (geographic={geographic}) differs at ({r},{c}): {g} vs {w}"
                );
                finite += usize::from(w.is_finite());
            }
        }
        assert!(
            finite > ROWS * COLS / 2,
            "{label}: too few finite cells ({finite})"
        );
    }
}

#[test]
fn slope_blocks_are_bitwise_identical() {
    check(&SlopeStreaming::default(), "slope");
}

#[test]
fn hillshade_blocks_are_bitwise_identical() {
    check(&HillshadeStreaming::default(), "hillshade");
}

#[test]
fn tpi_radius_10_blocks_are_bitwise_identical() {
    check(&TpiStreaming { radius: 10 }, "tpi r=10");
}

#[test]
fn curvature_blocks_are_bitwise_identical() {
    check(&CurvatureStreaming::default(), "curvature");
}
