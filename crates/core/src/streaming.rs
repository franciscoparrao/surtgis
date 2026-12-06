//! Streaming processor for window-based raster algorithms.
//!
//! Processes rasters strip-by-strip with bounded memory, enabling
//! arbitrarily large DEMs for algorithms that only need a local window.

use std::path::Path;

use ndarray::Array2;

use crate::error::Result;
use crate::io::strip_reader::StripReader;
use crate::io::strip_writer::{StripWriterConfig, write_geotiff_streaming};

/// Per-chunk geographic context for latitude-dependent cell-size
/// corrections, passed to [`WindowAlgorithm::process_chunk_geo`].
///
/// Geographic (lon/lat) rasters need a per-row metric cell size because a
/// degree of longitude shrinks with latitude (the batch path applies this
/// via `CellSizes`/`cell_dimensions` in the `algorithms` crate). `core` sits
/// below `algorithms` in the dependency graph and does not know that
/// ellipsoidal formula, so [`StripProcessor`] only supplies the raw
/// ingredients an implementation needs to derive each row's latitude:
///
/// - `row_offset`: absolute row index (within the full raster) of local
///   output row 0 in the current chunk. The absolute row for local row
///   `r` is `row_offset + r`.
/// - `origin_y`, `pixel_height`: from the raster's [`crate::GeoTransform`],
///   so the latitude of absolute row `ar` is
///   `origin_y + (ar as f64 + 0.5) * pixel_height`.
#[derive(Debug, Clone, Copy)]
pub struct GeoRowContext {
    /// Absolute row index (in the full raster) of local output row 0.
    pub row_offset: usize,
    /// Y coordinate of the raster's top-left corner (degrees).
    pub origin_y: f64,
    /// Pixel height in degrees (usually negative).
    pub pixel_height: f64,
}

/// Trait for algorithms that operate on a moving window.
///
/// Implementations define the kernel radius and how to process a chunk
/// of rows. The [`StripProcessor`] handles I/O and buffer management.
pub trait WindowAlgorithm: Send + Sync {
    /// Kernel radius (1 for 3x3, 10 for 21x21).
    fn kernel_radius(&self) -> usize;

    /// Process a chunk of input rows, producing output rows.
    ///
    /// `input` has `(chunk_rows + top_pad + bottom_pad)` rows x cols columns,
    /// where the padding is the halo clamped to image bounds.
    /// `output` has `chunk_rows` rows x cols columns.
    /// The algorithm should write results for the center rows only.
    fn process_chunk(
        &self,
        input: &Array2<f64>,
        output: &mut Array2<f64>,
        nodata: Option<f64>,
        cell_size_x: f64,
        cell_size_y: f64,
    );

    /// Like [`process_chunk`](Self::process_chunk), but also receives
    /// per-chunk geographic context so implementations can apply a
    /// latitude-dependent cell-size correction on geographic (lon/lat)
    /// rasters — mirroring the batch path's `CellSizes::for_dem` behavior.
    ///
    /// `geo_ctx` is `Some` only when the raster's CRS is geographic
    /// ([`crate::crs::CRS::is_geographic`]); it is `None` for projected
    /// rasters and for rasters with no CRS at all.
    ///
    /// The default implementation ignores `geo_ctx` and forwards to
    /// [`process_chunk`](Self::process_chunk) unchanged, so existing
    /// implementations that don't override this method keep their
    /// current (uncorrected) behavior on geographic rasters. Algorithms
    /// that need correct results on geographic CRSs (slope, aspect,
    /// hillshade, multidirectional hillshade) override it.
    fn process_chunk_geo(
        &self,
        input: &Array2<f64>,
        output: &mut Array2<f64>,
        nodata: Option<f64>,
        cell_size_x: f64,
        cell_size_y: f64,
        _geo_ctx: Option<GeoRowContext>,
    ) {
        self.process_chunk(input, output, nodata, cell_size_x, cell_size_y);
    }
}

/// Streaming processor that reads and writes GeoTIFF strip-by-strip.
///
/// Memory usage is bounded to approximately
/// `(chunk_rows + 2 * radius) * cols * 8` bytes for input plus
/// `chunk_rows * cols * 8` bytes for output.
pub struct StripProcessor {
    /// Number of output rows per chunk (default: 256).
    pub chunk_rows: usize,
}

impl StripProcessor {
    /// Create a new `StripProcessor` with the given chunk size.
    pub fn new(chunk_rows: usize) -> Self {
        Self { chunk_rows }
    }

    /// Process an entire raster file using streaming I/O.
    ///
    /// Returns `(rows, cols)` of the processed raster.
    pub fn process<A: WindowAlgorithm>(
        &self,
        input_path: &Path,
        output_path: &Path,
        algorithm: &A,
        compress: bool,
    ) -> Result<(usize, usize)> {
        let reader = StripReader::open(input_path)?;
        let rows = reader.rows();
        let cols = reader.cols();
        let radius = algorithm.kernel_radius();

        let nodata = reader.nodata();

        let config = StripWriterConfig {
            rows,
            cols,
            transform: reader.transform().clone(),
            crs: reader.crs().cloned(),
            // The output buffer masks cells with NaN (padding and every
            // WindowAlgorithm write NaN, never the input sentinel), so the
            // declared nodata must be NaN too. Propagating a finite input
            // sentinel here would make GDAL/QGIS/rasterio treat the NaN
            // cells as valid data.
            nodata: Some(f64::NAN),
            compress,
            rows_per_strip: self.chunk_rows as u32,
        };
        let cell_size_x = reader.transform().pixel_width.abs();
        let cell_size_y = reader.transform().pixel_height.abs();

        // REG-1: geographic (lon/lat) CRS needs a per-row latitude
        // correction, same as the batch path (`CellSizes::for_dem`).
        // Captured before `reader` moves into the RefCell below.
        let is_geographic = reader.crs().is_some_and(|c| c.is_geographic());
        let origin_y = reader.transform().origin_y;
        let pixel_height = reader.transform().pixel_height;

        // Use RefCell to share the reader with the sequential write callback.
        let reader_cell = std::cell::RefCell::new(reader);

        let mut current_out_row = 0usize;

        write_geotiff_streaming(output_path, &config, |_strip_idx, out_strip_rows| {
            let mut reader = reader_cell.borrow_mut();

            // Determine output row range
            let out_start = current_out_row;
            let out_end = (current_out_row + out_strip_rows).min(rows);
            let actual_out_rows = out_end - out_start;

            // Input range with halo (clamped to image bounds)
            let in_start = out_start.saturating_sub(radius);
            let in_end = (out_end + radius).min(rows);

            // Read the available input rows
            let raw_input = reader.read_rows(in_start, in_end - in_start)?;

            // Build a padded input buffer that always has exactly
            // (actual_out_rows + 2*radius) rows with the output centered.
            // Rows outside the image are filled with NaN.
            let padded_rows = actual_out_rows + 2 * radius;
            let mut input = Array2::<f64>::from_elem((padded_rows, cols), f64::NAN);

            // How many halo rows are missing at the top?
            let top_pad = radius.saturating_sub(out_start);
            // Copy raw data into the padded buffer at the right offset
            let copy_rows = raw_input.nrows().min(padded_rows - top_pad);
            input
                .slice_mut(ndarray::s![top_pad..top_pad + copy_rows, ..])
                .assign(&raw_input.slice(ndarray::s![..copy_rows, ..]));

            // Prepare output buffer
            let mut output = Array2::<f64>::from_elem((actual_out_rows, cols), f64::NAN);

            // Process: input[radius..radius+actual_out_rows] are the center rows
            let geo_ctx = is_geographic.then_some(GeoRowContext {
                row_offset: out_start,
                origin_y,
                pixel_height,
            });
            process_in_blocks(
                algorithm,
                &input,
                &mut output,
                radius,
                nodata,
                cell_size_x,
                cell_size_y,
                geo_ctx,
            );

            current_out_row = out_end;
            Ok(output)
        })?;

        Ok((rows, cols))
    }
}

/// Smallest block, in output rows, that [`process_in_blocks`] hands to one
/// thread. Small enough to give a 256-row strip ~16 blocks, large enough
/// that copying the halo stays a small fraction of the work.
const MIN_BLOCK_ROWS: usize = 16;

/// Run `algorithm` over one padded strip, split into row blocks that are
/// processed in parallel (with the `parallel` feature).
///
/// `input` holds `output.nrows() + 2 * radius` rows, output rows centred.
/// Each block gets its own copy of its rows plus the halo, so every output
/// cell sees exactly the window it would see in a single call: the result
/// is bit-identical to calling `process_chunk_geo` once on the whole strip,
/// because a `WindowAlgorithm`'s output row depends only on the input rows
/// within `radius` of it. `geo_ctx.row_offset` is shifted per block so
/// latitude-dependent cell sizes stay correct.
///
/// Until v1.10.4 the whole strip ran on one thread, so the streaming path
/// (every terrain command on a raster above 500 MB) ignored the thread
/// count.
#[allow(clippy::too_many_arguments)]
fn process_in_blocks<A: WindowAlgorithm>(
    algorithm: &A,
    input: &Array2<f64>,
    output: &mut Array2<f64>,
    radius: usize,
    nodata: Option<f64>,
    cell_size_x: f64,
    cell_size_y: f64,
    geo_ctx: Option<GeoRowContext>,
) {
    let out_rows = output.nrows();
    let cols = output.ncols();
    let block = MIN_BLOCK_ROWS.max(2 * radius);
    if out_rows < 2 * block {
        algorithm.process_chunk_geo(input, output, nodata, cell_size_x, cell_size_y, geo_ctx);
        return;
    }

    let run_block = |start: usize| {
        let end = (start + block).min(out_rows);
        let sub_in = input
            .slice(ndarray::s![start..end + 2 * radius, ..])
            .to_owned();
        let mut sub_out = Array2::<f64>::from_elem((end - start, cols), f64::NAN);
        let sub_geo = geo_ctx.map(|g| GeoRowContext {
            row_offset: g.row_offset + start,
            ..g
        });
        algorithm.process_chunk_geo(
            &sub_in,
            &mut sub_out,
            nodata,
            cell_size_x,
            cell_size_y,
            sub_geo,
        );
        (start, sub_out)
    };

    let starts: Vec<usize> = (0..out_rows).step_by(block).collect();
    #[cfg(feature = "parallel")]
    let blocks: Vec<(usize, Array2<f64>)> = {
        use ndarray::parallel::prelude::*;
        starts.into_par_iter().map(run_block).collect()
    };
    #[cfg(not(feature = "parallel"))]
    let blocks: Vec<(usize, Array2<f64>)> = starts.into_iter().map(run_block).collect();

    for (start, sub_out) in blocks {
        let n = sub_out.nrows();
        output
            .slice_mut(ndarray::s![start..start + n, ..])
            .assign(&sub_out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GeoTransform;
    use crate::io::{StripReader, write_geotiff};
    use crate::raster::Raster;
    use tempfile::TempDir;

    /// Minimal `WindowAlgorithm` mirroring the real implementations'
    /// masking contract: nodata/NaN cells produce NaN in the output.
    struct MaskToNan;

    impl WindowAlgorithm for MaskToNan {
        fn kernel_radius(&self) -> usize {
            1
        }

        fn process_chunk(
            &self,
            input: &Array2<f64>,
            output: &mut Array2<f64>,
            nodata: Option<f64>,
            _cell_size_x: f64,
            _cell_size_y: f64,
        ) {
            for r in 0..output.nrows() {
                for c in 0..output.ncols() {
                    let v = input[(r + 1, c)];
                    let masked = v.is_nan() || nodata.is_some_and(|nd| v == nd);
                    output[(r, c)] = if masked { f64::NAN } else { v };
                }
            }
        }
    }

    #[test]
    fn output_declares_nan_nodata_over_finite_input_sentinel() {
        // Regression (audit R4, H3): the output buffer masks cells with
        // NaN, but the writer config used to propagate the input's finite
        // sentinel (`nodata.or(Some(f64::NAN))`) into GDAL_NODATA — so
        // external tools saw tag=-9999 over NaN pixels and treated every
        // NaN as valid data. Invisible to any read-back through SurtGIS
        // itself, which re-normalizes on read; assert on the raw tag.
        let dir = TempDir::new().unwrap();
        let input_path = dir.path().join("in.tif");
        let output_path = dir.path().join("out.tif");

        let mut r = Raster::<f32>::from_vec(vec![5.0; 64], 8, 8).unwrap();
        r.set(3, 3, -9999.0).unwrap();
        r.set_transform(GeoTransform::new(0.0, 80.0, 10.0, -10.0));
        r.set_nodata(Some(-9999.0));
        write_geotiff(&r, &input_path, None).unwrap();
        // Precondition: the input really carries the finite sentinel tag.
        assert_eq!(
            StripReader::open(&input_path).unwrap().nodata(),
            Some(-9999.0)
        );

        StripProcessor::new(4)
            .process(&input_path, &output_path, &MaskToNan, false)
            .unwrap();

        let tag = StripReader::open(&output_path).unwrap().nodata();
        assert!(
            tag.is_some_and(f64::is_nan),
            "output GDAL_NODATA must be NaN (pixels are NaN-masked), got {tag:?}"
        );
    }
}
