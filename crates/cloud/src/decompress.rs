//! Tile decompression for COG tiles.
//!
//! Supports DEFLATE (via `flate2`), LZW (via `weezl`), and uncompressed.

use crate::error::{CloudError, Result};
use num_traits::NumCast;
use surtgis_core::RasterElement;

/// TIFF compression codes.
pub mod compression {
    /// No compression (raw samples).
    pub const NONE: u16 = 1;
    /// LZW compression.
    pub const LZW: u16 = 5;
    /// DEFLATE (zlib) compression.
    pub const DEFLATE: u16 = 8;
    /// ZSTD (GDAL `COMPRESS=ZSTD`, libtiff code 50000).
    pub const ZSTD: u16 = 50000;
    /// Adobe's DEFLATE variant (same codec, different tag value).
    pub const ADOBE_DEFLATE: u16 = 32946;
    /// LERC (GDAL `COMPRESS=LERC`, `LERC_DEFLATE`, `LERC_ZSTD`).
    pub const LERC: u16 = 34887;
}

/// TIFF sample format codes.
pub mod sample_format {
    /// Unsigned integer samples.
    pub const UNSIGNED_INT: u16 = 1;
    /// Signed (two's complement) integer samples.
    pub const SIGNED_INT: u16 = 2;
    /// IEEE floating-point samples.
    pub const FLOAT: u16 = 3;
}

/// Upper bound on a decompressed tile, above which the input is treated as
/// malformed / a decompression bomb and rejected instead of allocated.
///
/// A well-formed COG tile decompresses to exactly `expected_raw_size`
/// (`tile_w × tile_h × bytes_per_pixel`). We allow a little slack for
/// encoder padding; anything beyond it is refused. Without this, a crafted
/// DEFLATE stream inflates unbounded, entirely outside the composite's
/// `MemoryBudget` (which reserved only the tile's nominal size). The v0.17
/// fuzzing hardened `core`'s parsers, not this network-facing path.
fn decompress_cap(expected_raw_size: usize) -> usize {
    expected_raw_size
        .saturating_add(expected_raw_size / 16)
        .saturating_add(4096)
}

/// Decompress raw tile bytes according to the compression method.
///
/// The decompressed output is bounded by [`decompress_cap`]; a stream that
/// would expand past it is rejected before the excess is allocated.
pub fn decompress_tile(
    data: &[u8],
    compression_code: u16,
    expected_raw_size: usize,
) -> Result<Vec<u8>> {
    match compression_code {
        compression::NONE => Ok(data.to_vec()),

        #[cfg(feature = "deflate")]
        compression::DEFLATE | compression::ADOBE_DEFLATE => {
            // TIFF DEFLATE tiles use zlib format (with 2-byte header),
            // not raw deflate. Try zlib first, fall back to raw deflate.
            let cap = decompress_cap(expected_raw_size);
            match inflate_capped(flate2::read::ZlibDecoder::new(data), expected_raw_size, cap) {
                Ok(out) => Ok(out),
                Err(_) => {
                    // Fallback: raw deflate (no zlib header).
                    inflate_capped(
                        flate2::read::DeflateDecoder::new(data),
                        expected_raw_size,
                        cap,
                    )
                    .map_err(|e| CloudError::Decompress(format!("DEFLATE: {}", e)))
                }
            }
        }

        #[cfg(not(feature = "deflate"))]
        compression::DEFLATE | compression::ADOBE_DEFLATE => {
            Err(CloudError::UnsupportedCompression(compression_code))
        }

        #[cfg(feature = "lzw")]
        compression::LZW => {
            // weezl `decode_bytes` writes into a fixed buffer, so the bomb
            // is never allocated: if the output fills the cap before the
            // input is fully consumed, the tile is malformed/oversized.
            let cap = decompress_cap(expected_raw_size);
            let mut decoder =
                weezl::decode::Decoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8);
            let mut out = vec![0u8; cap];
            // `decode_bytes` decodes a prefix per call: loop until the buffer
            // is full, the end code is seen, or no progress is made.
            let (mut consumed_in, mut consumed_out) = (0usize, 0usize);
            let status = loop {
                let r = decoder.decode_bytes(&data[consumed_in..], &mut out[consumed_out..]);
                consumed_in += r.consumed_in;
                consumed_out += r.consumed_out;
                let st = r
                    .status
                    .map_err(|e| CloudError::Decompress(format!("LZW: {}", e)))?;
                let stalled = r.consumed_in == 0 && r.consumed_out == 0;
                if matches!(st, weezl::LzwStatus::Done)
                    || consumed_out >= cap
                    || consumed_in >= data.len()
                    || stalled
                {
                    break st;
                }
            };
            let result = weezl::BufferResult {
                consumed_in,
                consumed_out,
                status: Ok(status),
            };
            // A complete tile is all we need: like libtiff, keep the first
            // `expected_raw_size` bytes and ignore what the stream encodes
            // past them (some writers, e.g. the ALOS AW3D30 COGs on
            // Planetary Computer, emit extra codes before EOI). The cap
            // still bounds the allocation.
            if result.consumed_out >= expected_raw_size {
                out.truncate(expected_raw_size);
                return Ok(out);
            }
            if result.consumed_in < data.len() && !matches!(status, weezl::LzwStatus::Done) {
                return Err(CloudError::Decompress(format!(
                    "LZW: stream stopped after {} of {expected_raw_size} bytes with input left; malformed input",
                    result.consumed_out
                )));
            }
            out.truncate(result.consumed_out);
            Ok(out)
        }

        #[cfg(not(feature = "lzw"))]
        compression::LZW => Err(CloudError::UnsupportedCompression(compression_code)),

        #[cfg(feature = "zstd")]
        compression::ZSTD => {
            let cap = decompress_cap(expected_raw_size);
            let decoder = ruzstd::decoding::StreamingDecoder::new(data)
                .map_err(|e| CloudError::Decompress(format!("ZSTD: {e}")))?;
            inflate_capped(decoder, expected_raw_size, cap)
                .map_err(|e| CloudError::Decompress(format!("ZSTD: {e}")))
        }

        #[cfg(not(feature = "zstd"))]
        compression::ZSTD => Err(CloudError::UnsupportedCompression(compression_code)),

        #[cfg(feature = "lerc")]
        compression::LERC => decode_lerc(data, expected_raw_size),

        #[cfg(not(feature = "lerc"))]
        compression::LERC => Err(CloudError::UnsupportedCompression(compression_code)),

        _ => Err(CloudError::UnsupportedCompression(compression_code)),
    }
}

/// Read `reader` to the end, refusing more than `cap` bytes.
#[cfg(feature = "lerc")]
fn read_capped(reader: impl std::io::Read, cap: usize, what: &str) -> Result<Vec<u8>> {
    use std::io::Read;
    let mut out = Vec::new();
    reader
        .take(cap as u64 + 1)
        .read_to_end(&mut out)
        .map_err(|e| CloudError::Decompress(format!("{what}: {e}")))?;
    if out.len() > cap {
        return Err(CloudError::Decompress(format!(
            "{what}: output exceeds {cap} bytes; malformed input"
        )));
    }
    Ok(out)
}

/// Decode a LERC tile (TIFF compression 34887) to raw little-endian
/// samples, pixel-interleaved, `expected_raw_size` bytes.
///
/// GDAL may wrap the LERC blob in DEFLATE or ZSTD (`LercParameters` tag
/// 50674); the wrapper is recognised from the blob's own signature, so the
/// tag is not needed. Cells outside the LERC validity mask become NaN for
/// floating-point data (as libtiff does) and 0 for integers.
#[cfg(feature = "lerc")]
#[cfg_attr(
    not(any(feature = "zstd", feature = "deflate")),
    allow(unused_variables, unreachable_code)
)]
fn decode_lerc(data: &[u8], expected_raw_size: usize) -> Result<Vec<u8>> {
    use lerc_core::PixelData;
    use std::borrow::Cow;
    const ZSTD_MAGIC: [u8; 4] = [0x28, 0xB5, 0x2F, 0xFD];
    let is_lerc = |b: &[u8]| b.starts_with(b"Lerc2 ") || b.starts_with(b"CntZImage ");
    // A LERC blob is at most the raw samples plus header and mask.
    let cap = expected_raw_size.saturating_mul(2).saturating_add(1 << 20);
    let blob: Cow<[u8]> = if is_lerc(data) {
        Cow::Borrowed(data)
    } else if data.starts_with(&ZSTD_MAGIC) {
        #[cfg(feature = "zstd")]
        {
            let dec = ruzstd::decoding::StreamingDecoder::new(data)
                .map_err(|e| CloudError::Decompress(format!("LERC_ZSTD: {e}")))?;
            Cow::Owned(read_capped(dec, cap, "LERC_ZSTD")?)
        }
        #[cfg(not(feature = "zstd"))]
        return Err(CloudError::Decompress(
            "LERC_ZSTD tile needs the `zstd` feature".into(),
        ));
    } else if data.len() >= 2
        && data[0] == 0x78
        && ((data[0] as u16) << 8 | data[1] as u16) % 31 == 0
    {
        #[cfg(feature = "deflate")]
        {
            Cow::Owned(read_capped(
                flate2::read::ZlibDecoder::new(data),
                cap,
                "LERC_DEFLATE",
            )?)
        }
        #[cfg(not(feature = "deflate"))]
        return Err(CloudError::Decompress(
            "LERC_DEFLATE tile needs the `deflate` feature".into(),
        ));
    } else {
        return Err(CloudError::Decompress(
            "LERC tile is neither a LERC blob nor DEFLATE/ZSTD-wrapped".into(),
        ));
    };
    if !is_lerc(&blob) {
        return Err(CloudError::Decompress(
            "LERC tile: unwrapped data is not a LERC blob".into(),
        ));
    }
    let d = lerc_reader::decode(&blob).map_err(|e| CloudError::Decompress(format!("LERC: {e}")))?;
    let (w, h, depth) = (
        d.info.width as usize,
        d.info.height as usize,
        d.info.depth.max(1) as usize,
    );
    let valid = |pixel: usize| {
        d.mask
            .as_ref()
            .is_none_or(|m| m.get(pixel).is_some_and(|&v| v != 0))
    };
    macro_rules! to_bytes {
        ($v:expr, $invalid:expr) => {{
            let mut out = Vec::with_capacity($v.len() * std::mem::size_of_val(&$v[0]));
            for (i, x) in $v.iter().enumerate() {
                let x = if valid(i / depth) { *x } else { $invalid };
                out.extend_from_slice(&x.to_le_bytes());
            }
            out
        }};
    }
    let n = w * h * depth;
    let out = match &d.pixels {
        PixelData::F32(v) if v.len() == n => to_bytes!(v, f32::NAN),
        PixelData::F64(v) if v.len() == n => to_bytes!(v, f64::NAN),
        PixelData::I8(v) if v.len() == n => to_bytes!(v, 0i8),
        PixelData::U8(v) if v.len() == n => to_bytes!(v, 0u8),
        PixelData::I16(v) if v.len() == n => to_bytes!(v, 0i16),
        PixelData::U16(v) if v.len() == n => to_bytes!(v, 0u16),
        PixelData::I32(v) if v.len() == n => to_bytes!(v, 0i32),
        PixelData::U32(v) if v.len() == n => to_bytes!(v, 0u32),
        _ => {
            return Err(CloudError::Decompress(format!(
                "LERC: {w}×{h}×{depth} blob does not match its sample count"
            )));
        }
    };
    if out.len() != expected_raw_size {
        return Err(CloudError::Decompress(format!(
            "LERC: blob decodes to {} bytes, the tile needs {expected_raw_size}",
            out.len()
        )));
    }
    Ok(out)
}

/// Inflate `reader` into a buffer, refusing to allocate past `cap` bytes.
///
/// Reads at most `cap + 1` bytes: if the extra byte materializes the stream
/// expanded past the cap and is rejected as malformed.
#[cfg(feature = "deflate")]
fn inflate_capped(
    reader: impl std::io::Read,
    expected_raw_size: usize,
    cap: usize,
) -> std::result::Result<Vec<u8>, std::io::Error> {
    use std::io::Read;
    let mut out = Vec::with_capacity(expected_raw_size.min(cap));
    let mut limited = reader.take(cap as u64 + 1);
    limited.read_to_end(&mut out)?;
    if out.len() > cap {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("decompressed tile exceeds {cap} bytes; malformed input"),
        ));
    }
    Ok(out)
}

/// Undo horizontal differencing predictor (TIFF Predictor=2).
///
/// For each row, the first sample is stored as-is. Subsequent samples
/// store the difference from the previous sample as a WHOLE SAMPLE
/// (not individual bytes). For uint16, accumulate as u16 with wrapping.
pub fn undo_horizontal_differencing(data: &mut [u8], tile_width: usize, bytes_per_sample: usize) {
    undo_horizontal_differencing_multi(data, tile_width, bytes_per_sample, 1)
}

/// Same as [`undo_horizontal_differencing`] for pixel-interleaved tiles
/// with `samples_per_pixel` samples: TIFF predictor 2 differences each
/// sample against the same sample of the previous pixel, so the
/// accumulation stride is `samples_per_pixel` samples, row by row.
pub fn undo_horizontal_differencing_multi(
    data: &mut [u8],
    tile_width: usize,
    bytes_per_sample: usize,
    samples_per_pixel: usize,
) {
    let spp = samples_per_pixel.max(1);
    if tile_width == 0 || bytes_per_sample == 0 {
        return;
    }
    let row_bytes = tile_width * spp * bytes_per_sample;
    for row_start in (0..data.len()).step_by(row_bytes) {
        let row_end = (row_start + row_bytes).min(data.len());
        let row = &mut data[row_start..row_end];
        match bytes_per_sample {
            1 => {
                for i in spp..row.len() {
                    row[i] = row[i].wrapping_add(row[i - spp]);
                }
            }
            2 => {
                let samples = row.len() / 2;
                for i in spp..samples {
                    let p = (i - spp) * 2;
                    let prev = u16::from_le_bytes([row[p], row[p + 1]]);
                    let diff = u16::from_le_bytes([row[i * 2], row[i * 2 + 1]]);
                    let bytes = prev.wrapping_add(diff).to_le_bytes();
                    row[i * 2] = bytes[0];
                    row[i * 2 + 1] = bytes[1];
                }
            }
            4 => {
                let samples = row.len() / 4;
                for i in spp..samples {
                    let p = (i - spp) * 4;
                    let off = i * 4;
                    let prev = u32::from_le_bytes([row[p], row[p + 1], row[p + 2], row[p + 3]]);
                    let diff =
                        u32::from_le_bytes([row[off], row[off + 1], row[off + 2], row[off + 3]]);
                    let bytes = prev.wrapping_add(diff).to_le_bytes();
                    row[off..off + 4].copy_from_slice(&bytes);
                }
            }
            _ => {
                // Fallback: byte-level accumulation with the pixel stride
                // (may not be correct for >1 bps).
                let stride = bytes_per_sample * spp;
                for i in stride..row.len() {
                    row[i] = row[i].wrapping_add(row[i - stride]);
                }
            }
        }
    }
}

/// Undo floating-point predictor (TIFF Predictor=3).
///
/// Per TIFF Technical Note 3 — applies per row, in two steps:
///   1. Byte-wise cumulative sum with stride = `samples_per_pixel` (=1 for
///      grayscale DEM). Undoes the differencing applied during encoding.
///   2. Un-shuffle from planar (big-endian layout) to native-endian interleaved:
///      plane 0 = MSB of each sample, plane 1 = next byte, ..., last = LSB.
///
/// Matches the Rust `tiff` crate implementation (predict_f32) and libtiff.
/// Used by Copernicus DEM GLO-30/90, NASADEM, and other f32 COGs.
pub fn undo_floating_point_predictor(data: &mut [u8], tile_width: usize, bytes_per_sample: usize) {
    undo_floating_point_predictor_multi(data, tile_width, bytes_per_sample, 1)
}

/// Same as [`undo_floating_point_predictor`] but with explicit `samples_per_pixel`.
///
/// For multi-band (RGB etc.) use samples_per_pixel = number of bands.
/// For grayscale (DEM) use samples_per_pixel = 1.
pub fn undo_floating_point_predictor_multi(
    data: &mut [u8],
    tile_width: usize,
    bytes_per_sample: usize,
    samples_per_pixel: usize,
) {
    if tile_width == 0 || bytes_per_sample <= 1 || samples_per_pixel == 0 {
        return;
    }
    let row_bytes = tile_width * bytes_per_sample * samples_per_pixel;
    let mut tmp = vec![0u8; row_bytes];
    let n_samples_in_row = tile_width * samples_per_pixel;

    for row_start in (0..data.len()).step_by(row_bytes) {
        let row_end = (row_start + row_bytes).min(data.len());
        let row = &mut data[row_start..row_end];
        if row.len() != row_bytes {
            continue;
        }

        // Step 1: byte-wise cumsum with stride = samples_per_pixel.
        // (For grayscale, stride=1, so it's continuous byte-wise cumsum.)
        for i in samples_per_pixel..row_bytes {
            row[i] = row[i].wrapping_add(row[i - samples_per_pixel]);
        }

        // Step 2: un-shuffle planes → interleaved samples, big-endian to native.
        // Planar layout: [plane0 (MSB): sample 0, sample 1, ..., sample N-1,
        //                 plane1:        sample 0, sample 1, ..., sample N-1,
        //                 ...
        //                 plane{B-1} (LSB): sample 0, sample 1, ..., sample N-1]
        // where N = tile_width * samples_per_pixel, B = bytes_per_sample.
        match bytes_per_sample {
            4 => {
                for i in 0..n_samples_in_row {
                    let val = u32::from_be_bytes([
                        row[i],
                        row[n_samples_in_row + i],
                        row[2 * n_samples_in_row + i],
                        row[3 * n_samples_in_row + i],
                    ]);
                    let bytes = val.to_ne_bytes();
                    tmp[i * 4..i * 4 + 4].copy_from_slice(&bytes);
                }
            }
            8 => {
                for i in 0..n_samples_in_row {
                    let val = u64::from_be_bytes([
                        row[i],
                        row[n_samples_in_row + i],
                        row[2 * n_samples_in_row + i],
                        row[3 * n_samples_in_row + i],
                        row[4 * n_samples_in_row + i],
                        row[5 * n_samples_in_row + i],
                        row[6 * n_samples_in_row + i],
                        row[7 * n_samples_in_row + i],
                    ]);
                    let bytes = val.to_ne_bytes();
                    tmp[i * 8..i * 8 + 8].copy_from_slice(&bytes);
                }
            }
            2 => {
                for i in 0..n_samples_in_row {
                    let val = u16::from_be_bytes([row[i], row[n_samples_in_row + i]]);
                    let bytes = val.to_ne_bytes();
                    tmp[i * 2..i * 2 + 2].copy_from_slice(&bytes);
                }
            }
            _ => {
                for i in 0..n_samples_in_row {
                    for b in 0..bytes_per_sample {
                        tmp[i * bytes_per_sample + b] = row[b * n_samples_in_row + i];
                    }
                }
            }
        }
        row.copy_from_slice(&tmp);
    }
}

/// Convert raw decompressed bytes into typed values.
///
/// Interprets `raw` as an array of the appropriate type based on
/// `bits_per_sample` and `sample_format`, then casts each value to `T`.
pub fn bytes_to_typed<T: RasterElement>(
    raw: &[u8],
    bits_per_sample: u16,
    sample_format: u16,
) -> Result<Vec<T>> {
    let bps = bits_per_sample;
    let sf = sample_format;

    match (bps, sf) {
        (8, sample_format::UNSIGNED_INT) => cast_slice::<u8, T>(raw),
        (8, sample_format::SIGNED_INT) => cast_from_bytes::<i8, T>(raw),
        // 15-bit unsigned: tightly bit-packed (Sentinel-2 L2A on Planetary
        // Computer uses this for some bands to save 6.25 % on disk). See
        // BUG_TILE_DECODE_BPS15_STRIPING.md — previously this branch
        // mis-treated the buffer as padded u16, dropping 6.25 % of the
        // samples per tile and producing silent striping in composites.
        (15, sample_format::UNSIGNED_INT) => unpack_packed_to_u16::<T>(raw, 15),
        (16, sample_format::UNSIGNED_INT) => cast_from_le::<u16, T>(raw),
        (16, sample_format::SIGNED_INT) => cast_from_le::<i16, T>(raw),
        (32, sample_format::UNSIGNED_INT) => cast_from_le::<u32, T>(raw),
        (32, sample_format::SIGNED_INT) => cast_from_le::<i32, T>(raw),
        (32, sample_format::FLOAT) => cast_from_le::<f32, T>(raw),
        (64, sample_format::FLOAT) => cast_from_le::<f64, T>(raw),
        _ => Err(CloudError::UnsupportedDataType { bps, sf }),
    }
}

/// Unpack a TIFF buffer of unsigned integer samples that are stored at a
/// non-byte-aligned bit width (`bps` ∈ {9..=15}), packed MSB-first into the
/// byte stream as per the TIFF 6.0 spec § "FillOrder = 1". Returns one value
/// per sample, cast to `T`.
///
/// This matches GDAL and libtiff's behaviour on Planetary Computer Sentinel-2
/// L2A COGs, which store some bands at `bps=15` packed (491520 bytes for a
/// 512×512 tile rather than 524288 padded bytes).
fn unpack_packed_to_u16<T: RasterElement>(raw: &[u8], bps: u32) -> Result<Vec<T>> {
    if !(9..=16).contains(&bps) {
        return Err(CloudError::Decompress(format!(
            "unpack_packed_to_u16 called with unsupported bps={}",
            bps
        )));
    }
    let total_bits = (raw.len() as u64) * 8;
    if total_bits % (bps as u64) != 0 {
        return Err(CloudError::Decompress(format!(
            "raw data of {} bytes ({} bits) is not a clean multiple of {} bits per sample; \
             tile is likely truncated or the encoder padded samples in an unsupported way",
            raw.len(),
            total_bits,
            bps,
        )));
    }
    let n_samples = (total_bits / bps as u64) as usize;
    let mask: u32 = (1u32 << bps) - 1;

    let mut result = Vec::with_capacity(n_samples);
    let mut bit_pos: u64 = 0;
    for _ in 0..n_samples {
        let byte_offset = (bit_pos / 8) as usize;
        let bit_in_byte = (bit_pos % 8) as u32;

        // Read up to 3 bytes starting at byte_offset; for bps ≤ 16 plus any
        // 0..7 bit offset, the sample fits within 24 consecutive bits.
        let b0 = raw[byte_offset] as u32;
        let b1 = if byte_offset + 1 < raw.len() {
            raw[byte_offset + 1] as u32
        } else {
            0
        };
        let b2 = if byte_offset + 2 < raw.len() {
            raw[byte_offset + 2] as u32
        } else {
            0
        };
        let window: u32 = (b0 << 16) | (b1 << 8) | b2;
        let shift = 24 - bit_in_byte - bps;
        let sample = ((window >> shift) & mask) as u16;

        let f64_val = sample as f64;
        result.push(NumCast::from(f64_val).unwrap_or(T::default_nodata()));
        bit_pos += bps as u64;
    }
    Ok(result)
}

/// Cast a byte slice where each byte is one element.
fn cast_slice<S, T: RasterElement>(raw: &[u8]) -> Result<Vec<T>>
where
    S: Copy + Into<f64>,
{
    Ok(raw
        .iter()
        .map(|&b| {
            let src: S = unsafe { std::mem::transmute_copy(&b) };
            let f: f64 = src.into();
            NumCast::from(f).unwrap_or(T::default_nodata())
        })
        .collect())
}

/// Cast from i8 bytes.
fn cast_from_bytes<S, T: RasterElement>(raw: &[u8]) -> Result<Vec<T>>
where
    S: Copy + 'static,
{
    Ok(raw
        .iter()
        .map(|&b| {
            let v: S = unsafe { std::mem::transmute_copy(&b) };
            // Use NumCast to go through f64
            let f = unsafe { *(&v as *const S as *const i8) } as f64;
            NumCast::from(f).unwrap_or(T::default_nodata())
        })
        .collect())
}

/// Cast from little-endian multibyte types.
fn cast_from_le<S, T: RasterElement>(raw: &[u8]) -> Result<Vec<T>>
where
    S: Copy + 'static + LeRead,
{
    let elem_size = std::mem::size_of::<S>();
    if raw.len() % elem_size != 0 {
        return Err(CloudError::Decompress(format!(
            "raw data length {} not aligned to element size {}",
            raw.len(),
            elem_size
        )));
    }

    let count = raw.len() / elem_size;
    let mut result = Vec::with_capacity(count);

    for i in 0..count {
        let offset = i * elem_size;
        let value = S::read_le(&raw[offset..offset + elem_size]);
        let f64_val = value.to_f64_val();
        result.push(NumCast::from(f64_val).unwrap_or(T::default_nodata()));
    }

    Ok(result)
}

/// Trait for reading little-endian values from byte slices.
trait LeRead: Sized {
    fn read_le(data: &[u8]) -> Self;
    fn to_f64_val(&self) -> f64;
}

macro_rules! impl_le_read_int {
    ($t:ty) => {
        impl LeRead for $t {
            fn read_le(data: &[u8]) -> Self {
                let mut bytes = [0u8; std::mem::size_of::<$t>()];
                bytes.copy_from_slice(&data[..std::mem::size_of::<$t>()]);
                <$t>::from_le_bytes(bytes)
            }
            fn to_f64_val(&self) -> f64 {
                *self as f64
            }
        }
    };
}

impl_le_read_int!(u16);
impl_le_read_int!(i16);
impl_le_read_int!(u32);
impl_le_read_int!(i32);

impl LeRead for f32 {
    fn read_le(data: &[u8]) -> Self {
        let mut bytes = [0u8; 4];
        bytes.copy_from_slice(&data[..4]);
        f32::from_le_bytes(bytes)
    }
    fn to_f64_val(&self) -> f64 {
        *self as f64
    }
}

impl LeRead for f64 {
    fn read_le(data: &[u8]) -> Self {
        let mut bytes = [0u8; 8];
        bytes.copy_from_slice(&data[..8]);
        f64::from_le_bytes(bytes)
    }
    fn to_f64_val(&self) -> f64 {
        *self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "lerc")]
    mod lerc {
        use super::*;
        use lerc_writer::{EncodeOptions, MaskView, RasterView, encode};

        /// A 16×12 float tile with a hole, LERC-encoded losslessly.
        fn tile() -> (Vec<f32>, Vec<u8>, Vec<u8>) {
            let (w, h) = (16u32, 12u32);
            let vals: Vec<f32> = (0..w * h).map(|i| 1000.0 + i as f32 * 0.25).collect();
            let mask: Vec<u8> = (0..w * h).map(|i| (i % 7 != 3) as u8).collect();
            let mut opts = EncodeOptions::default();
            opts.max_z_error = 0.0;
            let blob = encode(
                RasterView::new(w, h, 1, &vals).unwrap(),
                Some(MaskView::new(w, h, &mask).unwrap()),
                opts,
            )
            .unwrap();
            (vals, mask, blob)
        }

        fn as_f32(b: &[u8]) -> Vec<f32> {
            b.chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        }

        fn check(out: &[u8], vals: &[f32], mask: &[u8]) {
            for ((got, want), m) in as_f32(out).iter().zip(vals).zip(mask) {
                if *m == 0 {
                    assert!(got.is_nan(), "masked cell must be NaN, got {got}");
                } else {
                    assert_eq!(got.to_bits(), want.to_bits());
                }
            }
        }

        #[test]
        fn plain_deflate_and_zstd_wrapped_tiles_decode_identically() {
            let (vals, mask, blob) = tile();
            let n = vals.len() * 4;
            check(
                &decompress_tile(&blob, compression::LERC, n).unwrap(),
                &vals,
                &mask,
            );
            #[cfg(feature = "deflate")]
            {
                use std::io::Write;
                let mut z =
                    flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
                z.write_all(&blob).unwrap();
                let wrapped = z.finish().unwrap();
                check(
                    &decompress_tile(&wrapped, compression::LERC, n).unwrap(),
                    &vals,
                    &mask,
                );
            }
            #[cfg(feature = "zstd")]
            {
                let mut wrapped = Vec::new();
                ruzstd::encoding::compress(
                    &blob[..],
                    &mut wrapped,
                    ruzstd::encoding::CompressionLevel::Fastest,
                );
                check(
                    &decompress_tile(&wrapped, compression::LERC, n).unwrap(),
                    &vals,
                    &mask,
                );
            }
        }

        #[test]
        fn wrong_size_and_garbage_are_errors_not_panics() {
            let (vals, _, blob) = tile();
            assert!(decompress_tile(&blob, compression::LERC, vals.len() * 4 + 4).is_err());
            assert!(decompress_tile(b"not a lerc blob at all", compression::LERC, 64).is_err());
            let mut truncated = blob.clone();
            truncated.truncate(blob.len() / 2);
            assert!(decompress_tile(&truncated, compression::LERC, vals.len() * 4).is_err());
        }
    }

    #[test]
    fn test_decompress_none() {
        let data = vec![1, 2, 3, 4];
        let out = decompress_tile(&data, compression::NONE, 4).unwrap();
        assert_eq!(out, data);
    }

    #[cfg(feature = "deflate")]
    #[test]
    fn test_decompress_deflate() {
        use std::io::Write;
        let original = vec![42u8; 256];
        let mut encoder =
            flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(&original).unwrap();
        let compressed = encoder.finish().unwrap();

        let decompressed =
            decompress_tile(&compressed, compression::DEFLATE, original.len()).unwrap();
        assert_eq!(decompressed, original);
    }

    /// A DEFLATE stream that inflates far past the expected tile size must be
    /// rejected, not allocated — the decompression-bomb guard (audit S2.3).
    #[cfg(feature = "deflate")]
    #[test]
    fn test_decompress_deflate_bomb_is_rejected() {
        use std::io::Write;
        // 8 MiB of zeros compresses to a tiny stream but claims a 1 KiB tile.
        let bomb_plain = vec![0u8; 8 * 1024 * 1024];
        let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::best());
        encoder.write_all(&bomb_plain).unwrap();
        let compressed = encoder.finish().unwrap();
        assert!(
            compressed.len() < 64 * 1024,
            "bomb should be tiny compressed"
        );

        let expected_tile = 1024; // pretend the tile is only 1 KiB
        let err = decompress_tile(&compressed, compression::DEFLATE, expected_tile);
        assert!(
            err.is_err(),
            "an 8 MiB expansion against a 1 KiB tile must be refused"
        );
    }

    /// A tile that decompresses to exactly its expected size still works
    /// (the cap has slack and does not clip well-formed tiles).
    #[cfg(feature = "deflate")]
    #[test]
    fn test_decompress_deflate_exact_size_ok() {
        use std::io::Write;
        let original = vec![7u8; 4096];
        let mut encoder =
            flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(&original).unwrap();
        let compressed = encoder.finish().unwrap();
        let out = decompress_tile(&compressed, compression::DEFLATE, original.len()).unwrap();
        assert_eq!(out, original);
    }

    #[cfg(feature = "lzw")]
    fn lzw_encode(raw: &[u8]) -> Vec<u8> {
        weezl::encode::Encoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8)
            .encode(raw)
            .unwrap()
    }

    #[cfg(feature = "lzw")]
    #[test]
    fn lzw_stream_longer_than_the_tile_keeps_the_tile() {
        // The writer encoded 10 % more than the tile holds (as the ALOS
        // AW3D30 COGs on Planetary Computer do): keep the tile, like libtiff.
        let raw: Vec<u8> = (0..1100u32).map(|i| (i * 7 % 251) as u8).collect();
        let out = decompress_tile(&lzw_encode(&raw), compression::LZW, 1000).unwrap();
        assert_eq!(out, raw[..1000]);
    }

    #[cfg(feature = "lzw")]
    #[test]
    fn lzw_exact_and_short_streams() {
        let raw: Vec<u8> = (0..4096u32).map(|i| (i % 13) as u8).collect();
        assert_eq!(
            decompress_tile(&lzw_encode(&raw), compression::LZW, 4096).unwrap(),
            raw
        );
        // A complete stream shorter than the tile is returned as is; the
        // caller decides whether a short tile is acceptable.
        let short = decompress_tile(&lzw_encode(&raw[..100]), compression::LZW, 4096).unwrap();
        assert_eq!(short, raw[..100]);
    }

    #[cfg(feature = "lzw")]
    #[test]
    fn lzw_bomb_is_bounded_by_the_tile_size() {
        // 16 MiB of zeros compresses to a few KiB; only the tile is kept.
        let bomb = lzw_encode(&vec![0u8; 16 << 20]);
        assert!(bomb.len() < 1 << 20);
        let out = decompress_tile(&bomb, compression::LZW, 4096).unwrap();
        assert_eq!(out.len(), 4096);
    }

    #[test]
    fn test_bytes_to_typed_f32() {
        let values: Vec<f32> = vec![1.0, 2.5, 3.0];
        let mut raw = Vec::new();
        for v in &values {
            raw.extend_from_slice(&v.to_le_bytes());
        }

        let result: Vec<f64> = bytes_to_typed(&raw, 32, sample_format::FLOAT).unwrap();
        assert_eq!(result.len(), 3);
        assert!((result[0] - 1.0).abs() < 1e-6);
        assert!((result[1] - 2.5).abs() < 1e-6);
        assert!((result[2] - 3.0).abs() < 1e-6);
    }

    #[test]
    fn test_bytes_to_typed_u16() {
        let values: Vec<u16> = vec![100, 200, 300];
        let mut raw = Vec::new();
        for v in &values {
            raw.extend_from_slice(&v.to_le_bytes());
        }

        let result: Vec<f64> = bytes_to_typed(&raw, 16, sample_format::UNSIGNED_INT).unwrap();
        assert_eq!(result.len(), 3);
        assert!((result[0] - 100.0).abs() < 1e-6);
        assert!((result[1] - 200.0).abs() < 1e-6);
    }

    /// Pack 16 samples of 15 bits each into 30 bytes (240 bits) MSB-first,
    /// then verify our unpacker recovers them. Regression test for
    /// BUG_TILE_DECODE_BPS15_STRIPING.md.
    #[test]
    fn test_bytes_to_typed_packed_15bit() {
        // 16 known samples, each fits in 15 bits (max 32767).
        let samples: [u16; 16] = [
            0, 1, 2, 0x7FFF, 0x4000, 0x2AAA, 0x5555, 0x1234, 0x4321, 0x6789, 0x0FFF, 0x7000,
            0x3CCC, 0x1248, 0x5A5A, 0x2727,
        ];

        // Pack MSB-first: total bits = 16 × 15 = 240 → 30 bytes.
        let mut bit_pos: u32 = 0;
        let mut packed = vec![0u8; 30];
        for &s in &samples {
            for b in 0..15 {
                // bit `b` of sample (MSB first within the 15 bits)
                let bit_in_sample = 14 - b;
                let bit_val = (s >> bit_in_sample) & 1;
                let byte_off = (bit_pos / 8) as usize;
                let bit_in_byte = 7 - (bit_pos % 8);
                packed[byte_off] |= (bit_val as u8) << bit_in_byte;
                bit_pos += 1;
            }
        }

        let unpacked: Vec<f64> = bytes_to_typed(&packed, 15, sample_format::UNSIGNED_INT).unwrap();
        assert_eq!(unpacked.len(), 16, "unpacked length mismatch");
        for (i, &expected) in samples.iter().enumerate() {
            assert_eq!(
                unpacked[i] as u16, expected,
                "sample {i}: expected {expected}, got {}",
                unpacked[i] as u16,
            );
        }
    }

    /// 512×512 tile at bps=15 should produce exactly 262144 samples from
    /// 491520 bytes (the value the postdoc's logs reported as `raw_len`).
    /// Pre-fix, the (15, UNSIGNED_INT) branch cast as u16 and produced
    /// 245760 samples — 6.25 % short.
    #[test]
    fn test_bytes_to_typed_15bit_pc_tile_size() {
        let n_samples = 512 * 512;
        let total_bits = n_samples * 15;
        let raw_len = total_bits / 8;
        assert_eq!(raw_len, 491520, "expected sentinel-2 tile raw_len");

        let raw = vec![0xAAu8; raw_len];
        let result: Vec<f64> = bytes_to_typed(&raw, 15, sample_format::UNSIGNED_INT).unwrap();
        assert_eq!(
            result.len(),
            n_samples,
            "must produce 262144 samples (got {})",
            result.len()
        );
    }

    /// Truncated tile (raw_len not a clean multiple of bps bits) must fail
    /// rather than silently returning a shorter buffer.
    #[test]
    fn test_bytes_to_typed_15bit_truncated_errors() {
        // 100 bytes = 800 bits, not divisible by 15
        let raw = vec![0u8; 100];
        let result: Result<Vec<f64>> = bytes_to_typed(&raw, 15, sample_format::UNSIGNED_INT);
        assert!(
            result.is_err(),
            "truncated 15-bit buffer should fail decode"
        );
    }

    #[test]
    fn horizontal_differencing_multi_uses_pixel_stride() {
        // Two pixels of three u8 samples, one row: encoded as first pixel
        // verbatim then per-sample deltas against the previous pixel.
        let mut row = vec![10u8, 20, 30, 1, 2, 3];
        undo_horizontal_differencing_multi(&mut row, 2, 1, 3);
        assert_eq!(row, vec![10, 20, 30, 11, 22, 33]);
        // u16, two pixels, two samples.
        let mut row16: Vec<u8> = [100u16, 200, 5, 7]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        undo_horizontal_differencing_multi(&mut row16, 2, 2, 2);
        let got: Vec<u16> = row16
            .chunks(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(got, vec![100, 200, 105, 207]);
        // spp = 1 matches the single-sample function.
        let mut a = vec![1u8, 1, 1, 1];
        let mut b = a.clone();
        undo_horizontal_differencing(&mut a, 4, 1);
        undo_horizontal_differencing_multi(&mut b, 4, 1, 1);
        assert_eq!(a, b);
    }
}
