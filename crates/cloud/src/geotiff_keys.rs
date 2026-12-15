//! GeoTIFF key extraction from IFD entries.
//!
//! Reads tags 33550 (ModelPixelScale), 33922 (ModelTiepoint),
//! 34264 (ModelTransformation), 34735 (GeoKeyDirectory), and
//! 42113 (GDAL_NODATA) to produce a `GeoTransform`, optional `CRS`,
//! and optional nodata value.

use surtgis_core::crs::CRS;
use surtgis_core::raster::GeoTransform;

use crate::ifd::{self, RawTagEntry, TiffByteOrder, tags};

/// GeoTIFF metadata extracted from IFD entries.
#[derive(Debug, Clone)]
pub struct GeoTiffMeta {
    /// Affine transform derived from pixel scale/tiepoint or transformation matrix.
    pub geo_transform: GeoTransform,
    /// Coordinate reference system resolved from the GeoKey directory.
    pub crs: Option<CRS>,
    /// Nodata value parsed from the `GDAL_NODATA` tag.
    pub nodata: Option<f64>,
}

/// Extract GeoTIFF metadata from resolved IFD tag values.
///
/// `resolved` is a list of `(tag_id, raw_bytes)` for tags whose values
/// were fetched from external offsets. `entries` are the raw tag entries
/// for inline value extraction.
pub fn extract_geotiff_meta(
    byte_order: TiffByteOrder,
    entries: &[RawTagEntry],
    resolved: &[(u16, Vec<u8>)],
) -> GeoTiffMeta {
    let mut geo_transform = extract_geotransform(byte_order, entries, resolved);
    if raster_type(byte_order, entries, resolved) == Some(2) {
        geo_transform = pixel_is_point_to_area(geo_transform);
    }
    let crs = extract_crs(byte_order, entries, resolved);
    let nodata = extract_nodata(entries, resolved);

    GeoTiffMeta {
        geo_transform,
        crs,
        nodata,
    }
}

/// Move a PixelIsPoint transform (tiepoint at the centre of the first
/// pixel) to the corner convention every `GeoTransform` here uses, as GDAL
/// does by default (`GTIFF_POINT_GEO_IGNORE=FALSE`).
fn pixel_is_point_to_area(mut gt: GeoTransform) -> GeoTransform {
    gt.origin_x -= 0.5 * (gt.pixel_width + gt.row_rotation);
    gt.origin_y -= 0.5 * (gt.col_rotation + gt.pixel_height);
    gt
}

/// GTRasterTypeGeoKey (1025): 1 = PixelIsArea, 2 = PixelIsPoint. `None`
/// when absent, which GeoTIFF reads as PixelIsArea.
fn raster_type(
    byte_order: TiffByteOrder,
    entries: &[RawTagEntry],
    resolved: &[(u16, Vec<u8>)],
) -> Option<u32> {
    let entry = entries.iter().find(|e| e.tag == tags::GEO_KEY_DIRECTORY)?;
    let data = resolved
        .iter()
        .find(|(tag, _)| *tag == tags::GEO_KEY_DIRECTORY)?
        .1
        .as_slice();
    let keys = ifd::read_offset_values_u64(byte_order, entry, data);
    let num_keys = *keys.get(3)? as usize;
    (0..num_keys)
        .map(|i| 4 + i * 4)
        .take_while(|&base| base + 3 < keys.len())
        .find(|&base| keys[base] == 1025 && keys[base + 1] == 0)
        .map(|base| keys[base + 3] as u32)
}

/// Extract GeoTransform from ModelPixelScale + ModelTiepoint, or from
/// ModelTransformation matrix, as written (tiepoint convention unchanged).
fn extract_geotransform(
    byte_order: TiffByteOrder,
    entries: &[RawTagEntry],
    resolved: &[(u16, Vec<u8>)],
) -> GeoTransform {
    // Try ModelPixelScale (33550) + ModelTiepoint (33922)
    let scale = find_resolved_f64(byte_order, entries, resolved, tags::MODEL_PIXEL_SCALE);
    let tiepoint = find_resolved_f64(byte_order, entries, resolved, tags::MODEL_TIEPOINT);

    if let (Some(scale), Some(tiepoint)) = (&scale, &tiepoint)
        && scale.len() >= 2
        && tiepoint.len() >= 6
    {
        let origin_x = tiepoint[3] - tiepoint[0] * scale[0];
        let origin_y = tiepoint[4] + tiepoint[1] * scale[1];
        let pixel_width = scale[0];
        let pixel_height = -scale[1];
        return GeoTransform::new(origin_x, origin_y, pixel_width, pixel_height);
    }

    // Try ModelTransformation (34264) — 4x4 matrix, row-major
    let transform = find_resolved_f64(byte_order, entries, resolved, tags::MODEL_TRANSFORMATION);
    if let Some(t) = &transform
        && t.len() >= 16
    {
        // Row-major 4x4: [a b c d / e f g h / ...]
        // GeoTransform from first two rows:
        // x = t[3] + col * t[0] + row * t[1]
        // y = t[7] + col * t[4] + row * t[5]
        return GeoTransform {
            origin_x: t[3],
            origin_y: t[7],
            pixel_width: t[0],
            pixel_height: t[5],
            row_rotation: t[1],
            col_rotation: t[4],
        };
    }

    GeoTransform::default()
}

/// Extract the CRS from GeoKeyDirectory (34735) and GeoDoubleParams
/// (34736): an EPSG code, or a user-defined sinusoidal CRS (the MODIS
/// grid). See [`surtgis_core::crs::geokeys::crs_from_geokeys`].
fn extract_crs(
    byte_order: TiffByteOrder,
    entries: &[RawTagEntry],
    resolved: &[(u16, Vec<u8>)],
) -> Option<CRS> {
    let entry = entries.iter().find(|e| e.tag == tags::GEO_KEY_DIRECTORY)?;
    if entry.inline {
        return None; // GeoKeyDirectory is always external
    }
    let data = resolved
        .iter()
        .find(|(tag, _)| *tag == tags::GEO_KEY_DIRECTORY)?
        .1
        .as_slice();
    let dir: Vec<u32> = ifd::read_offset_values_u64(byte_order, entry, data)
        .into_iter()
        .map(|k| k as u32)
        .collect();
    let doubles = find_resolved_f64(byte_order, entries, resolved, tags::GEO_DOUBLE_PARAMS)
        .unwrap_or_default();
    surtgis_core::crs::geokeys::crs_from_geokeys(&dir, &doubles)
}

/// Extract nodata from GDAL_NODATA tag (42113) — ASCII string.
fn extract_nodata(entries: &[RawTagEntry], resolved: &[(u16, Vec<u8>)]) -> Option<f64> {
    let entry = entries.iter().find(|e| e.tag == tags::GDAL_NODATA)?;

    if entry.inline {
        // Short strings live in the value field (4 bytes classic, 8 BigTIFF:
        // "-128\0" of the AlphaEarth tiles is inline there).
        let n = (entry.count as usize).min(entry.value_bytes.len());
        let s = std::str::from_utf8(&entry.value_bytes[..n]).ok()?;
        return s.trim_end_matches('\0').trim().parse::<f64>().ok();
    }

    let data = resolved
        .iter()
        .find(|(tag, _)| *tag == tags::GDAL_NODATA)?
        .1
        .as_slice();
    let s = ifd::read_offset_ascii(entry, data);
    s.trim().parse::<f64>().ok()
}

/// Helper: find resolved f64 values for a specific tag.
fn find_resolved_f64(
    byte_order: TiffByteOrder,
    entries: &[RawTagEntry],
    resolved: &[(u16, Vec<u8>)],
    tag_id: u16,
) -> Option<Vec<f64>> {
    let entry = entries.iter().find(|e| e.tag == tag_id)?;
    let inline_bytes;
    let data = if entry.inline {
        inline_bytes = entry.value_bytes;
        &inline_bytes[..]
    } else {
        resolved
            .iter()
            .find(|(tag, _)| *tag == tag_id)?
            .1
            .as_slice()
    };
    let values = ifd::read_offset_values_f64(byte_order, entry, data);
    if values.is_empty() {
        None
    } else {
        Some(values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_geotransform_from_scale_tiepoint() {
        // Simulate scale = [10.0, 10.0, 0.0], tiepoint = [0, 0, 0, 100.0, 200.0, 0]
        let bo = TiffByteOrder::LittleEndian;

        let scale_entry = RawTagEntry {
            tag: tags::MODEL_PIXEL_SCALE,
            type_id: 12, // DOUBLE
            count: 3,
            value_or_offset: 0,
            value_bytes: [0u8; 8],
            inline: false,
        };
        let tiepoint_entry = RawTagEntry {
            tag: tags::MODEL_TIEPOINT,
            type_id: 12,
            count: 6,
            value_or_offset: 0,
            value_bytes: [0u8; 8],
            inline: false,
        };

        let mut scale_data = Vec::new();
        for v in &[10.0f64, 10.0, 0.0] {
            scale_data.extend_from_slice(&v.to_le_bytes());
        }

        let mut tiepoint_data = Vec::new();
        for v in &[0.0f64, 0.0, 0.0, 100.0, 200.0, 0.0] {
            tiepoint_data.extend_from_slice(&v.to_le_bytes());
        }

        let entries = vec![scale_entry, tiepoint_entry];
        let resolved = vec![
            (tags::MODEL_PIXEL_SCALE, scale_data),
            (tags::MODEL_TIEPOINT, tiepoint_data),
        ];

        let meta = extract_geotiff_meta(bo, &entries, &resolved);
        assert_eq!(meta.geo_transform.origin_x, 100.0);
        assert_eq!(meta.geo_transform.origin_y, 200.0);
        assert_eq!(meta.geo_transform.pixel_width, 10.0);
        assert_eq!(meta.geo_transform.pixel_height, -10.0);
    }

    /// GeoKeys of a real MODIS tile (MCD64A1 h12v12 on Planetary Computer)
    /// as stored in the file: the directory (SHORT) and doubles (DOUBLE).
    #[test]
    fn modis_user_defined_crs_is_sinusoidal_not_epsg_32767() {
        let bo = TiffByteOrder::LittleEndian;
        let keys: [u16; 76] = [
            1, 1, 0, 18, 1024, 0, 1, 1, 1025, 0, 1, 1, 1026, 34737, 8, 0, 2048, 0, 1, 32767, 2049,
            34737, 153, 8, 2050, 0, 1, 32767, 2054, 0, 1, 9102, 2056, 0, 1, 32767, 2057, 34736, 1,
            3, 2058, 34736, 1, 4, 2061, 34736, 1, 5, 3072, 0, 1, 32767, 3074, 0, 1, 32767, 3075, 0,
            1, 24, 3076, 0, 1, 9001, 3082, 34736, 1, 1, 3083, 34736, 1, 2, 3088, 34736, 1, 0,
        ];
        let doubles = [0.0f64, 0.0, 0.0, 6371007.181, 6371007.181, 0.0];
        let entry = |tag, type_id, count| RawTagEntry {
            tag,
            type_id,
            count,
            value_or_offset: 0,
            value_bytes: [0u8; 8],
            inline: false,
        };
        let entries = vec![
            entry(tags::GEO_KEY_DIRECTORY, 3, keys.len() as u64),
            entry(tags::GEO_DOUBLE_PARAMS, 12, doubles.len() as u64),
        ];
        let resolved = vec![
            (
                tags::GEO_KEY_DIRECTORY,
                keys.iter().flat_map(|k| k.to_le_bytes()).collect(),
            ),
            (
                tags::GEO_DOUBLE_PARAMS,
                doubles.iter().flat_map(|d| d.to_le_bytes()).collect(),
            ),
        ];
        let crs = extract_geotiff_meta(bo, &entries, &resolved)
            .crs
            .expect("MODIS CRS");
        assert_eq!(crs.epsg(), None, "was EPSG:32767 before the fix");
        assert_eq!(crs.sinusoidal(), Some(surtgis_core::crs::Sinusoidal::MODIS));
    }
}
