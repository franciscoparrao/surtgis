//! Natural-colour rendering of three reflectance bands to 8-bit RGB.
//!
//! [`true_color`] turns red, green and blue reflectance (e.g. Sentinel-2
//! B04/B03/B02) into an 8-bit RGB image meant for print or screen. The
//! tone curve acts on **luminance only**, `L = 0.30 R + 0.59 G + 0.11 B`,
//! and the colour is carried by the ratio of each channel to `L`, so the
//! proportions between red, green and blue are not changed by the stretch:
//!
//! 1. Black and white points: `black = P(black_pct) × 0.35` and
//!    `white = P(white_pct)` of `L` over the valid cells (linear
//!    interpolation between order statistics, as `numpy.nanpercentile`),
//!    unless given explicitly.
//! 2. `x = clip((L − black) / (white − black), 1e-4, 1.15)`; a gamma
//!    `g = clip(ln(midtone) / ln(median x), 0.42, 1.5)` puts the median at
//!    the requested grey; the shadows are opened
//!    (`s = 0.55 e^(−x/0.12)`, `f = x^g (1 − s) + 0.8 √x s`), and an
//!    S-curve is blended in with weight `contrast`; the result is capped at
//!    0.97 after a 0.94 gain.
//! 3. Colour: `v = max(c − 0.3 black, 1e-4)^(1/1.75)` per channel `c`,
//!    divided by its own luminance; the departure from grey is scaled by
//!    `saturation` and, where `L < 0.07` (deep water, little signal), by
//!    `deep_water` rising linearly to 1, so dark water loses colour rather
//!    than turning violet.
//! 4. Where a channel would exceed 0.98 the saturation is lowered for that
//!    cell instead of clipping the channel.
//!
//! The constants are those of the print workflow this was ported from
//! (`satelite_revela.py` of the almanac), and the defaults of
//! [`TrueColorParams`] reproduce it.
//!
//! Cells where any band is NaN or nodata come out as mid grey (127, i.e.
//! 0.5 × 255 truncated, as in the original), or transparent when the
//! caller asks for an alpha band.

use surtgis_core::raster::Raster;
use surtgis_core::{Error, Result};

/// Luminance weights (ITU-R BT.601).
const LUMA: [f64; 3] = [0.30, 0.59, 0.11];

/// Parameters of [`true_color`]. Defaults reproduce the almanac's print
/// rendering.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct TrueColorParams {
    /// Divide the input by this to get reflectance (10 000 for Sentinel-2
    /// L2A digital numbers; 1 for reflectance already).
    pub scale: f64,
    /// Percentile of luminance (0–100) whose value × 0.35 is the black
    /// point. Default 0.4.
    pub black_pct: f64,
    /// Percentile of luminance (0–100) taken as the white point.
    /// Default 99.6.
    pub white_pct: f64,
    /// Explicit black point in reflectance (overrides `black_pct`).
    pub black: Option<f64>,
    /// Explicit white point in reflectance (overrides `white_pct`).
    pub white: Option<f64>,
    /// Grey level (0–1) the median luminance is mapped to. Default 0.5.
    pub midtone: f64,
    /// Weight (0–1) of the S-curve blended into the tone curve.
    /// Default 0.45.
    pub contrast: f64,
    /// Saturation multiplier (1 = as measured). Default 1.
    pub saturation: f64,
    /// Saturation kept where luminance is near zero (deep water), rising
    /// linearly to 1 at luminance 0.07. 1 disables the damping. Default 0.55.
    pub deep_water: f64,
}

impl Default for TrueColorParams {
    fn default() -> Self {
        Self {
            scale: 10_000.0,
            black_pct: 0.4,
            white_pct: 99.6,
            black: None,
            white: None,
            midtone: 0.5,
            contrast: 0.45,
            saturation: 1.0,
            deep_water: 0.55,
        }
    }
}

/// Result of [`true_color`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct TrueColorResult {
    /// Red, green and blue channels, 0–255, on the input grid.
    pub rgb: [Raster<u8>; 3],
    /// 255 where all three bands had data, 0 elsewhere.
    pub alpha: Raster<u8>,
    /// Black point actually used, in reflectance.
    pub black: f64,
    /// White point actually used, in reflectance.
    pub white: f64,
    /// Gamma applied to the normalised luminance.
    pub gamma: f64,
    /// Fraction (0–1) of cells with no data in some band.
    pub empty_fraction: f64,
}

/// Percentile (0–100) of sorted finite values, with linear interpolation
/// between order statistics (`numpy.percentile`'s default method).
fn percentile_sorted(sorted: &[f64], pct: f64) -> f64 {
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let rank = (pct / 100.0).clamp(0.0, 1.0) * (n - 1) as f64;
    let lo = rank.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    sorted[lo] + (sorted[hi] - sorted[lo]) * (rank - lo as f64)
}

fn sort_finite(mut v: Vec<f64>) -> Vec<f64> {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    v
}

/// Render red, green and blue bands as 8-bit natural colour.
///
/// The three rasters must share shape and geotransform. See the module
/// documentation for the tone and colour curves.
///
/// # Errors
/// Mismatched grids, invalid parameters, or no cell with data in all
/// three bands.
pub fn true_color(
    red: &Raster<f64>,
    green: &Raster<f64>,
    blue: &Raster<f64>,
    params: &TrueColorParams,
) -> Result<TrueColorResult> {
    let shape = red.shape();
    if green.shape() != shape || blue.shape() != shape {
        return Err(Error::Algorithm(format!(
            "true_color: bands differ in shape: red {:?}, green {:?}, blue {:?}",
            shape,
            green.shape(),
            blue.shape()
        )));
    }
    let gt = red.transform();
    for (name, b) in [("green", green), ("blue", blue)] {
        let o = b.transform();
        let tol = gt.pixel_width.abs().max(gt.pixel_height.abs()) * 1e-6;
        if (o.origin_x - gt.origin_x).abs() > tol
            || (o.origin_y - gt.origin_y).abs() > tol
            || (o.pixel_width - gt.pixel_width).abs() > tol
            || (o.pixel_height - gt.pixel_height).abs() > tol
        {
            return Err(Error::Algorithm(format!(
                "true_color: {name} is not on the red band's grid (resample it first)"
            )));
        }
    }
    let p = params;
    if !(p.scale.is_finite() && p.scale > 0.0) {
        return Err(Error::Algorithm(format!(
            "true_color: scale must be positive, got {}",
            p.scale
        )));
    }
    if !(p.midtone > 0.0 && p.midtone < 1.0) {
        return Err(Error::Algorithm(format!(
            "true_color: midtone must be in (0, 1), got {}",
            p.midtone
        )));
    }
    if !(0.0..=1.0).contains(&p.contrast) || !(0.0..=1.0).contains(&p.deep_water) {
        return Err(Error::Algorithm(
            "true_color: contrast and deep_water must be in [0, 1]".into(),
        ));
    }
    if !(p.saturation.is_finite() && p.saturation >= 0.0) {
        return Err(Error::Algorithm(
            "true_color: saturation must be >= 0".into(),
        ));
    }

    let (rows, cols) = shape;
    let n = rows * cols;
    let bands = [red, green, blue];
    // Reflectance per cell and channel, NaN where any band lacks data.
    let mut refl = vec![[f64::NAN; 3]; n];
    let mut lum = vec![f64::NAN; n];
    let mut valid = 0usize;
    for r in 0..rows {
        for c in 0..cols {
            let i = r * cols + c;
            let mut px = [0.0; 3];
            let mut ok = true;
            for (k, b) in bands.iter().enumerate() {
                let v = b.data()[[r, c]];
                if !v.is_finite() || b.nodata().is_some_and(|nd| v == nd) {
                    ok = false;
                    break;
                }
                px[k] = (v / p.scale).max(1e-4);
            }
            if ok {
                refl[i] = px;
                lum[i] = px[0] * LUMA[0] + px[1] * LUMA[1] + px[2] * LUMA[2];
                valid += 1;
            }
        }
    }
    if valid == 0 {
        return Err(Error::Algorithm(
            "true_color: no cell has data in all three bands".into(),
        ));
    }

    let need_sorted = p.black.is_none() || p.white.is_none();
    let sorted_lum = if need_sorted {
        sort_finite(lum.iter().copied().filter(|v| v.is_finite()).collect())
    } else {
        Vec::new()
    };
    let black = p
        .black
        .unwrap_or_else(|| percentile_sorted(&sorted_lum, p.black_pct) * 0.35);
    let white = p
        .white
        .unwrap_or_else(|| percentile_sorted(&sorted_lum, p.white_pct));
    // Also rejects NaN points (no ordering).
    if white.partial_cmp(&black) != Some(std::cmp::Ordering::Greater) {
        return Err(Error::Algorithm(format!(
            "true_color: white point {white} is not above black point {black}"
        )));
    }

    let norm = |l: f64| ((l - black) / (white - black)).clamp(1e-4, 1.15);
    let median_x = {
        let xs = sort_finite(
            lum.iter()
                .filter(|v| v.is_finite())
                .map(|&l| norm(l))
                .collect(),
        );
        percentile_sorted(&xs, 50.0)
    };
    let gamma = (p.midtone.ln() / median_x.ln()).clamp(0.42, 1.5);
    let gamma = if gamma.is_finite() { gamma } else { 1.0 };

    let mut out = [vec![127u8; n], vec![127u8; n], vec![127u8; n]];
    let mut alpha = vec![0u8; n];
    let k = p.contrast;
    for i in 0..n {
        let l = lum[i];
        if !l.is_finite() {
            continue;
        }
        alpha[i] = 255;
        // Tone curve on luminance.
        let x = norm(l);
        let s = 0.55 * (-x / 0.12).exp();
        let f0 = x.powf(gamma) * (1.0 - s) + 0.8 * x.sqrt() * s;
        let cc = f0.clamp(0.0, 1.0);
        let f = ((f0 * (1.0 - k) + cc * cc * (3.0 - 2.0 * cc) * k) * 0.94).min(0.97);
        // Colour: each channel relative to its own luminance.
        let a = refl[i];
        let mut v = [0.0; 3];
        for ch in 0..3 {
            v[ch] = (a[ch] - black * 0.3).max(1e-4).powf(1.0 / 1.75);
        }
        let vl = v[0] * LUMA[0] + v[1] * LUMA[1] + v[2] * LUMA[2];
        let deep = p.deep_water + (1.0 - p.deep_water) * (l / 0.07).clamp(0.0, 1.0);
        for vc in v.iter_mut() {
            *vc = 1.0 + (*vc / vl - 1.0) * p.saturation * deep;
        }
        // Lower the saturation rather than clip a channel.
        let m = v.iter().copied().fold(f64::NEG_INFINITY, f64::max) * f;
        let q = if m > 0.98 {
            ((0.98 - f) / (m - f).max(1e-4)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        for ch in 0..3 {
            let o = (f * (1.0 + (v[ch] - 1.0) * q)).clamp(0.0, 1.0);
            out[ch][i] = (o * 255.0) as u8;
        }
    }

    let to_raster = |data: Vec<u8>| -> Result<Raster<u8>> {
        let arr = ndarray::Array2::from_shape_vec((rows, cols), data)
            .map_err(|e| Error::Algorithm(format!("true_color: {e}")))?;
        let mut r = red.with_same_meta::<u8>(rows, cols);
        *r.data_mut() = arr;
        r.set_nodata(None);
        Ok(r)
    };
    let [ro, go, bo] = out;
    Ok(TrueColorResult {
        rgb: [to_raster(ro)?, to_raster(go)?, to_raster(bo)?],
        alpha: to_raster(alpha)?,
        black,
        white,
        gamma,
        empty_fraction: 1.0 - valid as f64 / n as f64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use surtgis_core::raster::GeoTransform;

    fn band(vals: &[f64], rows: usize, cols: usize) -> Raster<f64> {
        let mut r = Raster::<f64>::new(rows, cols);
        r.set_transform(GeoTransform::new(0.0, 100.0, 10.0, -10.0));
        for (i, v) in vals.iter().enumerate() {
            r.set(i / cols, i % cols, *v).unwrap();
        }
        r
    }

    fn ramp(rows: usize, cols: usize, k: f64) -> Raster<f64> {
        let vals: Vec<f64> = (0..rows * cols).map(|i| 200.0 + i as f64 * k).collect();
        band(&vals, rows, cols)
    }

    #[test]
    fn percentile_matches_numpy_linear() {
        let s = [1.0, 2.0, 3.0, 4.0];
        // numpy.percentile([1,2,3,4], [0, 25, 50, 99.6]) = 1, 1.75, 2.5, 3.988
        assert_eq!(percentile_sorted(&s, 0.0), 1.0);
        assert!((percentile_sorted(&s, 25.0) - 1.75).abs() < 1e-12);
        assert!((percentile_sorted(&s, 50.0) - 2.5).abs() < 1e-12);
        assert!((percentile_sorted(&s, 99.6) - 3.988).abs() < 1e-12);
    }

    #[test]
    fn grey_input_stays_grey_and_ordered() {
        // Equal reflectance in all bands is grey: R = G = B, increasing.
        let g = ramp(8, 8, 40.0);
        let res = true_color(&g, &g, &g, &TrueColorParams::default()).unwrap();
        let [r, gg, b] = &res.rgb;
        for (i, ((x, y), z)) in r.data().iter().zip(gg.data()).zip(b.data()).enumerate() {
            assert!(
                (*x as i32 - *y as i32).abs() <= 1 && (*y as i32 - *z as i32).abs() <= 1,
                "cell {i}: {x} {y} {z}"
            );
        }
        let v: Vec<u8> = r.data().iter().copied().collect();
        assert!(
            v.windows(2).all(|w| w[0] <= w[1]),
            "tone curve must be monotone"
        );
        assert!(res.white > res.black);
        assert_eq!(res.empty_fraction, 0.0);
    }

    #[test]
    fn hue_is_kept_and_nothing_clips_to_a_single_channel() {
        // A reddish surface: red > green > blue everywhere.
        let r = ramp(6, 6, 50.0);
        let g = ramp(6, 6, 35.0);
        let b = ramp(6, 6, 20.0);
        let res = true_color(&r, &g, &b, &TrueColorParams::default()).unwrap();
        for i in 0..36 {
            let (ro, go, bo) = (
                res.rgb[0].data().as_slice().unwrap()[i],
                res.rgb[1].data().as_slice().unwrap()[i],
                res.rgb[2].data().as_slice().unwrap()[i],
            );
            assert!(ro >= go && go >= bo, "cell {i}: {ro} {go} {bo}");
            assert!(ro < 255, "a channel at 255 would mean clipping");
        }
    }

    #[test]
    fn nodata_is_grey_and_transparent() {
        let mut r = ramp(4, 4, 30.0);
        r.set(0, 0, f64::NAN).unwrap();
        let g = ramp(4, 4, 30.0);
        let mut b = ramp(4, 4, 30.0);
        b.set_nodata(Some(-9999.0));
        b.set(1, 1, -9999.0).unwrap();
        let res = true_color(&r, &g, &b, &TrueColorParams::default()).unwrap();
        for (rr, cc) in [(0, 0), (1, 1)] {
            assert_eq!(res.alpha.data()[[rr, cc]], 0);
            for ch in &res.rgb {
                assert_eq!(ch.data()[[rr, cc]], 127);
            }
        }
        assert_eq!(res.alpha.data()[[2, 2]], 255);
        assert!((res.empty_fraction - 2.0 / 16.0).abs() < 1e-12);
    }

    #[test]
    fn explicit_points_are_used_and_validated() {
        let g = ramp(4, 4, 30.0);
        let mut p = TrueColorParams::default();
        p.black = Some(0.01);
        p.white = Some(0.2);
        let res = true_color(&g, &g, &g, &p).unwrap();
        assert_eq!((res.black, res.white), (0.01, 0.2));
        p.white = Some(0.005);
        assert!(true_color(&g, &g, &g, &p).is_err());
    }

    #[test]
    fn mismatched_grids_are_rejected() {
        let a = ramp(4, 4, 30.0);
        let b = ramp(4, 5, 30.0);
        assert!(true_color(&a, &a, &b, &TrueColorParams::default()).is_err());
        let mut c = ramp(4, 4, 30.0);
        c.set_transform(GeoTransform::new(5.0, 100.0, 10.0, -10.0));
        assert!(true_color(&a, &c, &a, &TrueColorParams::default()).is_err());
    }
}
