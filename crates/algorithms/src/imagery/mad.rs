//! Multivariate Alteration Detection (MAD) and Iteratively
//! Reweighted MAD (IR-MAD) for bitemporal change detection.
//!
//! References:
//! - Nielsen, A. A., Conradsen, K., & Simpson, J. J. (1998).
//!   "Multivariate Alteration Detection (MAD) and MAF
//!   Post-Processing in Multispectral, Bitemporal Image Data: New
//!   Approaches to Change Detection Studies." Remote Sensing of
//!   Environment 64(1), 1–19.
//! - Nielsen, A. A. (2007). "The Regularized Iteratively Reweighted
//!   MAD Method for Change Detection in Multi- and Hyperspectral
//!   Data." IEEE Transactions on Image Processing 16(2), 463–478.
//!
//! ## Algorithm sketch
//!
//! Given two `B`-band rasters `T1, T2` of the same scene at two
//! times, we look for the linear combinations of the mean-centred
//! bands
//!
//!   U_i = a_iᵀ (T1 − μ1),    V_i = b_iᵀ (T2 − μ2)
//!
//! that are *maximally correlated* across the two dates — this is
//! the canonical correlation analysis (CCA) problem. The MAD
//! variates are the differences
//!
//!   MAD_i = U_i − V_i,    i = 1..B
//!
//! Because U_i, V_i are the components of maximum agreement, the
//! MAD_i isolate the parts of the spectrum that *changed*. The
//! first MAD typically dominates the change signal, with
//! decreasing magnitude as `i` grows. Each MAD_i has zero mean and
//! variance `2·(1 − ρ_i)` where `ρ_i` is the i-th canonical correlation
//! returned alongside the rasters. Centring makes the MADs invariant to
//! a per-band gain/offset between the dates (e.g. an atmospheric or
//! calibration shift). In IR-MAD, `μ1, μ2` are the weighted means of the
//! last iteration, so the MADs have zero *weighted* mean.
//!
//! IR-MAD (Nielsen 2007) refines this by iteratively re-estimating
//! the joint covariance over pixels weighted by `1 − F_χ²(T², B)`,
//! where T² is the standardised squared norm of the MAD vector at
//! each pixel. Pixels that look "unchanged" (small T²) get higher
//! weights, so the covariance is increasingly estimated on the
//! no-change population — the canonical solution. Convergence
//! gives much sharper change maps than one-shot MAD.

use ndarray::Array2;
use surtgis_core::raster::Raster;
use surtgis_core::{Error, Result};

use crate::classification::pca::jacobi_eigen;
use crate::maybe_rayon::*;

/// Flat, contiguous view of one band's samples, row-major (`data[row *
/// cols + col]`). Extracting these once per call (instead of repeated
/// `Raster::get(row, col)`, which is `Result`-wrapped and re-derefs the
/// `Array2` on every cell/band) is what lets the hot loops below index
/// with a single `[p]` lookup and be handed out row-by-row to rayon.
#[inline]
fn band_slice(r: &Raster<f64>) -> Result<&[f64]> {
    r.data()
        .as_slice()
        .ok_or_else(|| Error::Other("raster data must be contiguous".into()))
}

// ─── Public API ────────────────────────────────────────────────────

/// One-shot MAD result.
#[derive(Debug)]
pub struct MadResult {
    /// The `B` MAD variate rasters, sorted in descending order of
    /// `(1 − ρ_i)` — i.e. MAD_1 captures the largest change signal.
    pub mad: Vec<Raster<f64>>,
    /// Canonical correlations `ρ_i ∈ [0, 1]`, matching `mad` order.
    /// `ρ_i = 1` means the i-th canonical components U_i and V_i are
    /// perfectly correlated (no change in that direction);
    /// `ρ_i = 0` means total anti-correlation.
    pub correlations: Vec<f64>,
}

/// Parameters controlling the iteratively re-weighted MAD (IR-MAD) iteration.
#[derive(Debug, Clone)]
pub struct IrMadParams {
    /// Maximum iterations.
    pub max_iter: usize,
    /// Convergence threshold on the max canonical-correlation
    /// change between iterations.
    pub tol: f64,
    /// Regularisation added to the diagonal of `S_XX, S_YY` to
    /// guard against singular covariance (Nielsen 2007 §IV.B).
    /// In units of the per-band variance. `0.0` disables.
    pub regularisation: f64,
}

impl Default for IrMadParams {
    fn default() -> Self {
        Self {
            max_iter: 25,
            tol: 1e-3,
            regularisation: 0.0,
        }
    }
}

/// Output of an IR-MAD change-detection run.
#[derive(Debug)]
pub struct IrMadResult {
    /// One MAD variate raster per input band.
    pub mad: Vec<Raster<f64>>,
    /// Canonical correlation for each MAD variate.
    pub correlations: Vec<f64>,
    /// Per-pixel "no-change" probability from the chi-square test
    /// on the standardised MAD norm — `0` = clear change, `1` =
    /// clear no-change. NaN where any input is NaN.
    pub weights: Raster<f64>,
    /// Iterations actually run (≤ `params.max_iter`).
    pub n_iter: usize,
}

/// One-shot MAD: solve the CCA on the unweighted joint covariance,
/// emit `B` MAD variates and `B` canonical correlations.
pub fn mad(t1: &[&Raster<f64>], t2: &[&Raster<f64>]) -> Result<MadResult> {
    let (rows, cols, b) = validate_inputs(t1, t2)?;
    let valid_mask = build_valid_mask(t1, t2, rows, cols)?;
    let n_valid = valid_mask.iter().filter(|v| **v).count();
    if n_valid < 2 {
        return Err(Error::Algorithm("MAD: need ≥2 valid pixels".into()));
    }
    let weights: Option<&[f64]> = None;
    let cca = solve_cca(t1, t2, &valid_mask, weights, 0.0, b)?;
    let mad_rasters = project_mad(t1, t2, &cca, rows, cols, b, &valid_mask)?;
    let rhos = cca.rhos;
    Ok(MadResult {
        mad: mad_rasters,
        correlations: rhos,
    })
}

/// IR-MAD: iteratively reweighted MAD (Nielsen 2007). Repeats MAD
/// with covariances re-estimated from the weighted samples until
/// the canonical correlations stabilise.
pub fn ir_mad(
    t1: &[&Raster<f64>],
    t2: &[&Raster<f64>],
    params: IrMadParams,
) -> Result<IrMadResult> {
    let (rows, cols, b) = validate_inputs(t1, t2)?;
    let valid_mask = build_valid_mask(t1, t2, rows, cols)?;
    let n_px = rows * cols;
    let n_valid = valid_mask.iter().filter(|v| **v).count();
    if n_valid < 2 {
        return Err(Error::Algorithm("IR-MAD: need ≥2 valid pixels".into()));
    }

    let mut weights: Vec<f64> = vec![1.0; n_px];
    let mut prev_rhos: Vec<f64> = vec![0.0; b];
    let mut cca = Cca::default();
    let mut n_iter = 0;

    // t1/t2 don't change across iterations, so their flat slices are
    // hoisted out of the loop instead of being re-derived every pass.
    let t1_data: Vec<&[f64]> = t1.iter().map(|r| band_slice(r)).collect::<Result<_>>()?;
    let t2_data: Vec<&[f64]> = t2.iter().map(|r| band_slice(r)).collect::<Result<_>>()?;

    for it in 1..=params.max_iter {
        n_iter = it;
        cca = solve_cca(
            t1,
            t2,
            &valid_mask,
            Some(&weights),
            params.regularisation,
            b,
        )?;
        let Cca {
            a,
            b: bv,
            rhos,
            mu_x,
            mu_y,
        } = &cca;

        // Compute MAD variates per valid pixel for the χ² weight. The
        // bands are centred on the current weighted means first
        // (Nielsen 2007): the χ²(B) no-change law holds only for
        // zero-mean MADs, and an uncentred projection would add the
        // constant a_iᵀμx − b_iᵀμy to every pixel's MAD_i, inflating T²
        // (and collapsing every weight to 0 when the dates differ by a
        // radiometric offset). MAD_i variance = 2·(1 − ρ_i); standardise
        // by that. Each pixel's
        // weight is independent of every other pixel's (no reduction), so
        // rows are handed out to rayon straight into their slice of the
        // output buffer — same `par_chunks_mut` harness as `par_map_rows`.
        let mut new_weights = vec![0.0; n_px];
        new_weights
            .par_chunks_mut(cols)
            .enumerate()
            .for_each(|(row, row_out)| {
                for (col, out) in row_out.iter_mut().enumerate() {
                    let p = row * cols + col;
                    if !valid_mask[p] {
                        continue;
                    }
                    let mut t2_stat = 0.0;
                    for i in 0..b {
                        let mut u = 0.0;
                        let mut v = 0.0;
                        for k in 0..b {
                            u += a[i * b + k] * (t1_data[k][p] - mu_x[k]);
                            v += bv[i * b + k] * (t2_data[k][p] - mu_y[k]);
                        }
                        let mad_i = u - v;
                        let var = (2.0 * (1.0 - rhos[i])).max(1e-12);
                        t2_stat += mad_i * mad_i / var;
                    }
                    *out = 1.0 - chi2_cdf(t2_stat, b);
                }
            });
        weights = new_weights;

        // Convergence: max change in any canonical correlation.
        let rhos = &cca.rhos;
        let max_delta = rhos
            .iter()
            .zip(prev_rhos.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        prev_rhos = rhos.clone();
        if max_delta < params.tol {
            break;
        }
    }

    let mad_rasters = project_mad(t1, t2, &cca, rows, cols, b, &valid_mask)?;
    // Pack weights as a raster.
    let mut w_data = vec![f64::NAN; n_px];
    for (i, &w) in weights.iter().enumerate() {
        if valid_mask[i] {
            w_data[i] = w;
        }
    }
    let mut w_ras = t1[0].with_same_meta::<f64>(rows, cols);
    w_ras.set_nodata(Some(f64::NAN));
    *w_ras.data_mut() =
        Array2::from_shape_vec((rows, cols), w_data).map_err(|e| Error::Other(e.to_string()))?;

    Ok(IrMadResult {
        mad: mad_rasters,
        correlations: cca.rhos,
        weights: w_ras,
        n_iter,
    })
}

// ─── Shared CCA core ────────────────────────────────────────────────

fn validate_inputs(t1: &[&Raster<f64>], t2: &[&Raster<f64>]) -> Result<(usize, usize, usize)> {
    if t1.is_empty() {
        return Err(Error::Algorithm("MAD: need ≥1 band".into()));
    }
    if t1.len() != t2.len() {
        return Err(Error::Algorithm(format!(
            "MAD: t1 has {} bands, t2 has {}",
            t1.len(),
            t2.len()
        )));
    }
    // Every band of both dates must live on the same grid
    // (shape + geotransform + EPSG-comparable CRS): the CCA pairs
    // pixels across dates positionally.
    let all: Vec<&Raster<f64>> = t1.iter().chain(t2.iter()).copied().collect();
    surtgis_core::raster::check_aligned(&all)?;
    let (rows, cols) = t1[0].shape();
    Ok((rows, cols, t1.len()))
}

fn build_valid_mask(
    t1: &[&Raster<f64>],
    t2: &[&Raster<f64>],
    rows: usize,
    cols: usize,
) -> Result<Vec<bool>> {
    // Independent per-pixel test (no cross-pixel reduction), so each row
    // can be evaluated by a different thread straight into its slice of
    // the output mask — same `par_chunks_mut` harness as `par_map_rows`.
    let slices: Vec<&[f64]> = t1
        .iter()
        .chain(t2.iter())
        .map(|r| band_slice(r))
        .collect::<Result<_>>()?;
    let n = rows * cols;
    let mut mask = vec![true; n];
    mask.par_chunks_mut(cols)
        .enumerate()
        .for_each(|(row, mask_row)| {
            for (col, valid) in mask_row.iter_mut().enumerate() {
                let p = row * cols + col;
                for s in &slices {
                    if !s[p].is_finite() {
                        *valid = false;
                        break;
                    }
                }
            }
        });
    Ok(mask)
}

/// Canonical solution of one CCA pass.
#[derive(Debug, Default)]
struct Cca {
    /// `a[i*B + k]`: k-th coefficient of the i-th canonical vector for T1.
    a: Vec<f64>,
    /// `b[i*B + k]`: k-th coefficient of the i-th canonical vector for T2.
    b: Vec<f64>,
    /// Canonical correlations, ascending (MAD_1 = smallest ρ).
    rhos: Vec<f64>,
    /// (Weighted) per-band means of T1 the covariances were centred on.
    mu_x: Vec<f64>,
    /// (Weighted) per-band means of T2 the covariances were centred on.
    mu_y: Vec<f64>,
}

/// Solve CCA on `(t1, t2)` over the `valid_mask` pixels with
/// optional per-pixel weights and optional diagonal regularisation.
/// Returns the canonical vectors (sorted in descending order of
/// `(1 − ρ)`) together with the weighted means the covariances were
/// centred on: the MAD variates must be projected from data centred on
/// the same means (`MAD_i = a_iᵀ(x − μx) − b_iᵀ(y − μy)`).
fn solve_cca(
    t1: &[&Raster<f64>],
    t2: &[&Raster<f64>],
    valid_mask: &[bool],
    weights: Option<&[f64]>,
    regularisation: f64,
    b: usize,
) -> Result<Cca> {
    let (rows, cols) = t1[0].shape();
    let t1_data: Vec<&[f64]> = t1.iter().map(|r| band_slice(r)).collect::<Result<_>>()?;
    let t2_data: Vec<&[f64]> = t2.iter().map(|r| band_slice(r)).collect::<Result<_>>()?;

    // Weighted means: a per-row partial sum computed independently in
    // parallel, then merged sequentially (cheap — O(rows·B), not
    // O(rows·cols·B)). The merge groups the sum by row instead of one
    // running total across every pixel; this can shift float rounding by
    // a handful of ULPs relative to the fully-sequential accumulation,
    // well inside the 1e-9 tolerances the existing tests use.
    let mean_partials: Vec<(Vec<f64>, Vec<f64>, f64)> = (0..rows)
        .into_par_iter()
        .map(|row| {
            let mut mu_x = vec![0.0; b];
            let mut mu_y = vec![0.0; b];
            let mut w_sum = 0.0;
            for col in 0..cols {
                let p = row * cols + col;
                if !valid_mask[p] {
                    continue;
                }
                let w = weights.map(|ws| ws[p]).unwrap_or(1.0);
                for k in 0..b {
                    mu_x[k] += w * t1_data[k][p];
                    mu_y[k] += w * t2_data[k][p];
                }
                w_sum += w;
            }
            (mu_x, mu_y, w_sum)
        })
        .collect();

    let mut mu_x = vec![0.0; b];
    let mut mu_y = vec![0.0; b];
    let mut w_sum = 0.0;
    for (px, py, pw) in mean_partials {
        for k in 0..b {
            mu_x[k] += px[k];
            mu_y[k] += py[k];
        }
        w_sum += pw;
    }
    if w_sum < 1e-9 {
        return Err(Error::Algorithm("MAD: total weight ≈ 0".into()));
    }
    for k in 0..b {
        mu_x[k] /= w_sum;
        mu_y[k] /= w_sum;
    }

    // Weighted covariance blocks: S_XX (B×B), S_YY (B×B), S_XY (B×B).
    // This is the O(rows·cols·B²) hot loop of CCA (re-run every IR-MAD
    // iteration), so it uses the same per-row-partial + sequential-merge
    // reduction as the means above.
    let cov_partials: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> = (0..rows)
        .into_par_iter()
        .map(|row| {
            let mut s_xx = vec![0.0; b * b];
            let mut s_yy = vec![0.0; b * b];
            let mut s_xy = vec![0.0; b * b];
            for col in 0..cols {
                let p = row * cols + col;
                if !valid_mask[p] {
                    continue;
                }
                let w = weights.map(|ws| ws[p]).unwrap_or(1.0);
                for i in 0..b {
                    let xi = t1_data[i][p] - mu_x[i];
                    let yi = t2_data[i][p] - mu_y[i];
                    for j in i..b {
                        let xj = t1_data[j][p] - mu_x[j];
                        let yj = t2_data[j][p] - mu_y[j];
                        s_xx[i * b + j] += w * xi * xj;
                        s_yy[i * b + j] += w * yi * yj;
                    }
                    for j in 0..b {
                        let yj = t2_data[j][p] - mu_y[j];
                        s_xy[i * b + j] += w * xi * yj;
                    }
                }
            }
            (s_xx, s_yy, s_xy)
        })
        .collect();

    let mut s_xx = vec![vec![0.0; b]; b];
    let mut s_yy = vec![vec![0.0; b]; b];
    let mut s_xy = vec![vec![0.0; b]; b];
    for (pxx, pyy, pxy) in cov_partials {
        for i in 0..b {
            for j in 0..b {
                s_xx[i][j] += pxx[i * b + j];
                s_yy[i][j] += pyy[i * b + j];
                s_xy[i][j] += pxy[i * b + j];
            }
        }
    }
    let inv_w = 1.0 / w_sum;
    for i in 0..b {
        for j in i..b {
            s_xx[i][j] *= inv_w;
            s_yy[i][j] *= inv_w;
            if j > i {
                s_xx[j][i] = s_xx[i][j];
                s_yy[j][i] = s_yy[i][j];
            }
        }
        for j in 0..b {
            s_xy[i][j] *= inv_w;
        }
    }

    // Diagonal regularisation (Nielsen 2007 eq. 23).
    if regularisation > 0.0 {
        for i in 0..b {
            let r = regularisation * s_xx[i][i].max(1e-12);
            s_xx[i][i] += r;
            let r = regularisation * s_yy[i][i].max(1e-12);
            s_yy[i][i] += r;
        }
    }

    // Cholesky: S_XX = L_X L_Xᵀ, S_YY = L_Y L_Yᵀ.
    let l_x = cholesky_lower(&s_xx, b)?;
    let l_y = cholesky_lower(&s_yy, b)?;

    // M = L_X⁻¹ · S_XY · L_Y⁻ᵀ. We compute it column by column:
    //   step 1: solve L_X · A = S_XY  for A = L_X⁻¹ S_XY (B×B)
    //   step 2: solve L_Y · M_row = A_col  ... done per row instead
    // Equivalent: M[i][j] = (L_X⁻¹ S_XY L_Y⁻ᵀ)[i][j]. Practical
    // path: A = solve_lower(L_X, S_XY) col-wise, then
    // Mᵀ = solve_lower(L_Y, Aᵀ) col-wise → transpose.
    let mut a_mat = vec![vec![0.0; b]; b]; // A = L_X⁻¹ S_XY
    for j in 0..b {
        let col: Vec<f64> = (0..b).map(|i| s_xy[i][j]).collect();
        let sol = solve_lower_tri(&l_x, &col, b);
        for i in 0..b {
            a_mat[i][j] = sol[i];
        }
    }
    let mut m_mat = vec![vec![0.0; b]; b]; // M = A · L_Y⁻ᵀ = (L_Y⁻¹ Aᵀ)ᵀ
    for i in 0..b {
        let row: Vec<f64> = (0..b).map(|j| a_mat[i][j]).collect();
        let sol = solve_lower_tri(&l_y, &row, b);
        for j in 0..b {
            m_mat[i][j] = sol[j];
        }
    }

    // Solve symmetric eigenproblem on MᵀM (B×B). Eigenvalues are
    // the squared canonical correlations; eigenvectors are V.
    let mut mtm = vec![vec![0.0; b]; b];
    for i in 0..b {
        for j in 0..b {
            let mut s = 0.0;
            for k in 0..b {
                s += m_mat[k][i] * m_mat[k][j];
            }
            mtm[i][j] = s;
        }
    }
    let (eigvals, eigvecs) = jacobi_eigen(&mtm, b)?;
    let mut order: Vec<usize> = (0..b).collect();
    // Sort descending by eigenvalue == ρ²: largest ρ → "no change",
    // but the convention used downstream (project_mad) reverses
    // this so MAD_1 = smallest ρ = max change. We'll sort ascending
    // here so the *output* ordering aligns with "MAD_1 = max change".
    order.sort_by(|&i, &j| eigvals[i].partial_cmp(&eigvals[j]).unwrap());
    let rhos: Vec<f64> = order
        .iter()
        .map(|&i| eigvals[i].max(0.0).sqrt().min(1.0))
        .collect();
    let v: Vec<Vec<f64>> = (0..b)
        .map(|k| (0..b).map(|j| eigvecs[k][order[j]]).collect())
        .collect();

    // U = M · V · diag(1/ρ); a_i = L_X⁻ᵀ u_i, b_i = L_Y⁻ᵀ v_i.
    let mut u = vec![vec![0.0; b]; b];
    for j in 0..b {
        for i in 0..b {
            let mut s = 0.0;
            for k in 0..b {
                s += m_mat[i][k] * v[k][j];
            }
            let inv = if rhos[j] > 1e-9 { 1.0 / rhos[j] } else { 0.0 };
            u[i][j] = s * inv;
        }
    }
    let mut a_flat = vec![0.0; b * b];
    let mut b_flat = vec![0.0; b * b];
    for j in 0..b {
        let u_col: Vec<f64> = (0..b).map(|i| u[i][j]).collect();
        let v_col: Vec<f64> = (0..b).map(|i| v[i][j]).collect();
        let a_col = solve_upper_tri_transposed(&l_x, &u_col, b);
        let bv_col = solve_upper_tri_transposed(&l_y, &v_col, b);
        for k in 0..b {
            a_flat[j * b + k] = a_col[k];
            b_flat[j * b + k] = bv_col[k];
        }
    }
    Ok(Cca {
        a: a_flat,
        b: b_flat,
        rhos,
        mu_x,
        mu_y,
    })
}

/// Project the MAD variates `MAD_i = a_iᵀ(x − μx) − b_iᵀ(y − μy)` from
/// band values centred on the CCA's means, so each MAD_i has zero
/// (weighted) mean and variance `2·(1 − ρ_i)`.
fn project_mad(
    t1: &[&Raster<f64>],
    t2: &[&Raster<f64>],
    cca: &Cca,
    rows: usize,
    cols: usize,
    b: usize,
    valid_mask: &[bool],
) -> Result<Vec<Raster<f64>>> {
    let n_px = rows * cols;
    let t1_data: Vec<&[f64]> = t1.iter().map(|r| band_slice(r)).collect::<Result<_>>()?;
    let t2_data: Vec<&[f64]> = t2.iter().map(|r| band_slice(r)).collect::<Result<_>>()?;
    let (a, bv, mu_x, mu_y) = (&cca.a, &cca.b, &cca.mu_x, &cca.mu_y);

    // Each pixel's B MAD variates are independent of every other pixel's
    // (no reduction), so rows are handed out to rayon in parallel. Values
    // are laid out band-interleaved per pixel (`interleaved[p*B + i]`) so
    // one contiguous per-row chunk (`cols*B` wide) can be written by a
    // single thread without any cross-thread bookkeeping; de-interleaving
    // into the final per-band `Vec<f64>`s afterwards is an O(n·B) copy,
    // negligible next to the O(n·B²) compute above.
    let mut interleaved = vec![f64::NAN; n_px * b];
    interleaved
        .par_chunks_mut(cols * b)
        .enumerate()
        .for_each(|(row, out_row)| {
            for col in 0..cols {
                let p = row * cols + col;
                if !valid_mask[p] {
                    continue;
                }
                for i in 0..b {
                    let mut u = 0.0;
                    let mut v = 0.0;
                    for k in 0..b {
                        u += a[i * b + k] * (t1_data[k][p] - mu_x[k]);
                        v += bv[i * b + k] * (t2_data[k][p] - mu_y[k]);
                    }
                    out_row[col * b + i] = u - v;
                }
            }
        });

    let mut rasters = Vec::with_capacity(b);
    for i in 0..b {
        let band_data: Vec<f64> = interleaved[i..].iter().step_by(b).copied().collect();
        let mut r = t1[0].with_same_meta::<f64>(rows, cols);
        r.set_nodata(Some(f64::NAN));
        *r.data_mut() = Array2::from_shape_vec((rows, cols), band_data)
            .map_err(|e| Error::Other(e.to_string()))?;
        rasters.push(r);
    }
    Ok(rasters)
}

// ─── Linear-algebra helpers (small B×B, no LAPACK) ──────────────────

/// Cholesky-Banachiewicz factorisation of a symmetric positive-
/// definite matrix `a` into lower-triangular `L` with
/// `a = L · Lᵀ`.
fn cholesky_lower(a: &[Vec<f64>], n: usize) -> Result<Vec<Vec<f64>>> {
    let mut l = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i][j];
            for k in 0..j {
                s -= l[i][k] * l[j][k];
            }
            if i == j {
                if s <= 0.0 {
                    return Err(Error::Algorithm(format!(
                        "Cholesky failed: non-positive diagonal at {} ({})",
                        i, s
                    )));
                }
                l[i][j] = s.sqrt();
            } else {
                l[i][j] = s / l[j][j];
            }
        }
    }
    Ok(l)
}

/// Forward substitution: solve `L · x = b` for `x` where `L` is
/// lower triangular.
fn solve_lower_tri(l: &[Vec<f64>], b: &[f64], n: usize) -> Vec<f64> {
    let mut x = vec![0.0; n];
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i][k] * x[k];
        }
        x[i] = s / l[i][i];
    }
    x
}

/// Solve `Lᵀ · x = b` for `x` where `L` is lower triangular
/// (equivalently: upper-triangular back-substitution on `Lᵀ`).
fn solve_upper_tri_transposed(l: &[Vec<f64>], b: &[f64], n: usize) -> Vec<f64> {
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for k in (i + 1)..n {
            s -= l[k][i] * x[k];
        }
        x[i] = s / l[i][i];
    }
    x
}

// ─── χ²(k) CDF (no rand / no special-function crate) ────────────────

/// Lower incomplete gamma function P(s, x) computed via the series
/// expansion for `x ≤ s + 1` and the continued-fraction expansion
/// otherwise. Sufficient precision for the IR-MAD weight (well below
/// 1e-6 on the regimes that matter).
fn lower_incomplete_gamma(s: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x < s + 1.0 {
        // Series expansion.
        let mut term = 1.0 / s;
        let mut sum = term;
        let mut a = s;
        for _ in 0..200 {
            a += 1.0;
            term *= x / a;
            sum += term;
            if term.abs() < sum.abs() * 1e-15 {
                break;
            }
        }
        sum * (-x + s * x.ln() - gamma_ln(s)).exp()
    } else {
        // Continued fraction (Numerical Recipes).
        let mut b = x + 1.0 - s;
        let mut c = 1e30;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..200 {
            let an = -(i as f64) * (i as f64 - s);
            b += 2.0;
            d = an * d + b;
            if d.abs() < 1e-30 {
                d = 1e-30;
            }
            c = b + an / c;
            if c.abs() < 1e-30 {
                c = 1e-30;
            }
            d = 1.0 / d;
            let delta = d * c;
            h *= delta;
            if (delta - 1.0).abs() < 1e-15 {
                break;
            }
        }
        let q = h * (-x + s * x.ln() - gamma_ln(s)).exp();
        1.0 - q
    }
}

/// Lanczos approximation to log Γ(x), accurate to ~1e-14.
fn gamma_ln(x: f64) -> f64 {
    let cof = [
        76.18009172947146,
        -86.50532032941677,
        24.01409824083091,
        -1.231739572450155,
        0.1208650973866179e-2,
        -0.5395239384953e-5,
    ];
    let mut y = x;
    let tmp = x + 5.5 - (x + 0.5) * (x + 5.5).ln();
    let mut ser = 1.000000000190015;
    for c in &cof {
        y += 1.0;
        ser += c / y;
    }
    -tmp + (2.5066282746310005 * ser / x).ln()
}

/// χ²(k) cumulative distribution function.
fn chi2_cdf(x: f64, k: usize) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    lower_incomplete_gamma(k as f64 / 2.0, x / 2.0)
}

// ─── Tests ──────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use surtgis_core::GeoTransform;

    fn raster_from_grid(grid: &[&[f64]]) -> Raster<f64> {
        let rows = grid.len();
        let cols = grid[0].len();
        let mut r = Raster::new(rows, cols);
        r.set_transform(GeoTransform::new(0.0, rows as f64, 1.0, -1.0));
        for (row, row_vals) in grid.iter().enumerate() {
            for (col, &v) in row_vals.iter().enumerate() {
                r.set(row, col, v).unwrap();
            }
        }
        r
    }

    fn ramp(rows: usize, cols: usize, sx: f64, sy: f64, offset: f64) -> Raster<f64> {
        let mut r = Raster::new(rows, cols);
        r.set_transform(GeoTransform::new(0.0, rows as f64, 1.0, -1.0));
        for row in 0..rows {
            for col in 0..cols {
                r.set(row, col, offset + sx * col as f64 + sy * row as f64)
                    .unwrap();
            }
        }
        r
    }

    #[test]
    fn cholesky_roundtrip_2x2() {
        let a = vec![vec![4.0, 2.0], vec![2.0, 3.0]];
        let l = cholesky_lower(&a, 2).unwrap();
        // L · Lᵀ == a.
        for i in 0..2 {
            for j in 0..2 {
                let mut s = 0.0;
                for k in 0..2 {
                    s += l[i][k] * l[j][k];
                }
                assert!((s - a[i][j]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn cholesky_rejects_non_positive_definite() {
        let a = vec![vec![1.0, 2.0], vec![2.0, 1.0]]; // det < 0
        assert!(cholesky_lower(&a, 2).is_err());
    }

    #[test]
    fn solve_lower_tri_roundtrip() {
        let l = vec![vec![2.0, 0.0], vec![3.0, 4.0]];
        // L · x = b for b = [4, 14] → x = [2, 2]
        let x = solve_lower_tri(&l, &[4.0, 14.0], 2);
        assert!((x[0] - 2.0).abs() < 1e-12);
        assert!((x[1] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn chi2_cdf_known_values() {
        // χ²(2) at x=0 -> 0; at x=2 -> 1 - e⁻¹ ≈ 0.6321
        assert!((chi2_cdf(0.0, 2) - 0.0).abs() < 1e-12);
        let cdf2 = chi2_cdf(2.0, 2);
        assert!(
            (cdf2 - (1.0 - (-1.0_f64).exp())).abs() < 1e-9,
            "χ²(2) at x=2 ≈ 0.632; got {}",
            cdf2
        );
        // χ²(4) at x=∞ -> 1
        assert!((chi2_cdf(100.0, 4) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn mad_identity_returns_near_zero_variates() {
        // T1 == T2 → MAD variates ≈ 0 and canonical correlations ≈ 1.
        let r0 = ramp(10, 10, 1.0, 0.5, 0.0);
        let r1 = ramp(10, 10, 0.5, 1.0, 100.0);
        let result = mad(&[&r0, &r1], &[&r0, &r1]).unwrap();
        assert_eq!(result.mad.len(), 2);
        for rho in &result.correlations {
            assert!(
                (*rho - 1.0).abs() < 1e-9,
                "rho should be 1 for identical inputs, got {}",
                rho
            );
        }
        // MAD variates near zero (machine-precision after subtraction).
        for v in &result.mad {
            for row in 0..10 {
                for col in 0..10 {
                    let m = v.get(row, col).unwrap();
                    assert!(m.abs() < 1e-9, "MAD at ({},{}) = {}", row, col, m);
                }
            }
        }
    }

    #[test]
    fn mad_detects_planted_change() {
        // Two-band scene with linearly INDEPENDENT bands (one
        // varies with col, the other with row²) so S_XX is full
        // rank. T2 = T1 except in a 4x4 block where band 1 is
        // boosted by +50. MAD_1 must light up exactly that block.
        let mut r0_t1 = Raster::new(20, 20);
        r0_t1.set_transform(GeoTransform::new(0.0, 20.0, 1.0, -1.0));
        let mut r1_t1 = Raster::new(20, 20);
        r1_t1.set_transform(GeoTransform::new(0.0, 20.0, 1.0, -1.0));
        for row in 0..20 {
            for col in 0..20 {
                r0_t1.set(row, col, col as f64).unwrap();
                r1_t1.set(row, col, (row as f64).powi(2) * 0.1).unwrap();
            }
        }
        let mut r0_t2 = r0_t1.clone();
        let r1_t2 = r1_t1.clone();
        for row in 8..12 {
            for col in 8..12 {
                r0_t2
                    .set(row, col, r0_t2.get(row, col).unwrap() + 50.0)
                    .unwrap();
            }
        }
        let result = mad(&[&r0_t1, &r1_t1], &[&r0_t2, &r1_t2]).unwrap();
        // MAD_1 magnitude inside the change block must dominate the
        // outside-block magnitude.
        let mut inside = 0.0_f64;
        let mut outside = 0.0_f64;
        let mut n_in = 0;
        let mut n_out = 0;
        for row in 0..20 {
            for col in 0..20 {
                let m = result.mad[0].get(row, col).unwrap().abs();
                if (8..12).contains(&row) && (8..12).contains(&col) {
                    inside += m;
                    n_in += 1;
                } else {
                    outside += m;
                    n_out += 1;
                }
            }
        }
        let mean_in = inside / n_in as f64;
        let mean_out = outside / n_out as f64;
        assert!(
            mean_in > 3.0 * mean_out,
            "MAD_1 should light up the change block: in={}, out={}",
            mean_in,
            mean_out
        );
    }

    #[test]
    fn mad_canonical_correlations_in_unit_interval() {
        let r0_t1 = ramp(15, 15, 1.0, 0.5, 0.0);
        let r1_t1 = ramp(15, 15, 0.5, 1.0, 50.0);
        // T2 = T1 + small Gaussian-like noise (deterministic).
        let mut r0_t2 = r0_t1.clone();
        let mut r1_t2 = r1_t1.clone();
        for row in 0..15 {
            for col in 0..15 {
                let n = ((row * 7 + col * 13) % 11) as f64 - 5.0;
                r0_t2
                    .set(row, col, r0_t2.get(row, col).unwrap() + 0.3 * n)
                    .unwrap();
                r1_t2
                    .set(row, col, r1_t2.get(row, col).unwrap() + 0.2 * n)
                    .unwrap();
            }
        }
        let result = mad(&[&r0_t1, &r1_t1], &[&r0_t2, &r1_t2]).unwrap();
        for rho in &result.correlations {
            assert!(
                (0.0..=1.0001).contains(rho),
                "canonical correlation out of [0,1]: {}",
                rho
            );
        }
    }

    #[test]
    fn mad_nan_propagates_to_all_outputs() {
        let mut r0 = ramp(8, 8, 1.0, 0.5, 0.0);
        let r1 = ramp(8, 8, 0.5, 1.0, 50.0);
        r0.set(2, 2, f64::NAN).unwrap();
        let result = mad(&[&r0, &r1], &[&r0, &r1]).unwrap();
        for m in &result.mad {
            assert!(m.get(2, 2).unwrap().is_nan());
        }
    }

    #[test]
    fn ir_mad_converges_and_emphasises_change_block() {
        let mut r0_t1 = Raster::new(20, 20);
        r0_t1.set_transform(GeoTransform::new(0.0, 20.0, 1.0, -1.0));
        let mut r1_t1 = Raster::new(20, 20);
        r1_t1.set_transform(GeoTransform::new(0.0, 20.0, 1.0, -1.0));
        for row in 0..20 {
            for col in 0..20 {
                r0_t1.set(row, col, col as f64).unwrap();
                r1_t1.set(row, col, (row as f64).powi(2) * 0.1).unwrap();
            }
        }
        let mut r0_t2 = r0_t1.clone();
        let r1_t2 = r1_t1.clone();
        for row in 8..12 {
            for col in 8..12 {
                r0_t2
                    .set(row, col, r0_t2.get(row, col).unwrap() + 50.0)
                    .unwrap();
            }
        }
        let res = ir_mad(
            &[&r0_t1, &r1_t1],
            &[&r0_t2, &r1_t2],
            IrMadParams {
                max_iter: 15,
                tol: 1e-4,
                regularisation: 1e-6,
            },
        )
        .unwrap();
        assert!(res.n_iter <= 15);
        // Inside the change block, weight (= no-change probability)
        // should be low; outside, high.
        let mut w_in = 0.0;
        let mut w_out = 0.0;
        let mut n_in = 0;
        let mut n_out = 0;
        for row in 0..20 {
            for col in 0..20 {
                let w = res.weights.get(row, col).unwrap();
                if (8..12).contains(&row) && (8..12).contains(&col) {
                    w_in += w;
                    n_in += 1;
                } else {
                    w_out += w;
                    n_out += 1;
                }
            }
        }
        let mean_w_in = w_in / n_in as f64;
        let mean_w_out = w_out / n_out as f64;
        assert!(
            mean_w_out > mean_w_in,
            "IR-MAD weights: outside ({}) should exceed inside ({})",
            mean_w_out,
            mean_w_in
        );
    }

    /// Deterministic standard-normal generator (64-bit LCG + Box-Muller),
    /// so the radiometric-offset tests need no `rand` dependency.
    struct Gauss(u64);
    impl Gauss {
        fn uniform(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        }
        fn next(&mut self) -> f64 {
            let u1 = self.uniform();
            let u2 = self.uniform();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        }
    }

    /// Two dates of a `bands`-band, `n×n` scene: T1 has independent
    /// N(mean_k, 10²) bands; T2 = gain·T1 + offset_k + N(0, 1) noise, plus
    /// `+change` on band 0 inside the `changed` block (rows/cols 0..changed).
    fn affine_pair(
        n: usize,
        gain: f64,
        offsets: &[f64],
        change: f64,
        changed: usize,
    ) -> (Vec<Raster<f64>>, Vec<Raster<f64>>) {
        let bands = offsets.len();
        let mut g = Gauss(0x5eed_1234_abcd_0042);
        let mut t1 = Vec::new();
        let mut t2 = Vec::new();
        for k in 0..bands {
            let mut r1 = Raster::new(n, n);
            r1.set_transform(GeoTransform::new(0.0, n as f64, 1.0, -1.0));
            let mut r2 = r1.clone();
            for row in 0..n {
                for col in 0..n {
                    let x = 100.0 + 20.0 * k as f64 + 10.0 * g.next();
                    let mut y = gain * x + offsets[k] + g.next();
                    if k == 0 && row < changed && col < changed {
                        y += change;
                    }
                    r1.set(row, col, x).unwrap();
                    r2.set(row, col, y).unwrap();
                }
            }
            t1.push(r1);
            t2.push(r2);
        }
        (t1, t2)
    }

    fn mean_of(r: &Raster<f64>) -> f64 {
        let v: Vec<f64> = r.data().iter().copied().filter(|x| x.is_finite()).collect();
        v.iter().sum::<f64>() / v.len() as f64
    }

    #[test]
    fn mad_variates_are_zero_mean_under_radiometric_offset() {
        // No change, constant offset between dates: the MAD variates are
        // differences of canonical variates of *mean-centred* data
        // (Nielsen et al. 1998), so each one has zero mean and variance
        // 2(1 - rho_i). Before the fix every MAD carried a_i'mu_x - b_i'mu_y.
        let (t1, t2) = affine_pair(60, 1.0, &[0.5, 0.3, -0.4], 0.0, 0);
        let r1: Vec<&Raster<f64>> = t1.iter().collect();
        let r2: Vec<&Raster<f64>> = t2.iter().collect();
        let res = mad(&r1, &r2).unwrap();
        for (i, m) in res.mad.iter().enumerate() {
            let mean = mean_of(m);
            let var = m
                .data()
                .iter()
                .map(|x| (x - mean) * (x - mean))
                .sum::<f64>()
                / (60.0 * 60.0);
            let expected = 2.0 * (1.0 - res.correlations[i]);
            assert!(
                mean.abs() < 1e-9,
                "MAD_{} mean should be 0, got {}",
                i + 1,
                mean
            );
            assert!(
                (var - expected).abs() < 1e-6 * expected.max(1e-12),
                "MAD_{} variance {} should equal 2(1-rho) = {}",
                i + 1,
                var,
                expected
            );
        }
    }

    #[test]
    fn ir_mad_no_change_weights_are_uniform_pvalues_under_offset() {
        // No change + per-band offset. On the first pass (unit weights)
        // the MADs are standardised with their own variance 2(1 - rho_i),
        // so T² ~ χ²(B) and the weights 1 - F(T²) are uniform p-values
        // with mean ≈ 0.5. Before the fix the uncentred MADs inflated T²
        // everywhere (mean weight 0.03 at offsets of < 1 % of the signal).
        for offsets in [[0.5, 0.3, -0.4], [30.0, -12.0, 5.0]] {
            let (t1, t2) = affine_pair(60, 1.0, &offsets, 0.0, 0);
            let r1: Vec<&Raster<f64>> = t1.iter().collect();
            let r2: Vec<&Raster<f64>> = t2.iter().collect();
            let one_pass = IrMadParams {
                max_iter: 1,
                ..IrMadParams::default()
            };
            let res = ir_mad(&r1, &r2, one_pass).unwrap();
            let w = mean_of(&res.weights);
            assert!(
                (0.45..=0.55).contains(&w),
                "offsets {:?}: mean no-change weight should be ≈ 0.5, got {}",
                offsets,
                w
            );

            // Converged run: the MADs are centred on the final weighted
            // means, so their weighted mean is 0 and, with no change,
            // their plain mean is ≈ 0 too.
            let res = ir_mad(&r1, &r2, IrMadParams::default()).unwrap();
            for (i, m) in res.mad.iter().enumerate() {
                let mean = mean_of(m);
                let sd = (2.0 * (1.0 - res.correlations[i])).sqrt();
                assert!(
                    mean.abs() < 0.1 * sd,
                    "offsets {:?}: MAD_{} mean {} not ≈ 0 (sd {})",
                    offsets,
                    i + 1,
                    mean,
                    sd
                );
            }
        }
    }

    #[test]
    fn ir_mad_gain_offset_with_change_does_not_collapse() {
        // T2 = 1.2·T1 + 30 + noise, 25 % of pixels changed. MAD is
        // invariant to affine radiometric changes, so IR-MAD must still
        // separate the changed block. Before the fix every weight was 0
        // at the first iteration and the next CCA failed with
        // "total weight ≈ 0".
        let (t1, t2) = affine_pair(60, 1.2, &[30.0, 30.0, 30.0], 25.0, 30);
        let r1: Vec<&Raster<f64>> = t1.iter().collect();
        let r2: Vec<&Raster<f64>> = t2.iter().collect();
        let res = ir_mad(&r1, &r2, IrMadParams::default()).unwrap();
        let (mut w_in, mut n_in, mut w_out, mut n_out) = (0.0, 0, 0.0, 0);
        for row in 0..60 {
            for col in 0..60 {
                let w = res.weights.get(row, col).unwrap();
                if row < 30 && col < 30 {
                    w_in += w;
                    n_in += 1;
                } else {
                    w_out += w;
                    n_out += 1;
                }
            }
        }
        let (w_in, w_out) = (w_in / n_in as f64, w_out / n_out as f64);
        assert!(w_out > 0.1, "unchanged mean weight {} collapsed", w_out);
        assert!(w_in < 1e-3, "changed mean weight {} should be ≈ 0", w_in);
    }

    #[test]
    fn rejects_mismatched_band_counts() {
        let r = ramp(5, 5, 1.0, 0.0, 0.0);
        assert!(mad(&[&r, &r], &[&r]).is_err());
    }

    #[test]
    fn rejects_empty_inputs() {
        assert!(mad(&[], &[]).is_err());
    }
}
