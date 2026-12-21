//! Python bindings for SurtGis geospatial algorithms via PyO3.
//!
//! All terrain functions accept a 2D numpy array (f64) and a `cell_size` parameter.
//! Returns a 2D numpy array of the same shape.

use numpy::ndarray::{Array2, Array3, Axis};
use numpy::{
    IntoPyArray, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[cfg(feature = "cloud")]
mod cloud;

use surtgis_algorithms::classification::{
    IsodataParams, KmeansParams, isodata as compute_isodata, kmeans_raster as compute_kmeans,
};
use surtgis_algorithms::fluvial::{
    ChiParams, ConcavityParams, DivideMigrationParams, KnickpointParams, KnickpointPolarity,
    KsnParams, channel_steepness as compute_channel_steepness,
    chi_transform as compute_chi_transform, concavity_index as compute_concavity_index,
    divide_migration as compute_divide_migration,
    knickpoint_detection as compute_knickpoint_detection,
};
use surtgis_algorithms::hydrology::{
    AdaptiveMfdParams,
    BreachParams,
    EnergyConeParams,
    FillSinksParams,
    HandParams,
    LaharzFlowType,
    LaharzParams,
    MfdParams,
    PriorityFloodParams,
    StreamNetworkParams,
    TfgaParams,
    WatershedParams,
    breach_depressions,
    energy_cone as compute_energy_cone,
    fill_sinks,
    flow_accumulation,
    flow_accumulation_mfd,
    flow_accumulation_mfd_adaptive as compute_adaptive_mfd,
    flow_accumulation_tfga as compute_tfga,
    flow_direction,
    flow_direction_dinf as compute_flow_direction_dinf,
    flow_path_length as compute_flow_path_length,
    hand as compute_hand,
    laharz as compute_laharz,
    melton_ruggedness as compute_melton_ruggedness,
    priority_flood,
    priority_flood_flat as compute_priority_flood_flat,
    strahler_order as compute_strahler_order,
    stream_network as compute_stream_network,
    // New hydrology imports
    watershed as compute_watershed,
};
use surtgis_algorithms::imagery::{
    EviParams,
    SaviParams,
    bsi as compute_bsi,
    db_to_linear as compute_db_to_linear,
    dual_pol_water_index as compute_dual_pol_water_index,
    evi as compute_evi,
    evi2 as compute_evi2,
    gndvi as compute_gndvi,
    lee_filter as compute_lee_filter,
    linear_to_db as compute_linear_to_db,
    // New imagery imports
    mndwi as compute_mndwi,
    msavi as compute_msavi,
    nbr as compute_nbr,
    ndbi as compute_ndbi,
    ndmi as compute_ndmi,
    ndre as compute_ndre,
    ndsi as compute_ndsi,
    ndvi as compute_ndvi,
    ndwi as compute_ndwi,
    ngrdi as compute_ngrdi,
    normalized_difference,
    reci as compute_reci,
    refined_lee_filter as compute_refined_lee_filter,
    sar_water_mask as compute_sar_water_mask,
    savi as compute_savi,
};
use surtgis_algorithms::interpolation::{
    IdwParams, NaturalNeighborParams, NearestNeighborParams, OrdinaryKrigingParams, SamplePoint,
    VariogramParams, empirical_variogram as compute_empirical_variogram,
    fit_best_variogram as compute_fit_best_variogram, idw as compute_idw,
    natural_neighbor as compute_natural_neighbor, nearest_neighbor as compute_nearest_neighbor,
    ordinary_kriging as compute_ordinary_kriging,
};
use surtgis_algorithms::landscape::{
    Connectivity, DiversityParams, label_patches as compute_label_patches,
    landscape_metrics as compute_landscape_metrics, patch_density as compute_patch_density,
    shannon_diversity as compute_shannon_diversity, simpson_diversity as compute_simpson_diversity,
};
use surtgis_algorithms::morphology::{
    StructuringElement, black_hat as compute_black_hat, closing as compute_closing,
    dilate as compute_dilate, erode as compute_erode, gradient as compute_gradient,
    opening as compute_opening, top_hat as compute_top_hat,
};
use surtgis_algorithms::pansharpening::{
    brovey as compute_brovey, gram_schmidt as compute_gram_schmidt,
    pca_pansharpen as compute_pca_pansharpen,
};
use surtgis_algorithms::segmentation::{
    FelzenszwalbParams, SlicParams, felzenszwalb as compute_felzenszwalb, slic as compute_slic,
};
use surtgis_algorithms::statistics::{
    FocalParams, FocalStatistic, ZonalStatistic, focal_statistics,
    zonal_statistics_raster as compute_zonal_statistics_raster,
};
use surtgis_algorithms::temporal::{
    linear_trend as compute_linear_trend,
    mann_kendall_with_times as compute_mann_kendall_with_times,
};
use surtgis_algorithms::terrain::{
    AdvancedCurvatureType,
    AspectOutput,
    ContourParams,
    ConvergenceParams,
    CostDistanceParams,
    CurvatureFormula,
    CurvatureParams,
    CurvatureType,
    DerivativeMethod,
    DevParams,
    ExcessTopographyParams,
    GaussianSmoothingParams,
    GeomorphonParams,
    HillshadeParams,
    LandformParams,
    MrvbfParams,
    MultiHillshadeParams,
    OpennessParams,
    SarParams,
    SlopeParams,
    SlopeUnits,
    SmoothingParams,
    SolarParams,
    SvfParams,
    TpiParams,
    TriParams,
    UncertaintyParams,
    ViewshedParams,
    VrmParams,
    WindExposureParams,
    accumulation_zones as compute_accumulation_zones,
    advanced_curvatures,
    aspect,
    contour_lines as compute_contour_lines,
    convergence_index as compute_convergence_index,
    cost_distance_map_units as compute_cost_distance_map_units,
    curvature,
    curvedness as compute_curvedness,
    dev as compute_dev,
    eastness,
    excess_topography as compute_excess_topography,
    feature_preserving_smoothing as compute_fps,
    gaussian_smoothing as compute_gaussian_smoothing,
    geomorphons as compute_geomorphons,
    hillshade,
    horizon_angle_map as compute_horizon_angle_map,
    landform_classification as compute_landform_classification,
    log_transform as compute_log_transform,
    mrvbf as compute_mrvbf,
    multidirectional_hillshade as compute_multi_hillshade,
    negative_openness,
    northness,
    positive_openness,
    shape_index as compute_shape_index,
    sky_view_factor as compute_svf,
    slope as compute_slope,
    // New terrain imports
    solar_radiation as compute_solar_radiation,
    surface_area_ratio as compute_surface_area_ratio,
    tpi as compute_tpi,
    tri as compute_tri,
    twi as compute_twi,
    uncertainty as compute_uncertainty,
    valley_depth as compute_valley_depth,
    viewshed as compute_viewshed,
    viewshed_xdraw as compute_viewshed_xdraw,
    vrm as compute_vrm,
    wind_exposure as compute_wind_exposure,
};
use surtgis_algorithms::texture::{
    GlcmParams, GlcmTexture, haralick_glcm as compute_haralick_glcm,
    laplacian as compute_laplacian, sobel_edge as compute_sobel_edge,
};
use surtgis_core::raster::{GeoTransform, Raster};

/// Build a Raster<f64> from a numpy 2D array and cell_size.
fn numpy_to_raster(arr: &PyReadonlyArray2<'_, f64>, cell_size: f64) -> PyResult<Raster<f64>> {
    let shape = arr.shape();
    let rows = shape[0];
    let cols = shape[1];
    let data: Vec<f64> = arr
        .as_slice()
        .map_err(|_| PyValueError::new_err("array must be contiguous C-order"))?
        .to_vec();
    let mut raster =
        Raster::from_vec(data, rows, cols).map_err(|e| PyValueError::new_err(e.to_string()))?;
    raster.set_transform(GeoTransform::new(0.0, 0.0, cell_size, -cell_size));
    Ok(raster)
}

/// Any NumPy array-like argument (array of any dtype, list, tuple),
/// converted with [`vector_f64`]; `gen_stubs.py` types it `npt.ArrayLike`.
type ArrayLike<'py> = Bound<'py, PyAny>;

/// Convert a 1-D array-like (NumPy array of any numeric dtype, list,
/// tuple) to `Vec<f64>`. An `(N, 1)` or `(1, N)` column/row is accepted
/// and flattened; any other shape is an error naming `name`.
fn vector_f64(py: Python<'_>, obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
    let np = py.import("numpy")?;
    let kwargs = pyo3::types::PyDict::new(py);
    kwargs.set_item("dtype", "float64")?;
    let arr = np
        .call_method("asarray", (obj,), Some(&kwargs))
        .map_err(|e| PyValueError::new_err(format!("{name}: not a numeric array ({e})")))?;
    let shape: Vec<usize> = arr.getattr("shape")?.extract()?;
    let ok = matches!(shape.as_slice(), [_] | [_, 1] | [1, _]);
    if !ok {
        return Err(PyValueError::new_err(format!(
            "{name} must be a 1-D array, got shape {shape:?}"
        )));
    }
    let flat = np.call_method1("ascontiguousarray", (arr.call_method0("ravel")?,))?;
    let view: PyReadonlyArray1<'_, f64> = flat.extract()?;
    Ok(view.as_slice()?.to_vec())
}

// ===========================================================================
// DEM uncertainty (dem_uncertainty::*) — EXPERIMENTAL
// ===========================================================================

fn parse_uncertainty_derivative(
    name: &str,
    threshold: f64,
) -> PyResult<surtgis_algorithms::dem_uncertainty::Derivative> {
    use surtgis_algorithms::dem_uncertainty::Derivative;
    use surtgis_algorithms::terrain::CurvatureType;
    Ok(match name.to_ascii_lowercase().replace('_', "-").as_str() {
        "elevation" => Derivative::Elevation,
        "slope" => Derivative::Slope,
        "aspect" => Derivative::Aspect,
        "curvature" | "curvature-general" => Derivative::Curvature(CurvatureType::General),
        "curvature-profile" => Derivative::Curvature(CurvatureType::Profile),
        "curvature-plan" => Derivative::Curvature(CurvatureType::Plan),
        "flow-acc" | "flow-accumulation" => Derivative::FlowAccumulationLog10,
        "streams" => Derivative::Streams { threshold },
        "twi" => Derivative::Twi,
        "hand" => Derivative::Hand { threshold },
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown derivative '{other}': elevation, slope, aspect, curvature-general, \
                 curvature-profile, curvature-plan, flow-acc, streams, twi, hand"
            )));
        }
    })
}

fn uncertainty_stats_dict<'py>(
    py: Python<'py>,
    s: surtgis_algorithms::dem_uncertainty::UncertaintyStats,
    circular: bool,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let d = pyo3::types::PyDict::new(py);
    d.set_item("mean", raster_to_numpy(py, s.mean))?;
    d.set_item("sd", raster_to_numpy(py, s.sd))?;
    d.set_item("count", raster_to_numpy(py, s.count))?;
    if !circular {
        d.set_item("min", raster_to_numpy(py, s.min))?;
        d.set_item("max", raster_to_numpy(py, s.max))?;
    }
    Ok(d)
}

/// A raster with a GDAL-order geotransform `(x0, dx, 0, y0, 0, dy)` (as
/// rasterio's `transform.to_gdal()` returns), or the default
/// `(0, cell_size, 0, 0, 0, -cell_size)`.
fn numpy_to_raster_gt(
    arr: &PyReadonlyArray2<'_, f64>,
    cell_size: f64,
    geotransform: Option<&[f64]>,
) -> PyResult<Raster<f64>> {
    let mut r = numpy_to_raster(arr, cell_size)?;
    if let Some(g) = geotransform {
        if g.len() != 6 {
            return Err(PyValueError::new_err(
                "geotransform must have 6 numbers (x0, dx, 0, y0, 0, dy), GDAL order",
            ));
        }
        r.set_transform(GeoTransform::new(g[0], g[3], g[1], g[5]));
    }
    Ok(r)
}

/// Monte Carlo uncertainty of a DEM derivative (EXPERIMENTAL).
///
/// Each realization adds a spatially correlated Gaussian error field to
/// the DEM and recomputes the derivative; per cell the result is the
/// mean (probability for "streams"), sd, min, max and count. Error
/// components add up: give ``rmse``/``range`` and/or ``errors`` as
/// ``[[sd, range], ...]``. ``range`` is the practical range in map units
/// (correlation 0.05 there; 0 = uncorrelated). With ``sd_map`` (per-cell
/// error sd, same shape) the components only set the correlation
/// structure. Same seed, same result for any thread count.
///
/// Args:
///     dem: 2D numpy array (f64), projected, square cells.
///     cell_size: cell size in map units (metres).
///     derivative: elevation, slope, aspect, curvature-general,
///         curvature-profile, curvature-plan, flow-acc, streams, twi, hand.
///     rmse: sd of one error component, metres.
///     range: practical range of that component, map units.
///     errors: extra components as [[sd, range], ...].
///     sd_map: per-cell error sd (heteroscedastic error), same shape.
///     realizations: number of realizations (>= 2).
///     seed: random seed.
///     threshold: accumulation threshold (cells) for streams and hand.
/// Returns:
///     dict with numpy arrays "mean", "sd", "count", and "min", "max"
///     (not for aspect, which is summarised on the circle).
#[pyfunction]
#[pyo3(signature = (dem, cell_size, derivative="slope", rmse=None, range=0.0, errors=None, sd_map=None, realizations=100, seed=0, threshold=1000.0))]
#[allow(clippy::too_many_arguments)]
fn uncertainty_monte_carlo<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
    derivative: &str,
    rmse: Option<f64>,
    range: f64,
    errors: Option<Vec<Vec<f64>>>,
    sd_map: Option<PyReadonlyArray2<'py, f64>>,
    realizations: usize,
    seed: u64,
    threshold: f64,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    use surtgis_algorithms::dem_uncertainty::{
        ErrorComponent, ErrorModel, MonteCarloParams, monte_carlo,
    };
    let d = parse_uncertainty_derivative(derivative, threshold)?;
    let mut components = vec![];
    if let Some(sd) = rmse {
        components.push(ErrorComponent { sd, range });
    }
    for e in errors.unwrap_or_default() {
        if e.len() != 2 {
            return Err(PyValueError::new_err("each error must be [sd, range]"));
        }
        components.push(ErrorComponent {
            sd: e[0],
            range: e[1],
        });
    }
    if components.is_empty() && sd_map.is_some() {
        components.push(ErrorComponent { sd: 1.0, range });
    }
    if components.is_empty() {
        return Err(PyValueError::new_err(
            "give the DEM error with rmse=..., errors=[[sd, range], ...] or sd_map=...",
        ));
    }
    let raster = numpy_to_raster(&dem, cell_size)?;
    let sd_raster = match &sd_map {
        Some(a) => Some(numpy_to_raster(a, cell_size)?),
        None => None,
    };
    let params = MonteCarloParams {
        error: ErrorModel { components },
        realizations,
        seed,
        sd_map: sd_raster,
    };
    let stats = py
        .detach(|| monte_carlo(&raster, &d, &params, None))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    uncertainty_stats_dict(py, stats, d.is_circular())
}

/// Ensemble uncertainty of a DEM derivative over co-registered DEMs
/// (EXPERIMENTAL): the derivative on each DEM, summarised per cell.
///
/// Args:
///     dems: list of 2D numpy arrays (f64) of the same shape and grid.
///     cell_size: cell size in map units (metres).
///     derivative: as in uncertainty_monte_carlo.
///     threshold: accumulation threshold (cells) for streams and hand.
/// Returns:
///     dict with numpy arrays "mean", "sd", "count", and "min", "max"
///     (not for aspect).
#[pyfunction]
#[pyo3(signature = (dems, cell_size, derivative="slope", threshold=1000.0))]
fn uncertainty_ensemble<'py>(
    py: Python<'py>,
    dems: Vec<PyReadonlyArray2<'py, f64>>,
    cell_size: f64,
    derivative: &str,
    threshold: f64,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    use surtgis_algorithms::dem_uncertainty::dem_ensemble;
    let d = parse_uncertainty_derivative(derivative, threshold)?;
    let rasters = dems
        .iter()
        .map(|a| numpy_to_raster(a, cell_size))
        .collect::<PyResult<Vec<_>>>()?;
    let refs: Vec<&Raster<f64>> = rasters.iter().collect();
    let stats = py
        .detach(|| dem_ensemble(&refs, &d))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    uncertainty_stats_dict(py, stats, d.is_circular())
}

/// Fit the DEM error model from control data (EXPERIMENTAL).
///
/// ``x``, ``y``, ``z`` are control points (GNSS, LiDAR ground) in the
/// DEM's CRS with their true elevation. Returns the bias (median DEM −
/// reference), ``sd = a + b·tan(slope) [+ c·bin_by]`` fitted on the robust
/// dispersion (NMAD) of slope (× bin_by) classes and rescaled so that
/// dh/sd has NMAD 1, the per-cell ``sd_map``, and the correlation of the
/// standardized error as ``[[relative_sd, range], ...]`` (a nugget plus a
/// Gaussian structure) — the inputs of uncertainty_monte_carlo.
///
/// Args:
///     dem: 2D numpy array (f64), projected.
///     x: control point x coordinates (map units).
///     y: control point y coordinates (map units).
///     z: control point reference elevations.
///     cell_size: cell size in map units (used without geotransform).
///     geotransform: (x0, dx, 0, y0, 0, dy), GDAL order (rasterio:
///         transform.to_gdal()); places the array in map coordinates.
///     bin_by: optional second explanatory raster (same shape), e.g.
///         canopy height.
///     slope_bins: slope classes.
///     by_bins: bin_by classes within each slope class.
/// Returns:
///     dict: bias, nmad, n_points, sd_intercept, sd_slope_coef,
///     sd_by_coef, scale, correlation ([[relative_sd, range_m], ...]),
///     sd_map (numpy array), calibration_by ([[x, nmad_std], ...]).
#[pyfunction]
#[pyo3(signature = (dem, x, y, z, cell_size=1.0, geotransform=None, bin_by=None, slope_bins=10, by_bins=5))]
#[allow(clippy::too_many_arguments)]
fn fit_dem_error<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    x: &ArrayLike<'py>,
    y: &ArrayLike<'py>,
    z: &ArrayLike<'py>,
    cell_size: f64,
    geotransform: Option<Vec<f64>>,
    bin_by: Option<PyReadonlyArray2<'py, f64>>,
    slope_bins: usize,
    by_bins: usize,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    use surtgis_algorithms::dem_uncertainty::{ErrorFitParams, fit_error_model};
    use surtgis_algorithms::interpolation::SamplePoint;
    let (xs, ys, zs) = (
        vector_f64(py, x, "x")?,
        vector_f64(py, y, "y")?,
        vector_f64(py, z, "z")?,
    );
    if xs.len() != ys.len() || xs.len() != zs.len() {
        return Err(PyValueError::new_err(
            "x, y and z must have the same length",
        ));
    }
    let gt = geotransform.as_deref();
    let raster = numpy_to_raster_gt(&dem, cell_size, gt)?;
    let by = match &bin_by {
        Some(a) => Some(numpy_to_raster_gt(a, cell_size, gt)?),
        None => None,
    };
    let pts: Vec<SamplePoint> = xs
        .iter()
        .zip(&ys)
        .zip(&zs)
        .map(|((&x, &y), &value)| SamplePoint { x, y, value })
        .collect();
    let params = ErrorFitParams {
        slope_bins,
        by_bins,
        bin_by: by,
        ..Default::default()
    };
    let f = py
        .detach(|| fit_error_model(&raster, &pts, &params))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let d = pyo3::types::PyDict::new(py);
    d.set_item("bias", f.bias)?;
    d.set_item("nmad", f.nmad)?;
    d.set_item("n_points", f.n_points)?;
    d.set_item("sd_intercept", f.sd_intercept)?;
    d.set_item("sd_slope_coef", f.sd_slope_coef)?;
    d.set_item("sd_by_coef", f.sd_by_coef)?;
    d.set_item("scale", f.scale)?;
    d.set_item(
        "correlation",
        f.correlation
            .components
            .iter()
            .map(|c| vec![c.sd, c.range])
            .collect::<Vec<_>>(),
    )?;
    d.set_item(
        "calibration_by",
        f.calibration_by
            .iter()
            .map(|(x, z)| vec![*x, *z])
            .collect::<Vec<_>>(),
    )?;
    d.set_item("sd_map", raster_to_numpy(py, f.sd_map))?;
    Ok(d)
}

/// Build a Raster<u8> from a numpy 2D u8 array and cell_size.
fn numpy_u8_to_raster(arr: &PyReadonlyArray2<'_, u8>, cell_size: f64) -> PyResult<Raster<u8>> {
    let shape = arr.shape();
    let rows = shape[0];
    let cols = shape[1];
    let data: Vec<u8> = arr
        .as_slice()
        .map_err(|_| PyValueError::new_err("array must be contiguous C-order"))?
        .to_vec();
    let mut raster =
        Raster::from_vec(data, rows, cols).map_err(|e| PyValueError::new_err(e.to_string()))?;
    raster.set_transform(GeoTransform::new(0.0, 0.0, cell_size, -cell_size));
    Ok(raster)
}

/// Build a Raster<i32> from a numpy 2D f64 array (rounding to nearest int).
///
/// Watershed-id rasters arrive from Python as f64 (that is how
/// `watershed_compute` returns them), so accept f64 and round.
fn numpy_f64_to_raster_i32(
    arr: &PyReadonlyArray2<'_, f64>,
    cell_size: f64,
) -> PyResult<Raster<i32>> {
    let shape = arr.shape();
    let rows = shape[0];
    let cols = shape[1];
    let data: Vec<i32> = arr
        .as_slice()
        .map_err(|_| PyValueError::new_err("array must be contiguous C-order"))?
        .iter()
        .map(|&v| if v.is_finite() { v.round() as i32 } else { 0 })
        .collect();
    let mut raster =
        Raster::from_vec(data, rows, cols).map_err(|e| PyValueError::new_err(e.to_string()))?;
    raster.set_transform(GeoTransform::new(0.0, 0.0, cell_size, -cell_size));
    Ok(raster)
}

/// Build one `Raster<f64>` per band from a `(bands, rows, cols)` numpy
/// stack — the input shape for every multi-band binding below (SLIC,
/// Felzenszwalb, pansharpening's MS stack, temporal trend/Mann-Kendall).
fn array3_to_rasters(
    stack: &PyReadonlyArray3<'_, f64>,
    cell_size: f64,
) -> PyResult<Vec<Raster<f64>>> {
    let shape = stack.shape();
    let (n_bands, rows, cols) = (shape[0], shape[1], shape[2]);
    let arr = stack.as_array();
    let mut rasters = Vec::with_capacity(n_bands);
    for b in 0..n_bands {
        let data: Vec<f64> = arr.index_axis(Axis(0), b).iter().copied().collect();
        let mut r =
            Raster::from_vec(data, rows, cols).map_err(|e| PyValueError::new_err(e.to_string()))?;
        r.set_transform(GeoTransform::new(0.0, 0.0, cell_size, -cell_size));
        rasters.push(r);
    }
    Ok(rasters)
}

/// Move a core array (ndarray 0.16) into the ndarray `numpy` builds on
/// (0.17). An owned, standard-layout array hands its `Vec` over without
/// copying the elements; anything else is copied in logical order.
pub(crate) fn to_np<T: Clone>(a: surtgis_core::ndarray::Array2<T>) -> Array2<T> {
    let dim = a.dim();
    let v = if a.is_standard_layout() {
        match a.into_raw_vec_and_offset() {
            (v, Some(0) | None) => v,
            (v, Some(off)) => v[off..off + dim.0 * dim.1].to_vec(),
        }
    } else {
        a.iter().cloned().collect()
    };
    Array2::from_shape_vec(dim, v).expect("shape and length agree")
}

/// Stack a `Vec<Raster<f64>>` (one per band) into a `(bands, rows, cols)`
/// numpy array — the mirror image of `array3_to_rasters`, used for
/// multi-band outputs (pansharpening).
fn rasters_to_array3<'py>(py: Python<'py>, rasters: Vec<Raster<f64>>) -> Bound<'py, PyArray3<f64>> {
    let n_bands = rasters.len();
    let (rows, cols) = rasters.first().map(|r| r.shape()).unwrap_or((0, 0));
    let mut out = Array3::<f64>::zeros((n_bands, rows, cols));
    for (b, r) in rasters.into_iter().enumerate() {
        out.index_axis_mut(Axis(0), b)
            .assign(&to_np(r.into_array()));
    }
    out.into_pyarray(py)
}

/// Convert Raster<f64> back to a numpy 2D array.
///
/// Takes ownership (not `&Raster<f64>`): `into_array()` moves the backing
/// `Vec` straight into the `PyArray` with no element-wise copy, unlike the
/// old `raster.data().clone()` which allocated and copied the whole grid
/// on every single call across the ~100 functions that return a raster.
fn raster_to_numpy<'py>(py: Python<'py>, raster: Raster<f64>) -> Bound<'py, PyArray2<f64>> {
    to_np(raster.into_array()).into_pyarray(py)
}

/// Convert Raster<u8> back to a numpy 2D array. See `raster_to_numpy` for
/// why this takes ownership instead of a reference.
fn raster_u8_to_numpy<'py>(py: Python<'py>, raster: Raster<u8>) -> Bound<'py, PyArray2<u8>> {
    to_np(raster.into_array()).into_pyarray(py)
}

/// Convert Raster<i32> back to a numpy 2D f64 array (cast i32 to f64).
///
/// Unlike `raster_to_numpy`/`raster_u8_to_numpy`, the i32->f64 element cast
/// (`mapv`) always allocates a new array regardless of ownership — there's
/// no copy to eliminate here, but it still takes the raster by value for
/// API consistency with the other two converters.
fn raster_i32_to_numpy_f64<'py>(py: Python<'py>, raster: Raster<i32>) -> Bound<'py, PyArray2<f64>> {
    to_np(raster.into_array().mapv(|v| v as f64)).into_pyarray(py)
}

// ===========================================================================
// Terrain
// ===========================================================================

/// Compute slope from a DEM.
///
/// Args:
///     dem: 2D numpy array (f64) of elevation values
///     cell_size: Cell size in map units (meters)
///     units: "degrees" (default) or "percent"
///
/// Returns:
///     2D numpy array of slope values
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0, units="degrees"))]
fn slope<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
    units: &str,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let slope_units = match units {
        "percent" | "pct" => SlopeUnits::Percent,
        _ => SlopeUnits::Degrees,
    };
    let result = py
        .detach(|| {
            compute_slope(&raster, {
                let mut p = SlopeParams::default();
                p.units = slope_units;
                p.z_factor = 1.0;
                p
            })
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute aspect in degrees (0-360, 0=North, clockwise).
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0))]
fn aspect_degrees<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let result = py
        .detach(|| aspect(&raster, AspectOutput::Degrees))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute hillshade from a DEM.
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0, azimuth=315.0, altitude=45.0))]
fn hillshade_compute<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
    azimuth: f64,
    altitude: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let result = py
        .detach(|| {
            hillshade(&raster, {
                let mut p = HillshadeParams::default();
                p.azimuth = azimuth;
                p.altitude = altitude;
                p.z_factor = 1.0;
                p.normalized = false;
                p
            })
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute multidirectional hillshade.
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0))]
fn multidirectional_hillshade<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let result = py
        .detach(|| compute_multi_hillshade(&raster, MultiHillshadeParams::default()))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute curvature. `ctype`: "general", "profile", or "plan".
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0, ctype="general"))]
fn curvature_compute<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
    ctype: &str,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let ct = match ctype {
        "profile" => CurvatureType::Profile,
        "plan" | "tangential" => CurvatureType::Plan,
        _ => CurvatureType::General,
    };
    let result = py
        .detach(|| {
            curvature(&raster, {
                let mut p = CurvatureParams::default();
                p.curvature_type = ct;
                p.method = DerivativeMethod::EvansYoung;
                p.formula = CurvatureFormula::Full;
                p.z_factor = 1.0;
                p
            })
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute TPI (Topographic Position Index).
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0, radius=3))]
fn tpi_compute<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
    radius: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let result = py
        .detach(|| {
            compute_tpi(&raster, {
                let mut p = TpiParams::default();
                p.radius = radius;
                p
            })
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute TRI (Terrain Ruggedness Index).
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0))]
fn tri_compute<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let result = py
        .detach(|| compute_tri(&raster, TriParams::default()))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute geomorphons landform classification (GRASS r.geomorphon parity).
/// Returns u8 landform codes (1-10, GRASS categories; 0 = nodata/border).
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0, flatness=1.0, radius=10, skip=0, flatness_distance=0.0))]
fn geomorphons_compute<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
    flatness: f64,
    radius: usize,
    skip: usize,
    flatness_distance: f64,
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let mut params = GeomorphonParams::default();
    params.radius = radius;
    params.flatness_threshold = flatness;
    params.skip = skip;
    params.flatness_distance = flatness_distance;
    let result = py
        .detach(|| compute_geomorphons(&raster, params))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_u8_to_numpy(py, result))
}

/// Compute northness (cos of aspect).
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0))]
fn northness_compute<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let result = py
        .detach(|| northness(&raster))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute eastness (sin of aspect).
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0))]
fn eastness_compute<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let result = py
        .detach(|| eastness(&raster))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute DEV (Deviation from Mean Elevation).
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0, radius=10))]
fn dev_compute<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
    radius: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let result = py
        .detach(|| compute_dev(&raster, DevParams { radius }))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute shape index.
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0))]
fn shape_index_compute<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let result = py
        .detach(|| compute_shape_index(&raster))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute curvedness.
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0))]
fn curvedness_compute<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let result = py
        .detach(|| compute_curvedness(&raster))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute sky view factor.
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0, directions=16, radius=10))]
fn sky_view_factor_compute<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
    directions: usize,
    radius: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let result = py
        .detach(|| compute_svf(&raster, SvfParams { directions, radius }))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute uncertainty maps (slope RMSE) from DEM error.
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0, dem_rmse=1.0))]
fn uncertainty_slope<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
    dem_rmse: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let result = py
        .detach(|| compute_uncertainty(&raster, UncertaintyParams { dem_rmse }))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result.slope_rmse))
}

/// Compute viewshed from observer location.
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0, observer_row=0, observer_col=0, observer_height=1.8, target_height=0.0, max_radius=0, earth_curvature=false, refraction_coeff=0.14286))]
fn viewshed_compute<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
    observer_row: usize,
    observer_col: usize,
    observer_height: f64,
    target_height: f64,
    max_radius: usize,
    earth_curvature: bool,
    refraction_coeff: f64,
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let result = py
        .detach(|| {
            let mut vp = ViewshedParams::default();
            vp.observer_row = observer_row;
            vp.observer_col = observer_col;
            vp.observer_height = observer_height;
            vp.target_height = target_height;
            vp.max_radius = max_radius;
            vp.earth_curvature = earth_curvature;
            vp.refraction_coeff = refraction_coeff;
            compute_viewshed(&raster, vp)
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_u8_to_numpy(py, result))
}

/// Compute positive openness (above-horizon visibility).
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0, directions=8, radius=10))]
fn openness_positive<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
    directions: usize,
    radius: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let result = py
        .detach(|| positive_openness(&raster, OpennessParams { directions, radius }))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute negative openness (below-horizon enclosure).
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0, directions=8, radius=10))]
fn openness_negative<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
    directions: usize,
    radius: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let result = py
        .detach(|| negative_openness(&raster, OpennessParams { directions, radius }))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute MRVBF (Multi-resolution Valley Bottom Flatness).
/// Returns a tuple (mrvbf, mrrtf).
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0))]
fn mrvbf_compute<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let (mrvbf, mrrtf) = py
        .detach(|| compute_mrvbf(&raster, MrvbfParams::default()))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((raster_to_numpy(py, mrvbf), raster_to_numpy(py, mrrtf)))
}

/// Compute VRM (Vector Ruggedness Measure, Sappington et al. 2007).
///
/// `cell_size` is the grid spacing in the same units as the elevations
/// (e.g. metres); the normals are built from the true slope angle, so the
/// result depends on it. `radius` is the window radius in cells.
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0, radius=1))]
fn vrm_compute<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
    radius: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let result = py
        .detach(|| compute_vrm(&raster, VrmParams { radius }))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute advanced curvature (Florinsky system).
/// ctype options: "mean_h", "gaussian_k", "unsphericity_m", "difference_e",
/// "minimal_kmin", "maximal_kmax", "horizontal_kh", "vertical_kv",
/// "horizontal_excess_khe", "vertical_excess_kve", "accumulation_ka",
/// "ring_kr", "rotor", "laplacian"
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0, ctype="mean_h"))]
fn advanced_curvature<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
    ctype: &str,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let curv_type = match ctype {
        "mean_h" | "mean" => AdvancedCurvatureType::MeanH,
        "gaussian_k" | "gaussian" => AdvancedCurvatureType::GaussianK,
        "unsphericity_m" | "unsphericity" => AdvancedCurvatureType::UnsphericitytM,
        "difference_e" | "difference" => AdvancedCurvatureType::DifferenceE,
        "minimal_kmin" | "kmin" => AdvancedCurvatureType::MinimalKmin,
        "maximal_kmax" | "kmax" => AdvancedCurvatureType::MaximalKmax,
        "horizontal_kh" | "kh" => AdvancedCurvatureType::HorizontalKh,
        "vertical_kv" | "kv" => AdvancedCurvatureType::VerticalKv,
        "horizontal_excess_khe" | "khe" => AdvancedCurvatureType::HorizontalExcessKhe,
        "vertical_excess_kve" | "kve" => AdvancedCurvatureType::VerticalExcessKve,
        "accumulation_ka" | "ka" => AdvancedCurvatureType::AccumulationKa,
        "ring_kr" | "kr" => AdvancedCurvatureType::RingKr,
        "rotor" => AdvancedCurvatureType::Rotor,
        "laplacian" => AdvancedCurvatureType::Laplacian,
        _ => {
            return Err(PyValueError::new_err(format!(
                "Unknown curvature type: {}",
                ctype
            )));
        }
    };
    let result = py
        .detach(|| advanced_curvatures(&raster, curv_type))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

// ===========================================================================
// Hydrology
// ===========================================================================

/// Fill sinks (depressions) in a DEM.
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0))]
fn fill_depressions<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let result = py
        .detach(|| fill_sinks(&raster, FillSinksParams::default()))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Priority-flood depression filling (Barnes 2014).
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0))]
fn priority_flood_fill<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let result = py
        .detach(|| priority_flood(&raster, PriorityFloodParams::default()))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute D8 flow direction. Returns u8 direction codes.
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0))]
fn flow_direction_d8<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let result = py
        .detach(|| flow_direction(&raster))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_u8_to_numpy(py, result))
}

/// Compute D-infinity flow direction (Tarboton 1997).
/// Returns continuous flow angles in radians [0, 2π), -1 for pits.
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0))]
fn flow_direction_dinf<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let result = py
        .detach(|| compute_flow_direction_dinf(&raster))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute flow accumulation from D8 flow direction raster.
#[pyfunction]
#[pyo3(signature = (fdir, cell_size=1.0))]
fn flow_accumulation_d8<'py>(
    py: Python<'py>,
    fdir: PyReadonlyArray2<'py, u8>,
    cell_size: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_u8_to_raster(&fdir, cell_size)?;
    let result = py
        .detach(|| flow_accumulation(&raster))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute TWI from a DEM: priority-flood fill → D8 → flow accumulation →
/// slope in radians → ln(a / tan β). Same pipeline and result as the CLI's
/// `hydrology twi`; the one-cell border, where the slope is undefined, is NaN.
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0))]
fn twi_compute<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let filled = py
        .detach(|| {
            // Same pipeline as the CLI's `hydrology twi`.
            surtgis_algorithms::hydrology::priority_flood(&raster, {
                let mut p = surtgis_algorithms::hydrology::PriorityFloodParams::default();
                p.epsilon = 0.0001;
                p
            })
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let fdir = py
        .detach(|| flow_direction(&filled))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let facc = py
        .detach(|| flow_accumulation(&fdir))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let slp = py
        .detach(|| {
            // `twi` takes radians, on the filled DEM like the CLI's
            // `hydrology twi`; degrees left ~45 % NaN.
            compute_slope(&filled, {
                let mut p = SlopeParams::default();
                p.units = SlopeUnits::Radians;
                p.z_factor = 1.0;
                p
            })
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let result = py
        .detach(|| compute_twi(&facc, &slp))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute HAND from a DEM (fill → flow_dir → flow_acc → HAND).
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0, stream_threshold=1000.0))]
fn hand_compute<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
    stream_threshold: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let filled = py
        .detach(|| fill_sinks(&raster, FillSinksParams::default()))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let fdir = py
        .detach(|| flow_direction(&filled))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let facc = py
        .detach(|| flow_accumulation(&fdir))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let result = py
        .detach(|| {
            compute_hand(&raster, &fdir, &facc, {
                let mut p = HandParams::default();
                p.stream_threshold = stream_threshold;
                p
            })
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Breach depressions (Lindsay 2016) - preferred over filling.
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0))]
fn breach_fill<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let result = py
        .detach(|| breach_depressions(&raster, BreachParams::default()))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute MFD (Multiple Flow Direction) accumulation.
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0, exponent=1.1))]
fn flow_accumulation_mfd_compute<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
    exponent: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let filled = py
        .detach(|| fill_sinks(&raster, FillSinksParams::default()))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let result = py
        .detach(|| flow_accumulation_mfd(&filled, MfdParams { exponent }))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Extract stream network from flow accumulation.
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0, threshold=1000.0))]
fn stream_network_compute<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
    threshold: f64,
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let filled = py
        .detach(|| fill_sinks(&raster, FillSinksParams::default()))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let fdir = py
        .detach(|| flow_direction(&filled))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let facc = py
        .detach(|| flow_accumulation(&fdir))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let result = py
        .detach(|| compute_stream_network(&facc, StreamNetworkParams { threshold }))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_u8_to_numpy(py, result))
}

// ===========================================================================
// Imagery
// ===========================================================================

/// Compute NDVI from NIR and Red bands.
#[pyfunction]
fn ndvi_compute<'py>(
    py: Python<'py>,
    nir: PyReadonlyArray2<'py, f64>,
    red: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let nir_r = numpy_to_raster(&nir, 1.0)?;
    let red_r = numpy_to_raster(&red, 1.0)?;
    let result = py
        .detach(|| compute_ndvi(&nir_r, &red_r))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute NDWI from Green and NIR bands.
#[pyfunction]
fn ndwi_compute<'py>(
    py: Python<'py>,
    green: PyReadonlyArray2<'py, f64>,
    nir: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let green_r = numpy_to_raster(&green, 1.0)?;
    let nir_r = numpy_to_raster(&nir, 1.0)?;
    let result = py
        .detach(|| compute_ndwi(&green_r, &nir_r))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute SAVI from NIR and Red bands.
///
/// Bands must be surface reflectance on a 0-1 scale (not integer DN such as
/// Sentinel-2 L2A x 10000): the index's additive constant assumes it.
#[pyfunction]
#[pyo3(signature = (nir, red, l_factor=0.5))]
fn savi_compute<'py>(
    py: Python<'py>,
    nir: PyReadonlyArray2<'py, f64>,
    red: PyReadonlyArray2<'py, f64>,
    l_factor: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let nir_r = numpy_to_raster(&nir, 1.0)?;
    let red_r = numpy_to_raster(&red, 1.0)?;
    let result = py
        .detach(|| compute_savi(&nir_r, &red_r, SaviParams { l_factor }))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute normalized difference: (A - B) / (A + B).
#[pyfunction]
fn normalized_diff<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'py, f64>,
    b: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let a_r = numpy_to_raster(&a, 1.0)?;
    let b_r = numpy_to_raster(&b, 1.0)?;
    let result = py
        .detach(|| normalized_difference(&a_r, &b_r))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute MNDWI (Modified NDWI) from Green and SWIR bands.
#[pyfunction]
fn mndwi_compute<'py>(
    py: Python<'py>,
    green: PyReadonlyArray2<'py, f64>,
    swir: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let green_r = numpy_to_raster(&green, 1.0)?;
    let swir_r = numpy_to_raster(&swir, 1.0)?;
    let result = py
        .detach(|| compute_mndwi(&green_r, &swir_r))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute NBR (Normalized Burn Ratio) from NIR and SWIR bands.
#[pyfunction]
fn nbr_compute<'py>(
    py: Python<'py>,
    nir: PyReadonlyArray2<'py, f64>,
    swir: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let nir_r = numpy_to_raster(&nir, 1.0)?;
    let swir_r = numpy_to_raster(&swir, 1.0)?;
    let result = py
        .detach(|| compute_nbr(&nir_r, &swir_r))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute EVI (Enhanced Vegetation Index) from NIR, Red, and Blue bands.
///
/// Bands must be surface reflectance on a 0-1 scale (not integer DN such as
/// Sentinel-2 L2A x 10000): the index's additive constant assumes it.
#[pyfunction]
#[pyo3(signature = (nir, red, blue, g=2.5, c1=6.0, c2=7.5, l=1.0))]
fn evi_compute<'py>(
    py: Python<'py>,
    nir: PyReadonlyArray2<'py, f64>,
    red: PyReadonlyArray2<'py, f64>,
    blue: PyReadonlyArray2<'py, f64>,
    g: f64,
    c1: f64,
    c2: f64,
    l: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let nir_r = numpy_to_raster(&nir, 1.0)?;
    let red_r = numpy_to_raster(&red, 1.0)?;
    let blue_r = numpy_to_raster(&blue, 1.0)?;
    let result = py
        .detach(|| compute_evi(&nir_r, &red_r, &blue_r, EviParams { g, c1, c2, l }))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute BSI (Bare Soil Index) from SWIR, NIR, Red, and Blue bands.
#[pyfunction]
fn bsi_compute<'py>(
    py: Python<'py>,
    swir: PyReadonlyArray2<'py, f64>,
    nir: PyReadonlyArray2<'py, f64>,
    red: PyReadonlyArray2<'py, f64>,
    blue: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let swir_r = numpy_to_raster(&swir, 1.0)?;
    let nir_r = numpy_to_raster(&nir, 1.0)?;
    let red_r = numpy_to_raster(&red, 1.0)?;
    let blue_r = numpy_to_raster(&blue, 1.0)?;
    let result = py
        .detach(|| compute_bsi(&swir_r, &red_r, &nir_r, &blue_r))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute NDRE (Normalized Difference Red Edge) from NIR and RedEdge bands.
#[pyfunction]
fn ndre_compute<'py>(
    py: Python<'py>,
    nir: PyReadonlyArray2<'py, f64>,
    red_edge: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let nir_r = numpy_to_raster(&nir, 1.0)?;
    let re_r = numpy_to_raster(&red_edge, 1.0)?;
    let result = py
        .detach(|| compute_ndre(&nir_r, &re_r))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute GNDVI (Green NDVI) from NIR and Green bands.
#[pyfunction]
fn gndvi_compute<'py>(
    py: Python<'py>,
    nir: PyReadonlyArray2<'py, f64>,
    green: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let nir_r = numpy_to_raster(&nir, 1.0)?;
    let green_r = numpy_to_raster(&green, 1.0)?;
    let result = py
        .detach(|| compute_gndvi(&nir_r, &green_r))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute NGRDI (Normalized Green-Red Difference) from Green and Red bands.
#[pyfunction]
fn ngrdi_compute<'py>(
    py: Python<'py>,
    green: PyReadonlyArray2<'py, f64>,
    red: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let green_r = numpy_to_raster(&green, 1.0)?;
    let red_r = numpy_to_raster(&red, 1.0)?;
    let result = py
        .detach(|| compute_ngrdi(&green_r, &red_r))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute RECI (Red Edge Chlorophyll Index) from NIR and RedEdge bands.
#[pyfunction]
fn reci_compute<'py>(
    py: Python<'py>,
    nir: PyReadonlyArray2<'py, f64>,
    red_edge: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let nir_r = numpy_to_raster(&nir, 1.0)?;
    let re_r = numpy_to_raster(&red_edge, 1.0)?;
    let result = py
        .detach(|| compute_reci(&nir_r, &re_r))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute NDSI (Normalized Difference Snow Index) from Green and SWIR bands.
#[pyfunction]
fn ndsi_compute<'py>(
    py: Python<'py>,
    green: PyReadonlyArray2<'py, f64>,
    swir: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let green_r = numpy_to_raster(&green, 1.0)?;
    let swir_r = numpy_to_raster(&swir, 1.0)?;
    let result = py
        .detach(|| compute_ndsi(&green_r, &swir_r))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute NDBI (Normalized Difference Built-up Index) from SWIR and NIR bands.
#[pyfunction]
fn ndbi_compute<'py>(
    py: Python<'py>,
    swir: PyReadonlyArray2<'py, f64>,
    nir: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let swir_r = numpy_to_raster(&swir, 1.0)?;
    let nir_r = numpy_to_raster(&nir, 1.0)?;
    let result = py
        .detach(|| compute_ndbi(&swir_r, &nir_r))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute NDMI (Normalized Difference Moisture Index) from NIR and SWIR bands.
#[pyfunction]
fn ndmi_compute<'py>(
    py: Python<'py>,
    nir: PyReadonlyArray2<'py, f64>,
    swir: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let nir_r = numpy_to_raster(&nir, 1.0)?;
    let swir_r = numpy_to_raster(&swir, 1.0)?;
    let result = py
        .detach(|| compute_ndmi(&nir_r, &swir_r))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute MSAVI (Modified Soil-Adjusted Vegetation Index) from NIR and Red bands.
///
/// Bands must be surface reflectance on a 0-1 scale (not integer DN such as
/// Sentinel-2 L2A x 10000): the index's additive constant assumes it.
#[pyfunction]
fn msavi_compute<'py>(
    py: Python<'py>,
    nir: PyReadonlyArray2<'py, f64>,
    red: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let nir_r = numpy_to_raster(&nir, 1.0)?;
    let red_r = numpy_to_raster(&red, 1.0)?;
    let result = py
        .detach(|| compute_msavi(&nir_r, &red_r))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute EVI2 (Two-band Enhanced Vegetation Index) from NIR and Red bands.
///
/// Bands must be surface reflectance on a 0-1 scale (not integer DN such as
/// Sentinel-2 L2A x 10000): the index's additive constant assumes it.
#[pyfunction]
fn evi2_compute<'py>(
    py: Python<'py>,
    nir: PyReadonlyArray2<'py, f64>,
    red: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let nir_r = numpy_to_raster(&nir, 1.0)?;
    let red_r = numpy_to_raster(&red, 1.0)?;
    let result = py
        .detach(|| compute_evi2(&nir_r, &red_r))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

// ===========================================================================
// Morphology
// ===========================================================================

/// Morphological erosion with square kernel.
#[pyfunction]
#[pyo3(signature = (data, radius=1))]
fn morph_erode<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    radius: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&data, 1.0)?;
    let elem = StructuringElement::Square(radius);
    let result = py
        .detach(|| compute_erode(&raster, &elem))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Morphological dilation with square kernel.
#[pyfunction]
#[pyo3(signature = (data, radius=1))]
fn morph_dilate<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    radius: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&data, 1.0)?;
    let elem = StructuringElement::Square(radius);
    let result = py
        .detach(|| compute_dilate(&raster, &elem))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Morphological opening (erosion followed by dilation).
#[pyfunction]
#[pyo3(signature = (data, radius=1))]
fn morph_opening<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    radius: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&data, 1.0)?;
    let elem = StructuringElement::Square(radius);
    let result = py
        .detach(|| compute_opening(&raster, &elem))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Morphological closing (dilation followed by erosion).
#[pyfunction]
#[pyo3(signature = (data, radius=1))]
fn morph_closing<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    radius: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&data, 1.0)?;
    let elem = StructuringElement::Square(radius);
    let result = py
        .detach(|| compute_closing(&raster, &elem))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Morphological gradient (dilation minus erosion).
#[pyfunction]
#[pyo3(signature = (data, radius=1))]
fn morph_gradient<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    radius: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&data, 1.0)?;
    let elem = StructuringElement::Square(radius);
    let result = py
        .detach(|| compute_gradient(&raster, &elem))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Top-hat transform (original minus opening). Extracts bright features.
#[pyfunction]
#[pyo3(signature = (data, radius=1))]
fn morph_top_hat<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    radius: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&data, 1.0)?;
    let elem = StructuringElement::Square(radius);
    let result = py
        .detach(|| compute_top_hat(&raster, &elem))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Black-hat transform (closing minus original). Extracts dark features.
#[pyfunction]
#[pyo3(signature = (data, radius=1))]
fn morph_black_hat<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    radius: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&data, 1.0)?;
    let elem = StructuringElement::Square(radius);
    let result = py
        .detach(|| compute_black_hat(&raster, &elem))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

// ===========================================================================
// Statistics
// ===========================================================================

/// Focal mean statistic.
#[pyfunction]
#[pyo3(signature = (data, radius=1, circular=false))]
fn focal_mean<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    radius: usize,
    circular: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&data, 1.0)?;
    let result = py
        .detach(|| {
            focal_statistics(&raster, {
                let mut p = FocalParams::default();
                p.statistic = FocalStatistic::Mean;
                p.radius = radius;
                p.circular = circular;
                p
            })
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Focal standard deviation.
#[pyfunction]
#[pyo3(signature = (data, radius=1, circular=false))]
fn focal_std<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    radius: usize,
    circular: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&data, 1.0)?;
    let result = py
        .detach(|| {
            focal_statistics(&raster, {
                let mut p = FocalParams::default();
                p.statistic = FocalStatistic::StdDev;
                p.radius = radius;
                p.circular = circular;
                p
            })
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Focal range (max - min).
#[pyfunction]
#[pyo3(signature = (data, radius=1, circular=false))]
fn focal_range<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    radius: usize,
    circular: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&data, 1.0)?;
    let result = py
        .detach(|| {
            focal_statistics(&raster, {
                let mut p = FocalParams::default();
                p.statistic = FocalStatistic::Range;
                p.radius = radius;
                p.circular = circular;
                p
            })
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Focal minimum statistic.
#[pyfunction]
#[pyo3(signature = (data, radius=1, circular=false))]
fn focal_min<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    radius: usize,
    circular: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&data, 1.0)?;
    let result = py
        .detach(|| {
            focal_statistics(&raster, {
                let mut p = FocalParams::default();
                p.statistic = FocalStatistic::Min;
                p.radius = radius;
                p.circular = circular;
                p
            })
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Focal maximum statistic.
#[pyfunction]
#[pyo3(signature = (data, radius=1, circular=false))]
fn focal_max<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    radius: usize,
    circular: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&data, 1.0)?;
    let result = py
        .detach(|| {
            focal_statistics(&raster, {
                let mut p = FocalParams::default();
                p.statistic = FocalStatistic::Max;
                p.radius = radius;
                p.circular = circular;
                p
            })
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Focal sum statistic.
#[pyfunction]
#[pyo3(signature = (data, radius=1, circular=false))]
fn focal_sum<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    radius: usize,
    circular: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&data, 1.0)?;
    let result = py
        .detach(|| {
            focal_statistics(&raster, {
                let mut p = FocalParams::default();
                p.statistic = FocalStatistic::Sum;
                p.radius = radius;
                p.circular = circular;
                p
            })
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Focal median statistic.
#[pyfunction]
#[pyo3(signature = (data, radius=1, circular=false))]
fn focal_median<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    radius: usize,
    circular: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&data, 1.0)?;
    let result = py
        .detach(|| {
            focal_statistics(&raster, {
                let mut p = FocalParams::default();
                p.statistic = FocalStatistic::Median;
                p.radius = radius;
                p.circular = circular;
                p
            })
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

// ===========================================================================
// New Terrain Functions
// ===========================================================================

/// Compute solar radiation (daily total Wh/m²) from a DEM.
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0, latitude=45.0, day=172))]
fn solar_radiation_compute<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
    latitude: f64,
    day: u32,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    // Compute slope and aspect in degrees, then convert to radians
    let slope_deg = py
        .detach(|| {
            compute_slope(&raster, {
                let mut p = SlopeParams::default();
                p.units = SlopeUnits::Degrees;
                p.z_factor = 1.0;
                p
            })
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let aspect_deg = py
        .detach(|| aspect(&raster, AspectOutput::Degrees))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let mut slope_rad = slope_deg;
    for v in slope_rad.data_mut().iter_mut() {
        if v.is_finite() {
            *v = v.to_radians();
        }
    }
    let mut aspect_rad = aspect_deg;
    for v in aspect_rad.data_mut().iter_mut() {
        if v.is_finite() {
            *v = v.to_radians();
        }
    }
    let mut params = SolarParams::default();
    params.day = day;
    params.latitude = latitude;
    let result = py
        .detach(|| compute_solar_radiation(&slope_rad, &aspect_rad, params))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result.total))
}

/// Compute surface area ratio (Jenness 2004).
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0))]
fn surface_area_ratio_compute<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let result = py
        .detach(|| compute_surface_area_ratio(&raster, SarParams::default()))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute valley depth.
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0))]
fn valley_depth_compute<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let result = py
        .detach(|| compute_valley_depth(&raster))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute convergence index.
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0, radius=1))]
fn convergence_index_compute<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
    radius: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let result = py
        .detach(|| compute_convergence_index(&raster, ConvergenceParams { radius }))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute landform classification (Weiss 2001, 11 classes).
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0))]
fn landform_classification_compute<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let result = py
        .detach(|| compute_landform_classification(&raster, LandformParams::default()))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute wind exposure (Topex index).
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0, directions=8, max_distance=30))]
fn wind_exposure_compute<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
    directions: usize,
    max_distance: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let result = py
        .detach(|| {
            compute_wind_exposure(
                &raster,
                WindExposureParams {
                    directions,
                    radius: max_distance,
                    ..WindExposureParams::default()
                },
            )
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Generate contour lines as a raster.
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0, interval=10.0))]
fn contour_lines_compute<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
    interval: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let result = py
        .detach(|| {
            compute_contour_lines(
                &raster,
                ContourParams {
                    interval,
                    base: 0.0,
                },
            )
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute accumulated cost distance from one source cell.
///
/// Each step costs the mean cost of the two cells times the step length
/// in map units: ``cell_size`` for cardinal steps, ``cell_size * sqrt(2)``
/// on diagonals. With a uniform cost of 1 the result is the distance in
/// the units of ``cell_size`` (300 at ten 30 m cells).
#[pyfunction]
#[pyo3(signature = (cost_surface, cell_size=1.0, source_row=0, source_col=0))]
fn cost_distance_compute<'py>(
    py: Python<'py>,
    cost_surface: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
    source_row: usize,
    source_col: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&cost_surface, cell_size)?;
    let result = py
        .detach(|| {
            compute_cost_distance_map_units(
                &raster,
                CostDistanceParams {
                    sources: vec![(source_row, source_col)],
                },
            )
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Feature-preserving DEM smoothing.
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0, iterations=3, threshold=15.0))]
fn feature_preserving_smoothing_compute<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
    iterations: usize,
    threshold: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let result = py
        .detach(|| {
            compute_fps(
                &raster,
                SmoothingParams {
                    radius: 2,
                    iterations,
                    threshold,
                },
            )
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Gaussian smoothing of a DEM.
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0, sigma=1.0))]
fn gaussian_smoothing_compute<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
    sigma: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let radius = (sigma * 3.0).ceil() as usize;
    let radius = if radius == 0 { 1 } else { radius };
    let result = py
        .detach(|| compute_gaussian_smoothing(&raster, GaussianSmoothingParams { radius, sigma }))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Sign-preserving log transform: f(x) = sign(x) * ln(1 + |x|).
#[pyfunction]
fn log_transform_compute<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&data, 1.0)?;
    let result = py
        .detach(|| compute_log_transform(&raster))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Classify terrain into accumulation/dispersion zones.
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0))]
fn accumulation_zones_compute<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let result = py
        .detach(|| compute_accumulation_zones(&raster))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute XDraw viewshed (faster than Bresenham for large DEMs).
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0, observer_row=0, observer_col=0, observer_height=1.8, target_height=0.0, max_radius=0, earth_curvature=false, refraction_coeff=0.14286))]
fn viewshed_xdraw_compute<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
    observer_row: usize,
    observer_col: usize,
    observer_height: f64,
    target_height: f64,
    max_radius: usize,
    earth_curvature: bool,
    refraction_coeff: f64,
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let result = py
        .detach(|| {
            let mut vp = ViewshedParams::default();
            vp.observer_row = observer_row;
            vp.observer_col = observer_col;
            vp.observer_height = observer_height;
            vp.target_height = target_height;
            vp.max_radius = max_radius;
            vp.earth_curvature = earth_curvature;
            vp.refraction_coeff = refraction_coeff;
            compute_viewshed_xdraw(&raster, vp)
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_u8_to_numpy(py, result))
}

/// Compute horizon angle map for a single azimuth direction.
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0, direction_degrees=0.0, max_distance=100))]
fn horizon_angle_map_compute<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
    direction_degrees: f64,
    max_distance: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let azimuth_rad = direction_degrees.to_radians();
    let result = py
        .detach(|| compute_horizon_angle_map(&raster, azimuth_rad, max_distance))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

// ===========================================================================
// New Hydrology Functions
// ===========================================================================

/// Delineate watershed from D8 flow direction with pour point.
#[pyfunction]
#[pyo3(signature = (fdir, cell_size=1.0, pour_row=0, pour_col=0))]
fn watershed_compute<'py>(
    py: Python<'py>,
    fdir: PyReadonlyArray2<'py, u8>,
    cell_size: f64,
    pour_row: usize,
    pour_col: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_u8_to_raster(&fdir, cell_size)?;
    let params = if pour_row == 0 && pour_col == 0 {
        {
            let mut p = WatershedParams::default();
            p.pour_points = vec![];
            p
        }
    } else {
        {
            let mut p = WatershedParams::default();
            p.pour_points = vec![(pour_row, pour_col)];
            p
        }
    };
    let result = py
        .detach(|| compute_watershed(&raster, params))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_i32_to_numpy_f64(py, result))
}

/// TFGA (Facet-to-Facet) flow accumulation.
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0))]
fn flow_accumulation_tfga_compute<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let filled = py
        .detach(|| fill_sinks(&raster, FillSinksParams::default()))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let result = py
        .detach(|| compute_tfga(&filled, TfgaParams::default()))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Adaptive MFD flow accumulation (MFD-md, Qin et al. 2007). `convergence` is the slope of the exponent f(e) = 1.1 + convergence × e, capped at 10.
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0, convergence=8.9))]
fn flow_accumulation_adaptive_mfd<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
    convergence: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let filled = py
        .detach(|| fill_sinks(&raster, FillSinksParams::default()))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let result = py
        .detach(|| {
            compute_adaptive_mfd(
                &filled,
                AdaptiveMfdParams {
                    scale_factor: convergence,
                    ..AdaptiveMfdParams::default()
                },
            )
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Priority-flood with flat resolution.
#[pyfunction]
#[pyo3(signature = (dem, cell_size=1.0))]
fn priority_flood_flat_compute<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let result = py
        .detach(|| compute_priority_flood_flat(&raster))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute Strahler stream order from flow direction and stream mask.
#[pyfunction]
#[pyo3(signature = (fdir, stream_mask, cell_size=1.0))]
fn strahler_order_compute<'py>(
    py: Python<'py>,
    fdir: PyReadonlyArray2<'py, u8>,
    stream_mask: PyReadonlyArray2<'py, u8>,
    cell_size: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let fdir_r = numpy_u8_to_raster(&fdir, cell_size)?;
    let mask_r = numpy_u8_to_raster(&stream_mask, cell_size)?;
    let result = py
        .detach(|| compute_strahler_order(&fdir_r, &mask_r))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute flow path length from D8 flow direction.
#[pyfunction]
#[pyo3(signature = (fdir, cell_size=1.0))]
fn flow_path_length_compute<'py>(
    py: Python<'py>,
    fdir: PyReadonlyArray2<'py, u8>,
    cell_size: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let fdir_r = numpy_u8_to_raster(&fdir, cell_size)?;
    let result = py
        .detach(|| compute_flow_path_length(&fdir_r))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

// ===========================================================================
// Classification
// ===========================================================================

/// K-means unsupervised classification on a single raster.
#[pyfunction]
#[pyo3(signature = (data, k=5, max_iterations=100))]
fn kmeans_compute<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    k: usize,
    max_iterations: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&data, 1.0)?;
    let result = py
        .detach(|| {
            compute_kmeans(
                &raster,
                KmeansParams {
                    k,
                    max_iterations,
                    ..KmeansParams::default()
                },
            )
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// ISODATA unsupervised classification on a single raster.
#[pyfunction]
#[pyo3(signature = (data, initial_k=5, max_iterations=50))]
fn isodata_compute<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    initial_k: usize,
    max_iterations: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&data, 1.0)?;
    let result = py
        .detach(|| {
            compute_isodata(
                &raster,
                IsodataParams {
                    initial_k,
                    max_iterations,
                    ..IsodataParams::default()
                },
            )
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

// ===========================================================================
// Interpolation
// ===========================================================================

/// IDW interpolation from scattered points to a raster grid.
/// Points given as (N,2) array of (x,y) coords, values as an (N,) or (N, 1)
/// array (any numeric dtype).
#[pyfunction]
#[pyo3(signature = (points_xy, values, grid_rows=100, grid_cols=100, cellsize=1.0, power=2.0))]
fn idw_interpolation<'py>(
    py: Python<'py>,
    points_xy: PyReadonlyArray2<'py, f64>,
    values: &ArrayLike<'py>,
    grid_rows: usize,
    grid_cols: usize,
    cellsize: f64,
    power: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let xy_shape = points_xy.shape();
    let n = xy_shape[0];
    if xy_shape[1] != 2 {
        return Err(PyValueError::new_err("points_xy must have shape (N, 2)"));
    }
    let val_vec = vector_f64(py, values, "values")?;
    if val_vec.len() != n {
        return Err(PyValueError::new_err(format!(
            "values has {} entries but points_xy has {n} points",
            val_vec.len()
        )));
    }
    let xy_slice = points_xy
        .as_slice()
        .map_err(|_| PyValueError::new_err("points_xy must be contiguous"))?;
    let val_slice = val_vec.as_slice();
    let mut sample_points = Vec::with_capacity(n);
    for i in 0..n {
        sample_points.push(SamplePoint::new(
            xy_slice[i * 2],
            xy_slice[i * 2 + 1],
            val_slice[i],
        ));
    }
    let transform = GeoTransform::new(0.0, grid_rows as f64 * cellsize, cellsize, -cellsize);
    let params = {
        let mut p = IdwParams::default();
        p.power = power;
        p.rows = grid_rows;
        p.cols = grid_cols;
        p.transform = transform;
        p
    };
    let result = py
        .detach(|| compute_idw(&sample_points, params))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Nearest-neighbor interpolation from scattered points to a raster grid.
#[pyfunction]
#[pyo3(signature = (points_xy, values, grid_rows=100, grid_cols=100, cellsize=1.0))]
fn nearest_neighbor_interpolation<'py>(
    py: Python<'py>,
    points_xy: PyReadonlyArray2<'py, f64>,
    values: &ArrayLike<'py>,
    grid_rows: usize,
    grid_cols: usize,
    cellsize: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let xy_shape = points_xy.shape();
    let n = xy_shape[0];
    if xy_shape[1] != 2 {
        return Err(PyValueError::new_err("points_xy must have shape (N, 2)"));
    }
    let val_vec = vector_f64(py, values, "values")?;
    if val_vec.len() != n {
        return Err(PyValueError::new_err(format!(
            "values has {} entries but points_xy has {n} points",
            val_vec.len()
        )));
    }
    let xy_slice = points_xy
        .as_slice()
        .map_err(|_| PyValueError::new_err("points_xy must be contiguous"))?;
    let val_slice = val_vec.as_slice();
    let mut sample_points = Vec::with_capacity(n);
    for i in 0..n {
        sample_points.push(SamplePoint::new(
            xy_slice[i * 2],
            xy_slice[i * 2 + 1],
            val_slice[i],
        ));
    }
    let transform = GeoTransform::new(0.0, grid_rows as f64 * cellsize, cellsize, -cellsize);
    let params = {
        let mut p = NearestNeighborParams::default();
        p.rows = grid_rows;
        p.cols = grid_cols;
        p.transform = transform;
        p
    };
    let result = py
        .detach(|| compute_nearest_neighbor(&sample_points, params))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Natural neighbor (Sibson) interpolation from scattered points to a raster grid.
#[pyfunction]
#[pyo3(signature = (points_xy, values, grid_rows=100, grid_cols=100, cellsize=1.0))]
fn natural_neighbor_interpolation<'py>(
    py: Python<'py>,
    points_xy: PyReadonlyArray2<'py, f64>,
    values: &ArrayLike<'py>,
    grid_rows: usize,
    grid_cols: usize,
    cellsize: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let xy_shape = points_xy.shape();
    let n = xy_shape[0];
    if xy_shape[1] != 2 {
        return Err(PyValueError::new_err("points_xy must have shape (N, 2)"));
    }
    let val_vec = vector_f64(py, values, "values")?;
    if val_vec.len() != n {
        return Err(PyValueError::new_err(format!(
            "values has {} entries but points_xy has {n} points",
            val_vec.len()
        )));
    }
    let xy_slice = points_xy
        .as_slice()
        .map_err(|_| PyValueError::new_err("points_xy must be contiguous"))?;
    let val_slice = val_vec.as_slice();
    let mut sample_points = Vec::with_capacity(n);
    for i in 0..n {
        sample_points.push(SamplePoint::new(
            xy_slice[i * 2],
            xy_slice[i * 2 + 1],
            val_slice[i],
        ));
    }
    let transform = GeoTransform::new(0.0, grid_rows as f64 * cellsize, cellsize, -cellsize);
    let params = NaturalNeighborParams {
        rows: grid_rows,
        cols: grid_cols,
        transform,
        ..NaturalNeighborParams::default()
    };
    let result = py
        .detach(|| compute_natural_neighbor(&sample_points, params))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

// ===========================================================================
// Landscape Ecology
// ===========================================================================

/// Label connected patches in a classification raster.
/// Returns (patch_labels as f64 array, number_of_patches).
#[pyfunction]
#[pyo3(signature = (classification, connectivity8=true))]
fn label_patches_compute<'py>(
    py: Python<'py>,
    classification: PyReadonlyArray2<'py, f64>,
    connectivity8: bool,
) -> PyResult<(Bound<'py, PyArray2<f64>>, usize)> {
    let raster = numpy_to_raster(&classification, 1.0)?;
    let conn = if connectivity8 {
        Connectivity::Eight
    } else {
        Connectivity::Four
    };
    let (labels, n_patches) = py
        .detach(|| compute_label_patches(&raster, conn))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((raster_i32_to_numpy_f64(py, labels), n_patches))
}

/// Compute Shannon Diversity Index in a moving window.
#[pyfunction]
#[pyo3(signature = (classification, radius=3))]
fn shannon_diversity_compute<'py>(
    py: Python<'py>,
    classification: PyReadonlyArray2<'py, f64>,
    radius: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&classification, 1.0)?;
    let result = py
        .detach(|| {
            compute_shannon_diversity(
                &raster,
                DiversityParams {
                    radius,
                    circular: false,
                },
            )
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute Simpson Diversity Index in a moving window.
#[pyfunction]
#[pyo3(signature = (classification, radius=3))]
fn simpson_diversity_compute<'py>(
    py: Python<'py>,
    classification: PyReadonlyArray2<'py, f64>,
    radius: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&classification, 1.0)?;
    let result = py
        .detach(|| {
            compute_simpson_diversity(
                &raster,
                DiversityParams {
                    radius,
                    circular: false,
                },
            )
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute patch density in a moving window.
#[pyfunction]
#[pyo3(signature = (classification, radius=3))]
fn patch_density_compute<'py>(
    py: Python<'py>,
    classification: PyReadonlyArray2<'py, f64>,
    radius: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&classification, 1.0)?;
    let result = py
        .detach(|| {
            compute_patch_density(
                &raster,
                DiversityParams {
                    radius,
                    circular: false,
                },
            )
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute landscape-level metrics (SHDI, SIDI, etc.).
/// Returns a tuple (shdi, sidi, num_patches, num_classes, total_area_m2, total_cells).
#[pyfunction]
fn landscape_metrics_compute<'py>(
    py: Python<'py>,
    classification: PyReadonlyArray2<'py, f64>,
) -> PyResult<(f64, f64, usize, usize, f64, usize)> {
    let raster = numpy_to_raster(&classification, 1.0)?;
    let metrics = py
        .detach(|| compute_landscape_metrics(&raster))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((
        metrics.shdi,
        metrics.sidi,
        metrics.num_patches,
        metrics.num_classes,
        metrics.total_area_m2,
        metrics.total_cells,
    ))
}

// ===========================================================================
// Texture
// ===========================================================================

/// Sobel edge detection (gradient magnitude).
#[pyfunction]
fn sobel_edge_compute<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&data, 1.0)?;
    let result = py
        .detach(|| compute_sobel_edge(&raster))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Laplacian edge detection (second derivative).
#[pyfunction]
fn laplacian_compute<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&data, 1.0)?;
    let result = py
        .detach(|| compute_laplacian(&raster))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

/// Compute GLCM (Haralick) texture feature.
/// texture: "contrast", "energy", "homogeneity", "correlation", "entropy", "dissimilarity"
#[pyfunction]
#[pyo3(signature = (data, radius=3, distance=1, texture="contrast"))]
fn haralick_glcm_compute<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    radius: usize,
    distance: usize,
    texture: &str,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&data, 1.0)?;
    let tex = match texture {
        "energy" | "asm" => GlcmTexture::Energy,
        "contrast" => GlcmTexture::Contrast,
        "homogeneity" | "idm" => GlcmTexture::Homogeneity,
        "correlation" => GlcmTexture::Correlation,
        "entropy" => GlcmTexture::Entropy,
        "dissimilarity" => GlcmTexture::Dissimilarity,
        _ => {
            return Err(PyValueError::new_err(format!(
                "Unknown texture type: {}",
                texture
            )));
        }
    };
    let result = py
        .detach(|| {
            compute_haralick_glcm(
                &raster,
                GlcmParams {
                    radius,
                    distance,
                    texture: tex,
                    ..GlcmParams::default()
                },
            )
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

// ===========================================================================
// ML / Geospatial extraction & prediction
// ===========================================================================

/// Extract pixel values from multiple rasters at point locations.
///
/// Args:
///     rasters: list of 2D numpy arrays (all same shape)
///     points_col: 1D array-like of column indices (pixel space, any
///         numeric dtype; fractional values are floored to the cell)
///     points_row: 1D array-like of row indices, same length
///
/// Returns:
///     2D numpy array of shape (N_valid_points, N_rasters) with extracted values.
///     Points outside bounds or with NaN in any raster are excluded.
///
/// Example:
///     import surtgis, rasterio, numpy as np
///     with rasterio.open("slope.tif") as src:
///         slope = src.read(1).astype(np.float64)
///         rows, cols = rasterio.transform.rowcol(src.transform, xs, ys)
///     aspect = rasterio.open("aspect.tif").read(1).astype(np.float64)
///     X = surtgis.extract_at_points([slope, aspect], cols, rows)
///
/// ``rasterio.transform.rowcol`` returns ``(rows, cols)``, in that order.
///
/// GIL note: this function intentionally does NOT release the GIL — the
/// gather loop reads the numpy buffers in place (no copy), so the borrows
/// must stay under the GIL. Cost is O(n_points * n_rasters) reads.
#[pyfunction]
fn extract_at_points<'py>(
    py: Python<'py>,
    rasters: Vec<PyReadonlyArray2<'py, f64>>,
    points_col: &ArrayLike<'py>,
    points_row: &ArrayLike<'py>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    if rasters.is_empty() {
        return Err(PyValueError::new_err("rasters list must not be empty"));
    }

    let ref_shape = rasters[0].shape().to_vec();
    for (i, r) in rasters.iter().enumerate().skip(1) {
        if r.shape() != ref_shape.as_slice() {
            return Err(PyValueError::new_err(format!(
                "Raster {} shape {:?} does not match raster 0 shape {:?}",
                i,
                r.shape(),
                ref_shape
            )));
        }
    }

    let cols_vec = vector_f64(py, points_col, "points_col")?;
    let rows_vec = vector_f64(py, points_row, "points_row")?;
    let (cols_slice, rows_slice) = (cols_vec.as_slice(), rows_vec.as_slice());

    let n_points = cols_slice.len();
    if rows_slice.len() != n_points {
        return Err(PyValueError::new_err(
            "points_col and points_row must have same length",
        ));
    }

    let n_rasters = rasters.len();
    let rows_max = ref_shape[0];
    let cols_max = ref_shape[1];

    // Pre-borrow all raster slices
    let raster_slices: Vec<&[f64]> = rasters
        .iter()
        .map(|r| {
            r.as_slice()
                .map_err(|_| PyValueError::new_err("rasters must be C-contiguous arrays"))
        })
        .collect::<PyResult<_>>()?;

    let mut result_data: Vec<f64> = Vec::new();
    let mut valid_count = 0usize;

    for i in 0..n_points {
        // floor, not truncation: -0.5 is outside, not cell 0.
        if !(cols_slice[i].is_finite() && rows_slice[i].is_finite()) {
            continue;
        }
        let col = cols_slice[i].floor() as isize;
        let row = rows_slice[i].floor() as isize;

        if row < 0 || col < 0 || row as usize >= rows_max || col as usize >= cols_max {
            continue;
        }

        let idx = row as usize * cols_max + col as usize;
        let mut has_nan = false;
        let start = result_data.len();

        for slice in &raster_slices {
            let v = slice[idx];
            if !v.is_finite() {
                has_nan = true;
                break;
            }
            result_data.push(v);
        }

        if has_nan {
            result_data.truncate(start);
        } else {
            valid_count += 1;
        }
    }

    let arr = Array2::from_shape_vec((valid_count, n_rasters), result_data)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

/// Apply a Python prediction function to a stack of rasters, producing a prediction raster.
///
/// Args:
///     rasters: list of 2D numpy arrays (all same shape), one per feature
///     predict_fn: Python callable that takes a 2D array (N, n_features) and returns 1D array (N,)
///     batch_size: number of pixels per batch (default 100000)
///
/// Returns:
///     2D numpy array with predictions. NaN where any input raster has NaN.
///
/// Example:
///     import surtgis, xgboost as xgb
///     model = xgb.XGBRegressor().fit(X_train, y_train)
///     prediction = surtgis.predict_raster([slope, aspect, tpi], model.predict)
///
/// GIL note: this function intentionally does NOT release the GIL — it calls
/// back into the Python `predict_fn` for every batch, which requires holding
/// the GIL by construction.
#[pyfunction]
#[pyo3(signature = (rasters, predict_fn, batch_size=100000))]
fn predict_raster<'py>(
    py: Python<'py>,
    rasters: Vec<PyReadonlyArray2<'py, f64>>,
    predict_fn: &Bound<'py, PyAny>,
    batch_size: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    if rasters.is_empty() {
        return Err(PyValueError::new_err("rasters list must not be empty"));
    }

    let rows = rasters[0].shape()[0];
    let cols = rasters[0].shape()[1];
    let ref_shape = rasters[0].shape().to_vec();

    for (i, r) in rasters.iter().enumerate().skip(1) {
        if r.shape() != ref_shape.as_slice() {
            return Err(PyValueError::new_err(format!(
                "Raster {} shape {:?} does not match raster 0 shape {:?}",
                i,
                r.shape(),
                ref_shape
            )));
        }
    }

    let n_features = rasters.len();
    let total_pixels = rows * cols;

    // Pre-borrow all raster slices
    let raster_slices: Vec<&[f64]> = rasters.iter().map(|r| r.as_slice().unwrap()).collect();

    let mut output = vec![f64::NAN; total_pixels];

    // Process in batches to avoid creating huge temporary arrays
    let mut batch_indices: Vec<usize> = Vec::with_capacity(batch_size);
    let mut batch_features: Vec<f64> = Vec::with_capacity(batch_size * n_features);

    for pixel in 0..total_pixels {
        // Check if all rasters have valid data at this pixel
        let mut valid = true;
        for slice in &raster_slices {
            if !slice[pixel].is_finite() {
                valid = false;
                break;
            }
        }

        if valid {
            batch_indices.push(pixel);
            for slice in &raster_slices {
                batch_features.push(slice[pixel]);
            }
        }

        // When batch is full or at the end, predict
        if batch_indices.len() >= batch_size
            || (pixel == total_pixels - 1 && !batch_indices.is_empty())
        {
            let n = batch_indices.len();
            let batch_arr = Array2::from_shape_vec((n, n_features), batch_features.clone())
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            let batch_py = batch_arr.into_pyarray(py);

            let predictions = predict_fn.call1((batch_py,))?;
            let pred_vec: Vec<f64> = predictions.extract().map_err(|e| {
                PyValueError::new_err(format!(
                    "predict_fn must return array-like of floats: {}",
                    e
                ))
            })?;

            for (j, &idx) in batch_indices.iter().enumerate() {
                if j < pred_vec.len() {
                    output[idx] = pred_vec[j];
                }
            }

            batch_indices.clear();
            batch_features.clear();
        }
    }

    let arr = Array2::from_shape_vec((rows, cols), output)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

// ===========================================================================
// Zonal statistics
// ===========================================================================

fn parse_zonal_statistic(s: &str) -> PyResult<ZonalStatistic> {
    match s.to_lowercase().as_str() {
        "mean" => Ok(ZonalStatistic::Mean),
        "stddev" | "std" => Ok(ZonalStatistic::StdDev),
        "min" => Ok(ZonalStatistic::Min),
        "max" => Ok(ZonalStatistic::Max),
        "range" => Ok(ZonalStatistic::Range),
        "sum" => Ok(ZonalStatistic::Sum),
        "count" => Ok(ZonalStatistic::Count),
        "median" => Ok(ZonalStatistic::Median),
        "majority" => Ok(ZonalStatistic::Majority),
        "minority" => Ok(ZonalStatistic::Minority),
        "variety" => Ok(ZonalStatistic::Variety),
        other => Err(PyValueError::new_err(format!(
            "unknown zonal statistic '{other}' (expected one of: mean, stddev, min, max, \
             range, sum, count, median, majority, minority, variety)"
        ))),
    }
}

/// Zonal statistics: for each zone in `zones` (integer IDs), compute
/// `statistic` over the corresponding cells of `values`, mapped back onto
/// a raster of the same shape (every cell in a zone gets that zone's
/// value — the same "broadcast back to grid" shape as the focal_* family).
///
/// Zone id `0` means "no zone" (excluded from every statistic, its output
/// cells come back NaN) — the same convention as watershed/basin IDs
/// elsewhere in this crate. Use positive zone ids only.
#[pyfunction]
#[pyo3(signature = (values, zones, cell_size=1.0, statistic="mean"))]
fn zonal_statistics_compute<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'py, f64>,
    zones: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
    statistic: &str,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let values_r = numpy_to_raster(&values, cell_size)?;
    let zones_r = numpy_f64_to_raster_i32(&zones, cell_size)?;
    let stat = parse_zonal_statistic(statistic)?;
    let result = py
        .detach(|| compute_zonal_statistics_raster(&values_r, &zones_r, stat))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result))
}

// ===========================================================================
// Kriging
// ===========================================================================

/// Ordinary Kriging interpolation from scattered points to a raster grid.
/// Points given as (N,2) array of (x,y) coords, values as (N,1) array —
/// same input shape as `idw_interpolation`/`nearest_neighbor_interpolation`.
///
/// Fits the best-RSS variogram model (spherical/exponential/Gaussian)
/// automatically from the empirical semivariance, then krige with it —
/// the common case; use the lower-level Rust API directly if you need to
/// choose or inspect the variogram model.
#[pyfunction]
#[pyo3(signature = (points_xy, values, grid_rows=100, grid_cols=100, cellsize=1.0, max_points=16))]
#[allow(clippy::too_many_arguments)]
fn ordinary_kriging_interpolation<'py>(
    py: Python<'py>,
    points_xy: PyReadonlyArray2<'py, f64>,
    values: &ArrayLike<'py>,
    grid_rows: usize,
    grid_cols: usize,
    cellsize: f64,
    max_points: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let xy_shape = points_xy.shape();
    let n = xy_shape[0];
    if xy_shape[1] != 2 {
        return Err(PyValueError::new_err("points_xy must have shape (N, 2)"));
    }
    let val_vec = vector_f64(py, values, "values")?;
    if val_vec.len() != n {
        return Err(PyValueError::new_err(format!(
            "values has {} entries but points_xy has {n} points",
            val_vec.len()
        )));
    }
    let xy_slice = points_xy
        .as_slice()
        .map_err(|_| PyValueError::new_err("points_xy must be contiguous"))?;
    let val_slice = val_vec.as_slice();
    let mut sample_points = Vec::with_capacity(n);
    for i in 0..n {
        sample_points.push(SamplePoint::new(
            xy_slice[i * 2],
            xy_slice[i * 2 + 1],
            val_slice[i],
        ));
    }
    let transform = GeoTransform::new(0.0, grid_rows as f64 * cellsize, cellsize, -cellsize);
    let result = py
        .detach(|| {
            let empirical =
                compute_empirical_variogram(&sample_points, VariogramParams::default())?;
            let fitted = compute_fit_best_variogram(&empirical)?;
            let params = {
                let mut p = OrdinaryKrigingParams::default();
                p.rows = grid_rows;
                p.cols = grid_cols;
                p.transform = transform;
                p.max_points = max_points;
                p
            };
            compute_ordinary_kriging(&sample_points, &fitted, params)
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, result.estimate))
}

// ===========================================================================
// Temporal: trend / Mann-Kendall
// ===========================================================================

/// Per-pixel linear trend across a temporal stack. `stack` is
/// `(time, rows, cols)`; `times` (optional) are the time coordinate for
/// each band, default `0..T`. Returns `(slope, intercept, r_squared, p_value)`.
#[pyfunction]
#[pyo3(signature = (stack, times=None, cell_size=1.0))]
fn linear_trend_compute<'py>(
    py: Python<'py>,
    stack: PyReadonlyArray3<'py, f64>,
    times: Option<PyReadonlyArray1<'py, f64>>,
    cell_size: f64,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
)> {
    let rasters = array3_to_rasters(&stack, cell_size)?;
    let refs: Vec<&Raster<f64>> = rasters.iter().collect();
    let times_vec: Option<Vec<f64>> = match times {
        Some(t) => Some(
            t.as_slice()
                .map_err(|_| PyValueError::new_err("times must be contiguous"))?
                .to_vec(),
        ),
        None => None,
    };
    let result = py
        .detach(|| compute_linear_trend(&refs, times_vec.as_deref()))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((
        raster_to_numpy(py, result.slope),
        raster_to_numpy(py, result.intercept),
        raster_to_numpy(py, result.r_squared),
        raster_to_numpy(py, result.p_value),
    ))
}

/// Per-pixel Mann-Kendall trend test across a temporal stack `(time, rows,
/// cols)`. Returns `(tau, p_value, trend, sens_slope)` — `trend` is
/// 1=increasing / -1=decreasing / 0=no significant trend at alpha=0.05.
///
/// `times` (optional, one value per band) feeds Sen's slope so irregularly
/// spaced acquisitions get the correct magnitude — the slope's units become
/// "per unit of `times`". S/tau/p are rank statistics and ignore spacing.
/// Without `times`, index spacing (0, 1, …, n−1) is used as before.
#[pyfunction]
#[pyo3(signature = (stack, cell_size=1.0, times=None))]
fn mann_kendall_compute<'py>(
    py: Python<'py>,
    stack: PyReadonlyArray3<'py, f64>,
    cell_size: f64,
    times: Option<Vec<f64>>,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
)> {
    let rasters = array3_to_rasters(&stack, cell_size)?;
    let refs: Vec<&Raster<f64>> = rasters.iter().collect();
    let result = py
        .detach(|| compute_mann_kendall_with_times(&refs, times.as_deref()))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((
        raster_to_numpy(py, result.tau),
        raster_to_numpy(py, result.p_value),
        raster_to_numpy(py, result.trend),
        raster_to_numpy(py, result.sens_slope),
    ))
}

// ===========================================================================
// Segmentation: SLIC / Felzenszwalb
// ===========================================================================

/// SLIC superpixel segmentation over a `(bands, rows, cols)` multi-band
/// stack. Returns an integer label raster (as f64, matching this binding's
/// other integer-raster outputs like `watershed_compute`).
#[pyfunction]
#[pyo3(signature = (bands, n_segments=100, compactness=0.1, cell_size=1.0))]
fn slic_compute<'py>(
    py: Python<'py>,
    bands: PyReadonlyArray3<'py, f64>,
    n_segments: usize,
    compactness: f64,
    cell_size: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let rasters = array3_to_rasters(&bands, cell_size)?;
    let refs: Vec<&Raster<f64>> = rasters.iter().collect();
    let params = SlicParams {
        n_segments,
        compactness,
        ..SlicParams::default()
    };
    let result = py
        .detach(|| compute_slic(&refs, params))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_i32_to_numpy_f64(py, result))
}

/// Felzenszwalb-Huttenlocher graph-based segmentation over a `(bands,
/// rows, cols)` multi-band stack. Returns an integer label raster (as
/// f64, same convention as `slic_compute`).
#[pyfunction]
#[pyo3(signature = (bands, scale=1.0, min_size=20, cell_size=1.0))]
fn felzenszwalb_compute<'py>(
    py: Python<'py>,
    bands: PyReadonlyArray3<'py, f64>,
    scale: f64,
    min_size: usize,
    cell_size: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let rasters = array3_to_rasters(&bands, cell_size)?;
    let refs: Vec<&Raster<f64>> = rasters.iter().collect();
    let params = FelzenszwalbParams { scale, min_size };
    let result = py
        .detach(|| compute_felzenszwalb(&refs, params))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_i32_to_numpy_f64(py, result))
}

// ===========================================================================
// Pansharpening
// ===========================================================================

/// Sharpen a multispectral stack `(bands, rows, cols)` using a
/// co-registered panchromatic band, on the same grid. `method`: "brovey"
/// (default), "gram_schmidt"/"gs", or "pca". Returns a `(bands, rows,
/// cols)` array, same band count as the input `ms` stack.
#[pyfunction]
#[pyo3(signature = (pan, ms, cell_size=1.0, method="brovey"))]
fn pansharpen_compute<'py>(
    py: Python<'py>,
    pan: PyReadonlyArray2<'py, f64>,
    ms: PyReadonlyArray3<'py, f64>,
    cell_size: f64,
    method: &str,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let pan_r = numpy_to_raster(&pan, cell_size)?;
    let ms_rasters = array3_to_rasters(&ms, cell_size)?;
    let ms_refs: Vec<&Raster<f64>> = ms_rasters.iter().collect();
    let method_lower = method.to_lowercase();
    let result = py
        .detach(|| match method_lower.as_str() {
            "brovey" => compute_brovey(&pan_r, &ms_refs),
            "gram_schmidt" | "gs" => compute_gram_schmidt(&pan_r, &ms_refs),
            "pca" => compute_pca_pansharpen(&pan_r, &ms_refs),
            other => Err(surtgis_core::Error::Other(format!(
                "unknown pansharpening method '{other}' (expected: brovey, gram_schmidt, pca)"
            ))),
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(rasters_to_array3(py, result))
}

// ===========================================================================
// Module definition
// ===========================================================================

/// SurtGis: High-performance geospatial analysis from Python.
///
/// Usage:
///     import numpy as np
///     import surtgis
///
///     dem = np.random.rand(100, 100) * 1000  # elevation in meters
///     slp = surtgis.slope(dem, cell_size=30.0)
///     asp = surtgis.aspect_degrees(dem, cell_size=30.0)
///     hs  = surtgis.hillshade_compute(dem, cell_size=30.0)
/// Full shaded-relief composite (terrain colormap + sphere shade + optional
/// ray-traced shadows + optional ambient occlusion). Returns an
/// `(H, W, 4) uint8` numpy array in row-major RGBA order.
///
/// `colormap` is one of `terrain`, `divergent`, `grayscale`, `ndvi`, `bwr`,
/// `geomorphons`, `water`, `accumulation`. Unknown names fall back to
/// `terrain`.
#[pyfunction]
#[pyo3(signature = (
    dem, cell_size=1.0, colormap="terrain", sun_azimuth=315.0,
    sun_altitude=45.0, shadows=true, ambient=false,
))]
#[allow(clippy::too_many_arguments)]
fn relief_compute<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
    colormap: &str,
    sun_azimuth: f64,
    sun_altitude: f64,
    shadows: bool,
    ambient: bool,
) -> PyResult<Bound<'py, PyArray3<u8>>> {
    use surtgis_colormap::ColorScheme;
    use surtgis_relief::{RayShadeParams, ReliefBuilder, ambient_shade, ray_shade, sphere_shade};

    let scheme = match colormap.to_ascii_lowercase().as_str() {
        "divergent" => ColorScheme::Divergent,
        "grayscale" | "greyscale" => ColorScheme::Grayscale,
        "ndvi" => ColorScheme::Ndvi,
        "bwr" | "blue-white-red" => ColorScheme::BlueWhiteRed,
        "geomorphons" => ColorScheme::Geomorphons,
        "water" => ColorScheme::Water,
        "accumulation" => ColorScheme::Accumulation,
        _ => ColorScheme::Terrain,
    };

    let raster = numpy_to_raster(&dem, cell_size)?;
    let (rows, cols) = raster.shape();

    let sphere = py
        .detach(|| {
            sphere_shade(&raster, {
                let mut p = HillshadeParams::default();
                p.azimuth = sun_azimuth;
                p.altitude = sun_altitude;
                p.z_factor = 1.0;
                p.normalized = true;
                p
            })
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let mut builder = ReliefBuilder::new(&raster)
        .base_colormap(scheme)
        .add_shade(sphere, 0.6);

    if shadows {
        let p = RayShadeParams::with_soft_shadow_altitude(
            sun_azimuth,
            (sun_altitude - 5.0).max(0.5),
            (sun_altitude + 5.0).min(89.0),
            11,
        );
        let p = RayShadeParams {
            suns: p.suns,
            radius: rows.max(cols),
        };
        let shadow = py
            .detach(|| ray_shade(&raster, &p))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        builder = builder.add_shadow(shadow, 0.7);
    }

    if ambient {
        let ao = py
            .detach(|| ambient_shade(&raster, 30))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        builder = builder.add_ambient(ao, 0.3);
    }

    let img = py
        .detach(|| builder.render())
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let arr = Array3::from_shape_vec((rows, cols, 4), img.pixels)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

// ===========================================================================
// SAR water / flood mapping (imagery::sar)
// ===========================================================================

/// Convert linear-power SAR backscatter to decibels (10·log10).
///
/// Args:
///     backscatter: 2D numpy array (f64), linear power.
///     cell_size: cell size in map units.
/// Returns:
///     2D numpy array of dB values (non-positive inputs -> NaN).
#[pyfunction]
#[pyo3(signature = (backscatter, cell_size=1.0))]
fn sar_linear_to_db<'py>(
    py: Python<'py>,
    backscatter: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let r = numpy_to_raster(&backscatter, cell_size)?;
    let out = py
        .detach(|| compute_linear_to_db(&r))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, out))
}

/// Convert decibel SAR backscatter back to linear power (10^(x/10)).
#[pyfunction]
#[pyo3(signature = (backscatter_db, cell_size=1.0))]
fn sar_db_to_linear<'py>(
    py: Python<'py>,
    backscatter_db: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let r = numpy_to_raster(&backscatter_db, cell_size)?;
    let out = py
        .detach(|| compute_db_to_linear(&r))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, out))
}

/// Dual-pol SAR water index: (co_pol - cross_pol) / (co_pol + cross_pol).
///
/// For Sentinel-1, pass co_pol = VV and cross_pol = VH (linear power).
#[pyfunction]
#[pyo3(signature = (co_pol, cross_pol, cell_size=1.0))]
fn sar_dual_pol_water_index<'py>(
    py: Python<'py>,
    co_pol: PyReadonlyArray2<'py, f64>,
    cross_pol: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let co = numpy_to_raster(&co_pol, cell_size)?;
    let cross = numpy_to_raster(&cross_pol, cell_size)?;
    let out = py
        .detach(|| compute_dual_pol_water_index(&co, &cross))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, out))
}

/// Threshold a backscatter or index raster into a binary water mask.
///
/// Args:
///     raster: 2D numpy array (f64), backscatter (dB) or a water index.
///     threshold: decision boundary.
///     water_above: if True, water is ABOVE the threshold (water index);
///         if False (default), water is below it (backscatter).
///     cell_size: cell size in map units.
/// Returns:
///     2D numpy array (uint8): 1=water, 0=land, 255=nodata.
#[pyfunction]
#[pyo3(signature = (raster, threshold, water_above=false, cell_size=1.0))]
fn sar_water_mask<'py>(
    py: Python<'py>,
    raster: PyReadonlyArray2<'py, f64>,
    threshold: f64,
    water_above: bool,
    cell_size: f64,
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    let r = numpy_to_raster(&raster, cell_size)?;
    let out = py
        .detach(|| compute_sar_water_mask(&r, threshold, !water_above))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_u8_to_numpy(py, out))
}

/// Lee adaptive speckle filter for SAR backscatter.
///
/// Args:
///     image: 2D numpy array (f64), single-band backscatter (linear power).
///     window_size: odd window side length (default 7).
///     looks: equivalent number of looks / ENL (default 1.0).
///     cell_size: cell size in map units.
///     refined: use the edge-aligned refined Lee (1981) instead of the classic
///         Lee (1980); preserves edges and linear features better (default False).
/// Returns:
///     2D numpy array (f64), speckle-filtered.
#[pyfunction]
#[pyo3(signature = (image, window_size=7, looks=1.0, cell_size=1.0, refined=false))]
fn sar_lee_filter<'py>(
    py: Python<'py>,
    image: PyReadonlyArray2<'py, f64>,
    window_size: usize,
    looks: f64,
    cell_size: f64,
    refined: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let r = numpy_to_raster(&image, cell_size)?;
    let out = py
        .detach(|| {
            if refined {
                compute_refined_lee_filter(&r, window_size, looks)
            } else {
                compute_lee_filter(&r, window_size, looks)
            }
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, out))
}

/// Excess topography above a threshold hillslope angle (Blöthe et al. 2015).
///
/// Args:
///     dem: 2D numpy array (f64) of elevations.
///     threshold_degrees: threshold hillslope angle (0 < θ < 90), default 30.
///     cell_size: cell size in map units.
///     max_iterations: max fast-sweeping rounds (default 200).
/// Returns:
///     2D numpy array (f64): excess height (z − slope-limited surface), >= 0.
#[pyfunction]
#[pyo3(signature = (dem, threshold_degrees=30.0, cell_size=1.0, max_iterations=200))]
fn excess_topography_compute<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    threshold_degrees: f64,
    cell_size: f64,
    max_iterations: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let out = py
        .detach(|| {
            compute_excess_topography(
                &raster,
                ExcessTopographyParams {
                    threshold_degrees,
                    max_iterations,
                    tolerance: 1e-4,
                },
            )
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, out))
}

/// Energy-cone lahar / mass-flow inundation (Malin & Sheridan 1982).
///
/// Args:
///     dem: 2D numpy array (f64) of elevations.
///     sources: list of (row, col) source cells.
///     cone_angle_degrees: energy-cone angle φ (H/L = tan φ); smaller = more mobile.
///     collapse_height: height added to the source elevation to set the apex.
///     cell_size: cell size in map units.
/// Returns:
///     2D numpy array (f64): energy height above ground (>0 = reached, 0 = not).
#[pyfunction]
#[pyo3(signature = (dem, sources, cone_angle_degrees=10.0, collapse_height=0.0, cell_size=1.0))]
fn energy_cone_compute<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    sources: Vec<(usize, usize)>,
    cone_angle_degrees: f64,
    collapse_height: f64,
    cell_size: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let raster = numpy_to_raster(&dem, cell_size)?;
    let out = py
        .detach(|| {
            compute_energy_cone(
                &raster,
                EnergyConeParams {
                    sources,
                    cone_angle_degrees,
                    collapse_height,
                },
            )
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, out))
}

/// LAHARZ lahar / debris-flow inundation (Iverson, Schilling & Vallance 1998).
///
/// Args:
///     dem: 2D numpy array (f64) of elevations.
///     flow_dir: 2D numpy array (uint8), D8 flow direction.
///     sources: list of (row, col) source cells. Seed proximal CHANNEL cells,
///         not the summit (a summit cell's D8 descent often runs down the wrong
///         drainage). Sources route independently; the footprint is their union.
///     volume_m3: flow volume in cubic metres (applied to each source).
///     flow_type: "lahar" | "debris-flow" | "rock-avalanche".
///     cell_size: cell size in metres.
/// Returns:
///     2D numpy array (f64): inundation depth (>0 = inundated, 0 = dry).
#[pyfunction]
#[pyo3(signature = (dem, flow_dir, sources, volume_m3, flow_type="lahar", cell_size=1.0, spread_aspect=None))]
fn laharz_compute<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    flow_dir: PyReadonlyArray2<'py, u8>,
    sources: Vec<(usize, usize)>,
    volume_m3: f64,
    flow_type: &str,
    cell_size: f64,
    spread_aspect: Option<f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let dem_r = numpy_to_raster(&dem, cell_size)?;
    let fdir = numpy_u8_to_raster(&flow_dir, cell_size)?;
    let ft = match flow_type.to_lowercase().as_str() {
        "lahar" => LaharzFlowType::Lahar,
        "debris-flow" | "debris" => LaharzFlowType::DebrisFlow,
        "rock-avalanche" | "rock" => LaharzFlowType::RockAvalanche,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown flow type '{other}' (use lahar | debris-flow | rock-avalanche)"
            )));
        }
    };
    let mut params = LaharzParams::from_flow_type(sources, volume_m3, ft);
    if let Some(a) = spread_aspect {
        params.spread_aspect = a;
    }
    let out = py
        .detach(|| compute_laharz(&dem_r, &fdir, params))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, out))
}

// ===========================================================================
// Melton ruggedness ratio (hydrology::melton)
// ===========================================================================

/// Melton ruggedness ratio per basin: (H_max - H_min) / sqrt(area).
///
/// Args:
///     watersheds: 2D numpy array of watershed ids (f64, rounded to int;
///         values <= 0 are ignored). The output of watershed_compute works.
///     dem: 2D numpy array (f64) of elevations, aligned with watersheds.
///     cell_size: cell size in metres.
/// Returns:
///     A list of dicts, one per basin, with keys: watershed_id, area_cells,
///     area_m2, min_elevation, max_elevation, relief, melton_ratio.
#[pyfunction]
#[pyo3(signature = (watersheds, dem, cell_size=1.0))]
fn melton_ruggedness_compute<'py>(
    py: Python<'py>,
    watersheds: PyReadonlyArray2<'py, f64>,
    dem: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
) -> PyResult<Bound<'py, pyo3::types::PyList>> {
    use pyo3::types::{PyDict, PyList};
    let ws = numpy_f64_to_raster_i32(&watersheds, cell_size)?;
    let dem_r = numpy_to_raster(&dem, cell_size)?;
    let metrics = py
        .detach(|| compute_melton_ruggedness(&ws, &dem_r, cell_size))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let out = PyList::empty(py);
    for m in &metrics {
        let d = PyDict::new(py);
        d.set_item("watershed_id", m.watershed_id)?;
        d.set_item("area_cells", m.area_cells)?;
        d.set_item("area_m2", m.area_m2)?;
        d.set_item("min_elevation", m.min_elevation)?;
        d.set_item("max_elevation", m.max_elevation)?;
        d.set_item("relief", m.relief)?;
        d.set_item("melton_ratio", m.melton_ratio)?;
        out.append(d)?;
    }
    Ok(out)
}

// ===========================================================================
// Fluvial toolkit (fluvial::*) — TopoToolbox-style channel metrics
// ===========================================================================

/// χ (chi) transform of a stream network.
///
/// Args:
///     stream: 2D numpy array (uint8), 1 = stream cell.
///     flow_dir: 2D numpy array (uint8), D8 flow direction.
///     flow_acc: 2D numpy array (f64), flow accumulation (cell counts).
///     theta_ref: reference concavity (default 0.45).
///     cell_size: cell size in metres.
/// Returns:
///     2D numpy array (f64) of χ along the streams (NaN off-network).
#[pyfunction]
#[pyo3(signature = (stream, flow_dir, flow_acc, theta_ref=0.45, cell_size=1.0))]
fn chi_compute<'py>(
    py: Python<'py>,
    stream: PyReadonlyArray2<'py, u8>,
    flow_dir: PyReadonlyArray2<'py, u8>,
    flow_acc: PyReadonlyArray2<'py, f64>,
    theta_ref: f64,
    cell_size: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let s = numpy_u8_to_raster(&stream, cell_size)?;
    let fd = numpy_u8_to_raster(&flow_dir, cell_size)?;
    let fa = numpy_to_raster(&flow_acc, cell_size)?;
    let out = py
        .detach(|| {
            compute_chi_transform(
                &s,
                &fd,
                &fa,
                ChiParams {
                    theta_ref,
                    cell_size_m: cell_size,
                    ..Default::default()
                },
            )
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, out))
}

/// Normalized channel steepness index k_sn (per-cell raster).
///
/// Args:
///     stream, flow_dir, flow_acc, dem: input rasters (uint8/uint8/f64/f64).
///     theta_ref: reference concavity (default 0.45).
///     segment_length_m: smoothing window along the channel (default 500).
///     cell_size: cell size in metres.
/// Returns:
///     2D numpy array (f64) of k_sn (NaN off-network).
#[pyfunction]
#[pyo3(signature = (stream, flow_dir, flow_acc, dem, theta_ref=0.45, segment_length_m=500.0, cell_size=1.0))]
fn ksn_compute<'py>(
    py: Python<'py>,
    stream: PyReadonlyArray2<'py, u8>,
    flow_dir: PyReadonlyArray2<'py, u8>,
    flow_acc: PyReadonlyArray2<'py, f64>,
    dem: PyReadonlyArray2<'py, f64>,
    theta_ref: f64,
    segment_length_m: f64,
    cell_size: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let s = numpy_u8_to_raster(&stream, cell_size)?;
    let fd = numpy_u8_to_raster(&flow_dir, cell_size)?;
    let fa = numpy_to_raster(&flow_acc, cell_size)?;
    let dem_r = numpy_to_raster(&dem, cell_size)?;
    let res = py
        .detach(|| {
            compute_channel_steepness(
                &s,
                &fd,
                &fa,
                &dem_r,
                KsnParams {
                    theta_ref,
                    segment_length_m,
                    cell_size_m: cell_size,
                    ..Default::default()
                },
                false,
            )
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(raster_to_numpy(py, res.ksn_raster))
}

/// Detect knickpoints on a stream network.
///
/// Returns a list of dicts: {row, col, elevation_m, magnitude_m, chi, polarity}
/// where polarity is "concave" or "convex".
#[pyfunction]
#[pyo3(signature = (stream, flow_dir, flow_acc, dem, theta_ref=0.45, cell_size=1.0))]
fn knickpoints_compute<'py>(
    py: Python<'py>,
    stream: PyReadonlyArray2<'py, u8>,
    flow_dir: PyReadonlyArray2<'py, u8>,
    flow_acc: PyReadonlyArray2<'py, f64>,
    dem: PyReadonlyArray2<'py, f64>,
    theta_ref: f64,
    cell_size: f64,
) -> PyResult<Bound<'py, pyo3::types::PyList>> {
    use pyo3::types::{PyDict, PyList};
    let s = numpy_u8_to_raster(&stream, cell_size)?;
    let fd = numpy_u8_to_raster(&flow_dir, cell_size)?;
    let fa = numpy_to_raster(&flow_acc, cell_size)?;
    let dem_r = numpy_to_raster(&dem, cell_size)?;
    let kps = py
        .detach(|| {
            compute_knickpoint_detection(
                &s,
                &fd,
                &fa,
                &dem_r,
                KnickpointParams {
                    theta_ref,
                    cell_size_m: cell_size,
                    ..Default::default()
                },
            )
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let out = PyList::empty(py);
    for k in &kps {
        let d = PyDict::new(py);
        d.set_item("row", k.row)?;
        d.set_item("col", k.col)?;
        d.set_item("elevation_m", k.elevation_m)?;
        d.set_item("magnitude_m", k.magnitude_m)?;
        d.set_item("chi", k.chi)?;
        let pol = match k.polarity {
            KnickpointPolarity::Concave => "concave",
            KnickpointPolarity::Convex => "convex",
        };
        d.set_item("polarity", pol)?;
        out.append(d)?;
    }
    Ok(out)
}

/// Best-fit channel concavity θ per basin (χ–elevation collinearity).
///
/// Args:
///     stream, flow_dir, flow_acc, dem: input rasters.
///     basins: 2D numpy array of basin ids (f64, rounded to int).
///     cell_size: cell size in metres.
/// Returns:
///     A list of dicts: {basin_id, theta_opt, theta_ci_low, theta_ci_high,
///     n_cells, rmse}.
#[pyfunction]
#[pyo3(signature = (stream, flow_dir, flow_acc, dem, basins, cell_size=1.0))]
fn concavity_compute<'py>(
    py: Python<'py>,
    stream: PyReadonlyArray2<'py, u8>,
    flow_dir: PyReadonlyArray2<'py, u8>,
    flow_acc: PyReadonlyArray2<'py, f64>,
    dem: PyReadonlyArray2<'py, f64>,
    basins: PyReadonlyArray2<'py, f64>,
    cell_size: f64,
) -> PyResult<Bound<'py, pyo3::types::PyList>> {
    use pyo3::types::{PyDict, PyList};
    let s = numpy_u8_to_raster(&stream, cell_size)?;
    let fd = numpy_u8_to_raster(&flow_dir, cell_size)?;
    let fa = numpy_to_raster(&flow_acc, cell_size)?;
    let dem_r = numpy_to_raster(&dem, cell_size)?;
    let basins_r = numpy_f64_to_raster_i32(&basins, cell_size)?;
    let results = py
        .detach(|| {
            compute_concavity_index(
                &s,
                &fd,
                &fa,
                &dem_r,
                &basins_r,
                ConcavityParams {
                    cell_size_m: cell_size,
                    ..Default::default()
                },
            )
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let out = PyList::empty(py);
    for r in &results {
        let d = PyDict::new(py);
        d.set_item("basin_id", r.basin_id)?;
        d.set_item("theta_opt", r.theta_opt)?;
        d.set_item("theta_ci_low", r.theta_ci.0)?;
        d.set_item("theta_ci_high", r.theta_ci.1)?;
        d.set_item("n_cells", r.n_cells)?;
        d.set_item("rmse", r.rmse)?;
        out.append(d)?;
    }
    Ok(out)
}

/// Drainage-divide migration metrics (across-divide χ / elevation asymmetry).
///
/// Args:
///     basins: 2D numpy array of basin ids (f64, rounded to int).
///     dem: 2D numpy array (f64).
///     flow_acc: 2D numpy array (f64).
///     chi: optional 2D numpy array (f64) of χ; enables the χ-difference metric.
///     cell_size: cell size in metres.
/// Returns:
///     A list of dicts: {basin_a, basin_b, median_chi_diff, median_elev_diff,
///     median_relief_diff, n_pairs}.
#[pyfunction]
#[pyo3(signature = (basins, dem, flow_acc, chi=None, cell_size=1.0))]
fn divide_migration_compute<'py>(
    py: Python<'py>,
    basins: PyReadonlyArray2<'py, f64>,
    dem: PyReadonlyArray2<'py, f64>,
    flow_acc: PyReadonlyArray2<'py, f64>,
    chi: Option<PyReadonlyArray2<'py, f64>>,
    cell_size: f64,
) -> PyResult<Bound<'py, pyo3::types::PyList>> {
    use pyo3::types::{PyDict, PyList};
    let basins_r = numpy_f64_to_raster_i32(&basins, cell_size)?;
    let dem_r = numpy_to_raster(&dem, cell_size)?;
    let fa = numpy_to_raster(&flow_acc, cell_size)?;
    let chi_r = match chi {
        Some(c) => Some(numpy_to_raster(&c, cell_size)?),
        None => None,
    };
    let results = py
        .detach(|| {
            compute_divide_migration(
                &basins_r,
                &dem_r,
                chi_r.as_ref(),
                &fa,
                DivideMigrationParams {
                    cell_size_m: cell_size,
                    ..Default::default()
                },
            )
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let out = PyList::empty(py);
    for r in &results {
        let d = PyDict::new(py);
        d.set_item("basin_a", r.basin_a)?;
        d.set_item("basin_b", r.basin_b)?;
        d.set_item("median_chi_diff", r.median_chi_diff)?;
        d.set_item("median_elev_diff", r.median_elev_diff)?;
        d.set_item("median_relief_diff", r.median_relief_diff)?;
        d.set_item("n_pairs", r.n_pairs)?;
        out.append(d)?;
    }
    Ok(out)
}

#[pymodule]
fn surtgis(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Terrain
    m.add_function(wrap_pyfunction!(slope, m)?)?;
    m.add_function(wrap_pyfunction!(aspect_degrees, m)?)?;
    m.add_function(wrap_pyfunction!(hillshade_compute, m)?)?;
    m.add_function(wrap_pyfunction!(multidirectional_hillshade, m)?)?;
    m.add_function(wrap_pyfunction!(curvature_compute, m)?)?;
    m.add_function(wrap_pyfunction!(tpi_compute, m)?)?;
    m.add_function(wrap_pyfunction!(tri_compute, m)?)?;
    m.add_function(wrap_pyfunction!(geomorphons_compute, m)?)?;
    m.add_function(wrap_pyfunction!(northness_compute, m)?)?;
    m.add_function(wrap_pyfunction!(eastness_compute, m)?)?;
    m.add_function(wrap_pyfunction!(dev_compute, m)?)?;
    m.add_function(wrap_pyfunction!(shape_index_compute, m)?)?;
    m.add_function(wrap_pyfunction!(curvedness_compute, m)?)?;
    m.add_function(wrap_pyfunction!(sky_view_factor_compute, m)?)?;
    m.add_function(wrap_pyfunction!(uncertainty_slope, m)?)?;
    m.add_function(wrap_pyfunction!(viewshed_compute, m)?)?;
    m.add_function(wrap_pyfunction!(openness_positive, m)?)?;
    m.add_function(wrap_pyfunction!(openness_negative, m)?)?;
    m.add_function(wrap_pyfunction!(mrvbf_compute, m)?)?;
    m.add_function(wrap_pyfunction!(vrm_compute, m)?)?;
    m.add_function(wrap_pyfunction!(advanced_curvature, m)?)?;

    // Hydrology
    m.add_function(wrap_pyfunction!(fill_depressions, m)?)?;
    m.add_function(wrap_pyfunction!(priority_flood_fill, m)?)?;
    m.add_function(wrap_pyfunction!(flow_direction_d8, m)?)?;
    m.add_function(wrap_pyfunction!(flow_direction_dinf, m)?)?;
    m.add_function(wrap_pyfunction!(flow_accumulation_d8, m)?)?;
    m.add_function(wrap_pyfunction!(twi_compute, m)?)?;
    m.add_function(wrap_pyfunction!(hand_compute, m)?)?;
    m.add_function(wrap_pyfunction!(breach_fill, m)?)?;
    m.add_function(wrap_pyfunction!(flow_accumulation_mfd_compute, m)?)?;
    m.add_function(wrap_pyfunction!(stream_network_compute, m)?)?;

    // Imagery
    m.add_function(wrap_pyfunction!(ndvi_compute, m)?)?;
    m.add_function(wrap_pyfunction!(ndwi_compute, m)?)?;
    m.add_function(wrap_pyfunction!(savi_compute, m)?)?;
    m.add_function(wrap_pyfunction!(normalized_diff, m)?)?;
    m.add_function(wrap_pyfunction!(mndwi_compute, m)?)?;
    m.add_function(wrap_pyfunction!(nbr_compute, m)?)?;
    m.add_function(wrap_pyfunction!(evi_compute, m)?)?;
    m.add_function(wrap_pyfunction!(bsi_compute, m)?)?;
    m.add_function(wrap_pyfunction!(ndre_compute, m)?)?;
    m.add_function(wrap_pyfunction!(gndvi_compute, m)?)?;
    m.add_function(wrap_pyfunction!(ngrdi_compute, m)?)?;
    m.add_function(wrap_pyfunction!(reci_compute, m)?)?;
    m.add_function(wrap_pyfunction!(ndsi_compute, m)?)?;
    m.add_function(wrap_pyfunction!(ndbi_compute, m)?)?;
    m.add_function(wrap_pyfunction!(ndmi_compute, m)?)?;
    m.add_function(wrap_pyfunction!(msavi_compute, m)?)?;
    m.add_function(wrap_pyfunction!(evi2_compute, m)?)?;

    // Morphology
    m.add_function(wrap_pyfunction!(morph_erode, m)?)?;
    m.add_function(wrap_pyfunction!(morph_dilate, m)?)?;
    m.add_function(wrap_pyfunction!(morph_opening, m)?)?;
    m.add_function(wrap_pyfunction!(morph_closing, m)?)?;
    m.add_function(wrap_pyfunction!(morph_gradient, m)?)?;
    m.add_function(wrap_pyfunction!(morph_top_hat, m)?)?;
    m.add_function(wrap_pyfunction!(morph_black_hat, m)?)?;

    // Statistics
    m.add_function(wrap_pyfunction!(focal_mean, m)?)?;
    m.add_function(wrap_pyfunction!(focal_std, m)?)?;
    m.add_function(wrap_pyfunction!(focal_range, m)?)?;
    m.add_function(wrap_pyfunction!(focal_min, m)?)?;
    m.add_function(wrap_pyfunction!(focal_max, m)?)?;
    m.add_function(wrap_pyfunction!(focal_sum, m)?)?;
    m.add_function(wrap_pyfunction!(focal_median, m)?)?;

    // New Terrain
    m.add_function(wrap_pyfunction!(solar_radiation_compute, m)?)?;
    m.add_function(wrap_pyfunction!(surface_area_ratio_compute, m)?)?;
    m.add_function(wrap_pyfunction!(valley_depth_compute, m)?)?;
    m.add_function(wrap_pyfunction!(convergence_index_compute, m)?)?;
    m.add_function(wrap_pyfunction!(landform_classification_compute, m)?)?;
    m.add_function(wrap_pyfunction!(wind_exposure_compute, m)?)?;
    m.add_function(wrap_pyfunction!(contour_lines_compute, m)?)?;
    m.add_function(wrap_pyfunction!(cost_distance_compute, m)?)?;
    m.add_function(wrap_pyfunction!(feature_preserving_smoothing_compute, m)?)?;
    m.add_function(wrap_pyfunction!(gaussian_smoothing_compute, m)?)?;
    m.add_function(wrap_pyfunction!(log_transform_compute, m)?)?;
    m.add_function(wrap_pyfunction!(accumulation_zones_compute, m)?)?;
    m.add_function(wrap_pyfunction!(viewshed_xdraw_compute, m)?)?;
    m.add_function(wrap_pyfunction!(horizon_angle_map_compute, m)?)?;

    // New Hydrology
    m.add_function(wrap_pyfunction!(watershed_compute, m)?)?;
    m.add_function(wrap_pyfunction!(flow_accumulation_tfga_compute, m)?)?;
    m.add_function(wrap_pyfunction!(flow_accumulation_adaptive_mfd, m)?)?;
    m.add_function(wrap_pyfunction!(priority_flood_flat_compute, m)?)?;
    m.add_function(wrap_pyfunction!(strahler_order_compute, m)?)?;
    m.add_function(wrap_pyfunction!(flow_path_length_compute, m)?)?;

    // Classification
    m.add_function(wrap_pyfunction!(kmeans_compute, m)?)?;
    m.add_function(wrap_pyfunction!(isodata_compute, m)?)?;

    // Interpolation
    m.add_function(wrap_pyfunction!(idw_interpolation, m)?)?;
    m.add_function(wrap_pyfunction!(nearest_neighbor_interpolation, m)?)?;
    m.add_function(wrap_pyfunction!(natural_neighbor_interpolation, m)?)?;

    // Landscape Ecology
    m.add_function(wrap_pyfunction!(label_patches_compute, m)?)?;
    m.add_function(wrap_pyfunction!(shannon_diversity_compute, m)?)?;
    m.add_function(wrap_pyfunction!(simpson_diversity_compute, m)?)?;
    m.add_function(wrap_pyfunction!(patch_density_compute, m)?)?;
    m.add_function(wrap_pyfunction!(landscape_metrics_compute, m)?)?;

    // Texture
    m.add_function(wrap_pyfunction!(sobel_edge_compute, m)?)?;
    m.add_function(wrap_pyfunction!(laplacian_compute, m)?)?;
    m.add_function(wrap_pyfunction!(haralick_glcm_compute, m)?)?;

    // ML / Geospatial extraction & prediction
    m.add_function(wrap_pyfunction!(extract_at_points, m)?)?;
    m.add_function(wrap_pyfunction!(predict_raster, m)?)?;

    // Relief composite (RGBA bytes, not GeoTIFF)
    m.add_function(wrap_pyfunction!(relief_compute, m)?)?;

    // SAR water / flood mapping
    m.add_function(wrap_pyfunction!(sar_linear_to_db, m)?)?;
    m.add_function(wrap_pyfunction!(sar_db_to_linear, m)?)?;
    m.add_function(wrap_pyfunction!(sar_dual_pol_water_index, m)?)?;
    m.add_function(wrap_pyfunction!(sar_water_mask, m)?)?;
    m.add_function(wrap_pyfunction!(sar_lee_filter, m)?)?;

    // Excess topography
    m.add_function(wrap_pyfunction!(excess_topography_compute, m)?)?;

    // Energy-cone lahar inundation
    m.add_function(wrap_pyfunction!(energy_cone_compute, m)?)?;

    // LAHARZ inundation
    m.add_function(wrap_pyfunction!(laharz_compute, m)?)?;

    // Melton ruggedness ratio
    m.add_function(wrap_pyfunction!(melton_ruggedness_compute, m)?)?;

    // Fluvial toolkit
    m.add_function(wrap_pyfunction!(chi_compute, m)?)?;
    m.add_function(wrap_pyfunction!(ksn_compute, m)?)?;
    m.add_function(wrap_pyfunction!(knickpoints_compute, m)?)?;
    m.add_function(wrap_pyfunction!(concavity_compute, m)?)?;
    m.add_function(wrap_pyfunction!(divide_migration_compute, m)?)?;

    // Zonal statistics
    m.add_function(wrap_pyfunction!(zonal_statistics_compute, m)?)?;

    // Kriging
    m.add_function(wrap_pyfunction!(ordinary_kriging_interpolation, m)?)?;

    // Temporal: trend / Mann-Kendall
    m.add_function(wrap_pyfunction!(linear_trend_compute, m)?)?;
    m.add_function(wrap_pyfunction!(mann_kendall_compute, m)?)?;

    // Segmentation: SLIC / Felzenszwalb
    m.add_function(wrap_pyfunction!(slic_compute, m)?)?;
    m.add_function(wrap_pyfunction!(uncertainty_monte_carlo, m)?)?;
    m.add_function(wrap_pyfunction!(uncertainty_ensemble, m)?)?;
    m.add_function(wrap_pyfunction!(fit_dem_error, m)?)?;
    m.add_function(wrap_pyfunction!(felzenszwalb_compute, m)?)?;

    // Pansharpening
    m.add_function(wrap_pyfunction!(pansharpen_compute, m)?)?;

    // Cloud: remote COG reading + STAC search (feature = "cloud")
    #[cfg(feature = "cloud")]
    cloud::register(m)?;

    Ok(())
}
