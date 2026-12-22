pub mod classification;
pub mod clip;
#[cfg(feature = "ecw")]
pub mod ecw;
pub mod embeddings;
pub mod extract;
pub mod extract_patches;
#[cfg(feature = "flow")]
pub mod flow;
pub mod fluvial;
pub mod gfm_profiles;
pub mod hydrology;
pub mod imagery;
pub mod info;
pub mod interpolation;
pub mod landscape;
pub mod morphology;
pub mod mosaic;
pub mod provenance;
pub mod relief;
#[cfg(feature = "relief-3d")]
pub mod relief_3d;
pub mod segmentation;
#[cfg(feature = "server")]
pub mod serve;
// Pipeline workflows depend on STAC for input data acquisition; without
// the cloud feature there's no useful pipeline operation available, and
// compiling it triggers unresolved imports for super::stac. Gate the
// whole module to match cog/stac.
#[cfg(feature = "cloud")]
pub mod pipeline;
pub mod stac_writer;
pub mod statistics;
pub mod temporal;
pub mod terrain;
pub mod texture;
pub mod uncertainty;
pub mod uncertainty_blocks;
pub mod vector;
pub mod zarr_writer;

#[cfg(feature = "cloud")]
pub mod cog;
#[cfg(all(feature = "cloud", feature = "projections"))]
pub mod gem15;
#[cfg(feature = "cloud")]
pub mod stac;

#[cfg(all(feature = "cloud", feature = "projections"))]
pub mod lake_catchment;
#[cfg(feature = "projections")]
pub mod reproject;

#[cfg(feature = "ml")]
pub mod ml;

#[cfg(feature = "onnx")]
pub mod infer;
