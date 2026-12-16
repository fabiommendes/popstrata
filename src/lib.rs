//! Bayesian inference of population structure from multilocus genotypes.
//!
//! The models come from Pritchard, Stephens and Donnelly (2000), Falush,
//! Stephens and Pritchard (2003) and Hubisz et al. (2009). `docs/model.md`
//! describes them and the sampler.

// The kernels index several arrays of the same size. An iterator over all of
// them is harder to read.
#![allow(clippy::needless_range_loop)]

pub mod ancestry;
pub mod batch;
pub mod chain;
pub mod cli;
pub mod config;
pub mod frequencies;
pub mod genotypes;
pub mod groups;
pub mod likelihood;
pub mod random;
pub mod report;
pub mod run;
pub mod special;
