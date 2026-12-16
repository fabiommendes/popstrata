//! Bayesian inference of population structure from multilocus genotypes.
//!
//! The models come from Pritchard, Stephens and Donnelly (2000), Falush,
//! Stephens and Pritchard (2003) and Hubisz et al. (2009). `docs/model.md`
//! describes them and the sampler.

pub mod ancestry;
pub mod chain;
pub mod config;
pub mod frequencies;
pub mod genotypes;
pub mod groups;
pub mod random;
pub mod report;
pub mod special;
