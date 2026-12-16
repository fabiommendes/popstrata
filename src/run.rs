//! A complete run of the chain, shared by the program and the Python package.

use anyhow::{Context, Result};
use rayon::ThreadPool;

use crate::chain::{Chain, Phase};
use crate::config::Run;
use crate::report::Summary;

/// Runs all iterations and summarizes the samples.
///
/// It calls `after` at the end of each iteration, and stops at its first error.
pub fn run(
    chain: &mut Chain,
    config: &Run,
    mut after: impl FnMut(u64, Phase, &Chain) -> Result<()>,
) -> Result<Summary> {
    let mut summary = Summary::new(chain);
    for iteration in 1..=config.total() {
        let phase = Phase::of(iteration, config.burn_in);
        chain.step(phase);
        if phase == Phase::Sampling {
            summary.add(chain);
        }
        after(iteration, phase, chain)?;
    }
    Ok(summary)
}

/// The seed of the settings, or a random one.
pub fn choose_seed(config: &Run) -> u64 {
    // TOML has no integers above i64::MAX, and the seed goes to the summary.
    config.seed.unwrap_or_else(|| rand::random::<u64>() >> 1)
}

/// Starts the threads of a run. Zero uses all processors.
pub fn start_threads(number: usize) -> Result<ThreadPool> {
    rayon::ThreadPoolBuilder::new().num_threads(number).build().context("cannot start the threads")
}
