//! Command line of popstrata.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use clap::Parser;

use popstrata::chain::{Chain, Phase};
use popstrata::config::Config;
use popstrata::genotypes::Genotypes;
use popstrata::groups::Groups;
use popstrata::report::{self, Summary, Trace};

/// Infers population structure and admixture from multilocus genotypes.
#[derive(Debug, Parser)]
#[command(version)]
struct Arguments {
    /// File with the settings of the run, in TOML.
    config: PathBuf,
    /// Replaces model.populations.
    #[arg(short = 'k', long)]
    populations: Option<usize>,
    /// Replaces run.seed.
    #[arg(long)]
    seed: Option<u64>,
    /// Replaces run.threads.
    #[arg(long)]
    threads: Option<usize>,
    /// Replaces output.directory. The path starts at the current folder.
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Does not show the progress.
    #[arg(short, long)]
    quiet: bool,
}

fn main() -> Result<()> {
    let arguments = Arguments::parse();
    let mut config = Config::read(&arguments.config)?;
    if let Some(populations) = arguments.populations {
        config.model.populations = populations;
    }
    if let Some(output) = arguments.output {
        config.output.directory = output;
    }
    config.run.seed = arguments.seed.or(config.run.seed);
    config.run.threads = arguments.threads.unwrap_or(config.run.threads);
    config.validate()?;
    rayon::ThreadPoolBuilder::new()
        .num_threads(config.run.threads)
        .build_global()
        .context("cannot start the threads")?;
    run(&config, arguments.quiet)
}

fn run(config: &Config, quiet: bool) -> Result<()> {
    let genotypes = Genotypes::read(&config.data.genotypes)?;
    let groups = match &config.data.groups {
        Some(path) => Groups::read(path, &genotypes.individuals)?,
        None => Groups::none(genotypes.individuals.len()),
    };
    // TOML has no integers above i64::MAX, and the seed goes to the summary.
    let seed = config.run.seed.unwrap_or_else(|| rand::random::<u64>() >> 1);

    let mut chain = Chain::new(&genotypes, &groups, config, seed)?;
    let mut summary = Summary::new(&chain);
    let mut trace = Trace::create(config, &chain, &groups)?;
    let total = config.run.burn_in + config.run.iterations;
    let mut shown = Instant::now();
    for iteration in 1..=total {
        let phase = Phase::of(iteration, config.run.burn_in);
        chain.step(phase);
        if phase == Phase::Sampling {
            summary.add(&chain);
        }
        if iteration % config.output.trace_every == 0 {
            trace.add(iteration, phase, &chain)?;
        }
        if !quiet && (shown.elapsed() > Duration::from_secs(2) || iteration == total) {
            shown = Instant::now();
            eprintln!(
                "{iteration}/{total} {}, ln likelihood {:.1}",
                phase.name(),
                chain.ln_likelihood()
            );
        }
    }
    trace.finish()?;
    report::write(&summary, &chain, &genotypes, &groups, config, seed)?;
    if !quiet {
        eprintln!("results in {}", config.output.directory.display());
    }
    Ok(())
}
