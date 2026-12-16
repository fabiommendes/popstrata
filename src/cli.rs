//! Command line of popstrata.

use std::ffi::OsString;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::Result;
use clap::Parser;

use crate::chain::Chain;
use crate::config::Config;
use crate::genotypes::Genotypes;
use crate::groups::Groups;
use crate::report::{self, Trace};
use crate::run;

/// Infers population structure and admixture from multilocus genotypes.
#[derive(Debug, Parser)]
#[command(name = "popstrata", version)]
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

/// Runs the program with the given arguments, which start with its name.
///
/// It shows the errors and returns the exit code.
pub fn main(arguments: impl IntoIterator<Item = OsString>) -> u8 {
    let arguments = match Arguments::try_parse_from(arguments) {
        Ok(arguments) => arguments,
        Err(message) => {
            // It is also the help or the version. There is nothing to do if the
            // output is closed.
            let _ = message.print();
            return u8::try_from(message.exit_code()).unwrap_or(1);
        }
    };
    match run(arguments) {
        Ok(()) => 0,
        Err(error) => {
            eprintln!("Error: {error:?}");
            1
        }
    }
}

fn run(arguments: Arguments) -> Result<()> {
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
    run::start_threads(config.run.threads)?.install(|| infer(&config, arguments.quiet))
}

fn infer(config: &Config, quiet: bool) -> Result<()> {
    let genotypes = Genotypes::read(&config.data.genotypes)?;
    let groups = match &config.data.groups {
        Some(path) => Groups::read(path, &genotypes.individuals)?,
        None => Groups::none(genotypes.individuals.len()),
    };
    let seed = run::choose_seed(&config.run);
    let mut chain = Chain::new(&genotypes, &groups, config, seed)?;
    let mut trace = Trace::create(config, &chain, &groups)?;
    let total = config.run.total();
    let mut shown = Instant::now();
    let summary = run::run(&mut chain, &config.run, |iteration, phase, chain| {
        if iteration % config.output.trace_every == 0 {
            trace.add(iteration, phase, chain)?;
        }
        if !quiet && (shown.elapsed() > Duration::from_secs(2) || iteration == total) {
            shown = Instant::now();
            eprintln!(
                "{iteration}/{total} {}, ln likelihood {:.1}",
                phase.name(),
                chain.ln_likelihood()
            );
        }
        Ok(())
    })?;
    trace.finish()?;
    report::write(&summary, &chain, &genotypes, &groups, config, seed)?;
    if !quiet {
        eprintln!("results in {}", config.output.directory.display());
    }
    Ok(())
}
