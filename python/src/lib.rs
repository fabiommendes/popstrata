//! The compiled part of the Python package. `popstrata/__init__.py` has the
//! public functions.

use std::ffi::OsString;
use std::panic::resume_unwind;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::thread;
use std::time::Duration;

use anyhow::{Result, ensure};
use numpy::{IntoPyArray, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use popstrata::chain::Chain;
use popstrata::config::{Ancestry, Config};
use popstrata::genotypes::{Genotypes, Locus, MISSING};
use popstrata::groups::Groups;
use popstrata::{cli, report, run};

/// Time between two checks for Ctrl+C.
const PAUSE: Duration = Duration::from_millis(100);

/// Individual, source population of the migrant, generations and probability.
type OriginRow = (usize, Option<usize>, Option<u32>, f64);

/// The results as flat arrays. The Python code gives them a shape.
struct Results {
    ancestry: Vec<f64>,
    /// Pairs of limits. Empty if individuals have a single ancestry.
    intervals: Vec<f64>,
    /// By locus, allele and population.
    frequencies: Vec<f64>,
    /// By locus and allele. Empty if the model does not have them.
    ancestral: Vec<f64>,
    populations: Vec<String>,
    parameters: Vec<(String, f64)>,
    origins: Option<Vec<OriginRow>>,
    /// One column for each name.
    trace: Vec<(String, Vec<f64>)>,
    ln_evidence: f64,
    ln_likelihood: f64,
    ln_likelihood_variance: f64,
    seed: u64,
}

/// Allele codes by individual, locus and copy.
struct Input {
    codes: Vec<u8>,
    individuals: usize,
    loci: usize,
    ploidy: usize,
}

impl Input {
    /// The largest number of alleles of a locus, observed or not.
    fn num_alleles(&self) -> usize {
        self.codes.iter().filter(|&&x| x != MISSING).max().map_or(0, |&x| usize::from(x) + 1)
    }

    /// Creates the matrix, where the name of each allele is its code.
    fn into_genotypes(self) -> Result<Genotypes> {
        ensure!(self.num_alleles() > 0, "all genotypes are missing");
        let alleles: Vec<String> = (0..self.num_alleles()).map(|x| x.to_string()).collect();
        let names = |n: usize| (0..n).map(|x| x.to_string());
        let loci = names(self.loci).map(|name| Locus { name, alleles: alleles.clone() }).collect();
        Genotypes::new(names(self.individuals).collect(), loci, self.ploidy, self.codes)
    }
}

/// Runs the sampler. `after` gets the number of the iteration.
fn sample(
    input: Input,
    groups: &Groups,
    config: &Config,
    mut after: impl FnMut(u64) -> Result<()>,
) -> Result<Results> {
    config.validate()?;
    let num_alleles = input.num_alleles();
    let genotypes = input.into_genotypes()?;
    let seed = run::choose_seed(&config.run);
    let mut chain = Chain::new(&genotypes, groups, config, seed)?;

    let populations = report::population_names(config, groups);
    let names = report::hyperparameter_names(&chain, &populations, &groups.labels);
    let mut trace: Vec<(String, Vec<f64>)> = ["iteration".to_owned(), "ln_likelihood".to_owned()]
        .into_iter()
        .chain(names.iter().cloned())
        .map(|name| (name, Vec::new()))
        .collect();
    let summary = run::run(&mut chain, &config.run, |iteration, _, chain| {
        if iteration % config.output.trace_every == 0 {
            let values = [iteration as f64, chain.ln_likelihood()]
                .into_iter()
                .chain(report::hyperparameters(chain));
            trace.iter_mut().zip(values).for_each(|((_, column), value)| column.push(value));
        }
        after(iteration)
    })?;

    let ancestry = summary.shares();
    let intervals = match config.model.ancestry {
        Ancestry::Admixed => (0..ancestry.len())
            .flat_map(|cell| <[f64; 2]>::from(summary.interval(cell, config.output.interval)))
            .collect(),
        Ancestry::Single => Vec::new(),
    };
    let origins = chain.origins().map(|origins| {
        let probabilities = summary.origins();
        let rows = probabilities.chunks_exact(origins.len()).enumerate();
        rows.filter_map(|(index, row)| Some((index, chain.home(index)?, row)))
            .flat_map(|(index, home, row)| {
                origins.of(home).zip(row).map(move |(origin, &probability)| {
                    let (from, generations) = origin.migrant.unzip();
                    (index, from, generations, probability)
                })
            })
            .collect()
    });
    Ok(Results {
        ancestry,
        intervals,
        frequencies: by_code(&genotypes, num_alleles, &summary.frequencies()),
        ancestral: by_code(&genotypes, num_alleles, &summary.ancestral()),
        populations,
        parameters: names.into_iter().zip(summary.hyperparameters()).collect(),
        origins,
        trace,
        ln_evidence: summary.ln_evidence(),
        ln_likelihood: summary.ln_likelihood_mean(),
        ln_likelihood_variance: summary.ln_likelihood_variance(),
        seed,
    })
}

/// Moves the values of each observed allele to the position of its code. The
/// other alleles get zeros.
fn by_code(genotypes: &Genotypes, num_alleles: usize, values: &[f64]) -> Vec<f64> {
    if values.is_empty() {
        return Vec::new();
    }
    let width = values.len() / genotypes.num_alleles();
    let mut out = vec![0.0; genotypes.loci.len() * num_alleles * width];
    let alleles = genotypes.loci.iter().enumerate().flat_map(|(locus, x)| {
        x.alleles.iter().map(move |name| {
            locus * num_alleles + name.parse::<usize>().expect("the name is the code")
        })
    });
    for (cell, values) in alleles.zip(values.chunks_exact(width)) {
        out[cell * width..][..width].copy_from_slice(values);
    }
    out
}

/// Runs the sampler in other threads.
///
/// This thread waits without the lock of the interpreter. From time to time, it
/// checks for Ctrl+C and calls `progress` with the numbers of finished and of all
/// iterations.
#[pyfunction]
fn infer<'py>(
    py: Python<'py>,
    codes: PyReadonlyArray1<'py, u8>,
    shape: (usize, usize, usize),
    groups: Option<Vec<Option<String>>>,
    settings: &str,
    progress: Option<Py<PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let to_error = |error: anyhow::Error| PyValueError::new_err(format!("{error:#}"));
    let config: Config =
        serde_json::from_str(settings).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let (individuals, loci, ploidy) = shape;
    let groups = match groups {
        Some(groups) => Groups::new(&groups.iter().map(Option::as_deref).collect::<Vec<_>>()),
        None => Groups::none(individuals),
    };
    let input = Input { codes: codes.as_slice()?.to_vec(), individuals, loci, ploidy };
    let pool = run::start_threads(config.run.threads).map_err(to_error)?;

    let total = config.run.total();
    let show = |done: u64| {
        Python::attach(|py| {
            py.check_signals()?;
            progress.as_ref().map_or(Ok(()), |f| f.call1(py, (done, total)).map(drop))
        })
    };
    let finished = AtomicU64::new(0);
    let stop = AtomicBool::new(false);
    let results = py.detach(|| {
        thread::scope(|scope| {
            // The channel carries no message. It closes when the worker ends.
            let (open, closed) = channel::<()>();
            let worker = scope.spawn(|| {
                let _open = open;
                pool.install(|| {
                    sample(input, &groups, &config, |iteration| {
                        finished.store(iteration, Ordering::Relaxed);
                        ensure!(!stop.load(Ordering::Relaxed), "interrupted");
                        Ok(())
                    })
                })
            });
            let mut outcome = Ok(());
            while outcome.is_ok() && closed.recv_timeout(PAUSE) == Err(RecvTimeoutError::Timeout) {
                outcome = show(finished.load(Ordering::Relaxed));
            }
            stop.store(outcome.is_err(), Ordering::Relaxed);
            let results = worker.join().unwrap_or_else(|panic| resume_unwind(panic));
            outcome?;
            let results = results.map_err(to_error)?;
            show(total)?;
            PyResult::Ok(results)
        })
    })?;
    to_dict(py, results)
}

fn to_dict(py: Python<'_>, results: Results) -> PyResult<Bound<'_, PyDict>> {
    let trace = PyDict::new(py);
    for (name, column) in results.trace {
        trace.set_item(name, column.into_pyarray(py))?;
    }
    let out = PyDict::new(py);
    out.set_item("ancestry", results.ancestry.into_pyarray(py))?;
    out.set_item("intervals", results.intervals.into_pyarray(py))?;
    out.set_item("frequencies", results.frequencies.into_pyarray(py))?;
    out.set_item("ancestral", results.ancestral.into_pyarray(py))?;
    out.set_item("populations", results.populations)?;
    let parameters = PyDict::new(py);
    for (name, value) in results.parameters {
        parameters.set_item(name, value)?;
    }
    out.set_item("parameters", parameters)?;
    out.set_item("origins", results.origins)?;
    out.set_item("trace", trace)?;
    out.set_item("ln_evidence", results.ln_evidence)?;
    out.set_item("ln_likelihood", results.ln_likelihood)?;
    out.set_item("ln_likelihood_variance", results.ln_likelihood_variance)?;
    out.set_item("seed", results.seed)?;
    Ok(out)
}

/// Runs the command line program and returns its exit code.
#[pyfunction]
fn main(py: Python<'_>, arguments: Vec<OsString>) -> u8 {
    py.detach(|| cli::main(arguments))
}

#[pymodule]
fn _popstrata(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    module.add_function(wrap_pyfunction!(infer, module)?)?;
    module.add_function(wrap_pyfunction!(main, module)?)
}
