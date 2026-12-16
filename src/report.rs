//! Summaries of the samples and the files with the results.

use std::fs::{self, File};
use std::path::Path;

use anyhow::{Context, Result};
use serde::Serialize;

use crate::chain::{Chain, Phase};
use crate::config::{Ancestry, Config, GroupRole};
use crate::genotypes::Genotypes;
use crate::groups::Groups;

/// Bins of the histogram of each ancestry share.
const BINS: usize = 500;

/// Running summary of the samples of a chain.
#[derive(Debug)]
pub struct Summary {
    samples: u32,
    shares: Vec<f64>,
    /// Counts by individual, population and bin.
    histograms: Vec<u32>,
    frequencies: Vec<f64>,
    ancestral: Vec<f64>,
    origins: Vec<f64>,
    hyperparameters: Vec<f64>,
    ln_likelihood: f64,
    /// Sum of the squared deviations of the log likelihood.
    ln_likelihood_spread: f64,
}

impl Summary {
    pub fn new(chain: &Chain) -> Self {
        Self {
            samples: 0,
            shares: vec![0.0; chain.shares().len()],
            histograms: vec![0; chain.shares().len() * BINS],
            frequencies: vec![0.0; chain.frequencies().values().len()],
            ancestral: vec![0.0; chain.frequencies().ancestral().map_or(0, <[f64]>::len)],
            origins: vec![0.0; chain.origin_probabilities().len()],
            hyperparameters: vec![0.0; hyperparameters(chain).len()],
            ln_likelihood: 0.0,
            ln_likelihood_spread: 0.0,
        }
    }

    pub fn add(&mut self, chain: &Chain) {
        self.samples += 1;
        add(&mut self.shares, chain.shares());
        add(&mut self.frequencies, chain.frequencies().values());
        add(&mut self.ancestral, chain.frequencies().ancestral().unwrap_or(&[]));
        add(&mut self.origins, chain.origin_probabilities());
        add(&mut self.hyperparameters, &hyperparameters(chain));
        for (histogram, share) in
            self.histograms.as_chunks_mut::<BINS>().0.iter_mut().zip(chain.shares())
        {
            histogram[((share * BINS as f64) as usize).min(BINS - 1)] += 1;
        }
        let value = chain.ln_likelihood();
        let change = value - self.ln_likelihood;
        self.ln_likelihood += change / f64::from(self.samples);
        self.ln_likelihood_spread += change * (value - self.ln_likelihood);
    }

    /// Posterior mean of the share of each individual and population.
    pub fn shares(&self) -> Vec<f64> {
        self.mean(&self.shares)
    }

    /// Posterior mean of the frequency of each allele and population.
    pub fn frequencies(&self) -> Vec<f64> {
        self.mean(&self.frequencies)
    }

    /// Posterior mean of the ancestral frequencies. It is empty if the model does
    /// not have them.
    pub fn ancestral(&self) -> Vec<f64> {
        self.mean(&self.ancestral)
    }

    /// Posterior mean of each parameter, in the order of `hyperparameters`.
    pub fn hyperparameters(&self) -> Vec<f64> {
        self.mean(&self.hyperparameters)
    }

    /// Posterior mean of the probability of each possible origin.
    pub fn origins(&self) -> Vec<f64> {
        self.mean(&self.origins)
    }

    pub fn ln_likelihood_mean(&self) -> f64 {
        self.ln_likelihood
    }

    pub fn ln_likelihood_variance(&self) -> f64 {
        self.ln_likelihood_spread / f64::from(self.samples)
    }

    /// Rough estimate of the log probability of the data given the number of
    /// populations (Pritchard et al. 2000, equation 12).
    pub fn ln_evidence(&self) -> f64 {
        self.ln_likelihood_mean() - self.ln_likelihood_variance() / 2.0
    }

    /// Limits that leave the same probability at each side of the interval.
    pub fn interval(&self, cell: usize, probability: f64) -> (f64, f64) {
        let histogram = &self.histograms[cell * BINS..][..BINS];
        let tail = (1.0 - probability) / 2.0;
        (quantile(histogram, tail), quantile(histogram, 1.0 - tail))
    }

    fn mean(&self, sums: &[f64]) -> Vec<f64> {
        sums.iter().map(|sum| sum / f64::from(self.samples)).collect()
    }
}

fn add(sums: &mut [f64], values: &[f64]) {
    sums.iter_mut().zip(values).for_each(|(sum, value)| *sum += value);
}

/// Finds a quantile of values in the unit interval.
fn quantile(histogram: &[u32], probability: f64) -> f64 {
    let total: u32 = histogram.iter().sum();
    let target = probability * f64::from(total);
    let mut below = 0.0;
    for (bin, &count) in histogram.iter().enumerate() {
        let count = f64::from(count);
        if count > 0.0 && below + count >= target {
            return (bin as f64 + (target - below) / count) / histogram.len() as f64;
        }
        below += count;
    }
    1.0
}

/// All scalar parameters of the model, in the order of their names.
pub fn hyperparameters(chain: &Chain) -> Vec<f64> {
    [chain.ancestry_prior().hyperparameters().as_slice(), chain.frequencies().drift()].concat()
}

pub fn hyperparameter_names(
    chain: &Chain,
    populations: &[String],
    groups: &[String],
) -> Vec<String> {
    let mut names = chain.ancestry_prior().hyperparameter_names(populations, groups);
    if !chain.frequencies().drift().is_empty() {
        names.extend(populations.iter().map(|name| format!("drift.{name}")));
    }
    names
}

/// Names of the populations: the groups that they come from, if known.
pub fn population_names(config: &Config, groups: &Groups) -> Vec<String> {
    let known =
        if config.model.groups == GroupRole::Origin { groups.labels.as_slice() } else { &[] };
    (0..config.model.populations)
        .map(|i| known.get(i).cloned().unwrap_or_else(|| format!("population_{}", i + 1)))
        .collect()
}

//
// Files
//

/// The trace of the scalar parameters, written while the chain runs.
#[derive(Debug)]
pub struct Trace {
    writer: csv::Writer<File>,
}

impl Trace {
    pub fn create(config: &Config, chain: &Chain, groups: &Groups) -> Result<Self> {
        let directory = &config.output.directory;
        fs::create_dir_all(directory)
            .with_context(|| format!("cannot create {}", directory.display()))?;
        let mut writer = create(directory, "trace.csv")?;
        let populations = population_names(config, groups);
        let names = hyperparameter_names(chain, &populations, &groups.labels);
        let fixed = ["iteration", "phase", "ln_likelihood"].map(str::to_owned);
        writer.write_record(fixed.iter().chain(&names))?;
        Ok(Self { writer })
    }

    pub fn add(&mut self, iteration: u64, phase: Phase, chain: &Chain) -> Result<()> {
        let start = [
            iteration.to_string(),
            phase.name().to_owned(),
            format!("{:.3}", chain.ln_likelihood()),
        ];
        let values = hyperparameters(chain).into_iter().map(|value| format!("{value:.6}"));
        self.writer.write_record(start.into_iter().chain(values))?;
        Ok(())
    }

    pub fn finish(mut self) -> Result<()> {
        Ok(self.writer.flush()?)
    }
}

#[derive(Serialize)]
struct SummaryFile<'a> {
    version: &'a str,
    seed: u64,
    individuals: usize,
    loci: usize,
    ln_evidence: f64,
    ln_likelihood_mean: f64,
    ln_likelihood_variance: f64,
    /// Posterior means.
    parameters: toml::Table,
    settings: &'a Config,
}

/// Writes the result files in the output directory.
pub fn write(
    summary: &Summary,
    chain: &Chain,
    genotypes: &Genotypes,
    groups: &Groups,
    config: &Config,
    seed: u64,
) -> Result<()> {
    let directory = &config.output.directory;
    let populations = population_names(config, groups);
    write_ancestry(summary, genotypes, groups, config, &populations)?;
    write_frequencies(summary, genotypes, directory, &populations)?;
    if chain.origins().is_some() {
        write_origins(summary, chain, genotypes, groups, directory, &populations)?;
    }

    let names = hyperparameter_names(chain, &populations, &groups.labels);
    let values = summary.hyperparameters().into_iter().map(toml::Value::Float);
    let file = SummaryFile {
        version: env!("CARGO_PKG_VERSION"),
        seed,
        individuals: genotypes.individuals.len(),
        loci: genotypes.loci.len(),
        ln_evidence: summary.ln_evidence(),
        ln_likelihood_mean: summary.ln_likelihood_mean(),
        ln_likelihood_variance: summary.ln_likelihood_variance(),
        parameters: names.into_iter().zip(values).collect(),
        settings: config,
    };
    let path = directory.join("summary.toml");
    fs::write(&path, toml::to_string(&file)?)
        .with_context(|| format!("cannot write {}", path.display()))
}

fn write_ancestry(
    summary: &Summary,
    genotypes: &Genotypes,
    groups: &Groups,
    config: &Config,
    populations: &[String],
) -> Result<()> {
    // The share of an individual with a single ancestry is a probability, and
    // has no interval.
    let has_intervals = config.model.ancestry == Ancestry::Admixed;
    let mut writer = create(&config.output.directory, "ancestry.csv")?;
    let mut header = vec!["individual".to_owned(), "group".to_owned()];
    header.extend_from_slice(populations);
    if has_intervals {
        header.extend(populations.iter().flat_map(|p| [format!("{p}_low"), format!("{p}_high")]));
    }
    writer.write_record(&header)?;

    let shares = summary.shares();
    for (index, shares) in shares.chunks_exact(populations.len()).enumerate() {
        let mut row =
            vec![genotypes.individuals[index].clone(), group_of(groups, index).to_owned()];
        row.extend(shares.iter().map(|share| format!("{share:.5}")));
        if has_intervals {
            for population in 0..populations.len() {
                let cell = index * populations.len() + population;
                let (low, high) = summary.interval(cell, config.output.interval);
                row.extend([format!("{low:.4}"), format!("{high:.4}")]);
            }
        }
        writer.write_record(&row)?;
    }
    Ok(writer.flush()?)
}

fn write_frequencies(
    summary: &Summary,
    genotypes: &Genotypes,
    directory: &Path,
    populations: &[String],
) -> Result<()> {
    let mut writer = create(directory, "frequencies.csv")?;
    let ancestral = summary.ancestral();
    let mut header = vec!["locus".to_owned(), "allele".to_owned()];
    header.extend((!ancestral.is_empty()).then(|| "ancestral".to_owned()));
    header.extend_from_slice(populations);
    writer.write_record(&header)?;

    let frequencies = summary.frequencies();
    let alleles =
        genotypes.loci.iter().flat_map(|l| l.alleles.iter().map(move |allele| (&l.name, allele)));
    let rows = alleles.zip(frequencies.chunks_exact(populations.len()));
    for (index, ((locus, allele), frequencies)) in rows.enumerate() {
        let mut row = vec![locus.clone(), allele.clone()];
        row.extend(ancestral.get(index).into_iter().chain(frequencies).map(|f| format!("{f:.5}")));
        writer.write_record(&row)?;
    }
    Ok(writer.flush()?)
}

/// Writes one line for each possible origin of each individual with a home.
fn write_origins(
    summary: &Summary,
    chain: &Chain,
    genotypes: &Genotypes,
    groups: &Groups,
    directory: &Path,
    populations: &[String],
) -> Result<()> {
    let Some(origins) = chain.origins() else { return Ok(()) };
    let mut writer = create(directory, "origins.csv")?;
    writer.write_record([
        "individual",
        "group",
        "migrant_from",
        "generations_ago",
        "probability",
    ])?;
    let probabilities = summary.origins();
    for (index, probabilities) in probabilities.chunks_exact(origins.len()).enumerate() {
        let Some(home) = chain.home(index) else { continue };
        for (origin, probability) in origins.of(home).zip(probabilities) {
            let (from, generation) =
                origin.migrant.map_or(Default::default(), |(from, generation)| {
                    (populations[from].clone(), generation.to_string())
                });
            writer.write_record([
                genotypes.individuals[index].as_str(),
                group_of(groups, index),
                &from,
                &generation,
                &format!("{probability:.5}"),
            ])?;
        }
    }
    Ok(writer.flush()?)
}

fn create(directory: &Path, name: &str) -> Result<csv::Writer<File>> {
    let path = directory.join(name);
    let file = File::create(&path).with_context(|| format!("cannot write {}", path.display()))?;
    Ok(csv::Writer::from_writer(file))
}

fn group_of(groups: &Groups, individual: usize) -> &str {
    groups.members[individual].map_or("", |group| &groups.labels[group])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantiles_interpolate_inside_a_bin() {
        assert_eq!(quantile(&[0, 4, 0, 0], 0.5), 0.375);
        assert_eq!(quantile(&[1, 1, 1, 1], 0.25), 0.25);
        assert_eq!(quantile(&[0, 0, 0, 3], 1.0), 1.0);
    }
}
