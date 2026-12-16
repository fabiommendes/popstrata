//! Allele frequencies of the populations and their prior.

use std::ops::Range;

use rand::{Rng, RngExt};
use rayon::prelude::*;

use crate::config::{self, FrequencyModel};
use crate::genotypes::Genotypes;
use crate::random::{Purpose, Step, accept, draw_dirichlet, normal, stream};
use crate::special::ln_rising;

/// Loci in one unit of parallel work. The random streams depend on it.
const LOCI_PER_BLOCK: usize = 256;

/// A frequency is never zero, so that the likelihood is never zero.
const SMALLEST: f64 = 1e-100;

#[derive(Clone, Debug)]
pub struct Frequencies {
    populations: usize,
    allele_prior: f64,
    /// Frequencies by allele and population. The alleles of all loci are in
    /// sequence.
    values: Vec<f64>,
    ancestral: Option<Ancestral>,
    blocks: Vec<Block>,
}

/// The ancestral population of the correlated model.
#[derive(Clone, Debug)]
struct Ancestral {
    values: Vec<f64>,
    step: Step,
    /// Drift of each population since it left the ancestral one.
    drift: Vec<f64>,
    drift_steps: Vec<Step>,
    prior_shape: f64,
    prior_rate: f64,
}

#[derive(Clone, Debug)]
struct Block {
    /// Alleles of each locus, as positions in the list of all alleles.
    loci: Vec<Range<usize>>,
}

impl Block {
    fn alleles(&self) -> usize {
        self.loci.iter().map(Range::len).sum()
    }
}

impl Frequencies {
    pub fn new(
        genotypes: &Genotypes,
        populations: usize,
        model: FrequencyModel,
        settings: &config::Frequencies,
    ) -> Self {
        let total = genotypes.num_alleles();
        let ends = genotypes.offsets().iter().skip(1).copied().chain([total]);
        let loci: Vec<Range<usize>> =
            genotypes.offsets().iter().zip(ends).map(|(&start, end)| start..end).collect();
        let ancestral = (model == FrequencyModel::Correlated)
            .then(|| Ancestral::new(&genotypes.allele_counts(), &loci, populations, settings));
        Self {
            populations,
            allele_prior: settings.allele_prior,
            values: vec![0.0; total * populations],
            ancestral,
            blocks: loci.chunks(LOCI_PER_BLOCK).map(|loci| Block { loci: loci.to_vec() }).collect(),
        }
    }

    /// Frequencies by allele and population.
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    pub fn ancestral(&self) -> Option<&[f64]> {
        self.ancestral.as_ref().map(|ancestral| ancestral.values.as_slice())
    }

    pub fn drift(&self) -> &[f64] {
        self.ancestral.as_ref().map_or(&[], |ancestral| &ancestral.drift)
    }

    /// Updates the drift of the populations, given the same counts as `update`.
    pub fn update_drift(&mut self, counts: &[u32], seed: u64, iteration: u64, adapting: bool) {
        if let Some(ancestral) = &mut self.ancestral {
            ancestral.update_drift(counts, &self.blocks, seed, iteration, adapting);
        }
    }

    /// Updates the ancestral and the population frequencies, given the number of copies of
    /// each allele that come from each population.
    ///
    /// The updates of the prior integrate the frequencies out. They mix better
    /// than updates that depend on the current frequencies, as the drift and
    /// the frequencies are strongly correlated.
    pub fn update(&mut self, counts: &[u32], seed: u64, iteration: u64, adapting: bool) {
        if let Some(ancestral) = &mut self.ancestral {
            ancestral.update_values(
                counts,
                &self.blocks,
                self.allele_prior,
                seed,
                iteration,
                adapting,
            );
        }
        self.draw(counts, seed, iteration);
    }

    fn draw(&mut self, counts: &[u32], seed: u64, iteration: u64) {
        let populations = self.populations;
        let ancestral = self.ancestral.as_ref();
        let sizes: Vec<f64> = self
            .ancestral
            .iter()
            .flat_map(|a| a.drift.iter().copied().map(size_from_drift))
            .collect();
        let blocks = split(&mut self.values, &self.blocks, populations);
        blocks.into_par_iter().enumerate().for_each(|(index, (block, mut values))| {
            // The blocks of `update_values` use the even units.
            let mut rng = stream(seed, Purpose::Loci, iteration, 2 * index + 1);
            let mut draw = Vec::new();
            for alleles in &block.loci {
                let locus;
                (locus, values) = values.split_at_mut(alleles.len() * populations);
                draw.resize(alleles.len(), 0.0);
                for population in 0..populations {
                    let shapes = alleles.clone().map(|allele| {
                        let prior = ancestral.map_or(self.allele_prior, |ancestral| {
                            ancestral.values[allele] * sizes[population]
                        });
                        prior + f64::from(counts[allele * populations + population])
                    });
                    draw_dirichlet(&mut rng, shapes, &mut draw);
                    for (allele, &value) in draw.iter().enumerate() {
                        locus[allele * populations + population] = value.max(SMALLEST);
                    }
                }
            }
        });
    }
}

impl Ancestral {
    fn new(
        counts: &[u32],
        loci: &[Range<usize>],
        populations: usize,
        settings: &config::Frequencies,
    ) -> Self {
        let mut values = Vec::with_capacity(counts.len());
        for alleles in loci {
            let counts = &counts[alleles.clone()];
            let total = counts.iter().sum::<u32>() as f64 + counts.len() as f64;
            values.extend(counts.iter().map(|&count| (f64::from(count) + 1.0) / total));
        }
        let variance = settings.drift_sd.powi(2);
        Self {
            values,
            step: Step::new(0.05),
            drift: vec![settings.drift_mean; populations],
            drift_steps: vec![Step::new(0.5); populations],
            prior_shape: settings.drift_mean.powi(2) / variance,
            prior_rate: settings.drift_mean / variance,
        }
    }

    fn update_drift(
        &mut self,
        counts: &[u32],
        blocks: &[Block],
        seed: u64,
        iteration: u64,
        adapting: bool,
    ) {
        let mut rng = stream(seed, Purpose::Priors, iteration, 1);
        let populations = self.drift.len();
        let Self { values, drift, drift_steps, prior_shape, prior_rate, .. } = self;
        for (population, (drift, step)) in drift.iter_mut().zip(drift_steps).enumerate() {
            let ln_density = |drift: f64| {
                // Below this value the population is the same as the ancestral.
                if !(1e-12..1.0).contains(&drift) {
                    return f64::NEG_INFINITY;
                }
                let size = size_from_drift(drift);
                let of_locus = |alleles: &Range<usize>| {
                    let mut total = 0;
                    let mut sum = 0.0;
                    for allele in alleles.clone() {
                        let count = counts[allele * populations + population];
                        sum += ln_rising(values[allele] * size, count);
                        total += count;
                    }
                    sum - ln_rising(size, total)
                };
                let of_blocks: Vec<f64> =
                    blocks.par_iter().map(|b| b.loci.iter().map(of_locus).sum()).collect();
                (*prior_shape - 1.0) * drift.ln() - *prior_rate * drift
                    + of_blocks.iter().sum::<f64>()
            };
            step.walk(&mut rng, drift, adapting, ln_density);
        }
    }

    /// Moves some frequency between two random alleles of each locus.
    fn update_values(
        &mut self,
        counts: &[u32],
        blocks: &[Block],
        allele_prior: f64,
        seed: u64,
        iteration: u64,
        adapting: bool,
    ) {
        let populations = self.drift.len();
        let sizes: Vec<f64> = self.drift.iter().copied().map(size_from_drift).collect();
        let width = self.step.width();
        let update_block = |(index, (block, mut values)): (usize, (&Block, &mut [f64]))| {
            let mut rng = stream(seed, Purpose::Loci, iteration, 2 * index);
            let (mut accepted, mut proposals) = (0_u32, 0_u32);
            for alleles in &block.loci {
                let locus;
                (locus, values) = values.split_at_mut(alleles.len());
                for _ in 1..alleles.len() {
                    let (from, to) = draw_pair(&mut rng, alleles.len());
                    let change = width * normal(&mut rng);
                    let (old_from, old_to) = (locus[from], locus[to]);
                    let (new_from, new_to) = (old_from - change, old_to + change);
                    proposals += 1;
                    if new_from <= 0.0 || new_to <= 0.0 {
                        continue;
                    }
                    let mut ln_ratio = (allele_prior - 1.0)
                        * (new_from.ln() + new_to.ln() - old_from.ln() - old_to.ln());
                    for (population, size) in sizes.iter().enumerate() {
                        let count =
                            |allele| counts[(alleles.start + allele) * populations + population];
                        let (count_from, count_to) = (count(from), count(to));
                        ln_ratio += ln_rising(size * new_from, count_from)
                            - ln_rising(size * old_from, count_from)
                            + ln_rising(size * new_to, count_to)
                            - ln_rising(size * old_to, count_to);
                    }
                    if accept(&mut rng, ln_ratio) {
                        (locus[from], locus[to]) = (new_from, new_to);
                        accepted += 1;
                    }
                }
            }
            (accepted, proposals)
        };
        let (accepted, proposals) = split(&mut self.values, blocks, 1)
            .into_par_iter()
            .enumerate()
            .map(update_block)
            .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        if adapting && proposals > 0 {
            self.step.adapt(f64::from(accepted) / f64::from(proposals));
        }
    }
}

/// Total of the Dirichlet shapes of a population with this drift.
fn size_from_drift(drift: f64) -> f64 {
    (1.0 - drift) / drift
}

/// Draws two different indices below `n`.
pub fn draw_pair(rng: &mut impl Rng, n: usize) -> (usize, usize) {
    let first = rng.random_range(0..n);
    let second = rng.random_range(0..n - 1);
    (first, second + usize::from(second >= first))
}

/// Splits values by allele in one slice for each block.
fn split<'a>(
    mut values: &'a mut [f64],
    blocks: &'a [Block],
    per_allele: usize,
) -> Vec<(&'a Block, &'a mut [f64])> {
    let mut parts = Vec::with_capacity(blocks.len());
    for block in blocks {
        let (part, rest) = values.split_at_mut(block.alleles() * per_allele);
        parts.push((block, part));
        values = rest;
    }
    parts
}
