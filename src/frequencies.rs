//! Allele frequencies of the populations and their prior.

use std::ops::Range;

use rand::{Rng, RngExt};
use rayon::prelude::*;

use crate::batch::{LnRisingSum, ln_rising_each};
use crate::config::{self, FrequencyModel};
use crate::genotypes::Genotypes;
use crate::random::{Purpose, Step, accept, draw_dirichlet, normal, stream};

/// Loci in one unit of parallel work. The random streams depend on it.
const LOCI_PER_BLOCK: usize = 256;

/// A frequency is never zero, so that the likelihood is never zero. Smaller
/// values have the same effect as this one, which fits in a `f32`.
const SMALLEST: f64 = 1e-30;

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
    /// Alleles of all loci of the block.
    fn alleles(&self) -> Range<usize> {
        self.loci[0].start..self.loci[self.loci.len() - 1].end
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
        let starts = genotypes.offsets().iter().map(|&start| start as usize);
        let ends = starts.clone().skip(1).chain([total]);
        let loci: Vec<Range<usize>> = starts.zip(ends).map(|(start, end)| start..end).collect();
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
        let Self { populations, allele_prior, values, ancestral, blocks } = self;
        let populations = *populations;
        let values = split(values, blocks, populations);
        let Some(ancestral) = ancestral else {
            values.into_par_iter().enumerate().for_each(|(index, (block, values))| {
                let mut rng = stream(seed, Purpose::Loci, iteration, index);
                draw(&mut rng, block, counts, populations, |_, _| *allele_prior, values);
            });
            return;
        };

        let sizes: Vec<f64> = ancestral.drift.iter().copied().map(size_from_drift).collect();
        let prior = AncestralPrior { sizes, allele_prior: *allele_prior };
        let width = ancestral.step.width();
        let (accepted, proposals) = values
            .into_par_iter()
            .zip(split(&mut ancestral.values, blocks, 1))
            .enumerate()
            .map(|(index, ((block, values), (_, ancestral)))| {
                let mut rng = stream(seed, Purpose::Loci, iteration, index);
                let result = prior.update_block(&mut rng, block, counts, width, ancestral);
                let start = block.alleles().start;
                let shape = |allele: usize, population: usize| {
                    ancestral[allele - start] * prior.sizes[population]
                };
                draw(&mut rng, block, counts, populations, shape, values);
                result
            })
            .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        if adapting && proposals > 0 {
            ancestral.step.adapt(f64::from(accepted) / f64::from(proposals));
        }
    }
}

/// Draws the frequencies of all populations in a block.
///
/// `prior` gives the shape of the Dirichlet prior for an allele and a
/// population.
fn draw(
    rng: &mut impl Rng,
    block: &Block,
    counts: &[u32],
    populations: usize,
    prior: impl Fn(usize, usize) -> f64,
    mut values: &mut [f64],
) {
    let mut draw = Vec::new();
    for alleles in &block.loci {
        let locus;
        (locus, values) = values.split_at_mut(alleles.len() * populations);
        draw.resize(alleles.len(), 0.0);
        for population in 0..populations {
            let shapes = alleles.clone().map(|allele| {
                let count = counts[allele * populations + population];
                prior(allele, population) + f64::from(count)
            });
            draw_dirichlet(rng, shapes, &mut draw);
            for (allele, &value) in draw.iter().enumerate() {
                locus[allele * populations + population] = value.max(SMALLEST);
            }
        }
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

        // Given the ancestral frequencies, the populations are independent.
        // One pass over the loci is enough to update all of them.
        let proposals: Vec<f64> =
            drift.iter().zip(&*drift_steps).map(|(&x, step)| step.propose(&mut rng, x)).collect();
        // Below this value the population is the same as the ancestral.
        let is_valid = |drift: f64| (1e-12..1.0).contains(&drift);
        let ln_ratio = |block: &Block, population: usize| {
            let proposal = proposals[population];
            if !is_valid(proposal) {
                return 0.0;
            }
            let ln_probability = |size: f64| {
                let (mut alleles, mut loci) = (LnRisingSum::default(), LnRisingSum::default());
                for locus in &block.loci {
                    let mut total = 0;
                    for allele in locus.clone() {
                        let count = counts[allele * populations + population];
                        alleles.add(values[allele] * size, count);
                        total += count;
                    }
                    loci.add(size, total);
                }
                alleles.finish() - loci.finish()
            };
            ln_probability(size_from_drift(proposal))
                - ln_probability(size_from_drift(drift[population]))
        };
        let of_blocks: Vec<Vec<f64>> = blocks
            .par_iter()
            .map(|block| (0..populations).map(|population| ln_ratio(block, population)).collect())
            .collect();

        for (population, (drift, step)) in drift.iter_mut().zip(drift_steps).enumerate() {
            let proposal = proposals[population];
            let ln_ratio = if is_valid(proposal) {
                (*prior_shape - 1.0) * (proposal / *drift).ln() - *prior_rate * (proposal - *drift)
                    + of_blocks.iter().map(|block| block[population]).sum::<f64>()
            } else {
                f64::NEG_INFINITY
            };
            step.decide(&mut rng, drift, proposal, adapting, ln_ratio);
        }
    }
}

/// What the update of the ancestral frequencies reads.
#[derive(Debug)]
struct AncestralPrior {
    /// Total of the Dirichlet shapes of each population.
    sizes: Vec<f64>,
    allele_prior: f64,
}

/// A proposal to move some frequency between two alleles of a locus.
#[derive(Clone, Copy, Debug)]
struct Move {
    /// The alleles that lose and gain, as positions in the block.
    alleles: [usize; 2],
    old: [f64; 2],
    new: [f64; 2],
}

impl AncestralPrior {
    /// Moves some frequency between random pairs of alleles of each locus.
    ///
    /// It returns the number of accepted moves and of proposals.
    fn update_block(
        &self,
        rng: &mut impl Rng,
        block: &Block,
        counts: &[u32],
        width: f64,
        values: &mut [f64],
    ) -> (u32, u32) {
        let start = block.alleles().start;
        let most_alleles = block.loci.iter().map(Range::len).max().unwrap_or(0);
        let (mut accepted, mut proposals) = (0, 0);
        let mut moves = Vec::with_capacity(block.loci.len());
        // Each round has one move of each locus, so that they are independent.
        for round in 1..most_alleles {
            moves.clear();
            for locus in block.loci.iter().filter(|locus| locus.len() > round) {
                let (from, to) = draw_pair(rng, locus.len());
                let alleles = [from, to].map(|allele| locus.start - start + allele);
                let change = width * normal(rng);
                let old = alleles.map(|allele| values[allele]);
                let new = [old[0] - change, old[1] + change];
                proposals += 1;
                if new[0] > 0.0 && new[1] > 0.0 {
                    moves.push(Move { alleles, old, new });
                }
            }
            for (step, ln_ratio) in moves.iter().zip(self.ln_ratios(&moves, counts, start)) {
                if accept(rng, ln_ratio) {
                    values[step.alleles[0]] = step.new[0];
                    values[step.alleles[1]] = step.new[1];
                    accepted += 1;
                }
            }
        }
        (accepted, proposals)
    }

    fn ln_ratios(&self, moves: &[Move], counts: &[u32], start: usize) -> Vec<f64> {
        let populations = self.sizes.len();
        let mut ln_ratios: Vec<f64> = if self.allele_prior == 1.0 {
            vec![0.0; moves.len()]
        } else {
            let ln_prior = |x: [f64; 2]| (self.allele_prior - 1.0) * (x[0].ln() + x[1].ln());
            moves.iter().map(|step| ln_prior(step.new) - ln_prior(step.old)).collect()
        };
        let mut shapes = vec![0.0; moves.len()];
        let mut copies = vec![0.0; moves.len()];
        let mut terms = vec![0.0; moves.len()];
        for (population, size) in self.sizes.iter().enumerate() {
            for side in 0..2 {
                for (copies, step) in copies.iter_mut().zip(moves) {
                    let allele = start + step.alleles[side];
                    *copies = f64::from(counts[allele * populations + population]);
                }
                for (sign, is_new) in [(1.0, true), (-1.0, false)] {
                    for (shape, step) in shapes.iter_mut().zip(moves) {
                        *shape = size * if is_new { step.new[side] } else { step.old[side] };
                    }
                    ln_rising_each(&shapes, &copies, &mut terms);
                    ln_ratios.iter_mut().zip(&terms).for_each(|(sum, term)| *sum += sign * term);
                }
            }
        }
        ln_ratios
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
        let (part, rest) = values.split_at_mut(block.alleles().len() * per_allele);
        parts.push((block, part));
        values = rest;
    }
    parts
}
