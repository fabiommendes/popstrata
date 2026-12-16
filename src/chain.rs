//! The Markov chain that samples the parameters of the model.

use anyhow::{Result, ensure};
use rand::{Rng, RngExt};
use rayon::prelude::*;

use crate::ancestry::{AncestryPrior, Members};
use crate::config::{Config, GroupRole, LearnFrom};
use crate::frequencies::Frequencies;
use crate::genotypes::{Genotypes, MISSING};
use crate::groups::Groups;
use crate::random::{Purpose, accept, draw_dirichlet, draw_index, normalize_ln, stream};
use crate::special::LnProduct;

/// Iterations between two attempts to replace the whole ancestry of the
/// admixed individuals. It lets them jump between populations.
const JUMP_EVERY: u64 = 10;

/// Part of the run that an iteration belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// The parameters of the priors keep their starting values.
    ///
    /// The chain starts without any structure. If the priors adjust to this
    /// state, they hide the structure of the data and the chain gets stuck.
    WarmUp,
    /// The width of the proposals adapts.
    BurnIn,
    Sampling,
}

impl Phase {
    /// The first half of the burn-in is the warm-up.
    pub fn of(iteration: u64, burn_in: u64) -> Self {
        if iteration <= burn_in / 2 {
            Self::WarmUp
        } else if iteration <= burn_in {
            Self::BurnIn
        } else {
            Self::Sampling
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::WarmUp => "warm-up",
            Self::BurnIn => "burn-in",
            Self::Sampling => "sampling",
        }
    }
}

#[derive(Debug)]
pub struct Chain<'a> {
    genotypes: &'a Genotypes,
    populations: usize,
    seed: u64,
    iteration: u64,
    ancestry_prior: AncestryPrior,
    frequencies: Frequencies,
    origins: Option<Origins>,
    members: Members,
    individuals: Vec<Individual>,
    /// Copies of each allele (row) that come from each population (column).
    allele_copies: Vec<u32>,
    /// Copies of each individual (row) that come from each population
    /// (column). In the single ancestry model it is one or zero.
    copies: Vec<u32>,
    shares: Vec<f64>,
    origin_probabilities: Vec<f64>,
    ln_likelihoods: Vec<f64>,
}

/// What the groups say about one individual.
#[derive(Clone, Copy, Debug)]
struct Individual {
    /// Group that adjusts the prior of the ancestry.
    hint: Option<usize>,
    /// Population that the individual comes from, unless it is a migrant.
    home: Option<usize>,
    /// If the allele frequencies are estimated from this individual.
    informative: bool,
}

/// The possible ancestries of an individual with a known home.
#[derive(Clone, Debug)]
pub struct Origins {
    migration_rate: f64,
    generations: u32,
    populations: usize,
}

/// One possible ancestry of an individual with a known home.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Origin {
    /// Population that the migrant came from, and how many generations ago.
    pub migrant: Option<(usize, u32)>,
    /// Share of the genome that comes from the migrant.
    pub share: f64,
    pub prior: f64,
}

impl Origins {
    /// Number of possible ancestries.
    pub fn len(&self) -> usize {
        1 + (self.populations - 1) * (self.generations as usize + 1)
    }

    pub fn is_empty(&self) -> bool {
        false
    }

    /// Lists the ancestries of an individual from `home`: no migrants first,
    /// then one migrant for each generation and population.
    pub fn of(&self, home: usize) -> impl Iterator<Item = Origin> + '_ {
        // There are 2^t ancestors in generation t, and any of them could be
        // the migrant.
        let weights =
            (self.populations - 1) as f64 * f64::from((1_u32 << (self.generations + 1)) - 1);
        let no_migrant = Origin { migrant: None, share: 0.0, prior: 1.0 - self.migration_rate };
        let migrants = (0..=self.generations).flat_map(move |generation| {
            let others = (0..self.populations).filter(move |&other| other != home);
            others.map(move |other| {
                let ancestors = f64::from(1_u32 << generation);
                Origin {
                    migrant: Some((other, generation)),
                    share: 1.0 / ancestors,
                    prior: self.migration_rate * ancestors / weights,
                }
            })
        });
        std::iter::once(no_migrant).chain(migrants)
    }
}

impl<'a> Chain<'a> {
    pub fn new(
        genotypes: &'a Genotypes,
        groups: &Groups,
        config: &Config,
        seed: u64,
    ) -> Result<Self> {
        let populations = config.model.populations;
        let count = genotypes.individuals.len();
        let role = config.model.groups;
        if role == GroupRole::Origin {
            ensure!(
                groups.labels.len() <= populations,
                "there are {} groups, but only {populations} populations",
                groups.labels.len()
            );
            ensure!(
                genotypes.ploidy <= 2,
                "groups can be the origin of their members only in haploid and diploid data"
            );
        }
        let individuals: Vec<Individual> = groups
            .members
            .iter()
            .map(|&group| Individual {
                hint: group.filter(|_| role == GroupRole::Hint),
                home: group.filter(|_| role == GroupRole::Origin),
                informative: config.frequencies.learn_from == LearnFrom::Everyone
                    || group.is_some(),
            })
            .collect();

        let hints = if role == GroupRole::Hint { groups.labels.len() } else { 0 };
        let mut members = Members { ungrouped: Vec::new(), groups: vec![Vec::new(); hints] };
        for (index, individual) in individuals.iter().enumerate() {
            match individual {
                Individual { home: Some(_), .. } => {}
                Individual { hint: Some(group), .. } => members.groups[*group].push(index),
                _ => members.ungrouped.push(index),
            }
        }

        let ancestry_prior = AncestryPrior::new(config, &members);
        let origins = (role == GroupRole::Origin).then_some(Origins {
            migration_rate: if populations == 1 { 0.0 } else { config.origin.migration_rate },
            generations: match ancestry_prior {
                AncestryPrior::Admixed(_) => config.origin.generations,
                // A descendant of a migrant is admixed.
                AncestryPrior::Single(_) => 0,
            },
            populations,
        });
        let per_individual = origins.as_ref().map_or(0, Origins::len);
        let mut chain = Self {
            genotypes,
            populations,
            seed,
            iteration: 0,
            ancestry_prior,
            frequencies: Frequencies::new(
                genotypes,
                populations,
                config.model.frequencies,
                &config.frequencies,
            ),
            origins,
            members,
            individuals,
            allele_copies: vec![0; genotypes.num_alleles() * populations],
            copies: vec![0; count * populations],
            shares: vec![0.0; count * populations],
            origin_probabilities: vec![0.0; count * per_individual],
            ln_likelihoods: vec![0.0; count],
        };
        chain.start();
        Ok(chain)
    }

    /// Gives random sources to all allele copies.
    fn start(&mut self) {
        let is_single = matches!(self.ancestry_prior, AncestryPrior::Single(_));
        let populations = self.populations;
        for (index, individual) in self.individuals.iter().enumerate() {
            let mut rng = stream(self.seed, Purpose::Start, 0, index);
            let mut shares = vec![1.0 / populations as f64; populations];
            let fixed = match individual.home {
                None if is_single => Some(rng.random_range(0..populations)),
                home => home,
            };
            if let Some(population) = fixed {
                shares.fill(0.0);
                shares[population] = 1.0;
            }
            let uniform = vec![1.0; self.allele_copies.len()];
            let copies = &mut self.copies[index * populations..][..populations];
            let sources =
                Sources { genotypes: self.genotypes, populations, index, frequencies: &uniform };
            sources.draw(
                &mut rng,
                &shares,
                copies,
                individual.informative.then_some(&mut self.allele_copies),
            );
            if is_single {
                copies.iter_mut().for_each(|n| *n = u32::from(*n > 0));
            }
        }
    }

    /// Runs one iteration.
    pub fn step(&mut self, phase: Phase) {
        self.iteration += 1;
        let adapting = phase != Phase::Sampling;
        let (seed, iteration) = (self.seed, self.iteration);
        let mut rng = stream(seed, Purpose::Priors, iteration, 0);
        if phase != Phase::WarmUp {
            self.ancestry_prior.update(&mut rng, &self.copies, &self.members, adapting);
            self.frequencies.update_drift(&self.allele_copies, seed, iteration, adapting);
        }
        self.frequencies.update(&self.allele_copies, seed, iteration, adapting);
        self.update_individuals();
    }

    fn update_individuals(&mut self) {
        let Self { genotypes, populations, seed, iteration, .. } = *self;
        let context = Context {
            genotypes,
            frequencies: self.frequencies.values(),
            ancestry_prior: &self.ancestry_prior,
            origins: self.origins.as_ref(),
            jump: iteration.is_multiple_of(JUMP_EVERY),
        };
        let individuals = &self.individuals;
        let per_individual = self.origins.as_ref().map_or(0, Origins::len);
        // Several blocks for each thread, as some processors can be busy.
        let blocks = match rayon::current_num_threads() {
            1 => 1,
            threads => 4 * threads,
        };
        let block = individuals.len().div_ceil(blocks);
        // `par_chunks` does not accept empty chunks.
        let mut no_origins = vec![0.0; if per_individual == 0 { individuals.len() } else { 0 }];
        let (origin_probabilities, per_individual) = match per_individual {
            0 => (&mut no_origins, 1),
            n => (&mut self.origin_probabilities, n),
        };
        let cells = self.allele_copies.len();

        let parts: Vec<Vec<u32>> = self
            .copies
            .par_chunks_mut(block * populations)
            .zip(self.shares.par_chunks_mut(block * populations))
            .zip(origin_probabilities.par_chunks_mut(block * per_individual))
            .zip(self.ln_likelihoods.par_chunks_mut(block))
            .enumerate()
            .map(|(part, (((copies, shares), origins), ln_likelihoods))| {
                let mut allele_copies = vec![0; cells];
                let rows = copies
                    .chunks_exact_mut(populations)
                    .zip(shares.chunks_exact_mut(populations))
                    .zip(origins.chunks_exact_mut(per_individual))
                    .zip(ln_likelihoods);
                for (position, (((copies, shares), origins), ln_likelihood)) in rows.enumerate() {
                    let index = part * block + position;
                    let individual = individuals[index];
                    let mut rng = stream(seed, Purpose::Individuals, iteration, index);
                    let allele_copies = individual.informative.then_some(&mut allele_copies);
                    *ln_likelihood = context.update(
                        &mut rng,
                        index,
                        individual,
                        copies,
                        shares,
                        origins,
                        allele_copies.map(Vec::as_mut_slice),
                    );
                }
                allele_copies
            })
            .collect();

        self.allele_copies.par_iter_mut().with_min_len(4096).enumerate().for_each(|(cell, sum)| {
            *sum = parts.iter().map(|part| part[cell]).sum();
        });
    }

    /// Share of the genome of each individual (row) that comes from each
    /// population (column).
    ///
    /// In the single ancestry model, it is the probability that the individual
    /// comes from the population.
    pub fn shares(&self) -> &[f64] {
        &self.shares
    }

    /// Probability of each possible ancestry of each individual, or all zeros
    /// if the individual has no known home.
    pub fn origin_probabilities(&self) -> &[f64] {
        &self.origin_probabilities
    }

    pub fn origins(&self) -> Option<&Origins> {
        self.origins.as_ref()
    }

    /// Population that each individual comes from, if its group says it.
    pub fn home(&self, individual: usize) -> Option<usize> {
        self.individuals[individual].home
    }

    pub fn frequencies(&self) -> &Frequencies {
        &self.frequencies
    }

    pub fn ancestry_prior(&self) -> &AncestryPrior {
        &self.ancestry_prior
    }

    /// Log probability of the genotypes given the frequencies and ancestries.
    pub fn ln_likelihood(&self) -> f64 {
        self.ln_likelihoods.iter().sum()
    }
}

/// What the update of one individual reads from the chain.
struct Context<'a> {
    genotypes: &'a Genotypes,
    frequencies: &'a [f64],
    ancestry_prior: &'a AncestryPrior,
    origins: Option<&'a Origins>,
    jump: bool,
}

impl Context<'_> {
    /// Draws the ancestry of the individual and the source of its alleles.
    ///
    /// It returns the log likelihood of the individual.
    #[allow(clippy::too_many_arguments)]
    fn update(
        &self,
        rng: &mut impl Rng,
        index: usize,
        individual: Individual,
        copies: &mut [u32],
        shares: &mut [f64],
        origins: &mut [f64],
        allele_copies: Option<&mut [u32]>,
    ) -> f64 {
        let sources = Sources {
            genotypes: self.genotypes,
            populations: copies.len(),
            index,
            frequencies: self.frequencies,
        };
        match (self.ancestry_prior, individual.home, self.origins) {
            (prior, Some(home), Some(possible)) => {
                let possible: Vec<Origin> = possible.of(home).collect();
                sources.ln_origins(home, &possible, origins);
                normalize_ln(origins);
                let origin = &possible[draw_index(rng, origins)];
                shares.fill(0.0);
                shares[home] = 1.0 - origin.share;
                if let Some((other, _)) = origin.migrant {
                    shares[other] = origin.share;
                }
                let ln_likelihood = sources.draw_origins(rng, home, origin, copies, allele_copies);
                if matches!(prior, AncestryPrior::Single(_)) {
                    copies.iter_mut().for_each(|n| *n = u32::from(*n > 0));
                }
                ln_likelihood
            }
            (AncestryPrior::Admixed(prior), ..) => {
                let shapes = prior.of(individual.hint);
                let posterior = shapes.iter().zip(&*copies).map(|(x, &n)| x + f64::from(n));
                draw_dirichlet(rng, posterior, shares);
                if self.jump {
                    let mut proposal = vec![0.0; shares.len()];
                    draw_dirichlet(rng, shapes.iter().copied(), &mut proposal);
                    let ln_ratio = sources.ln_likelihood(&proposal) - sources.ln_likelihood(shares);
                    if accept(rng, ln_ratio) {
                        shares.copy_from_slice(&proposal);
                    }
                }
                sources.draw(rng, shares, copies, allele_copies)
            }
            (AncestryPrior::Single(prior), ..) => {
                let mut ln_likelihoods = vec![0.0; shares.len()];
                sources.ln_populations(&mut ln_likelihoods);
                let prior = prior.of(individual.hint);
                for ((share, ln), prior) in shares.iter_mut().zip(&ln_likelihoods).zip(prior) {
                    *share = ln + prior.ln();
                }
                normalize_ln(shares);
                let population = draw_index(rng, shares);
                copies.fill(0);
                copies[population] = 1;
                if let Some(allele_copies) = allele_copies {
                    sources.count(population, allele_copies);
                }
                ln_likelihoods[population]
            }
        }
    }
}

/// Case of `Sources::migrant_weights` where all alleles come from the migrant.
const ALL_MIGRANT: usize = 3;

/// The observed alleles of a locus, as positions in the list of all alleles.
#[derive(Clone, Copy, Debug)]
struct Genotype {
    first: Option<usize>,
    second: Option<usize>,
}

impl Genotype {
    fn new(mut alleles: impl Iterator<Item = usize>) -> Self {
        Self { first: alleles.next(), second: alleles.next() }
    }

    fn alleles(self) -> impl Iterator<Item = usize> {
        self.first.into_iter().chain(self.second)
    }
}

/// The alleles of one individual and their frequencies in each population.
struct Sources<'a> {
    genotypes: &'a Genotypes,
    populations: usize,
    index: usize,
    frequencies: &'a [f64],
}

impl Sources<'_> {
    /// Iterates over the copies of each locus, as positions in the list of all
    /// alleles.
    fn loci(&self) -> impl Iterator<Item = impl Iterator<Item = usize> + '_> + '_ {
        let copies = self.genotypes.of(self.index).chunks_exact(self.genotypes.ploidy);
        copies.zip(self.genotypes.offsets()).map(|(copies, offset)| {
            let observed = copies.iter().filter(|&&code| code != MISSING);
            observed.map(move |&code| offset + usize::from(code))
        })
    }

    /// Draws the population that each allele copy comes from.
    ///
    /// It returns the log likelihood, which is a by-product of the draw.
    fn draw(
        &self,
        rng: &mut impl Rng,
        shares: &[f64],
        copies: &mut [u32],
        mut allele_copies: Option<&mut [u32]>,
    ) -> f64 {
        let populations = shares.len();
        let last = populations - 1;
        let mut likelihood = LnProduct::ONE;
        let mut cumulative = vec![0.0; populations];
        copies.fill(0);
        for locus in self.loci() {
            let mut previous = usize::MAX;
            for allele in locus {
                let start = allele * populations;
                if allele != previous {
                    let mut sum = 0.0;
                    let frequencies = &self.frequencies[start..][..populations];
                    for ((total, f), q) in cumulative.iter_mut().zip(frequencies).zip(shares) {
                        sum += f * q;
                        *total = sum;
                    }
                    previous = allele;
                }
                let total = cumulative[last];
                likelihood.multiply(total);
                let point = rng.random::<f64>() * total;
                let source: usize =
                    cumulative[..last].iter().map(|&sum| usize::from(sum <= point)).sum();
                copies[source] += 1;
                if let Some(allele_copies) = &mut allele_copies {
                    allele_copies[start + source] += 1;
                }
            }
        }
        likelihood.ln()
    }

    fn ln_likelihood(&self, shares: &[f64]) -> f64 {
        let populations = shares.len();
        let mut likelihood = LnProduct::ONE;
        for allele in self.loci().flatten() {
            let frequencies = &self.frequencies[allele * populations..][..populations];
            likelihood.multiply(frequencies.iter().zip(shares).map(|(f, q)| f * q).sum());
        }
        likelihood.ln()
    }

    /// Log likelihood of an individual that comes from each population.
    fn ln_populations(&self, out: &mut [f64]) {
        let populations = out.len();
        let mut likelihoods = vec![LnProduct::ONE; populations];
        for allele in self.loci().flatten() {
            let frequencies = &self.frequencies[allele * populations..][..populations];
            likelihoods.iter_mut().zip(frequencies).for_each(|(product, &f)| product.multiply(f));
        }
        out.iter_mut().zip(likelihoods).for_each(|(out, product)| *out = product.ln());
    }

    /// Log of the prior times the likelihood of each possible ancestry.
    fn ln_origins(&self, home: usize, possible: &[Origin], out: &mut [f64]) {
        let mut likelihoods = vec![LnProduct::ONE; possible.len()];
        for locus in self.loci() {
            let locus = Genotype::new(locus);
            for (product, origin) in likelihoods.iter_mut().zip(possible) {
                product.multiply(self.migrant_weights(home, origin, locus).iter().sum());
            }
        }
        for ((out, product), origin) in out.iter_mut().zip(likelihoods).zip(possible) {
            *out = product.ln() + origin.prior.ln();
        }
    }

    /// Draws the source of the alleles of an individual with a known home.
    ///
    /// It returns the log likelihood.
    fn draw_origins(
        &self,
        rng: &mut impl Rng,
        home: usize,
        origin: &Origin,
        copies: &mut [u32],
        mut allele_copies: Option<&mut [u32]>,
    ) -> f64 {
        let populations = copies.len();
        let other = origin.migrant.map_or(home, |(other, _)| other);
        let mut likelihood = LnProduct::ONE;
        copies.fill(0);
        for locus in self.loci() {
            let locus = Genotype::new(locus);
            let weights = self.migrant_weights(home, origin, locus);
            likelihood.multiply(weights.iter().sum());
            let chosen = draw_index(rng, &weights);
            for (position, allele) in locus.alleles().enumerate() {
                let is_migrant = chosen == ALL_MIGRANT || chosen == position + 1;
                let source = if is_migrant { other } else { home };
                copies[source] += 1;
                if let Some(allele_copies) = &mut allele_copies {
                    allele_copies[allele * populations + source] += 1;
                }
            }
        }
        likelihood.ln()
    }

    /// Probability of a genotype in each case: no allele comes from the
    /// migrant, only the first one, only the second one, or all of them.
    ///
    /// The alleles of a genotype come from different parents. If the migrant
    /// is an ancestor, and not the individual, only one of the parents can
    /// descend from it.
    fn migrant_weights(&self, home: usize, origin: &Origin, genotype: Genotype) -> [f64; 4] {
        let populations = self.populations;
        let frequency =
            |allele: usize, source: usize| self.frequencies[allele * populations + source];
        let Genotype { first, second } = genotype;
        let Some((other, generation)) = origin.migrant else {
            return [genotype.alleles().map(|a| frequency(a, home)).product(), 0.0, 0.0, 0.0];
        };
        if generation == 0 {
            return [0.0, 0.0, 0.0, genotype.alleles().map(|a| frequency(a, other)).product()];
        }
        match (first, second) {
            (Some(a), Some(b)) => [
                (1.0 - 2.0 * origin.share) * frequency(a, home) * frequency(b, home),
                origin.share * frequency(a, other) * frequency(b, home),
                origin.share * frequency(a, home) * frequency(b, other),
                0.0,
            ],
            (Some(a), None) => {
                let home = (1.0 - origin.share) * frequency(a, home);
                [home, origin.share * frequency(a, other), 0.0, 0.0]
            }
            _ => [1.0, 0.0, 0.0, 0.0],
        }
    }

    /// Counts all alleles of the individual as copies from one population.
    fn count(&self, population: usize, allele_copies: &mut [u32]) {
        let populations = self.populations;
        for allele in self.loci().flatten() {
            allele_copies[allele * populations + population] += 1;
        }
    }
}
