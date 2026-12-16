//! The Markov chain that samples the parameters of the model.

use anyhow::{Result, ensure};
use rand::{Rng, RngExt};
use rayon::prelude::*;

use crate::ancestry::{AncestryPrior, Members};
use crate::batch::{BATCH, Batch, LnProduct, Uniforms, vectorize};
use crate::config::{Config, GroupRole, LearnFrom};
use crate::frequencies::Frequencies;
use crate::genotypes::Genotypes;
use crate::groups::Groups;
use crate::likelihood::{AlleleTable, Alleles};
use crate::random::{Purpose, accept, draw_dirichlet, draw_index, normalize_ln, stream};

/// Iterations between two attempts to replace the whole ancestry of the
/// admixed individuals. It lets them jump between populations.
const JUMP_EVERY: u64 = 10;

/// Cells of a table of alleles and populations in one unit of parallel work.
const CELLS_PER_PART: usize = 8192;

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
    /// Number of iterations of the warm-up.
    fn warm_up(burn_in: u64) -> u64 {
        burn_in / 2
    }

    /// The first half of the burn-in is the warm-up.
    pub fn of(iteration: u64, burn_in: u64) -> Self {
        if iteration <= Self::warm_up(burn_in) {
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
    /// Number of iterations of the warm-up.
    warm_up: u64,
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
    /// The allele frequencies, in the layout that the updates read.
    table: AlleleTable,
    /// Allele copies of each block of individuals. They are only kept to avoid
    /// an allocation in each iteration.
    partial_copies: Vec<Vec<u32>>,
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
            warm_up: Phase::warm_up(config.run.burn_in),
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
            table: AlleleTable::new(genotypes, populations),
            partial_copies: Vec::new(),
        };
        chain.start();
        Ok(chain)
    }

    /// Gives random sources to all allele copies.
    fn start(&mut self) {
        let is_single = matches!(self.ancestry_prior, AncestryPrior::Single(_));
        let populations = self.populations;
        let mut uniform = AlleleTable::new(self.genotypes, populations);
        uniform.update(self.genotypes, &vec![1.0; self.allele_copies.len()]);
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
            let copies = &mut self.copies[index * populations..][..populations];
            let sources =
                Sources { genotypes: self.genotypes, populations, index, table: &uniform };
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
        // The last iteration of the warm-up gives a single population to each
        // individual, as the priors expect.
        let starts_admixed = phase == Phase::WarmUp && iteration < self.warm_up;
        self.update_individuals(starts_admixed);
    }

    fn update_individuals(&mut self, starts_admixed: bool) {
        let Self { genotypes, populations, seed, iteration, .. } = *self;
        self.table.update(genotypes, self.frequencies.values());
        let context = Context {
            genotypes,
            table: &self.table,
            ancestry_prior: &self.ancestry_prior,
            origins: self.origins.as_ref(),
            jump: iteration.is_multiple_of(JUMP_EVERY),
            starts_admixed,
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

        self.partial_copies.resize(individuals.len().div_ceil(block), Vec::new());
        self.copies
            .par_chunks_mut(block * populations)
            .zip(self.shares.par_chunks_mut(block * populations))
            .zip(origin_probabilities.par_chunks_mut(block * per_individual))
            .zip(self.ln_likelihoods.par_chunks_mut(block))
            .zip(&mut self.partial_copies)
            .enumerate()
            .for_each(|(part, ((((copies, shares), origins), ln_likelihoods), allele_copies))| {
                allele_copies.clear();
                allele_copies.resize(cells, 0);
                let rows = copies
                    .chunks_exact_mut(populations)
                    .zip(shares.chunks_exact_mut(populations))
                    .zip(origins.chunks_exact_mut(per_individual))
                    .zip(ln_likelihoods);
                for (position, (((copies, shares), origins), ln_likelihood)) in rows.enumerate() {
                    let index = part * block + position;
                    let individual = individuals[index];
                    let mut rng = stream(seed, Purpose::Individuals, iteration, index);
                    let allele_copies = individual.informative.then_some(&mut *allele_copies);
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
            });

        let partial_copies = &self.partial_copies;
        let parts = self.allele_copies.par_chunks_mut(CELLS_PER_PART).enumerate();
        parts.for_each(|(index, sums)| {
            sums.fill(0);
            for copies in partial_copies {
                let copies = &copies[index * CELLS_PER_PART..][..sums.len()];
                sums.iter_mut().zip(copies).for_each(|(sum, n)| *sum += n);
            }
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
    table: &'a AlleleTable,
    ancestry_prior: &'a AncestryPrior,
    origins: Option<&'a Origins>,
    jump: bool,
    /// Whether individuals of a single population are admixed for now.
    starts_admixed: bool,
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
            table: self.table,
        };
        match (self.ancestry_prior, individual.home, self.origins) {
            (prior, Some(home), Some(possible)) => {
                let possible: Vec<Origin> = possible.of(home).collect();
                sources.ln_origins(home, &possible, origins);
                let ln_joint = origins.to_vec();
                normalize_ln(origins);
                let chosen = draw_index(rng, origins);
                let origin = &possible[chosen];
                shares.fill(0.0);
                shares[home] = 1.0 - origin.share;
                if let Some((other, _)) = origin.migrant {
                    shares[other] = origin.share;
                }
                sources.draw_origins(rng, home, origin, copies, allele_copies);
                if matches!(prior, AncestryPrior::Single(_)) {
                    copies.iter_mut().for_each(|n| *n = u32::from(*n > 0));
                }
                ln_joint[chosen] - origin.prior.ln()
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
            (AncestryPrior::Single(_), ..) if self.starts_admixed => {
                let posterior = copies.iter().map(|&n| START_CONCENTRATION + f64::from(n));
                draw_dirichlet(rng, posterior, shares);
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

/// Concentration of the admixed start of the single ancestry model.
///
/// An individual that changes its population as a whole rarely leaves a wrong
/// mode. Admixed individuals move one allele at a time, so the populations
/// separate slowly. Among the values from 0.05 to 10, 3 had the fewest chains in a
/// wrong mode.
const START_CONCENTRATION: f64 = 3.0;

/// Case of `Sources::migrant_weights` where all alleles come from the migrant.
const ALL_MIGRANT: usize = 3;

/// The alleles of one individual and their frequencies in each population.
struct Sources<'a> {
    genotypes: &'a Genotypes,
    populations: usize,
    index: usize,
    table: &'a AlleleTable,
}

impl Sources<'_> {
    /// Calls a function with the alleles of each batch and their frequencies
    /// in each population.
    #[inline(always)]
    fn for_each_batch(&self, mut f: impl FnMut(&Alleles, &mut [Batch])) {
        let mut alleles = Alleles::default();
        let mut frequencies = vec![[0.0; BATCH]; self.populations];
        for batch in 0..self.genotypes.loci.len().div_ceil(BATCH) {
            for copy in 0..self.genotypes.ploidy {
                vectorize(
                    #[inline(always)]
                    || {
                        alleles.read(self.genotypes, self.index, copy, batch);
                        self.table.read(batch, &alleles, 1.0, &mut frequencies);
                        f(&alleles, &mut frequencies);
                    },
                );
            }
        }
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
        let populations = self.populations;
        let mut likelihood = LnProduct::ONE;
        let mut uniforms = Uniforms::new(rng);
        // Allele copies that come from this population or from one after it.
        let mut from = vec![0; populations + 1];
        self.for_each_batch(
            #[inline(always)]
            |alleles, frequencies| {
                // Replaces the frequencies with the probability that the allele
                // comes from this population or from one before it.
                let mut totals = [0.0; BATCH];
                for (frequencies, &share) in frequencies.iter_mut().zip(shares) {
                    let share = share as f32;
                    for i in 0..BATCH {
                        totals[i] += frequencies[i] * share;
                    }
                    *frequencies = totals;
                }
                likelihood.multiply(&totals);

                let mut points = [0.0; BATCH];
                uniforms.fill(&mut points);
                points.iter_mut().zip(&totals).for_each(|(point, total)| *point *= total);

                // Cell of each allele and source in the table of allele copies.
                let mut cells = alleles.cells.map(|allele| allele * populations as u32);
                from[0] += alleles.observed.iter().sum::<u32>();
                for (cumulative, from) in frequencies.iter().zip(&mut from[1..populations]) {
                    let mut count = 0;
                    for i in 0..BATCH {
                        let is_after = u32::from(cumulative[i] <= points[i]);
                        cells[i] += is_after;
                        count += is_after & alleles.observed[i];
                    }
                    *from += count;
                }
                if let Some(allele_copies) = allele_copies.as_deref_mut() {
                    for (&cell, &observed) in cells.iter().zip(&alleles.observed) {
                        allele_copies[cell as usize] += observed;
                    }
                }
            },
        );
        for (copies, from) in copies.iter_mut().zip(from.windows(2)) {
            *copies = from[0] - from[1];
        }
        likelihood.ln()
    }

    fn ln_likelihood(&self, shares: &[f64]) -> f64 {
        let mut likelihood = LnProduct::ONE;
        self.for_each_batch(
            #[inline(always)]
            |_, frequencies| {
                let mut totals = [0.0; BATCH];
                for (frequencies, &share) in frequencies.iter().zip(shares) {
                    let share = share as f32;
                    totals.iter_mut().zip(frequencies).for_each(|(sum, f)| *sum += f * share);
                }
                likelihood.multiply(&totals);
            },
        );
        likelihood.ln()
    }

    /// Log likelihood of an individual that comes from each population.
    fn ln_populations(&self, out: &mut [f64]) {
        let mut likelihoods = vec![LnProduct::ONE; self.populations];
        self.for_each_batch(
            #[inline(always)]
            |_, frequencies| {
                for (product, frequencies) in likelihoods.iter_mut().zip(frequencies) {
                    product.multiply(frequencies);
                }
            },
        );
        out.iter_mut().zip(&likelihoods).for_each(|(out, product)| *out = product.ln());
    }

    /// Calls a function with the alleles of each batch of genotypes and the
    /// frequencies of both alleles in each population.
    ///
    /// The second allele of haploid data is missing.
    #[inline(always)]
    fn for_each_genotype_batch(&self, mut f: impl FnMut(&[Alleles; 2], &[Vec<Batch>; 2])) {
        let mut alleles = [Alleles::default(), Alleles::default()];
        let mut frequencies = [0, 1].map(|_| vec![[1.0; BATCH]; self.populations]);
        for batch in 0..self.genotypes.loci.len().div_ceil(BATCH) {
            vectorize(
                #[inline(always)]
                || {
                    for copy in 0..self.genotypes.ploidy {
                        alleles[copy].read(self.genotypes, self.index, copy, batch);
                        self.table.read(batch, &alleles[copy], 1.0, &mut frequencies[copy]);
                    }
                    f(&alleles, &frequencies);
                },
            );
        }
    }

    /// Log of the prior times the likelihood of each possible ancestry.
    fn ln_origins(&self, home: usize, possible: &[Origin], out: &mut [f64]) {
        let mut likelihoods = vec![LnProduct::ONE; possible.len()];
        self.for_each_genotype_batch(
            #[inline(always)]
            |_, [first, second]| {
                for (product, origin) in likelihoods.iter_mut().zip(possible) {
                    let other = origin.migrant.map_or(home, |(other, _)| other);
                    let (a, b) = (&first[home], &second[home]);
                    let (c, d) = (&first[other], &second[other]);
                    let mut weights = [0.0; BATCH];
                    match origin.migrant {
                        None | Some((_, 0)) => {
                            for i in 0..BATCH {
                                weights[i] = c[i] * d[i];
                            }
                        }
                        Some(_) => {
                            let share = origin.share as f32;
                            for i in 0..BATCH {
                                weights[i] = (1.0 - 2.0 * share) * a[i] * b[i]
                                    + share * c[i] * b[i]
                                    + share * a[i] * d[i];
                            }
                        }
                    }
                    product.multiply(&weights);
                }
            },
        );
        for ((out, product), origin) in out.iter_mut().zip(likelihoods).zip(possible) {
            *out = product.ln() + origin.prior.ln();
        }
    }

    /// Draws the source of the alleles of an individual with a known home.
    fn draw_origins(
        &self,
        rng: &mut impl Rng,
        home: usize,
        origin: &Origin,
        copies: &mut [u32],
        mut allele_copies: Option<&mut [u32]>,
    ) {
        let other = origin.migrant.map_or(home, |(other, _)| other);
        copies.fill(0);
        self.for_each_genotype_batch(|alleles, [first, second]| {
            for i in 0..BATCH {
                let of = |population: usize| {
                    [first[population][i], second[population][i]].map(f64::from)
                };
                let chosen = draw_index(rng, &migrant_weights(origin, of(home), of(other)));
                for (position, alleles) in alleles.iter().enumerate() {
                    let is_migrant = chosen == ALL_MIGRANT || chosen == position + 1;
                    let source = if is_migrant { other } else { home };
                    copies[source] += alleles.observed[i];
                    if let Some(allele_copies) = &mut allele_copies {
                        let cell = alleles.cells[i] as usize * self.populations + source;
                        allele_copies[cell] += alleles.observed[i];
                    }
                }
            }
        });
    }

    /// Counts all alleles of the individual as copies from one population.
    fn count(&self, population: usize, allele_copies: &mut [u32]) {
        let populations = self.populations;
        for allele in self.genotypes.alleles(self.index) {
            allele_copies[allele * populations + population] += 1;
        }
    }
}

/// Probability of a genotype in each case: no allele comes from the migrant,
/// only the first one, only the second one, or all of them.
///
/// The arguments have the frequency of both alleles in the population of the
/// individual and in that of the migrant, which is one for a missing allele.
///
/// The alleles of a genotype come from different parents. If the migrant is an
/// ancestor, and not the individual, only one of the parents can descend from
/// it.
fn migrant_weights(origin: &Origin, home: [f64; 2], other: [f64; 2]) -> [f64; 4] {
    match origin.migrant {
        None => [home[0] * home[1], 0.0, 0.0, 0.0],
        Some((_, 0)) => [0.0, 0.0, 0.0, other[0] * other[1]],
        Some(_) => [
            (1.0 - 2.0 * origin.share) * home[0] * home[1],
            origin.share * other[0] * home[1],
            origin.share * home[0] * other[1],
            0.0,
        ],
    }
}
