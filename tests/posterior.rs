//! Compares the sampler with the exact posterior on tiny data sets.
//!
//! The reference draws all parameters from the prior and weights each draw by
//! the likelihood of the data. It implements the definition of the models
//! directly and shares no code with the sampler.

use std::ops::Range;

use popstrata::chain::{Chain, Phase};
use popstrata::config::{Ancestry, Config, FrequencyModel, GroupRole};
use popstrata::genotypes::{Genotypes, Locus};
use popstrata::groups::Groups;
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use rand_distr::{Distribution, Gamma};
use rayon::prelude::*;

const POPULATIONS: usize = 2;
/// Alleles of each individual (row) at each locus, with -1 for missing ones.
const DATA: [[[i8; 2]; 4]; 4] = [
    [[0, 0], [0, 0], [0, 1], [2, 0]],
    [[0, 0], [0, 1], [0, 0], [0, 0]],
    [[1, 1], [1, 1], [-1, 1], [1, 1]],
    [[1, 0], [1, 1], [1, 1], [1, -1]],
];
const ALLELES: [usize; 4] = [2, 2, 2, 3];
const FREQUENCY_DRAWS: u32 = 40;
const GROUPS: [Option<usize>; 4] = [Some(0), Some(0), Some(1), None];
const INDIVIDUALS: Range<usize> = 0..4;

fn genotypes() -> Genotypes {
    let loci = ALLELES
        .iter()
        .enumerate()
        .map(|(i, &n)| Locus {
            name: i.to_string(),
            alleles: (0..n).map(|a| a.to_string()).collect(),
        })
        .collect();
    let codes = DATA.iter().flatten().flatten().map(|&a| a as u8).collect();
    Genotypes::new(INDIVIDUALS.map(|i| i.to_string()).collect(), loci, 2, codes).unwrap()
}

fn config(ancestry: Ancestry, frequencies: FrequencyModel, groups: GroupRole) -> Config {
    let mut config: Config = toml::from_str(
        "[data]\n genotypes = 'none'\n [model]\n populations = 2\n \
         [admixture]\n max_concentration = 3.0\n \
         [frequencies]\n drift_mean = 0.3\n drift_sd = 0.25\n \
         [origin]\n migration_rate = 0.3\n generations = 2\n \
         [hint]\n max_similarity = 5.0\n",
    )
    .unwrap();
    config.model.ancestry = ancestry;
    config.model.frequencies = frequencies;
    config.model.groups = groups;
    config
}

/// Posterior means: the probability that two allele copies of different
/// individuals have the same source, for all pairs, the mean share of
/// population 0, and some parameters of the priors.
type Means = Vec<f64>;

fn means(shares: &[[f64; POPULATIONS]; 4], labelled: bool, parameters: &[f64]) -> Means {
    let mut means = Vec::new();
    for i in INDIVIDUALS {
        for j in 0..i {
            means.push((0..POPULATIONS).map(|k| shares[i][k] * shares[j][k]).sum());
        }
        // Without labels, the populations are exchangeable.
        means.extend(labelled.then_some(shares[i][0]));
    }
    means.extend(parameters);
    means
}

/// Returns the means and their standard errors.
fn from_chain(config: &Config) -> (Means, Means) {
    let genotypes = genotypes();
    let labels = GROUPS.map(|g| g.map(|g| ["a", "b"][g]));
    let groups = Groups::new(&labels);
    let labelled = config.model.groups == GroupRole::Origin;
    let run = |seed| {
        let mut chain = Chain::new(&genotypes, &groups, config, seed).unwrap();
        let mut sums = Vec::new();
        let (burn_in, iterations) = (2_000, 80_000);
        for iteration in 1..=burn_in + iterations {
            chain.step(Phase::of(iteration, burn_in));
            if iteration <= burn_in {
                continue;
            }
            let shares = chain.shares();
            let shares = std::array::from_fn(|i| [shares[2 * i], shares[2 * i + 1]]);
            let mut parameters = Vec::new();
            let of_ancestry = chain.ancestry_prior().hyperparameters();
            // The similarity or the concentration.
            parameters.extend(of_ancestry.first());
            if of_ancestry.len() > 1 && config.model.ancestry == Ancestry::Admixed {
                parameters.push((of_ancestry[1] + of_ancestry[2]) / 2.0);
                parameters.push(of_ancestry[3..7].iter().sum::<f64>() / 4.0);
            }
            let drift = chain.frequencies().drift();
            parameters.extend((!drift.is_empty()).then(|| (drift[0] + drift[1]) / 2.0));
            let means = means(&shares, labelled, &parameters);
            sums.resize(means.len(), 0.0);
            sums.iter_mut().zip(means).for_each(|(s, x)| *s += x / iterations as f64);
        }
        sums
    };
    // One thread for each chain, as the data set is tiny.
    let run = &run;
    let in_pool = move |seed| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        pool.install(|| run(seed))
    };
    let chains: Vec<Means> = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..8_u64).map(|seed| scope.spawn(move || in_pool(seed))).collect();
        threads.into_iter().map(|thread| thread.join().unwrap()).collect()
    });
    let mean = |i: usize| chains.iter().map(|chain| chain[i]).sum::<f64>() / 8.0;
    let error = |i: usize| {
        let squares: f64 = chains.iter().map(|chain| (chain[i] - mean(i)).powi(2)).sum();
        (squares / (7.0 * 8.0)).sqrt()
    };
    (0..chains[0].len()).map(|i| (mean(i), error(i))).unzip()
}

//
// The reference
//

struct Prior {
    rng: SmallRng,
}

impl Prior {
    fn gamma(&mut self, shape: f64, rate: f64) -> f64 {
        Gamma::new(shape, 1.0 / rate).unwrap().sample(&mut self.rng)
    }

    fn dirichlet(&mut self, shapes: &[f64]) -> Vec<f64> {
        let draws: Vec<f64> = shapes.iter().map(|&s| self.gamma(s.max(1e-300), 1.0)).collect();
        let total: f64 = draws.iter().sum();
        if total > 0.0 {
            return draws.iter().map(|x| x / total).collect();
        }
        // All draws underflow if the shapes are tiny. The limit is a draw that
        // gives everything to one category.
        let mut point = self.rng.random::<f64>() * shapes.iter().sum::<f64>();
        let mut chosen = 0;
        while chosen + 1 < shapes.len() && point >= shapes[chosen] {
            point -= shapes[chosen];
            chosen += 1;
        }
        (0..shapes.len()).map(|i| f64::from(u8::from(i == chosen))).collect()
    }

    fn uniform(&mut self, max: f64) -> f64 {
        (1.0 - self.rng.random::<f64>()) * max
    }

    fn one_of(&mut self, weights: &[f64]) -> usize {
        let point = self.rng.random::<f64>();
        usize::from(point > weights[0])
    }
}

fn draw(config: &Config, prior: &mut Prior) -> (f64, Means) {
    let mut parameters = Vec::new();
    let groups = config.model.groups;

    // Ancestry of the individuals that have no known home.
    let mut shares = [[0.0; 2]; 4];
    match (config.model.ancestry, groups) {
        (Ancestry::Admixed, GroupRole::Hint) => {
            let overall = [prior.uniform(3.0), prior.uniform(3.0)];
            let similarity = prior.uniform(5.0);
            let mut local = [[0.0; 2]; 2];
            for cell in local.iter_mut() {
                *cell = overall.map(|mean| prior.gamma(similarity * mean, similarity));
            }
            for i in INDIVIDUALS {
                let shapes = GROUPS[i].map_or(overall, |g| local[g]);
                let draw = prior.dirichlet(&shapes);
                shares[i] = [draw[0], draw[1]];
            }
            parameters.push(similarity);
            parameters.push((overall[0] + overall[1]) / 2.0);
            parameters.push(local.iter().flatten().sum::<f64>() / 4.0);
        }
        (Ancestry::Admixed, _) => {
            let concentration = prior.uniform(3.0);
            for share in &mut shares {
                let draw = prior.dirichlet(&[concentration; 2]);
                *share = [draw[0], draw[1]];
            }
            parameters.push(concentration);
        }
        (Ancestry::Single, role) => {
            let mut overall = vec![0.5; 2];
            let mut local = vec![overall.clone(); 2];
            if role == GroupRole::Hint {
                overall = prior.dirichlet(&[1.0, 1.0]);
                let similarity = prior.uniform(5.0);
                let shapes = [overall[0] * similarity, overall[1] * similarity];
                local = vec![prior.dirichlet(&shapes), prior.dirichlet(&shapes)];
                parameters.push(similarity);
            }
            for i in INDIVIDUALS {
                let weights = GROUPS[i].map_or(&overall, |g| &local[g]);
                shares[i][prior.one_of(weights)] = 1.0;
            }
        }
    }
    if groups == GroupRole::Origin {
        for i in INDIVIDUALS {
            let Some(home) = GROUPS[i] else { continue };
            let mut other = 0.0;
            if prior.rng.random::<f64>() < 0.3 {
                // Generation t has weight 2^t.
                other = match (config.model.ancestry, prior.rng.random_range(0..7)) {
                    (Ancestry::Single, _) | (_, 0) => 1.0,
                    (_, 1..3) => 0.5,
                    _ => 0.25,
                };
            }
            shares[i][home] = 1.0 - other;
            shares[i][1 - home] = other;
        }
    }

    // Frequencies and likelihood.
    let correlated = config.model.frequencies == FrequencyModel::Correlated;
    let mut drift = [0.0; 2];
    if correlated {
        for drift in &mut drift {
            // Mean 0.3 and standard deviation 0.25, truncated at 1.
            *drift = loop {
                let draw = prior.gamma(1.44, 4.8);
                if draw < 1.0 {
                    break draw;
                }
            }
        }
        parameters.push((drift[0] + drift[1]) / 2.0);
    }
    // The loci are independent given the shares and the drift. The mean over
    // several frequencies for each locus has much less variance.
    let mut likelihood = 1.0;
    for (locus, &alleles) in ALLELES.iter().enumerate() {
        let mut sum = 0.0;
        for _ in 0..FREQUENCY_DRAWS {
            let mut shapes = [vec![1.0; alleles], vec![1.0; alleles]];
            if correlated {
                let ancestral = prior.dirichlet(&vec![1.0; alleles]);
                for (shapes, drift) in shapes.iter_mut().zip(drift) {
                    *shapes = ancestral.iter().map(|p| p * (1.0 - drift) / drift).collect();
                }
            }
            let frequencies = shapes.map(|shapes| prior.dirichlet(&shapes));
            let mut product = 1.0;
            for i in INDIVIDUALS {
                let observed = DATA[i][locus].into_iter().filter(|&a| a >= 0);
                let p = |k: usize, a: i8| frequencies[k][a as usize];
                let alleles: Vec<i8> = observed.collect();
                match (groups == GroupRole::Origin, GROUPS[i], alleles.as_slice()) {
                    // At most one of the parents descends from a migrant.
                    (true, Some(home), &[a, b]) if shares[i][home] > 0.0 => {
                        let migrant = 1 - home;
                        let chance = 2.0 * shares[i][migrant];
                        let mixed = p(home, a) * p(migrant, b) + p(migrant, a) * p(home, b);
                        product *= chance * mixed / 2.0 + (1.0 - chance) * p(home, a) * p(home, b);
                    }
                    _ => {
                        for &a in &alleles {
                            product *= shares[i][0] * p(0, a) + shares[i][1] * p(1, a);
                        }
                    }
                }
            }
            sum += product;
        }
        likelihood *= sum / f64::from(FREQUENCY_DRAWS);
    }
    (likelihood, means(&shares, groups == GroupRole::Origin, &parameters))
}

fn from_prior(config: &Config) -> Means {
    let parts: Vec<(f64, f64, Means)> = (0..64_u64)
        .into_par_iter()
        .map(|seed| {
            let mut prior = Prior { rng: SmallRng::seed_from_u64(seed) };
            let mut total = 0.0;
            let mut squares = 0.0;
            let mut sums = Vec::new();
            for _ in 0..8_000 {
                let (weight, means) = draw(config, &mut prior);
                total += weight;
                squares += weight * weight;
                sums.resize(means.len(), 0.0);
                sums.iter_mut().zip(means).for_each(|(s, x)| *s += weight * x);
            }
            (total, squares, sums)
        })
        .collect();
    let total: f64 = parts.iter().map(|part| part.0).sum();
    let squares: f64 = parts.iter().map(|part| part.1).sum();
    println!("effective draws: {:.0}", total * total / squares);
    (0..parts[0].2.len()).map(|i| parts.iter().map(|part| part.2[i]).sum::<f64>() / total).collect()
}

fn check(ancestry: Ancestry, frequencies: FrequencyModel, groups: GroupRole) {
    let config = config(ancestry, frequencies, groups);
    let (sampled, errors) = from_chain(&config);
    let exact = from_prior(&config);
    println!(
        "{ancestry:?} {frequencies:?} {groups:?}\n  {sampled:.4?}\n  {exact:.4?}\n  {errors:.4?}"
    );
    for ((sampled, exact), error) in sampled.iter().zip(&exact).zip(&errors) {
        let tolerance = 0.015 * exact.max(1.0) + 4.0 * error;
        assert!((sampled - exact).abs() < tolerance, "{sampled} != {exact}");
    }
}

#[test]
fn admixed_independent() {
    check(Ancestry::Admixed, FrequencyModel::Independent, GroupRole::Ignored);
}

#[test]
fn admixed_correlated() {
    check(Ancestry::Admixed, FrequencyModel::Correlated, GroupRole::Ignored);
}

#[test]
fn single_independent() {
    check(Ancestry::Single, FrequencyModel::Independent, GroupRole::Ignored);
}

#[test]
fn single_correlated() {
    check(Ancestry::Single, FrequencyModel::Correlated, GroupRole::Ignored);
}

#[test]
fn admixed_with_origins() {
    check(Ancestry::Admixed, FrequencyModel::Correlated, GroupRole::Origin);
}

#[test]
fn single_with_origins() {
    check(Ancestry::Single, FrequencyModel::Independent, GroupRole::Origin);
}

#[test]
fn admixed_with_hints() {
    check(Ancestry::Admixed, FrequencyModel::Independent, GroupRole::Hint);
}

#[test]
fn single_with_hints() {
    check(Ancestry::Single, FrequencyModel::Correlated, GroupRole::Hint);
}
