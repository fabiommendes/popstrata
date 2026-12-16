//! The chain must find the populations from a random start.

use popstrata::chain::{Chain, Phase};
use popstrata::config::{Ancestry, Config, FrequencyModel};
use popstrata::genotypes::{Genotypes, Locus};
use popstrata::groups::Groups;
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use rayon::prelude::*;

const POPULATIONS: usize = 4;
const MEMBERS: usize = 15;
const LOCI: usize = 200;
const CHAINS: u64 = 40;
const BURN_IN: u64 = 400;

/// Diploid individuals of populations with independent frequencies, in order.
fn genotypes() -> Genotypes {
    let mut rng = SmallRng::seed_from_u64(1);
    let frequencies: Vec<[f64; LOCI]> =
        (0..POPULATIONS).map(|_| std::array::from_fn(|_| rng.random_range(0.2..0.8))).collect();
    let mut codes = Vec::new();
    for individual in 0..POPULATIONS * MEMBERS {
        for frequency in frequencies[individual / MEMBERS] {
            codes.extend([(); 2].map(|()| u8::from(rng.random_bool(frequency))));
        }
    }
    let loci = (0..LOCI)
        .map(|i| Locus { name: i.to_string(), alleles: vec!["A".into(), "G".into()] })
        .collect();
    let individuals = (0..POPULATIONS * MEMBERS).map(|i| i.to_string()).collect();
    Genotypes::new(individuals, loci, 2, codes).unwrap()
}

/// Whether each population of the chain has exactly the members of a simulated
/// one.
fn found_populations(chain: &Chain) -> bool {
    let populations: Vec<usize> = chain
        .shares()
        .as_chunks::<POPULATIONS>()
        .0
        .iter()
        .map(|shares| (0..POPULATIONS).max_by(|&a, &b| shares[a].total_cmp(&shares[b])).unwrap())
        .collect();
    let mut first: Vec<usize> = populations.iter().step_by(MEMBERS).copied().collect();
    first.sort_unstable();
    first.dedup();
    let together =
        populations.as_chunks::<MEMBERS>().0.iter().all(|x| x.iter().all(|&y| y == x[0]));
    together && first.len() == POPULATIONS
}

#[test]
fn single_ancestry_chains_rarely_get_stuck() {
    let mut config: Config =
        toml::from_str("[data]\n genotypes = 'none'\n [model]\n populations = 4\n").unwrap();
    config.model.ancestry = Ancestry::Single;
    config.model.frequencies = FrequencyModel::Independent;
    config.run.burn_in = BURN_IN;
    let genotypes = genotypes();
    let groups = Groups::none(genotypes.individuals.len());
    let found = (0..CHAINS)
        .into_par_iter()
        .filter(|&seed| {
            let mut chain = Chain::new(&genotypes, &groups, &config, seed).unwrap();
            (1..=BURN_IN).for_each(|i| chain.step(Phase::of(i, BURN_IN)));
            found_populations(&chain)
        })
        .count();
    assert!(found as u64 >= CHAINS * 8 / 10, "only {found} of {CHAINS} chains");
}
