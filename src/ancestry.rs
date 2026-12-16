//! Priors of the ancestry of the individuals.
//!
//! The updates here receive how many allele copies of each individual come
//! from each population, and integrate the ancestry shares out.

use rand::Rng;

use crate::batch::LnRisingSum;
use crate::config::{self, Ancestry};
use crate::frequencies::draw_pair;
use crate::random::{Step, accept, draw_dirichlet, normal};
use crate::special::{ln_dirichlet_multinomial, ln_gamma_density};

/// Metropolis updates of each parameter in an iteration. They are cheap
/// compared with the update of the individuals.
const REPEATS: usize = 3;

/// The individuals whose ancestry is unknown, by group.
#[derive(Clone, Debug)]
pub struct Members {
    pub ungrouped: Vec<usize>,
    pub groups: Vec<Vec<usize>>,
}

#[derive(Clone, Debug)]
pub enum AncestryPrior {
    Admixed(Concentrations),
    Single(Proportions),
}

impl AncestryPrior {
    pub fn new(config: &config::Config, members: &Members) -> Self {
        let populations = config.model.populations;
        let groups = members.groups.len();
        match config.model.ancestry {
            Ancestry::Admixed => Self::Admixed(Concentrations::new(
                &config.admixture,
                &config.hint,
                populations,
                groups,
                !members.ungrouped.is_empty() || groups > 0,
            )),
            Ancestry::Single => Self::Single(Proportions::new(&config.hint, populations, groups)),
        }
    }

    /// Updates the prior given the copies of each individual (row) that come
    /// from each population (column).
    pub fn update(
        &mut self,
        rng: &mut impl Rng,
        copies: &[u32],
        members: &Members,
        adapting: bool,
    ) {
        for _ in 0..REPEATS {
            match self {
                Self::Admixed(prior) => prior.update(rng, copies, members, adapting),
                Self::Single(prior) => prior.update(rng, copies, members, adapting),
            }
        }
    }

    /// Names of the values in `hyperparameters`.
    pub fn hyperparameter_names(&self, populations: &[String], groups: &[String]) -> Vec<String> {
        let name = match self {
            Self::Admixed(prior) if !prior.is_used => return Vec::new(),
            Self::Admixed(prior) if prior.by_group.is_none() => {
                return vec!["concentration".to_owned()];
            }
            Self::Single(prior) if prior.by_group.is_none() => return Vec::new(),
            Self::Admixed(_) => "concentration",
            Self::Single(_) => "proportion",
        };
        let mut names = vec!["similarity".to_owned()];
        names.extend(populations.iter().map(|p| format!("{name}.{p}")));
        for group in groups {
            names.extend(populations.iter().map(|p| format!("{name}.{group}.{p}")));
        }
        names
    }

    pub fn hyperparameters(&self) -> Vec<f64> {
        match self {
            Self::Admixed(Concentrations { is_used: false, .. }) => Vec::new(),
            Self::Admixed(Concentrations { overall, by_group: None, .. }) => vec![overall[0]],
            Self::Single(Proportions { by_group: None, .. }) => Vec::new(),
            Self::Admixed(Concentrations { overall, by_group: Some(by_group), .. }) => {
                [&[by_group.similarity], overall.as_slice(), &by_group.values].concat()
            }
            Self::Single(Proportions { overall, by_group: Some(by_group), .. }) => {
                [&[by_group.similarity], overall.as_slice(), &by_group.values].concat()
            }
        }
    }
}

/// Values of each group (row) and population (column).
///
/// The groups vary around the overall values. A large similarity keeps them
/// close together.
#[derive(Clone, Debug)]
pub struct ByGroup {
    values: Vec<f64>,
    value_steps: Vec<Step>,
    similarity: f64,
    similarity_step: Step,
    max_similarity: f64,
}

impl ByGroup {
    fn new(settings: &config::Hint, overall: &[f64], groups: usize) -> Self {
        Self {
            values: overall.repeat(groups),
            value_steps: vec![Step::new(0.5); overall.len() * groups],
            similarity: settings.similarity,
            similarity_step: Step::new(0.5),
            max_similarity: settings.max_similarity,
        }
    }
}

/// Shapes of the Dirichlet prior of the ancestry shares.
#[derive(Clone, Debug)]
pub struct Concentrations {
    /// One for each population. They are all equal if there are no groups.
    overall: Vec<f64>,
    steps: Vec<Step>,
    by_group: Option<ByGroup>,
    /// False if the origin of all individuals is known.
    is_used: bool,
    estimate: bool,
    max: f64,
}

impl Concentrations {
    fn new(
        admixture: &config::Admixture,
        hint: &config::Hint,
        populations: usize,
        groups: usize,
        is_used: bool,
    ) -> Self {
        let overall = vec![admixture.concentration; populations];
        Self {
            by_group: (groups > 0).then(|| ByGroup::new(hint, &overall, groups)),
            overall,
            steps: vec![Step::new(0.3); populations],
            is_used,
            estimate: admixture.estimate,
            max: admixture.max_concentration,
        }
    }

    pub fn of(&self, group: Option<usize>) -> &[f64] {
        let populations = self.overall.len();
        match (&self.by_group, group) {
            (Some(by_group), Some(group)) => &by_group.values[group * populations..][..populations],
            _ => &self.overall,
        }
    }

    fn update(&mut self, rng: &mut impl Rng, copies: &[u32], members: &Members, adapting: bool) {
        if self.by_group.is_some() {
            self.update_by_group(rng, copies, members, adapting);
        }
        if !self.estimate || !self.is_used {
            return;
        }
        let populations = self.overall.len();
        if self.by_group.is_some() {
            for population in 0..populations {
                self.update_overall(rng, copies, members, population, adapting);
            }
            return;
        }
        let max = self.max;
        let ln_density = |value: f64| {
            if value >= max {
                return f64::NEG_INFINITY;
            }
            let (mut shares, mut totals) = (LnRisingSum::default(), LnRisingSum::default());
            for &individual in &members.ungrouped {
                let copies = row(copies, individual, populations);
                copies.iter().for_each(|&n| shares.add(value, n));
                totals.add(value * populations as f64, copies.iter().sum());
            }
            shares.finish() - totals.finish()
        };
        let mut value = self.overall[0];
        self.steps[0].walk(rng, &mut value, adapting, ln_density);
        self.overall.fill(value);
    }

    fn update_overall(
        &mut self,
        rng: &mut impl Rng,
        copies: &[u32],
        members: &Members,
        population: usize,
        adapting: bool,
    ) {
        let Some(by_group) = &self.by_group else { return };
        let populations = self.overall.len();
        let others = self.overall.iter().sum::<f64>() - self.overall[population];
        let max = self.max;
        let ln_density = |value: f64| {
            if value >= max {
                return f64::NEG_INFINITY;
            }
            let groups: f64 = by_group.values[population..]
                .iter()
                .step_by(populations)
                .map(|x| ln_gamma_density(x.ln(), by_group.similarity * value, by_group.similarity))
                .sum();
            let ungrouped = ln_shares(&members.ungrouped, copies, populations, population);
            groups + ungrouped(value, others)
        };
        let mut value = self.overall[population];
        self.steps[population].walk(rng, &mut value, adapting, ln_density);
        self.overall[population] = value;
    }

    fn update_by_group(
        &mut self,
        rng: &mut impl Rng,
        copies: &[u32],
        members: &Members,
        adapting: bool,
    ) {
        let Some(by_group) = &mut self.by_group else { return };
        let populations = self.overall.len();
        let overall = &self.overall;

        for (group, members) in members.groups.iter().enumerate() {
            for (population, &mean) in overall.iter().enumerate() {
                let cell = group * populations + population;
                let mut value = by_group.values[cell];
                let others =
                    row_of(&by_group.values, group, populations).iter().sum::<f64>() - value;
                let similarity = by_group.similarity;
                let shares = ln_shares(members, copies, populations, population);
                let ln_density = |value: f64| {
                    ln_gamma_density(value.ln(), similarity * mean, similarity)
                        + shares(value, others.max(0.0))
                };
                by_group.value_steps[cell].walk(rng, &mut value, adapting, ln_density);
                by_group.values[cell] = value;
            }
        }

        let values = &by_group.values;
        let max = by_group.max_similarity;
        let ln_density = |similarity: f64| {
            if similarity >= max {
                return f64::NEG_INFINITY;
            }
            let of_cell =
                |(x, mean): (&f64, &f64)| ln_gamma_density(x.ln(), similarity * mean, similarity);
            values.iter().zip(overall.iter().cycle()).map(of_cell).sum()
        };
        by_group.similarity_step.walk(rng, &mut by_group.similarity, adapting, ln_density);
    }
}

/// The part of the log probability of the copies that depends on one shape,
/// as a function of this shape and of the sum of the other ones.
fn ln_shares<'a>(
    members: &'a [usize],
    copies: &'a [u32],
    populations: usize,
    population: usize,
) -> impl Fn(f64, f64) -> f64 + 'a {
    move |shape, others| {
        let (mut shares, mut totals) = (LnRisingSum::default(), LnRisingSum::default());
        for &individual in members {
            let copies = row(copies, individual, populations);
            shares.add(shape, copies[population]);
            totals.add(shape + others, copies.iter().sum());
        }
        shares.finish() - totals.finish()
    }
}

/// Prior probability that an individual comes from each population.
#[derive(Clone, Debug)]
pub struct Proportions {
    /// All equal and fixed if there are no groups.
    overall: Vec<f64>,
    step: Step,
    by_group: Option<ByGroup>,
}

impl Proportions {
    fn new(hint: &config::Hint, populations: usize, groups: usize) -> Self {
        let overall = vec![1.0 / populations as f64; populations];
        Self {
            by_group: (groups > 0).then(|| ByGroup::new(hint, &overall, groups)),
            overall,
            step: Step::new(0.1),
        }
    }

    pub fn of(&self, group: Option<usize>) -> &[f64] {
        match (&self.by_group, group) {
            (Some(by_group), Some(group)) => row_of(&by_group.values, group, self.overall.len()),
            _ => &self.overall,
        }
    }

    fn update(&mut self, rng: &mut impl Rng, copies: &[u32], members: &Members, adapting: bool) {
        let Some(by_group) = &mut self.by_group else { return };
        let populations = self.overall.len();
        let count = |members: &[usize]| {
            let mut counts = vec![0; populations];
            for &individual in members {
                let copies = row(copies, individual, populations);
                counts.iter_mut().zip(copies).for_each(|(sum, &n)| *sum += u32::from(n > 0));
            }
            counts
        };
        let ungrouped = count(&members.ungrouped);
        let groups: Vec<Vec<u32>> = members.groups.iter().map(|members| count(members)).collect();
        let ln_groups = |overall: &[f64], similarity: f64| -> f64 {
            groups
                .iter()
                .map(|n| ln_dirichlet_multinomial(overall.iter().map(|x| x * similarity), n))
                .sum()
        };

        let overall = &mut self.overall;
        let max = by_group.max_similarity;
        let ln_density = |similarity: f64| {
            if similarity >= max { f64::NEG_INFINITY } else { ln_groups(overall, similarity) }
        };
        by_group.similarity_step.walk(rng, &mut by_group.similarity, adapting, ln_density);

        let similarity = by_group.similarity;
        let ln_density = |overall: &[f64]| {
            let single: f64 =
                overall.iter().zip(&ungrouped).map(|(x, &n)| f64::from(n) * x.ln()).sum();
            single + ln_groups(overall, similarity)
        };
        for _ in 1..populations {
            let (from, to) = draw_pair(rng, populations);
            let change = self.step.width() * normal(rng);
            let mut proposal = overall.clone();
            proposal[from] -= change;
            proposal[to] += change;
            let accepted = proposal[from] > 0.0
                && proposal[to] > 0.0
                && accept(rng, ln_density(&proposal) - ln_density(overall));
            if accepted {
                *overall = proposal;
            }
            if adapting {
                self.step.adapt(f64::from(u8::from(accepted)));
            }
        }

        for (values, counts) in by_group.values.chunks_exact_mut(populations).zip(&groups) {
            let shapes = overall.iter().zip(counts).map(|(x, &n)| x * similarity + f64::from(n));
            draw_dirichlet(rng, shapes, values);
        }
    }
}

fn row(values: &[u32], index: usize, width: usize) -> &[u32] {
    &values[index * width..][..width]
}

fn row_of(values: &[f64], index: usize, width: usize) -> &[f64] {
    &values[index * width..][..width]
}
