//! Random streams, draws and the proposal steps of the Metropolis updates.

use rand::{Rng, RngExt, SeedableRng};
use rand_distr::{Distribution, Gamma, StandardNormal};
use rand_xoshiro::Xoshiro256PlusPlus;

/// What a random stream is used for.
#[derive(Clone, Copy, Debug)]
pub enum Purpose {
    Start,
    Priors,
    Loci,
    Individuals,
}

/// Creates an independent stream for one unit of work.
///
/// Work runs in parallel. With one stream per unit, the result depends on the
/// seed only, and not on the number of threads.
pub fn stream(seed: u64, purpose: Purpose, iteration: u64, unit: usize) -> Xoshiro256PlusPlus {
    let key = [purpose as u64, iteration, unit as u64]
        .iter()
        .fold(mix(seed), |key, &part| mix(key ^ mix(part)));
    Xoshiro256PlusPlus::seed_from_u64(key)
}

/// The finalizer of SplitMix64.
fn mix(value: u64) -> u64 {
    let mut z = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

pub fn normal(rng: &mut impl Rng) -> f64 {
    StandardNormal.sample(rng)
}

/// Accepts a Metropolis proposal given the logarithm of its ratio.
pub fn accept(rng: &mut impl Rng, ln_ratio: f64) -> bool {
    ln_ratio >= 0.0 || rng.random::<f64>().ln() < ln_ratio
}

/// Draws the logarithm of a gamma variate with unit rate.
///
/// A small shape gives variates below the smallest `f64`.
pub fn ln_gamma_draw(rng: &mut impl Rng, shape: f64) -> f64 {
    if shape >= 1.0 {
        draw_gamma(rng, shape).ln()
    } else {
        draw_gamma(rng, shape + 1.0).ln() + (1.0 - rng.random::<f64>()).ln() / shape
    }
}

fn draw_gamma(rng: &mut impl Rng, shape: f64) -> f64 {
    Gamma::new(shape, 1.0).expect("the shape is positive and finite").sample(rng)
}

/// Fills `out` with a draw from a Dirichlet distribution.
pub fn draw_dirichlet(rng: &mut impl Rng, shapes: impl Iterator<Item = f64>, out: &mut [f64]) {
    out.iter_mut().zip(shapes).for_each(|(value, shape)| *value = shape);
    if out.iter().any(|&shape| shape < 1.0) {
        out.iter_mut().for_each(|value| *value = ln_gamma_draw(rng, *value));
        return normalize_ln(out);
    }
    // These draws cannot underflow, and need no logarithms.
    for value in &mut *out {
        *value = draw_gamma(rng, *value);
    }
    let total: f64 = out.iter().sum();
    out.iter_mut().for_each(|value| *value /= total);
}

/// Draws an index with probability proportional to its weight.
pub fn draw_index(rng: &mut impl Rng, weights: &[f64]) -> usize {
    let mut left = rng.random::<f64>() * weights.iter().sum::<f64>();
    for (index, &weight) in weights.iter().enumerate() {
        left -= weight;
        if left < 0.0 {
            return index;
        }
    }
    weights.len() - 1
}

/// Replaces log weights with probabilities that sum to one.
pub fn normalize_ln(weights: &mut [f64]) {
    let max = weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    weights.iter_mut().for_each(|w| *w = (*w - max).exp());
    let total: f64 = weights.iter().sum();
    weights.iter_mut().for_each(|w| *w /= total);
}

/// The width of a random walk proposal.
///
/// The width adapts during the burn-in, to accept about 44% of the proposals.
/// It is frozen afterwards, as the samples are only valid for a fixed width.
#[derive(Clone, Debug)]
pub struct Step {
    ln_width: f64,
    updates: f64,
}

impl Step {
    const TARGET: f64 = 0.44;

    pub fn new(width: f64) -> Self {
        Self { ln_width: width.ln(), updates: 0.0 }
    }

    pub fn width(&self) -> f64 {
        self.ln_width.exp()
    }

    /// Adapts the width to the share of proposals accepted at this width.
    pub fn adapt(&mut self, accepted: f64) {
        self.updates += 1.0;
        let change = (accepted - Self::TARGET) / self.updates.powf(0.6);
        self.ln_width = (self.ln_width + change).clamp(1e-5_f64.ln(), 10_f64.ln());
    }

    /// Updates a positive value with a random walk on its logarithm.
    ///
    /// `ln_density` is the log density of the value itself, not of its
    /// logarithm, and returns minus infinity outside the support.
    pub fn walk(
        &mut self,
        rng: &mut impl Rng,
        value: &mut f64,
        adapting: bool,
        ln_density: impl Fn(f64) -> f64,
    ) {
        let proposal = self.propose(rng, *value);
        let ln_ratio = ln_density(proposal) - ln_density(*value);
        self.decide(rng, value, proposal, adapting, ln_ratio);
    }

    /// First half of `walk`, for callers that compute many densities at once.
    pub fn propose(&self, rng: &mut impl Rng, value: f64) -> f64 {
        value * (self.width() * normal(rng)).exp()
    }

    /// Second half of `walk`, given the log ratio of the densities.
    pub fn decide(
        &mut self,
        rng: &mut impl Rng,
        value: &mut f64,
        proposal: f64,
        adapting: bool,
        ln_ratio: f64,
    ) {
        let accepted = proposal > SMALLEST && accept(rng, ln_ratio + (proposal / *value).ln());
        if accepted {
            *value = proposal;
        }
        if adapting {
            self.adapt(f64::from(u8::from(accepted)));
        }
    }
}

/// Values that walk on a logarithmic scale stop here, before they underflow.
const SMALLEST: f64 = 1e-250;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dirichlet_draws_have_the_expected_mean() {
        let mut rng = stream(1, Purpose::Start, 0, 0);
        let shapes = [0.1, 0.5, 1.4];
        let mut sums = [0.0; 3];
        let mut draw = [0.0; 3];
        for _ in 0..200_000 {
            draw_dirichlet(&mut rng, shapes.iter().copied(), &mut draw);
            sums.iter_mut().zip(draw).for_each(|(sum, x)| *sum += x);
        }
        for (sum, shape) in sums.iter().zip(shapes) {
            assert!((sum / 200_000.0 - shape / 2.0).abs() < 0.005);
        }
    }

    #[test]
    fn dirichlet_draws_survive_tiny_shapes() {
        let mut rng = stream(1, Purpose::Start, 0, 0);
        let mut draw = [0.0; 2];
        draw_dirichlet(&mut rng, [1e-9, 1e-9].into_iter(), &mut draw);
        assert!((draw[0] + draw[1] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn the_walk_samples_its_target() {
        let mut rng = stream(3, Purpose::Start, 0, 0);
        let mut step = Step::new(0.1);
        let (mut value, mut sum) = (1.0, 0.0);
        for i in 0..400_000 {
            // Gamma with shape 3 and rate 2.
            step.walk(&mut rng, &mut value, i < 1000, |x| 2.0 * x.ln() - 2.0 * x);
            sum += value;
        }
        assert!((sum / 400_000.0 - 1.5).abs() < 0.02);
    }
}
