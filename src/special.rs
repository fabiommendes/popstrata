//! Special functions that stay accurate for very small and very large shapes.

const SERIES_FROM: f64 = 10.0;
const HALF_LN_TWO_PI: f64 = 0.918_938_533_204_672_8;

/// Natural logarithm of the gamma function, for `x > 0`.
pub fn ln_gamma(x: f64) -> f64 {
    let mut x = x;
    let mut product = 1.0;
    while x < SERIES_FROM {
        product *= x;
        x += 1.0;
    }
    (x - 0.5) * x.ln() - x + HALF_LN_TWO_PI + stirling_tail(x) - product.ln()
}

/// Logarithm of `x (x + 1) ... (x + n - 1)`, which is `ln Γ(x + n) - ln Γ(x)`.
///
/// The difference of two `ln_gamma` loses all its digits when `x` is large.
/// That is the normal case here: a population with little drift has shapes
/// above 1e6.
pub fn ln_rising(x: f64, n: u32) -> f64 {
    let mut x = x;
    let mut left = n;
    let mut product = 1.0;
    while left > 0 && (x < SERIES_FROM || n <= 4) {
        product *= x;
        x += 1.0;
        left -= 1;
    }
    if left == 0 {
        return if n == 0 { 0.0 } else { product.ln() };
    }
    let steps = f64::from(left);
    let end = x + steps;
    product.ln() + (x - 0.5) * (steps / x).ln_1p() + steps * end.ln() - steps + stirling_tail(end)
        - stirling_tail(x)
}

/// Log density of a gamma distribution, given the logarithm of the variate.
pub fn ln_gamma_density(ln_x: f64, shape: f64, rate: f64) -> f64 {
    shape * rate.ln() - ln_gamma(shape) + (shape - 1.0) * ln_x - rate * ln_x.exp()
}

/// Log probability of drawing `counts` in a given order from a distribution
/// that has a Dirichlet prior with these shapes.
pub fn ln_dirichlet_multinomial(shapes: impl Iterator<Item = f64>, counts: &[u32]) -> f64 {
    let (mut total, mut sum) = (0.0, 0.0);
    for (shape, &count) in shapes.zip(counts) {
        total += shape;
        sum += ln_rising(shape, count);
    }
    sum - ln_rising(total, counts.iter().sum())
}

fn stirling_tail(x: f64) -> f64 {
    let inverse = 1.0 / x;
    let square = inverse * inverse;
    inverse * (1.0 / 12.0 - square * (1.0 / 360.0 - square * (1.0 / 1260.0 - square / 1680.0)))
}

/// A product of many small factors, kept as a logarithm plus a remainder.
///
/// It takes one logarithm per hundreds of factors.
#[derive(Clone, Copy, Debug)]
pub struct LnProduct {
    ln: f64,
    factor: f64,
}

impl LnProduct {
    pub const ONE: Self = Self { ln: 0.0, factor: 1.0 };

    #[inline]
    pub fn multiply(&mut self, factor: f64) {
        self.factor *= factor;
        if self.factor < 1e-200 {
            self.ln += self.factor.ln();
            self.factor = 1.0;
        }
    }

    pub fn ln(self) -> f64 {
        self.ln + self.factor.ln()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(a: f64, b: f64, tolerance: f64) {
        assert!((a - b).abs() <= tolerance * b.abs().max(1.0), "{a} != {b}");
    }

    #[test]
    fn ln_gamma_matches_known_values() {
        assert_close(ln_gamma(0.5), std::f64::consts::PI.sqrt().ln(), 1e-12);
        assert_close(ln_gamma(1.0), 0.0, 1e-12);
        assert_close(ln_gamma(11.0), 3_628_800_f64.ln(), 1e-12);
        assert_close(ln_gamma(1e-200), -(1e-200_f64.ln()), 1e-12);
    }

    #[test]
    fn ln_rising_matches_the_sum_of_logarithms() {
        for x in [1e-100, 1e-3, 0.7, 9.5, 123.4, 1e7, 1e13] {
            for n in [0, 1, 4, 5, 12, 300] {
                let expected: f64 = (0..n).map(|i| (x + f64::from(i)).ln()).sum();
                assert_close(ln_rising(x, n), expected, 1e-12);
            }
        }
    }

    #[test]
    fn products_do_not_underflow() {
        let mut product = LnProduct::ONE;
        (0..1000).for_each(|_| product.multiply(1e-40));
        assert_close(product.ln(), 1000.0 * 1e-40_f64.ln(), 1e-12);
    }
}
