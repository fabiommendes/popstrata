//! Kernels that process many values at once.
//!
//! The loops are plain Rust in a form that the compiler turns into vector
//! instructions. [`vectorize`] runs them with the best instructions of the
//! processor. The results do not depend on the instructions, as each lane does
//! the same operations and none of them is fused.

use std::f64::consts::LN_2;

use rand::Rng;

/// Values that are processed side by side.
const LANES: usize = 16;

/// Number of values in a batch. The buffers of a few batches fit in the L1
/// cache.
pub const BATCH: usize = 128;

/// Values of one batch of alleles.
///
/// Single precision is enough here: a relative error of 1e-7 in the probability
/// of a source is much smaller than the noise of the chain.
pub type Batch = [f32; BATCH];

/// Runs a function compiled for the instruction set of this processor.
///
/// It only affects the functions that are inlined in `kernel`.
#[inline(always)]
pub fn vectorize<R>(kernel: impl FnOnce() -> R) -> R {
    pulp::Arch::new().dispatch(kernel)
}

//
// Special functions
//

/// Natural logarithm of a positive normal number, without branches.
///
/// It is the algorithm of FreeBSD's `log`, with an error below 1 ulp.
#[inline(always)]
pub fn ln(x: f64) -> f64 {
    const SQRT_HALF: u64 = 0x3fe6_a09e_667f_3bcd;
    const EXPONENT: u64 = 0xfff << 52;
    const ONE: u64 = 1023 << 52;
    // Bits of 2^52: an integer below it, in the low bits, becomes a float.
    const INTEGER: u64 = 0x4330_0000_0000_0000;
    const INTEGER_BIAS: f64 = 4_503_599_627_370_496.0 + 1023.0;
    const LN_2_HIGH: f64 = 6.931_471_803_691_238e-1;
    const LN_2_LOW: f64 = 1.908_214_929_270_587_7e-10;

    let bits = x.to_bits();
    let shifted = bits.wrapping_sub(SQRT_HALF).wrapping_add(ONE);
    let exponent = f64::from_bits((shifted >> 52) | INTEGER) - INTEGER_BIAS;
    let mantissa = f64::from_bits(bits.wrapping_sub((shifted & EXPONENT).wrapping_sub(ONE)));

    let f = mantissa - 1.0;
    let s = f / (2.0 + f);
    let z = s * s;
    let w = z * z;
    let even = w
        * (0.399_999_999_994_094_2 + w * (0.222_221_984_321_497_84 + w * 0.153_138_376_992_093_73));
    let odd = z
        * (0.666_666_666_666_673_5
            + w * (0.285_714_287_436_623_9
                + w * (0.181_835_721_616_180_5 + w * 0.147_981_986_051_165_86)));
    let half_square = 0.5 * f * f;
    exponent * LN_2_HIGH
        - ((half_square - (s * (half_square + (even + odd)) + exponent * LN_2_LOW)) - f)
}

/// Same as `special::ln_rising`, without branches. `x` must be at least
/// `SMALLEST_SHAPE`.
#[inline(always)]
fn ln_rising(x: f64, n: f64) -> f64 {
    // Moves x to where the Stirling series is accurate.
    const SHIFT: f64 = 10.0;
    let end = x + n;
    macro_rules! product {
        ($x:expr, $($i:literal)*) => { $x $(* ($x + $i))* };
    }
    let below = product!(x, 1.0 2.0 3.0 4.0 5.0 6.0 7.0 8.0 9.0);
    let above = product!(end, 1.0 2.0 3.0 4.0 5.0 6.0 7.0 8.0 9.0);
    let x = x + SHIFT;
    let end = end + SHIFT;

    // ln(1 + n / x), with a correction for what is lost when adding one.
    let ratio = n / x;
    let sum = 1.0 + ratio;
    let ln_ratio = ln(sum) + (ratio - (sum - 1.0)) / sum;

    (x - 0.5) * ln_ratio + n * ln(end) - n + (stirling_tail(end) - stirling_tail(x))
        - ln(above / below)
}

/// The products in `ln_rising` overflow below this value.
const SMALLEST_SHAPE: f64 = 1e-200;

#[inline(always)]
fn stirling_tail(x: f64) -> f64 {
    let inverse = 1.0 / x;
    let square = inverse * inverse;
    inverse * (1.0 / 12.0 - square * (1.0 / 360.0 - square * (1.0 / 1260.0 - square / 1680.0)))
}

/// Computes `special::ln_rising` for each shape and count.
///
/// The slices must have the same size.
pub fn ln_rising_each(shapes: &[f64], counts: &[f64], out: &mut [f64]) {
    vectorize(
        #[inline(always)]
        || {
            for ((out, &x), &n) in out.iter_mut().zip(shapes).zip(counts) {
                *out = ln_rising(x.max(SMALLEST_SHAPE), n);
            }
        },
    );
}

/// A sum of `special::ln_rising` of many shapes and counts.
#[derive(Debug)]
pub struct LnRisingSum {
    shapes: [f64; BATCH],
    counts: [f64; BATCH],
    len: usize,
    sum: f64,
}

impl Default for LnRisingSum {
    fn default() -> Self {
        Self { shapes: [1.0; BATCH], counts: [0.0; BATCH], len: 0, sum: 0.0 }
    }
}

impl LnRisingSum {
    #[inline(always)]
    pub fn add(&mut self, shape: f64, count: u32) {
        self.shapes[self.len] = shape;
        self.counts[self.len] = f64::from(count);
        self.len += 1;
        if self.len == BATCH {
            self.flush();
        }
    }

    fn flush(&mut self) {
        let mut values = [0.0; BATCH];
        let len = self.len;
        ln_rising_each(&self.shapes[..len], &self.counts[..len], &mut values[..len]);
        self.sum += values[..len].iter().sum::<f64>();
        self.len = 0;
    }

    pub fn finish(mut self) -> f64 {
        self.flush();
        self.sum
    }
}

//
// Products
//

/// The logarithm of a product of many small factors.
///
/// It multiplies the mantissas and adds the exponents, so it never underflows
/// and takes few logarithms.
#[derive(Clone, Copy, Debug)]
pub struct LnProduct {
    mantissas: [f32; LANES],
    exponents: [u32; LANES],
    /// Sum of the logarithms of the batches that are not in the lanes.
    ln: f64,
    batches: u32,
}

impl LnProduct {
    pub const ONE: Self =
        Self { mantissas: [1.0; LANES], exponents: [0; LANES], ln: 0.0, batches: 0 };

    /// The exponents would overflow after many more batches than this.
    const MAX_BATCHES: u32 = 1 << 16;

    /// Multiplies by all values of a batch, which must be positive normal
    /// numbers.
    #[inline(always)]
    pub fn multiply(&mut self, factors: &Batch) {
        let Self { mut mantissas, mut exponents, .. } = *self;
        for factors in factors.as_chunks::<LANES>().0 {
            for lane in 0..LANES {
                let (mantissa, exponent) = split(factors[lane]);
                mantissas[lane] *= mantissa;
                exponents[lane] += exponent;
            }
        }
        // A batch multiplies each mantissa by less than 2^8.
        for lane in 0..LANES {
            let (mantissa, exponent) = split(mantissas[lane]);
            mantissas[lane] = mantissa;
            exponents[lane] += exponent;
        }
        self.mantissas = mantissas;
        self.exponents = exponents;
        self.batches += 1;
        if self.batches == Self::MAX_BATCHES {
            *self = Self { ln: self.ln(), ..Self::ONE };
        }
    }

    pub fn ln(&self) -> f64 {
        let exponents: u64 = self.exponents.iter().map(|&x| u64::from(x)).sum();
        let splits = u64::from(self.batches) * (BATCH + LANES) as u64;
        let exponent = exponents as f64 - 127.0 * splits as f64;
        let mantissas: f64 = self.mantissas.iter().map(|&m| f64::from(m).ln()).sum();
        self.ln + exponent * LN_2 + mantissas
    }
}

/// Splits a positive number in a mantissa from 1 to 2 and a biased exponent.
#[inline(always)]
fn split(x: f32) -> (f32, u32) {
    const MANTISSA: u32 = (1 << 23) - 1;
    let bits = x.to_bits();
    (f32::from_bits((bits & MANTISSA) | (127 << 23)), bits >> 23)
}

//
// Random numbers
//

/// Several xoshiro128++ generators side by side.
#[derive(Clone, Debug)]
pub struct Uniforms {
    state: [[u32; LANES]; 4],
}

impl Uniforms {
    pub fn new(rng: &mut impl Rng) -> Self {
        let mut state = [[0; LANES]; 4];
        for pair in state.as_flattened_mut().as_chunks_mut::<2>().0 {
            let bits = rng.next_u64();
            *pair = [bits as u32, (bits >> 32) as u32];
        }
        Self { state }
    }

    /// Draws numbers in the unit interval, which excludes one.
    #[inline(always)]
    pub fn fill(&mut self, out: &mut Batch) {
        let [mut a, mut b, mut c, mut d] = self.state;
        for out in out.as_chunks_mut::<LANES>().0 {
            for i in 0..LANES {
                let bits = a[i].wrapping_add(d[i]).rotate_left(7).wrapping_add(a[i]);
                out[i] = f32::from_bits((bits >> 9) | (127 << 23)) - 1.0;
                let shifted = b[i] << 9;
                c[i] ^= a[i];
                d[i] ^= b[i];
                b[i] ^= c[i];
                a[i] ^= d[i];
                c[i] ^= shifted;
                d[i] = d[i].rotate_left(11);
            }
        }
        self.state = [a, b, c, d];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::{Purpose, stream};
    use crate::special;

    fn assert_close(a: f64, b: f64, tolerance: f64) {
        assert!((a - b).abs() <= tolerance * b.abs().max(1.0), "{a} != {b}");
    }

    #[test]
    fn logarithms_match_the_standard_library() {
        let mut x = 1e-300;
        while x < 1e300 {
            assert_close(ln(x), x.ln(), 4e-16);
            x *= 1.37;
        }
        for x in [0.5, 0.707, 0.708, 1.0 - 1e-10, 1.0, 1.0 + 1e-10, 1.414, 1.415] {
            assert!((ln(x) - x.ln()).abs() <= 1e-15 * x.ln().abs(), "{x}");
        }
    }

    #[test]
    fn ln_rising_matches_the_scalar_version() {
        for x in [1e-100, 1e-3, 0.7, 9.5, 123.4, 1e7, 1e12] {
            for n in [0, 1, 2, 4, 5, 12, 300, 100_000] {
                let mut sum = LnRisingSum::default();
                sum.add(x, n);
                assert_close(sum.finish(), special::ln_rising(x, n), 1e-12);
            }
        }
    }

    #[test]
    fn products_do_not_underflow() {
        let mut product = LnProduct::ONE;
        let mut factors = [1.0; BATCH];
        factors[..100].fill(3e-30);
        (0..100_000).for_each(|_| product.multiply(&factors));
        assert_close(product.ln(), 1e7 * f64::from(3e-30_f32).ln(), 1e-7);
    }

    #[test]
    fn uniforms_follow_the_reference_generator() {
        use rand::{Rng, SeedableRng};
        use rand_xoshiro::Xoshiro128PlusPlus;

        let mut uniforms = Uniforms::new(&mut stream(1, Purpose::Start, 0, 0));
        let mut references: Vec<Xoshiro128PlusPlus> = (0..LANES)
            .map(|lane| {
                let words = uniforms.state.iter().flat_map(|word| word[lane].to_le_bytes());
                let mut seed = [0; 16];
                seed.iter_mut().zip(words).for_each(|(byte, word)| *byte = word);
                Xoshiro128PlusPlus::from_seed(seed)
            })
            .collect();
        let mut out = [0.0; BATCH];
        for _ in 0..3 {
            uniforms.fill(&mut out);
            for (i, &value) in out.iter().enumerate() {
                let expected = references[i % LANES].next_u32() >> 9;
                assert_eq!(value, expected as f32 / (1 << 23) as f32);
                assert!((0.0..1.0).contains(&value));
            }
        }
    }
}
