//! Small, dependency-free datasets, so exercises are reproducible.

/// One input and its target.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sample {
    pub x: f64,
    pub y: f64,
}

/// A set of samples.
#[derive(Clone, Debug, PartialEq)]
pub struct Dataset {
    samples: Vec<Sample>,
}

impl Dataset {
    pub fn new(samples: Vec<Sample>) -> Self { Self { samples } }

    pub fn samples(&self) -> &[Sample] { &self.samples }

    pub fn len(&self) -> usize { self.samples.len() }

    pub fn is_empty(&self) -> bool { self.samples.is_empty() }
}

/// A small deterministic generator, so tests and examples agree.
///
/// This is a linear congruential generator, not a good source of
/// randomness. It is fine for repeatable teaching examples.
struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self { Self(seed) }

    /// A uniform number in `[0, 1)`.
    fn next_unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    /// A uniform number in `[-1, 1)`.
    fn next_signed(&mut self) -> f64 { self.next_unit() * 2.0 - 1.0 }
}

/// `y = slope * x + intercept + noise`, with `x` in `[-1, 1)`.
pub fn line(count: usize, slope: f64, intercept: f64, noise: f64, seed: u64) -> Dataset {
    let mut rng = Lcg::new(seed);
    let samples = (0..count)
        .map(|_| {
            let x = rng.next_signed();
            let y = slope * x + intercept + noise * rng.next_signed();
            Sample { x, y }
        })
        .collect();
    Dataset::new(samples)
}
