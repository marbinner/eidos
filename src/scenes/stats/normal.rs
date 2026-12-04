//! The normal distribution, from six sides, one picture each (tabs over the picture).
//!
//! - The bell: its two numbers μ and σ as handles (the peak, and the point where the
//!   curve bends), the shares within 1, 2 and 3 σ, a z scale that moves and stretches
//!   with it, and the same curve on a logarithmic axis, where it is a parabola; beside
//!   it the chance of landing beyond kσ for k up to 6, against a tail that falls only
//!   exponentially.
//! - Adding two: one density slid across another, the area of their product tracing
//!   the density of the sum (bells, flat blocks or two-sided exponentials, in closed
//!   form): the means add, the variances add, and only the bell comes back a bell.
//! - Only the bell: three properties no other distribution has. The most entropy for
//!   its mean and variance; a sample's mean independent of its spread (clouds of
//!   simulated samples from three sources); a cloud of two independent coordinates that
//!   looks the same after any turn (three clouds turning, with the exact density of
//!   their shadows).
//! - Relatives: simulated normal numbers squared, divided, exponentiated, standardised
//!   with an estimated spread, each histogram under the curve it should follow.
//! - Is it a bell?: quantile-against-quantile plots of samples from five sources.
//! - Five sigma: a heavy-tailed source with the bell's spread, counted beyond kσ over a
//!   million simulated draws, against what the bell says.
//!
//! Every sample is simulated from a seed. The numbers in the captions are worked out by
//! the functions the picture uses, and held by the tests at the end.

use super::plot::{self, button, even_row, Axis, Film, Glide, Label, Labels, Plot, Rect, AXES, BUTTONS, CURVES, MARKS, OWN};
use super::*;
use crate::math::laws::{self, Law};
use crate::math::stats::{self as st, Dist, Histogram};

pub const DEF: SceneDef = SceneDef {
    id: "normal",
    title: "The normal distribution",
    group: EACH,
    blurb: "The bell curve from several sides: what its two numbers mean, why sums land on it, which properties single it out, and how to tell when data do not follow it.",
    make: |_| Box::new(Normal::create()),
};

// ----- the mathematics ---------------------------------------------------------------

const SQRT2: f64 = std::f64::consts::SQRT_2;
const SQRT3: f64 = 1.732_050_807_568_877_2;

/// The share of any bell within k standard deviations of its mean, erf(k/√2).
fn within(k: f64) -> f64 {
    st::erf(k / SQRT2)
}

/// The share of any bell more than k standard deviations from its mean, on either
/// side: erfc(k/√2), which keeps its digits far out.
fn beyond(k: f64) -> f64 {
    st::erfc(k / SQRT2)
}

/// The same for the two-sided exponential with spread 1 (scale 1/√2): e^{−√2 k}.
fn two_sided_beyond(k: f64) -> f64 {
    (-SQRT2 * k.max(0.0)).exp()
}

/// The heavy-tailed source of this scene: Student's t with 3 degrees of freedom,
/// scaled to spread 1 (its variance is 3, so divided by √3).
fn heavy() -> laws::StudentT {
    laws::StudentT { df: 3.0, location: 0.0, scale: 1.0 / SQRT3 }
}

/// Its share more than k spreads from its centre, on either side.
fn heavy_beyond(k: f64) -> f64 {
    2.0 * Law::survival(&heavy(), k.max(0.0)).min(0.5)
}

/// The density at x of a bell with mean `mu` and spread `sd`.
fn bell(x: f64, mu: f64, sd: f64) -> f64 {
    if sd > 0.0 {
        st::normal_pdf((x - mu) / sd) / sd
    } else {
        f64::NAN
    }
}

/// How far apart the two humps are, in spreads of the whole, unless the visitor moves
/// them: each hump is then a bell of spread √(1 − 0.81) = 0.44.
const HUMPS: f64 = 0.9;
/// The furthest apart they may be moved (each hump then has spread 0.2).
const HUMPS_MOST: f64 = 0.98;

/// Shapes a distribution can have, each with its mean and spread given: what is
/// compared with the bell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    Bell,
    /// A flat block (the uniform distribution).
    Block,
    /// The two-sided exponential (the Laplace distribution).
    TwoSided,
    /// Two bells, half the probability in each, `a` spreads either side of the mean.
    Humps,
}

impl Shape {
    /// The density at x of this shape with mean `m` and spread `s` (> 0); for the
    /// humps, `a` is how far each is from the mean in spreads (below 1).
    fn density(self, x: f64, m: f64, s: f64, a: f64) -> f64 {
        if s.is_nan() || s <= 0.0 || x.is_nan() {
            return f64::NAN;
        }
        let z = (x - m) / s;
        let d = match self {
            Shape::Bell => st::normal_pdf(z),
            Shape::Block => {
                if z.abs() <= SQRT3 {
                    1.0 / (2.0 * SQRT3)
                } else {
                    0.0
                }
            }
            // (scale b = 1/√2, so that the variance 2b² is 1: e^{−|z|/b} / (2b))
            Shape::TwoSided => (-SQRT2 * z.abs()).exp() / SQRT2,
            Shape::Humps => {
                let a = a.max(0.0).min(HUMPS_MOST);
                let w = (1.0 - a * a).sqrt();
                0.5 * (st::normal_pdf((z - a) / w) + st::normal_pdf((z + a) / w)) / w
            }
        };
        d / s
    }

    /// The entropy of this shape with spread 1, in nats (−∫ f ln f): in closed form but
    /// for the humps, which take a quadrature (a few hundred microseconds).
    fn entropy(self, a: f64) -> f64 {
        match self {
            Shape::Bell => 0.5 * (2.0 * std::f64::consts::PI * std::f64::consts::E).ln(),
            Shape::Block => (2.0 * SQRT3).ln(),
            Shape::TwoSided => 1.0 + SQRT2.ln(),
            Shape::Humps => {
                let a = a.max(0.0).min(HUMPS_MOST);
                let f = |x: f64| {
                    let d = Shape::Humps.density(x, 0.0, 1.0, a);
                    if d > 0.0 {
                        -d * d.ln()
                    } else {
                        0.0
                    }
                };
                laws::integrate_pieces(f, &[-12.0, -a - 1e-9, 0.0, a + 1e-9, 12.0])
            }
        }
    }

    /// Its excess kurtosis (with spread 1): how much heavier its tails are than a bell's.
    fn kurtosis(self, a: f64) -> f64 {
        match self {
            Shape::Bell => 0.0,
            Shape::Block => -1.2,
            Shape::TwoSided => 3.0,
            // (E Z⁴ of the mixture: a⁴ + 6a²w² + 3w⁴, with w² = 1 − a²)
            Shape::Humps => {
                let (a2, w2) = (a * a, 1.0 - a * a);
                a2 * a2 + 6.0 * a2 * w2 + 3.0 * w2 * w2 - 3.0
            }
        }
    }

    /// One draw with mean 0 and spread 1.
    fn draw(self, rng: &mut Rng) -> f64 {
        match self {
            Shape::Bell => st::normal(rng),
            Shape::Block => SQRT3 * (2.0 * st::unit(rng) - 1.0),
            Shape::TwoSided => {
                let e = -st::unit(rng).ln() / SQRT2;
                if st::unit(rng) < 0.5 {
                    -e
                } else {
                    e
                }
            }
            Shape::Humps => {
                let side = if st::unit(rng) < 0.5 { -HUMPS } else { HUMPS };
                side + (1.0 - HUMPS * HUMPS).sqrt() * st::normal(rng)
            }
        }
    }

    /// Its name, as the picture and the panel give it.
    fn name(self) -> &'static str {
        match self {
            Shape::Bell => "the bell",
            Shape::Block => "flat block",
            Shape::TwoSided => "two-sided exponential",
            Shape::Humps => "two humps",
        }
    }
}

/// The density at x of X + Y, for X of this shape with mean and spread `one`, Y with
/// `two`, independent; in closed form for bells, flat blocks and two-sided
/// exponentials. A spread of 0 is a value that is always the same (the other's density,
/// moved); both 0 has no density (NaN).
fn sum_density(shape: Shape, one: (f64, f64), two: (f64, f64), x: f64) -> f64 {
    let ((m1, s1), (m2, s2)) = (one, two);
    let (m, d) = (m1 + m2, x - m1 - m2);
    if !(s1 >= 0.0 && s2 >= 0.0) || x.is_nan() || (s1 == 0.0 && s2 == 0.0) {
        return f64::NAN;
    }
    if s1 == 0.0 || s2 == 0.0 {
        return shape.density(x, m, s1.max(s2), HUMPS);
    }
    match shape {
        Shape::Bell | Shape::Humps => bell(x, m, s1.hypot(s2)),
        Shape::Block => {
            // the length of the overlap of [−a₁, a₁] and [d − a₂, d + a₂], over 4 a₁ a₂
            let (a1, a2) = (SQRT3 * s1, SQRT3 * s2);
            let overlap = (a1.min(d + a2) - (-a1).max(d - a2)).max(0.0);
            overlap / (4.0 * a1 * a2)
        }
        Shape::TwoSided => {
            // the characteristic functions multiply: 1/((1 + b₁²t²)(1 + b₂²t²)) splits
            // into b₁²/(1 + b₁²t²) − b₂²/(1 + b₂²t²) over b₁² − b₂²
            let (b1, b2, d) = (s1 / SQRT2, s2 / SQRT2, d.abs());
            if (b1 - b2).abs() <= 1e-5 * b1.max(b2) {
                let b = 0.5 * (b1 + b2);
                (1.0 + d / b) * (-d / b).exp() / (4.0 * b)
            } else {
                (b1 * (-d / b1).exp() - b2 * (-d / b2).exp()) / (2.0 * (b1 * b1 - b2 * b2))
            }
        }
    }
}

/// Where the density of a cloud of two independent coordinates of this shape (each
/// with spread 1) falls off: the edge of the region holding `share` of its
/// probability, as (the region's kind, its size). The bell's is a circle of this
/// radius, the two-sided exponential's a diamond |x| + |y| = this; the flat block's is
/// its whole square, of this half-side, holding everything.
fn cloud_edge(shape: Shape, share: f64) -> f64 {
    match shape {
        // P(R ≤ r) = 1 − e^{−r²/2}
        Shape::Bell | Shape::Humps => (-2.0 * (1.0 - share).ln()).sqrt(),
        Shape::Block => SQRT3,
        // |X| + |Y| is a gamma of shape 2 and rate √2: P(≤ c) = 1 − e^{−u}(1 + u), u = √2 c
        Shape::TwoSided => laws::find_root(|u| (-u).exp() * (1.0 + u) - (1.0 - share), 0.0, 60.0).unwrap_or(f64::NAN) / SQRT2,
    }
}

/// The sources the samples come from, each with mean 0 and spread 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
    Bell,
    /// An exponential less its mean: a long tail to the right.
    Skewed,
    /// Student's t with 3 degrees of freedom, scaled (see [`heavy`]).
    Heavy,
    /// A flat block: nothing beyond √3.
    Bounded,
    /// Two bells, half the draws from each (as [`Shape::Humps`] at [`HUMPS`]).
    TwoBells,
}

const SOURCES: [Source; 5] = [Source::Bell, Source::Skewed, Source::Heavy, Source::Bounded, Source::TwoBells];

impl Source {
    fn draw(self, rng: &mut Rng) -> f64 {
        match self {
            Source::Bell => st::normal(rng),
            Source::Skewed => -st::unit(rng).ln() - 1.0,
            Source::Heavy => Law::sample(&heavy(), rng),
            Source::Bounded => Shape::Block.draw(rng),
            Source::TwoBells => Shape::Humps.draw(rng),
        }
    }

    /// Its name on the picture.
    fn name(self) -> &'static str {
        match self {
            Source::Bell => "a bell",
            Source::Skewed => "a skewed source",
            Source::Heavy => "a heavy-tailed source",
            Source::Bounded => "a bounded source",
            Source::TwoBells => "two bells mixed",
        }
    }

    /// What its quantile plot looks like.
    fn look(self) -> &'static str {
        match self {
            Source::Bell => "a straight line",
            Source::Skewed => "bent: a long tail to the right",
            Source::Heavy => "both ends bent away: long tails",
            Source::Bounded => "both ends flattened: no tails",
            Source::TwoBells => "steep in the middle",
        }
    }
}

/// The sources of the clouds of samples' means and spreads.
const CLOUD_SOURCES: [Source; 3] = [Source::Bell, Source::Skewed, Source::Heavy];
/// Samples in each cloud.
const SAMPLES: usize = 1000;
/// The sizes of sample a visitor may choose for the clouds.
const SAMPLE_N: [usize; 2] = [2, 30];

/// For samples of `n` values from each cloud source: each sample's mean and standard
/// deviation (dividing by n − 1), `SAMPLES` of them.
fn clouds(n: usize, seed: u64) -> [Vec<(f64, f64)>; 3] {
    let n = n.max(2);
    let mut rng = Rng::new(seed);
    let mut values = vec![0.0; n];
    CLOUD_SOURCES.map(|source| {
        (0..SAMPLES)
            .map(|_| {
                for v in values.iter_mut() {
                    *v = source.draw(&mut rng);
                }
                (st::mean(&values), st::sd(&values))
            })
            .collect()
    })
}

/// The correlation of the samples' means and spreads, and of their means' distances
/// from the true mean 0 and their spreads (0 for fewer than three).
fn cloud_r(cloud: &[(f64, f64)]) -> (f64, f64) {
    if cloud.len() < 3 {
        return (0.0, 0.0);
    }
    let (m, s): (Vec<f64>, Vec<f64>) = cloud.iter().copied().unzip();
    let far: Vec<f64> = m.iter().map(|v| v.abs()).collect();
    (st::correlation(&m, &s), st::correlation(&far, &s))
}

/// Points in each cloud of two independent coordinates.
const PAIRS: usize = 1500;
/// The shapes of the turning clouds.
const PAIR_SHAPES: [Shape; 3] = [Shape::Bell, Shape::Block, Shape::TwoSided];

fn pairs(seed: u64) -> [Vec<(f64, f64)>; 3] {
    let mut rng = Rng::new(seed);
    PAIR_SHAPES.map(|shape| (0..PAIRS).map(|_| (shape.draw(&mut rng), shape.draw(&mut rng))).collect())
}

/// The density at x of a cloud's shadow on the horizontal axis after it has turned by
/// `theta` (radians): the law of X cos θ − Y sin θ, which for these symmetric shapes is
/// the sum of one with spread |cos θ| and one with spread |sin θ|.
fn shadow_density(shape: Shape, theta: f64, x: f64) -> f64 {
    sum_density(shape, (0.0, theta.cos().abs()), (0.0, theta.sin().abs()), x)
}

/// The excess kurtosis of that shadow: the fourth cumulant adds, and scales by the
/// fourth power, so it is κ (cos⁴θ + sin⁴θ).
fn shadow_kurtosis(shape: Shape, theta: f64) -> f64 {
    let (c, s) = (theta.cos(), theta.sin());
    shape.kurtosis(HUMPS) * (c.powi(4) + s.powi(4))
}

/// Draws in each histogram of the relatives.
const KIN_DRAWS: usize = 4000;

/// A histogram of simulated draws under the curve they should follow.
#[derive(Clone, Debug, Default)]
struct Kin {
    lo: f64,
    hi: f64,
    width: f64,
    /// Each bin's count over the draws times the bin's width (a density).
    heights: Vec<f64>,
    counts: Vec<u64>,
    /// The share of the draws beyond the chart.
    outside: f64,
    /// The largest gap between the draws' cumulative share and the law's cumulative
    /// probability (Kolmogorov's distance).
    gap: f64,
    law: Option<Dist>,
}

impl Kin {
    fn of(values: &[f64], lo: f64, hi: f64, bins: usize, law: Dist) -> Kin {
        let h = Histogram::of(values, lo, hi, bins);
        let n = values.len().max(1) as f64;
        let inside: u64 = h.counts.iter().map(|&c| c as u64).sum();
        let mut sorted = st::sorted(values);
        sorted.retain(|v| v.is_finite());
        let m = sorted.len().max(1) as f64;
        let gap = sorted.iter().enumerate().map(|(i, &v)| (law.cdf(v) - i as f64 / m).abs().max((law.cdf(v) - (i + 1) as f64 / m).abs())).fold(0.0, f64::max);
        Kin {
            lo,
            hi,
            width: h.width(),
            heights: (0..h.counts.len()).map(|i| h.density(i)).collect(),
            counts: h.counts.iter().map(|&c| c as u64).collect(),
            outside: 1.0 - inside as f64 / n,
            gap,
            law: Some(law),
        }
    }
}

/// The four relatives, from simulated standard normal numbers: the sum of `squares`
/// squares; the ratio of two; e to the power of one; and a sample of `size` values'
/// mean over its estimated standard error.
fn kin(squares: usize, size: usize, seed: u64) -> [Kin; 4] {
    let (k, n) = (squares.max(1), size.max(2));
    let mut rng = Rng::new(seed);
    let mut z = move || st::normal(&mut rng);
    let sums: Vec<f64> = (0..KIN_DRAWS).map(|_| (0..k).map(|_| z().powi(2)).sum()).collect();
    let ratios: Vec<f64> = (0..KIN_DRAWS).map(|_| z() / z()).collect();
    let exps: Vec<f64> = (0..KIN_DRAWS).map(|_| z().exp()).collect();
    let mut sample = vec![0.0; n];
    let ts: Vec<f64> = (0..KIN_DRAWS)
        .map(|_| {
            for v in sample.iter_mut() {
                *v = z();
            }
            st::mean(&sample) / (st::sd(&sample) / (n as f64).sqrt())
        })
        .collect();
    let top = squares_reach(k);
    [
        Kin::of(&sums, 0.0, top, 40, Dist::ChiSquare { df: k as f64 }),
        Kin::of(&ratios, -6.0, 6.0, 48, Dist::Cauchy { centre: 0.0, scale: 1.0 }),
        Kin::of(&exps, 0.0, 6.0, 48, Dist::LogNormal { mu: 0.0, sigma: 1.0 }),
        Kin::of(&ts, -5.0, 5.0, 40, Dist::StudentT { df: (n - 1) as f64 }),
    ]
}

/// How far the chart of a sum of k squares reaches: a whole number past where all but
/// half a percent of the chi-square lies.
fn squares_reach(k: usize) -> f64 {
    Dist::ChiSquare { df: k.max(1) as f64 }.quantile(0.995).ceil().max(6.0)
}

/// The share of draws counted, and how many draws, in the race beyond kσ.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Tally {
    drawn: u64,
    /// How many landed more than k spreads from the centre, for k = 0 to 8.
    over: [u64; 9],
}

impl Tally {
    fn add(&mut self, x: f64) {
        self.drawn += 1;
        let a = x.abs();
        for (k, o) in self.over.iter_mut().enumerate() {
            if a > k as f64 {
                *o += 1;
            }
        }
    }

    fn share(&self, k: usize) -> f64 {
        if self.drawn == 0 {
            0.0
        } else {
            self.over.get(k).copied().unwrap_or(0) as f64 / self.drawn as f64
        }
    }
}

/// Draws from each source in the race beyond kσ.
const FIVE_DRAWS: u64 = 1_000_000;
/// Draws taken together as one step of the race, and steps a second.
const FIVE_BATCH: u64 = 2_000;
const FIVE_RATE: f32 = 100.0;
/// The race's sources: the bell, and the heavy-tailed source.
const FIVE_SOURCES: [Source; 2] = [Source::Bell, Source::Heavy];

/// Curves that never change, worked out once (a tail's share takes an incomplete gamma
/// or beta function, a microsecond or so a point): the shares beyond k on the tail
/// chart (the bell's and the two-sided exponential's) and on the race's (the bell's and
/// the heavy-tailed source's), in log₁₀, and the race's two densities.
struct Fixed {
    tail_bell: Vec<(f64, f64)>,
    tail_two: Vec<(f64, f64)>,
    five_bell: Vec<(f64, f64)>,
    five_heavy: Vec<(f64, f64)>,
    dens_bell: Vec<(f64, f64)>,
    dens_heavy: Vec<(f64, f64)>,
}

impl Fixed {
    fn new() -> Fixed {
        let line = |range: [f64; 2], n: usize, g: &dyn Fn(f64) -> f64| -> Vec<(f64, f64)> { (0..n).map(|i| along(range, i, n)).map(|x| (x, g(x))).collect() };
        let heavy = heavy();
        Fixed {
            tail_bell: line(TAIL_K, 261, &|k| beyond(k).log10()),
            tail_two: line(TAIL_K, 261, &|k| two_sided_beyond(k).log10()),
            five_bell: line(FIVE_K, 341, &|k| beyond(k).log10()),
            five_heavy: line(FIVE_K, 341, &|k| heavy_beyond(k).log10()),
            dens_bell: line([-6.0, 6.0], 301, &|x| bell(x, 0.0, 1.0)),
            dens_heavy: line([-6.0, 6.0], 301, &|x| Law::density(&heavy, x)),
        }
    }
}

// ----- what the scene shows ------------------------------------------------------------

/// The six pictures, one for each tab over the picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Picture {
    Bell,
    Sum,
    Only,
    Relatives,
    Check,
    Five,
}

const PICTURES: [Picture; 6] = [Picture::Bell, Picture::Sum, Picture::Only, Picture::Relatives, Picture::Check, Picture::Five];

impl Picture {
    fn tab(self) -> &'static str {
        match self {
            Picture::Bell => "the bell",
            Picture::Sum => "adding two",
            Picture::Only => "only the bell",
            Picture::Relatives => "relatives",
            Picture::Check => "is it a bell?",
            Picture::Five => "five sigma",
        }
    }
}

/// The three properties "only the bell" shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Only {
    Entropy,
    MeanSd,
    Round,
}

const ONLY: [Only; 3] = [Only::Entropy, Only::MeanSd, Only::Round];

impl Only {
    fn tab(self) -> &'static str {
        match self {
            Only::Entropy => "most entropy",
            Only::MeanSd => "mean and spread",
            Only::Round => "round",
        }
    }
}

/// What the bell's entropy is compared with.
const RIVALS: [Shape; 3] = [Shape::Block, Shape::TwoSided, Shape::Humps];
/// What can be added in "adding two".
const ADDABLE: [Shape; 3] = [Shape::Bell, Shape::Block, Shape::TwoSided];

// The bell's chart: x from −6 to 6, its density up to 0.7 (the peak of the narrowest
// bell, σ = 0.6, is 0.66), and on the logarithmic axis from 10⁻⁶·⁵ up.
const BELL_X: [f64; 2] = [-6.0, 6.0];
const BELL_TOP: f64 = 0.7;
const BELL_LOG: [f64; 2] = [-6.5, 0.3];
const MU_RANGE: [f64; 2] = [-3.0, 3.0];
const SIGMA_RANGE: [f64; 2] = [0.6, 2.5];
/// The chart of the chance beyond kσ: k from 0 to 6.5, down to 10⁻⁹·⁶.
const TAIL_K: [f64; 2] = [0.0, 6.5];
const TAIL_LOG: [f64; 2] = [-9.6, 0.3];

// Adding two: x from −7 to 7, means from −2 to 2 and spreads from 0.4 to 2.
const SUM_X: [f64; 2] = [-7.0, 7.0];
const SUM_MEAN: [f64; 2] = [-2.0, 2.0];
const SUM_SPREAD: [f64; 2] = [0.4, 2.0];
/// The seconds the slide across takes.
const SLIDE_SECONDS: f64 = 7.0;
/// Points along each curve of a sum (an odd number: one in the middle).
const SUM_POINTS: usize = 401;

/// The entropy chart's x, and the points along the rival's curve.
const ENTROPY_X: [f64; 2] = [-4.0, 4.0];
const RIVAL_POINTS: usize = 321;

/// The race beyond kσ: k from 0 to 8.5, down to 10⁻¹⁰.
const FIVE_K: [f64; 2] = [0.0, 8.5];
const FIVE_LOG: [f64; 2] = [-10.0, 0.3];
/// Where a share of none is put, on the logarithmic axis (below the chart).
const NONE_YET: f64 = -12.0;

/// The seeds the experiments use (the captions' numbers are for these): the turning
/// clouds and the relatives, the clouds of means and spreads, the quantile plots, and
/// the race beyond kσ.
const SEED: u64 = 7;
const CLOUD_SEED: u64 = 39;
const QQ_SEED: u64 = 24;
const FIVE_SEED: u64 = 1;

/// One of the "things to try".
struct Trial {
    button: &'static str,
    caption: &'static str,
}

const TRIALS: [Trial; 6] = [
    Trial {
        button: r"one, two, three $\sigma$",
        caption: r"The standard bell, $\mu = 0$ and $\sigma = 1$. Within one $\sigma$ of the mean lies 68.27 % of it, within two 95.45 %, within three 99.73 % (the shaded bands). The curve bends at $\mu \pm \sigma$, the white dots: drag the right one to change $\sigma$, the top one to move $\mu$. The shares stay the same, because every bell is this one moved and stretched, and the $z$ scale under the axis moves and stretches with it.",
    },
    Trial {
        button: "on a logarithmic axis",
        caption: r"The same bell with its density on a logarithmic axis: a parabola, since $\ln f(x) = -(x - \mu)^2/(2\sigma^2)$ plus a constant. It falls ever faster. The two-sided exponential with the same mean and spread (orange) is a tent of two straight lines. On the right, the chance of landing more than $k\sigma$ from the mean: 0.32, 0.046, 0.0027, $6.3 \times 10^{-5}$, $5.7 \times 10^{-7}$ and $2.0 \times 10^{-9}$ for $k = 1$ to 6. The two-sided exponential's falls by the same factor at every step, $e^{-\sqrt{2}} = 0.24$, and at $k = 6$ is $2.1 \times 10^{-4}$, about 100 000 times the bell's.",
    },
    Trial {
        button: "add two: variances add",
        caption: r"Two independent bells of spread 1, $X$ (green) and $Y$ (orange). Slide $Y$ across: at each $s$ the area under their product (blue) is the density of the sum $X + Y$ at $s$, and the dot draws it below. The sum is a bell again; the means add, and the variances, not the spreads: its spread is $\sqrt{1 + 1} = 1.41$, not 2 (pink). Choose flat blocks instead and the sum is a triangle, no longer a flat block: of these, only the bell comes back as itself, and among all distributions of finite, non-zero variance only the bell does.",
    },
    Trial {
        button: "mean and spread of a sample",
        caption: r"1 000 simulated samples of 10 values from each of three sources, each source with mean 0 and spread 1; each dot is one sample, at its mean across and its standard deviation up. From a bell (the first) the cloud has no tilt and no shape: the correlation $r$ of mean and spread is 0.02, and of the mean's distance from 0 and the spread 0.00. From the skewed source a high mean comes with a large spread: $r = 0.79$. From the heavy-tailed one $r = -0.06$, near 0 (it changes a lot with new samples, as a few far values decide it), yet the cloud has a shape: the further the mean from 0, the larger the spread ($r = 0.50$ between the two). For samples of two or more independent draws from one distribution of finite, non-zero variance, the mean and the spread are independent only if that distribution is normal.",
    },
    Trial {
        button: "is it a bell?",
        caption: r"100 simulated values from each of five sources, sorted, each against where a bell's value of the same rank would lie. The bell's lie along the purple line ($r = 0.995$). The skewed source's bend, both ends above the line ($r = 0.913$); the heavy-tailed one's bend away from it at both ends, the lowest below and the highest above ($r = 0.959$); the bounded one's bend the other way, both ends flattened ($r = 0.967$); the two bells' climb steeply in the middle ($r = 0.973$). Every $r$ is high: the shape of the dots says more than the number.",
    },
    Trial {
        button: "five sigma",
        caption: r"A heavy-tailed source (Student's $t$ with 3 degrees of freedom, scaled to spread 1) against the bell with the same mean and spread, a million simulated draws from each. Beyond $5\sigma$ the bell puts $5.7 \times 10^{-7}$, one draw in about 1.7 million; the heavy-tailed source puts 0.0032 there, 5 650 times as much, and 3 224 of its draws landed there, none of the bell's. In the middle it is narrower than the bell, and beyond $2\sigma$ it has less (0.041 against 0.046): judged by the bell, data like these look tame in the middle and impossible in the tails.",
    },
];

/// The scene opens as the first experiment sets it up.
const OPENING: usize = 0;

// Kinds of line of this scene's own (see `plot::apart`): the leaders of labels, and
// dashed curves.
const LEADERS: u8 = OWN;
const DASHED: u8 = OWN + 1;

// The numbers that glide in `look`.
const LOG: usize = 0;
const COMPARE: usize = 1;
const MU: usize = 2;
const SIGMA: usize = 3;
const M1: usize = 4;
const S1: usize = 5;
const M2: usize = 6;
const S2: usize = 7;
const TOP_A: usize = 8;
const TOP_B: usize = 9;
const TOP_E: usize = 10;
const LOOKS: usize = 11;

// The scene's labels, one set for each chart, and its axes.
const L_BELL: usize = 0;
const L_TAIL: usize = 1;
const L_SUM_A: usize = 2;
const L_SUM_B: usize = 3;
const L_ENTROPY: usize = 4;
const L_FIVE: usize = 5;
const L_COUNT: usize = 6;

pub struct Normal {
    picture: Picture,
    // the bell
    mu: f64,
    sigma: f64,
    log: bool,
    compare: bool,
    // adding two
    shape: Shape,
    one: (f64, f64),
    two: (f64, f64),
    slide: Film,
    // only the bell
    only: Only,
    rival: Shape,
    humps: f64,
    /// The humps' entropy, worked out for this separation.
    humps_entropy: (f64, f64),
    sample_n: usize,
    sample_seed: u64,
    clouds: [Vec<(f64, f64)>; 3],
    reveal: Film,
    turn: Film,
    pairs: [Vec<(f64, f64)>; 3],
    // relatives
    squares: usize,
    t_size: usize,
    kin_seed: u64,
    kin: [Kin; 4],
    // is it a bell?
    qq_n: usize,
    qq_seed: u64,
    qq: [Vec<f64>; 5],
    qq_r: [f64; 5],
    // five sigma
    five_seed: u64,
    tally: [Tally; 2],
    five_rng: [Rng; 2],
    running: bool,
    pace: Pace,
    // how it is drawn: numbers that glide, labels, axes
    look: Glide,
    rival_curve: Glide,
    ranges: Glide,
    shares: Glide,
    labels: [Labels; L_COUNT],
    axes: [Axis; 24],
    /// A handle is held (what it moves is drawn where the hand puts it).
    held: bool,
    moving: bool,
    fixed: Fixed,
}

impl Normal {
    /// (Nothing here needs the graphics device, so the tests can make one too.)
    fn create() -> Normal {
        let mut s = Normal {
            picture: Picture::Bell,
            mu: 0.0,
            sigma: 1.0,
            log: false,
            compare: false,
            shape: Shape::Bell,
            one: (0.0, 1.0),
            two: (0.0, 1.0),
            slide: Film::new(SUM_X[1] - SUM_X[0], SLIDE_SECONDS),
            only: Only::MeanSd,
            rival: Shape::TwoSided,
            humps: HUMPS,
            humps_entropy: (HUMPS, Shape::Humps.entropy(HUMPS)),
            sample_n: 10,
            sample_seed: CLOUD_SEED,
            clouds: clouds(10, CLOUD_SEED),
            reveal: Film::new(SAMPLES as f64, 4.0),
            turn: Film::new(90.0, 9.0),
            pairs: pairs(SEED),
            squares: 1,
            t_size: 5,
            kin_seed: SEED,
            kin: kin(1, 5, SEED),
            qq_n: 100,
            qq_seed: QQ_SEED,
            qq: Default::default(),
            qq_r: [0.0; 5],
            five_seed: FIVE_SEED,
            tally: [Tally::default(); 2],
            five_rng: [Rng::new(SEED), Rng::new(SEED + 1)],
            running: false,
            pace: Pace::default(),
            look: Glide::default(),
            rival_curve: Glide::default(),
            ranges: Glide::default(),
            shares: Glide::default(),
            labels: Default::default(),
            axes: [Axis::default(); 24],
            held: false,
            moving: false,
            fixed: Fixed::new(),
        };
        s.make_qq();
        s.restart_race(FIVE_SEED);
        s.running = false;
        s.set_up(OPENING);
        s.snap();
        s
    }

    /// Set up one of the experiments in `TRIALS`: every setting it depends on.
    fn set_up(&mut self, k: usize) {
        match k {
            0 | 1 => {
                self.picture = Picture::Bell;
                (self.mu, self.sigma) = (0.0, 1.0);
                self.log = k == 1;
                self.compare = k == 1;
            }
            2 => {
                self.picture = Picture::Sum;
                self.shape = Shape::Bell;
                (self.one, self.two) = ((0.0, 1.0), (0.0, 1.0));
                self.slide = Film::new(SUM_X[1] - SUM_X[0], SLIDE_SECONDS);
                self.slide.play();
            }
            3 => {
                self.picture = Picture::Only;
                self.only = Only::MeanSd;
                self.new_clouds(10, CLOUD_SEED);
            }
            4 => {
                self.picture = Picture::Check;
                self.qq_n = 100;
                self.qq_seed = QQ_SEED;
                self.make_qq();
            }
            _ => {
                self.picture = Picture::Five;
                self.restart_race(FIVE_SEED);
            }
        }
    }

    /// New clouds of samples' means and spreads, shown coming in.
    fn new_clouds(&mut self, n: usize, seed: u64) {
        self.sample_n = n.clamp(SAMPLE_N[0], SAMPLE_N[1]);
        self.sample_seed = seed;
        self.clouds = clouds(self.sample_n, seed);
        self.reveal = Film::new(SAMPLES as f64, 4.0);
        self.reveal.play();
    }

    /// New samples for the quantile plots.
    fn make_qq(&mut self) {
        let mut rng = Rng::new(self.qq_seed);
        let n = self.qq_n.max(2);
        // (sorted, as the plots take them; and how straight each is, kept)
        self.qq = SOURCES.map(|source| st::sorted(&(0..n).map(|_| source.draw(&mut rng)).collect::<Vec<f64>>()));
        self.qq_r = std::array::from_fn(|i| qq_r(&self.qq[i]));
    }

    /// New draws for the relatives.
    fn make_kin(&mut self) {
        self.kin = kin(self.squares, self.t_size, self.kin_seed);
    }

    /// The race beyond kσ from the start, running.
    fn restart_race(&mut self, seed: u64) {
        self.five_seed = seed;
        self.tally = [Tally::default(); 2];
        self.five_rng = [Rng::new(seed), Rng::new(seed.wrapping_add(1))];
        self.running = true;
        self.pace.reset();
    }

    /// `steps` more steps of the race (each a batch of draws from both sources), up to
    /// its end.
    fn race_steps(&mut self, steps: usize) {
        for _ in 0..steps {
            if self.tally[0].drawn >= FIVE_DRAWS {
                break;
            }
            for (i, source) in FIVE_SOURCES.iter().enumerate() {
                for _ in 0..FIVE_BATCH {
                    let x = source.draw(&mut self.five_rng[i]);
                    self.tally[i].add(x);
                }
            }
        }
        if self.tally[0].drawn >= FIVE_DRAWS {
            self.running = false;
        }
    }

    /// The race, at its rate in the scene's time, within the frame's allowance.
    fn race(&mut self, dt: f32, real_dt: f32) {
        if !self.running || dt.is_nan() || dt <= 0.0 {
            return;
        }
        let mut turn = scene_turn(&mut self.pace, FIVE_RATE, dt, real_dt);
        while turn.next() {
            self.race_steps(1);
        }
        self.pace.end(turn);
    }

    /// The race run to its end at once (for the tests and the numbers).
    #[cfg(test)]
    fn finish_race(&mut self) {
        while self.running {
            self.race_steps(50);
        }
    }

    /// The humps' entropy, worked out again if their separation has changed.
    fn humps_entropy(&mut self) -> f64 {
        if self.humps_entropy.0 != self.humps {
            self.humps_entropy = (self.humps, Shape::Humps.entropy(self.humps));
        }
        self.humps_entropy.1
    }

    /// An entropy of the chart's: the humps' as kept.
    fn entropy_of(&self, shape: Shape) -> f64 {
        if shape == Shape::Humps {
            self.humps_entropy.1
        } else {
            shape.entropy(self.humps)
        }
    }

    /// The angle the clouds have turned through, in radians.
    fn theta(&self) -> f64 {
        self.turn.at().to_radians()
    }

    /// Where the numbers that glide are going.
    fn look_goal(&self) -> Vec<f32> {
        let mut g = vec![0.0f32; LOOKS];
        g[LOG] = self.log as u8 as f32;
        g[COMPARE] = self.compare as u8 as f32;
        g[MU] = self.mu as f32;
        g[SIGMA] = self.sigma as f32;
        (g[M1], g[S1], g[M2], g[S2]) = (self.one.0 as f32, self.one.1 as f32, self.two.0 as f32, self.two.1 as f32);
        let peak = |shape: Shape, s: f64| shape.density(0.0, 0.0, s, HUMPS);
        g[TOP_A] = (1.15 * peak(self.shape, self.one.1).max(peak(self.shape, self.two.1))) as f32;
        let joint = self.one.1.hypot(self.two.1);
        let wrong = if self.shape == Shape::Bell { peak(Shape::Bell, self.one.1 + self.two.1) } else { 0.0 };
        g[TOP_B] = (1.2 * sum_density(self.shape, (0.0, self.one.1), (0.0, self.two.1), 0.0).max(peak(self.shape, joint)).max(wrong)) as f32;
        g[TOP_E] = (1.12 * peak(Shape::Bell, 1.0).max(self.rival_peak())) as f32;
        g
    }

    fn rival_peak(&self) -> f64 {
        (0..RIVAL_POINTS).map(|i| self.rival.density(along(ENTROPY_X, i, RIVAL_POINTS), 0.0, 1.0, self.humps)).fold(0.0, f64::max)
    }

    fn rival_goal(&self) -> Vec<f32> {
        (0..RIVAL_POINTS).map(|i| self.rival.density(along(ENTROPY_X, i, RIVAL_POINTS), 0.0, 1.0, self.humps) as f32).collect()
    }

    /// The quantile plots' ranges up their sides: each sample's least and greatest
    /// values, with a little room.
    fn ranges_goal(&self) -> Vec<f32> {
        self.qq
            .iter()
            .flat_map(|v| {
                let (lo, hi) = v.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &x| (a.min(x), b.max(x)));
                let (lo, hi) = if lo.is_finite() && hi > lo { (lo, hi) } else { (-3.0, 3.0) };
                let pad = 0.08 * (hi - lo);
                [(lo - pad) as f32, (hi + pad) as f32]
            })
            .collect()
    }

    /// The measured shares beyond k = 1 to 8 for both sources of the race, in log₁₀
    /// (`NONE_YET` where none has gone that far).
    fn shares_goal(&self) -> Vec<f32> {
        self.tally.iter().flat_map(|t| (1..=8).map(move |k| if t.over[k] > 0 { t.share(k).log10() as f32 } else { NONE_YET as f32 })).collect()
    }

    /// Everything that glides, put where it is going at once.
    fn snap(&mut self) {
        self.look.snap(&self.look_goal());
        self.rival_curve.snap(&self.rival_goal());
        self.ranges.snap(&self.ranges_goal());
        self.shares.snap(&self.shares_goal());
    }

    /// The films and the race, by the scene's time, and the glides by real time.
    fn advance(&mut self, dt: f32, real_dt: f32) {
        match self.picture {
            Picture::Sum => {
                self.slide.advance(dt);
            }
            Picture::Only if self.only == Only::MeanSd => {
                self.reveal.advance(dt);
            }
            Picture::Only if self.only == Only::Round => {
                self.turn.advance(dt);
            }
            Picture::Five => self.race(dt, real_dt),
            _ => {}
        }
        self.humps_entropy();
        let mut moving = self.look.follow(&self.look_goal(), real_dt, false);
        moving |= self.rival_curve.follow(&self.rival_goal(), real_dt, false);
        moving |= self.ranges.follow(&self.ranges_goal(), real_dt, true);
        moving |= self.shares.follow(&self.shares_goal(), real_dt, false);
        // (what a handle moves is drawn where the hand puts it)
        if self.held {
            let mut g = self.look.shown.clone();
            let goal = self.look_goal();
            for i in [MU, SIGMA] {
                g[i] = goal[i];
            }
            self.look.snap(&g);
        }
        self.moving = moving;
    }

    /// Whether the picture shown has anything moving in it.
    fn busy(&self) -> bool {
        let film = match self.picture {
            Picture::Sum => self.slide.playing,
            Picture::Only => match self.only {
                Only::MeanSd => self.reveal.playing,
                Only::Round => self.turn.playing,
                Only::Entropy => false,
            },
            Picture::Five => self.running,
            _ => false,
        };
        film || self.moving || self.held || self.labels.iter().any(Labels::gliding)
    }

    /// Show a picture (from a tab), starting what it plays.
    fn show(&mut self, picture: Picture) {
        if self.picture == picture {
            return;
        }
        self.picture = picture;
        match picture {
            Picture::Sum if self.slide.ended() || self.slide.at() == 0.0 => self.slide.restart(),
            Picture::Only => self.show_only(self.only, true),
            Picture::Five if self.tally[0].drawn == 0 => self.restart_race(self.five_seed),
            _ => {}
        }
    }

    /// Show one of "only the bell"'s three pictures.
    fn show_only(&mut self, only: Only, again: bool) {
        if self.only == only && !again {
            return;
        }
        self.only = only;
        match only {
            Only::MeanSd if self.reveal.ended() || again => {
                self.reveal = Film::new(SAMPLES as f64, 4.0);
                self.reveal.play();
            }
            Only::Round if self.turn.ended() || self.turn.at() == 0.0 => {
                self.turn = Film::new(90.0, 9.0);
                self.turn.play();
            }
            _ => {}
        }
    }
}

/// The i-th of `n` points evenly across `range`.
fn along(range: [f64; 2], i: usize, n: usize) -> f64 {
    range[0] + (range[1] - range[0]) * i as f64 / (n.max(2) - 1) as f64
}

// ----- where things go -------------------------------------------------------------------

/// Where everything goes on a canvas (logical pixels).
#[derive(Clone, Copy, Debug)]
struct Layout {
    view: Vec2,
    narrow: bool,
    /// Text sizes: words, small print.
    text: f32,
    small: f32,
    side: f32,
    tabs: [Rect; 6],
    /// Under the tabs.
    below_tabs: f32,
    /// Too small for anything but the tabs.
    tiny: bool,
}

impl Layout {
    fn of(view: Vec2, inset: f32) -> Layout {
        let view = view.max(Vec2::ONE);
        let narrow = view.x < 640.0;
        let (text, small) = if narrow { (11.5, 10.5) } else { (13.0, 11.5) };
        let side = if narrow { 8.0 } else { 18.0 };
        let top = inset.max(0.0) + if narrow { 6.0 } else { 10.0 };
        let h = if narrow { 24.0 } else { 26.0 };
        let tabs: [Rect; 6] = if narrow {
            let (a, b) = (even_row(3, side, view.x - side, top, h, 5.0), even_row(3, side, view.x - side, top + h + 5.0, h, 5.0));
            std::array::from_fn(|i| if i < 3 { a[i] } else { b[i - 3] })
        } else {
            let r = even_row(6, side, (view.x - side).min(side + 6.0 * 126.0), top, h, 6.0);
            std::array::from_fn(|i| r[i])
        };
        let below_tabs = tabs[5].1.y + 8.0;
        let tiny = view.x < 240.0 || view.y - below_tabs < 150.0;
        Layout { view, narrow, text, small, side, tabs, below_tabs, tiny }
    }
}

/// A chart's rectangle inside a box, leaving `left`, `above`, `right` and `below`
/// pixels for what is written round it.
fn inside(b: Rect, left: f32, above: f32, right: f32, below: f32) -> Rect {
    let min = b.0 + Vec2::new(left, above);
    let max = (b.1 - Vec2::new(right, below)).max(min + Vec2::ONE);
    (min, max)
}

/// Whether a chart's rectangle has room for a chart.
fn roomy(r: Rect) -> bool {
    r.1.x - r.0.x >= 60.0 && r.1.y - r.0.y >= 40.0
}

/// A dashed curve y = g(x) across a chart, as exactly `n` points (so that `eidos
/// motion` can follow it): what lies beyond the chart is pressed against its edge,
/// unseen. (The kit's `path_even` draws solid lines only.)
#[allow(clippy::too_many_arguments)]
fn dashed_curve(f: &mut Frame, p: &Plot, kind: u8, n: usize, width: f32, color: Color, g: impl Fn(f64) -> f64) {
    let n = n.max(2);
    let (lo, hi) = p.rect;
    let pts: Vec<(Vec3, Color)> = (0..n)
        .map(|i| {
            let x = along(p.x, i, n);
            let at = p.at(x, g(x));
            let seen = at.is_finite() && plot::within(at, p.rect, 0.5);
            let at = if at.x.is_finite() { Vec2::new(at.x, if at.y.is_finite() { at.y } else { hi.y }) } else { lo };
            (f.hud(at.max(lo).min(hi)), if seen { color } else { color.a(0.0) })
        })
        .collect();
    let batch = plot::apart(f, kind, true);
    batch.brk();
    for (q, c) in pts {
        batch.push(q, width, c);
    }
    batch.brk();
}

/// Dots at screen points in dot batch `k`, each seen or not: one for each in every
/// frame, so the batch keeps its count.
fn dots_seen(f: &mut Frame, k: u8, pts: &[(Vec2, bool)], size: f32, color: Color) {
    let corner = Vec2::ZERO;
    let placed: Vec<(Vec3, Color)> = pts.iter().map(|&(p, seen)| (f.hud(if p.is_finite() { p } else { corner }), if seen && p.is_finite() { color } else { color.a(0.0) })).collect();
    let batch = plot::dot_batch(f, k);
    for (p, c) in placed {
        batch.push(p, size, c);
    }
}

// ----- the scene ---------------------------------------------------------------------------

impl Scene for Normal {
    fn view(&self) -> View {
        View::Flat { center: Vec2::ZERO, half_height: 1.0 }
    }

    fn settings(&self, s: &mut ViewSettings) {
        s.grid = false;
        s.bloom = s.bloom.min(0.2);
    }

    fn animated(&self) -> bool {
        self.busy()
    }

    fn pointer_hint(&self) -> Option<&'static str> {
        Some("tabs over the picture: six sides of the bell    white dots: drag    buttons on the picture: click")
    }

    fn ui(&mut self, ui: &mut egui::Ui, _: &Gfx) {
        self.panel(ui);
    }

    /// A link may name one of the things to try, `try=1` to `try=6` (the scene does not
    /// write such links itself: they are for pointing at a lesson, and for pictures of it).
    fn open_link(&mut self, state: &str) {
        let k = state.strip_prefix("try=").and_then(|k| k.parse::<usize>().ok());
        if let Some(k) = k.filter(|k| (1..=TRIALS.len()).contains(k)) {
            self.set_up(k - 1);
            self.snap();
        }
    }

    fn frame(&mut self, f: &mut Frame) {
        let lay = Layout::of(f.view_size(), f.top_inset);
        plot::hold(f, &[AXES, CURVES, MARKS, BUTTONS, LEADERS], &[MARKS, DASHED], &[0, 1, 2, 3, 4, 5]);
        // (the buttons first: a click on one is then not also a click on the picture)
        if !lay.tiny {
            for (r, picture) in lay.tabs.iter().zip(PICTURES) {
                if button(f, *r, picture.tab(), lay.small, self.picture == picture) {
                    self.show(picture);
                }
            }
        }
        self.held = false;
        if lay.tiny {
            self.advance(f.dt, f.real_dt);
            return;
        }
        let width = lay.view.x - 2.0 * lay.side;
        let used = wrapped_px(f, Vec2::new(lay.side, lay.below_tabs), width, self.headline(lay.narrow), lay.text, pal::TEXT.a(0.92));
        let area = (Vec2::new(lay.side, lay.below_tabs + used + 10.0), Vec2::new(lay.view.x - lay.side, lay.view.y - 8.0));
        if area.1.y - area.0.y < 120.0 {
            self.advance(f.dt, f.real_dt);
            return;
        }
        match self.picture {
            Picture::Bell => self.draw_bell(f, &lay, area),
            Picture::Sum => self.draw_sum(f, &lay, area),
            Picture::Only => self.draw_only(f, &lay, area),
            Picture::Relatives => self.draw_relatives(f, &lay, area),
            Picture::Check => self.draw_check(f, &lay, area),
            Picture::Five => self.draw_five(f, &lay, area),
        }
        self.advance(f.dt, f.real_dt);
    }
}

impl Normal {
    /// The sentence over the picture: what it shows.
    fn headline(&self, narrow: bool) -> &'static str {
        match (self.picture, self.only, narrow) {
            (Picture::Bell, _, false) => r"Two numbers make a bell: $\mu$, where it is centred, and $\sigma$, how wide it is. Drag the white dots.",
            (Picture::Bell, _, true) => r"$\mu$, where it is centred; $\sigma$, how wide. Drag the white dots.",
            (Picture::Sum, _, false) => r"Slide one density across another: the area under their product is the density of the sum $X + Y$ at $s$.",
            (Picture::Sum, _, true) => r"The area under the product of the two is the density of $X + Y$ at $s$.",
            (Picture::Only, Only::Entropy, false) => r"Of every shape with mean 0 and spread 1, the bell has the most entropy: it commits to the least.",
            (Picture::Only, Only::Entropy, true) => r"With mean 0 and spread 1, the bell has the most entropy.",
            (Picture::Only, Only::MeanSd, false) => r"Each dot is one simulated sample of $n$ values: its mean across, its standard deviation up.",
            (Picture::Only, Only::MeanSd, true) => r"Each dot: one simulated sample of $n$ values, its mean and its spread.",
            (Picture::Only, Only::Round, false) => r"Two independent coordinates of spread 1, simulated, turning about the centre; under each cloud its shadow's exact density.",
            (Picture::Only, Only::Round, true) => r"Two independent coordinates, turning; beside each, its shadow.",
            (Picture::Relatives, _, false) => r"Standard normal numbers $Z$ transformed: each histogram is 4 000 simulated draws, each curve the law they should follow.",
            (Picture::Relatives, _, true) => r"Normal numbers $Z$ transformed: 4 000 simulated draws each.",
            (Picture::Check, _, false) => r"Each simulated sample sorted, against where a bell's values of the same ranks would lie: a straight line means bell-shaped.",
            (Picture::Check, _, true) => r"Each sample sorted, against a bell's: straight means bell-shaped.",
            (Picture::Five, _, false) => r"A heavy-tailed source with the bell's mean and spread: how often its simulated draws land beyond $k\sigma$, against what the bell says.",
            (Picture::Five, _, true) => r"A heavy-tailed source against the bell, beyond $k\sigma$.",
        }
    }
}

// ----- the bell ----------------------------------------------------------------------------

impl Normal {
    fn draw_bell(&mut self, f: &mut Frame, lay: &Layout, area: Rect) {
        let (a0, a1) = area;
        let (w, h) = (a1.x - a0.x, a1.y - a0.y);
        let wide = !lay.narrow && w >= 860.0 && w > 1.05 * h;
        let (main_box, tail_box) = if wide {
            let split = a0.x + w * 0.6;
            ((a0, Vec2::new(split - 12.0, a1.y)), (Vec2::new(split + 12.0, a0.y), a1))
        } else {
            let split = a0.y + h * 0.6;
            ((a0, Vec2::new(a1.x, split)), (Vec2::new(a0.x, split + 8.0), a1))
        };
        let s = lay.small;
        // under the chart: the axis's numbers, the z scale, and three brackets
        let below = 5.0 * s + 52.0;
        let rect = inside(main_box, 46.0, 40.0, 8.0, below);
        if roomy(rect) {
            self.bell_chart(f, lay, rect);
        }
        let tail = inside(tail_box, 46.0, 40.0, 10.0, s + 22.0);
        if roomy(tail) {
            self.tail_chart(f, lay, tail);
        }
    }

    /// The bell, its bands, its handles, the z scale and the brackets under it.
    fn bell_chart(&mut self, f: &mut Frame, lay: &Layout, rect: Rect) {
        let s = lay.small;
        let l = &self.look;
        let (mu, sig, wl, cmp) = (l.get(MU) as f64, l.get(SIGMA) as f64, l.get(LOG).clamp(0.0, 1.0) as f64, l.get(COMPARE).clamp(0.0, 1.0));
        let lin = Plot::new(rect, BELL_X, [0.0, BELL_TOP]);
        let logp = Plot::new(rect, BELL_X, BELL_LOG);
        // a density as the chart's y, on the way from the one axis to the other
        let y_of = |v: f64| -> f64 {
            let a = lin.px_y(v);
            let b = logp.px_y(v.max(1e-300).log10().max(-60.0));
            lin.y_at(a + (b - a) * wl as f32)
        };
        self.axes[0].x(f, &lin, lin.x, "", s);
        if wl < 0.5 {
            self.axes[1].y(f, &lin, lin.y, "density", s);
            lin.title(f, r"$f(x) = \frac{1}{\sigma\sqrt{2\pi}}\, e^{-(x - \mu)^2/(2\sigma^2)}$", lay.text);
        } else {
            self.axes[2].log_y(f, &logp, logp.y, "density, on a logarithmic axis", s);
            lin.title(f, r"$\ln f(x) = -\frac{(x - \mu)^2}{2\sigma^2} - \ln(\sigma\sqrt{2\pi})$: a parabola", lay.text);
        }
        // the bands within 1, 2 and 3 σ (areas: they fade on the logarithmic axis)
        let fade = ((1.0 - wl) * (1.0 - wl)) as f32;
        if fade > 0.01 {
            for k in [3.0, 2.0, 1.0] {
                lin.area(f, mu - k * sig, mu + k * sig, 0.0, 160, TRUTH.a(0.13 * fade), |x| bell(x, mu, sig));
            }
        }
        // the curve, and the two-sided exponential to compare
        // (sampled at fixed places of z = (x − μ)/σ, so that the curve moves and stretches
        // with the bell as a whole: on a grid fixed in x, the tent's corner would be cut
        // differently at every μ, and its points would slide to and fro along it)
        let n = 601;
        let curve = |g: &dyn Fn(f64) -> f64| -> Vec<(f64, f64)> { (0..n).map(|i| mu + sig * along([-15.0, 15.0], i, n)).map(|x| (x, y_of(g(x)))).collect() };
        lin.path_even(f, CURVES, curve(&|x| Shape::TwoSided.density(x, mu, sig, 0.0)), 360, 1.8, OTHER.a(0.95 * cmp));
        lin.path_even(f, CURVES, curve(&|x| bell(x, mu, sig)), 360, 2.4, TRUTH);
        // the mean, and where the curve bends
        let peak = bell(mu, mu, sig);
        let (top, bend) = (lin.at(mu, y_of(peak)), y_of(bell(mu + sig, mu, sig)));
        plot::dashed_of(f, MARKS, Vec2::new(top.x, rect.1.y), top, 1.0, pal::WHITE.a(0.45));
        lin.dots(f, 0, &[(mu - sig, bend)], 8.0, pal::WHITE);
        if let Some((x, _)) = lin.handle(f, 1, mu, y_of(peak), pal::WHITE) {
            self.mu = x.max(MU_RANGE[0]).min(MU_RANGE[1]);
            self.held = true;
        }
        if let Some((x, _)) = lin.handle(f, 2, mu + sig, bend, pal::WHITE) {
            self.sigma = (x - self.mu).max(SIGMA_RANGE[0]).min(SIGMA_RANGE[1]);
            self.held = true;
        }
        let (left, right) = (lin.at(mu - sig, bend), lin.at(mu + sig, bend));
        let bends = if wl < 0.5 { "bends here" } else { "" };
        let mut labels = vec![
            Label::new(top + Vec2::new(10.0, -6.0), Align2::LEFT_BOTTOM, format!(r"$\mu = {}$: mean, median and mode", num(self.mu, 2)), pal::WHITE).or(top + Vec2::new(-10.0, -6.0), Align2::RIGHT_BOTTOM),
            Label::new(right + Vec2::new(10.0, -4.0), Align2::LEFT_BOTTOM, format!(r"$\mu + \sigma$ {bends} ($\sigma = {}$)", num(self.sigma, 2)), pal::WHITE).or(right + Vec2::new(10.0, 4.0), Align2::LEFT_TOP).key("plus"),
            Label::new(left + Vec2::new(-10.0, -4.0), Align2::RIGHT_BOTTOM, format!(r"$\mu - \sigma$ {bends}"), pal::WHITE.a(0.85)).or(left + Vec2::new(-10.0, 4.0), Align2::RIGHT_TOP).key("minus"),
        ];
        let tent_x = mu + 2.6 * sig;
        // (always in its place, and seen as much as the curve is: a label that came and
        // went would come from the chart's corner)
        let tent = lin.at(tent_x, y_of(Shape::TwoSided.density(tent_x, mu, sig, 0.0)));
        labels.push(Label::new(tent + Vec2::new(8.0, -4.0), Align2::LEFT_BOTTOM, r"two-sided exponential, the same $\mu$ and $\sigma$", OTHER.a(cmp)).or(tent + Vec2::new(-8.0, -4.0), Align2::RIGHT_BOTTOM));
        for at in [top, left, right] {
            self.labels[L_BELL].avoid((at - Vec2::splat(9.0), at + Vec2::splat(9.0)));
        }
        self.moving |= self.labels[L_BELL].place(f, rect, s, LEADERS, labels);
        // the z scale: it moves and stretches with the bell
        let zy = rect.1.y + s + 18.0;
        plot::line_of(f, MARKS, Vec2::new(rect.0.x, zy), Vec2::new(rect.1.x, zy), 1.0, pal::DIM.a(0.5));
        f.text_px(Vec2::new(rect.0.x - 8.0, zy), r"$z$", s, pal::TEXT, Align2::RIGHT_CENTER);
        for z in -3..=3 {
            let x = lin.px_x(mu + z as f64 * sig);
            let seen = if x >= rect.0.x - 0.5 && x <= rect.1.x + 0.5 { 1.0 } else { 0.0 };
            let x = x.max(rect.0.x).min(rect.1.x);
            plot::line_of(f, MARKS, Vec2::new(x, zy - 4.0), Vec2::new(x, zy + 4.0), 1.0, pal::TEXT.a(0.8 * seen));
            f.text_px(Vec2::new(x, zy + 6.0), num(z as f64, 0), s, pal::TEXT.a(0.85 * seen), Align2::CENTER_TOP);
        }
        // the brackets: what lies within 1, 2 and 3 σ
        for k in 1..=3 {
            let y = zy + 2.0 * s + 14.0 + (k - 1) as f32 * (s + 8.0);
            let (xl, xr) = (lin.px_x(mu - k as f64 * sig), lin.px_x(mu + k as f64 * sig));
            let (cl, cr) = (xl.max(rect.0.x).min(rect.1.x), xr.max(rect.0.x).min(rect.1.x));
            let ends = [(xl, cl), (xr, cr)].map(|(x, c)| (c, if (x - c).abs() < 0.5 { 1.0 } else { 0.0 }));
            plot::line_of(f, MARKS, Vec2::new(cl, y), Vec2::new(cr, y), 1.2, TRUTH.a(0.75));
            for (x, seen) in ends {
                plot::line_of(f, MARKS, Vec2::new(x, y - 4.0), Vec2::new(x, y + 4.0), 1.2, TRUTH.a(0.75 * seen));
            }
            // (beside the bracket's right end, or its left end where there is no room)
            let share = num(100.0 * within(k as f64), 2);
            let text = if lay.narrow { format!("{share} %") } else { format!(r"{share} % within ${k}\sigma$") };
            // (pressed in from the chart's right edge, over the bracket, where it runs out of
            // room: it slides, and never jumps to the other end)
            let wide = f.text_size(&text, s).x + 14.0;
            let x = (cr + 8.0).min(rect.1.x + 8.0 - wide).max(rect.0.x - 30.0);
            f.caption_px(Vec2::new(x, y), text, s, TRUTH, Align2::LEFT_CENTER);
        }
    }

    /// The chance of landing more than kσ from the mean, for any bell, against the
    /// two-sided exponential's.
    fn tail_chart(&mut self, f: &mut Frame, lay: &Layout, rect: Rect) {
        let s = lay.small;
        let p = Plot::new(rect, TAIL_K, TAIL_LOG);
        self.axes[3].x(f, &p, p.x, r"$k$", s);
        self.axes[4].log_y(f, &p, p.y, "", s);
        p.title(f, r"the chance of landing more than $k\sigma$ from $\mu$", lay.text);
        p.path_even(f, CURVES, self.fixed.tail_two.iter().copied(), 300, 1.8, OTHER);
        p.path_even(f, CURVES, self.fixed.tail_bell.iter().copied(), 300, 2.4, TRUTH);
        let dots: Vec<(f64, f64)> = (1..=6).map(|k| (k as f64, beyond(k as f64).log10())).collect();
        p.dots(f, 0, &dots, 7.0, TRUTH);
        let mut labels: Vec<Label> = dots
            .iter()
            .map(|&(k, y)| {
                let at = p.at(k, y);
                Label::new(at + Vec2::new(-7.0, -2.0), Align2::RIGHT_BOTTOM, format!("${}$", num_sig(beyond(k), 2)), TRUTH).or(at + Vec2::new(7.0, 2.0), Align2::LEFT_TOP).key(("tail", k as u32))
            })
            .collect();
        let k = 4.3;
        let on = p.at(k, two_sided_beyond(k).log10());
        labels.push(Label::new(on + Vec2::new(6.0, -6.0), Align2::LEFT_BOTTOM, r"two-sided exponential: $e^{-\sqrt{2}\,k}$, a straight line", OTHER).or(on + Vec2::new(-6.0, -6.0), Align2::RIGHT_BOTTOM).leader(on));
        self.moving |= self.labels[L_TAIL].place(f, rect, s, LEADERS, labels);
    }
}

// ----- adding two ----------------------------------------------------------------------------

impl Normal {
    fn draw_sum(&mut self, f: &mut Frame, lay: &Layout, area: Rect) {
        let (a0, a1) = area;
        let s = lay.small;
        let l = &self.look;
        let (m1, s1, m2, s2) = (l.get(M1) as f64, l.get(S1) as f64, l.get(M2) as f64, l.get(S2) as f64);
        let (top_a, top_b) = (l.get(TOP_A).max(1e-3) as f64, l.get(TOP_B).max(1e-3) as f64);
        let shape = self.shape;
        // the foot: the play button and the numbers
        let foot_h = 2.0 * (s + 5.0) + 6.0;
        let usable = (a1.y - a0.y) - foot_h;
        let split = a0.y + usable * 0.5;
        let rect_a = inside((a0, Vec2::new(a1.x, split)), 46.0, 40.0, 8.0, 2.0 * s + 14.0);
        let rect_b = inside((Vec2::new(a0.x, split + 4.0), Vec2::new(a1.x, a1.y - foot_h)), 46.0, 40.0, 8.0, 2.0 * s + 14.0);
        let at = SUM_X[0] + self.slide.at();
        let f1 = move |x: f64| shape.density(x, m1, s1, HUMPS);
        let g = move |x: f64| shape.density(at - x, m2, s2, HUMPS);
        let h = move |x: f64| sum_density(shape, (m1, s1), (m2, s2), x);
        let n = SUM_POINTS;
        let xs: Vec<f64> = (0..n).map(|i| along(SUM_X, i, n)).collect();
        if roomy(rect_a) && roomy(rect_b) {
            let pa = Plot::new(rect_a, SUM_X, [0.0, top_a]);
            let pb = Plot::new(rect_b, SUM_X, [0.0, top_b]);
            self.axes[5].x(f, &pa, pa.x, r"$x$", s);
            self.axes[6].y(f, &pa, [0.0, top_a], "density", s);
            self.axes[7].x(f, &pb, pb.x, r"$s$", s);
            self.axes[8].y(f, &pb, [0.0, top_b], "density", s);
            let title = match shape {
                Shape::Block => "two independent flat blocks, $X$ and $Y$, and their product",
                Shape::TwoSided => "two independent two-sided exponentials, $X$ and $Y$, and their product",
                _ => "two independent bells, $X$ and $Y$, and their product",
            };
            pa.title(f, title, lay.text);
            pb.title(f, r"the density of the sum $X + Y$", lay.text);
            // the product: its area is the density of the sum at s
            pa.area(f, SUM_X[0], SUM_X[1], 0.0, 400, pal::BLUE.a(0.38), |x| f1(x) * g(x));
            pa.path_even(f, CURVES, xs.iter().map(|&x| (x, f1(x))), 360, 2.2, TRUTH);
            // (Y's curve on places fixed to it, so that it slides as a whole)
            pa.path_even(f, CURVES, (0..2 * n - 1).map(|i| along([-14.0, 14.0], i, 2 * n - 1) + at - m2).map(|x| (x, g(x))), 360, 2.0, OTHER);
            pa.path_even(f, CURVES, xs.iter().map(|&x| (x, f1(x) * g(x))), 360, 1.5, pal::BLUE);
            // Y's handle: at its peak
            let peak2 = shape.density(m2, m2, s2, HUMPS);
            if let Some((x, _)) = pa.handle(f, 3, at - m2, peak2, OTHER) {
                self.slide.seek(x + m2 - SUM_X[0]);
                self.slide.pause();
                self.held = true;
            }
            // below: the sum, drawn as far as s, and what it is compared with
            let here = h(at);
            let pts: Vec<(f64, f64)> = xs.iter().map(|&x| (x, h(x))).collect();
            let upto = (at - SUM_X[0]) / (SUM_X[1] - SUM_X[0]) * (n - 1) as f64;
            let joint = s1.hypot(s2);
            let m = m1 + m2;
            dashed_curve(f, &pb, DASHED, 300, 1.4, pal::WHITE.a(0.75), |x| shape.density(x, m, joint, HUMPS));
            let wrong = if shape == Shape::Bell { 0.9 } else { 0.0 };
            dashed_curve(f, &pb, DASHED, 300, 1.4, ALARM.a(wrong), |x| bell(x, m, s1 + s2));
            pb.reveal(f, CURVES, &pts, upto, false, 360, 2.4, pal::BLUE);
            plot::dashed_of(f, MARKS, pb.at(at, 0.0).max(rect_b.0).min(rect_b.1), pb.at(at, here).max(rect_b.0).min(rect_b.1), 1.0, pal::BLUE.a(0.6));
            pb.dots(f, 0, &[(at, here)], 8.0, pal::BLUE);
            // the labels
            let peak1 = shape.density(m1, m1, s1, HUMPS);
            let (x_top, y_top) = (pa.at(m1, peak1), pa.at(at - m2, peak2));
            // (the product's label at its balance point, which moves smoothly with s)
            let (mass, moment) = xs.iter().fold((0.0, 0.0), |(m, mx), &x| (m + f1(x) * g(x), mx + x * f1(x) * g(x)));
            let centre = if mass > 1e-300 { moment / mass } else { 0.5 * (m1 + at - m2) };
            let prod = pa.at(centre, f1(centre) * g(centre));
            let above = vec![
                Label::new(x_top + Vec2::new(-8.0, -4.0), Align2::RIGHT_BOTTOM, r"$X$", TRUTH).or(x_top + Vec2::new(8.0, -4.0), Align2::LEFT_BOTTOM),
                Label::new(y_top + Vec2::new(10.0, -4.0), Align2::LEFT_BOTTOM, r"$Y$, placed so that $x + y = s$ (drag)", OTHER).or(y_top + Vec2::new(-10.0, -4.0), Align2::RIGHT_BOTTOM),
                Label::new(prod + Vec2::new(8.0, -2.0), Align2::LEFT_BOTTOM, format!("their product: area ${}$", num(here, 3)), pal::BLUE).or(prod + Vec2::new(-8.0, -2.0), Align2::RIGHT_BOTTOM).leader(prod),
            ];
            self.labels[L_SUM_A].avoid((y_top - Vec2::splat(9.0), y_top + Vec2::splat(9.0)));
            self.moving |= self.labels[L_SUM_A].place(f, rect_a, s, LEADERS, above);
            let dot = pb.at(at, here);
            let fit_x = m + 1.9 * joint;
            let fit = pb.at(fit_x, shape.density(fit_x, m, joint, HUMPS));
            let bad_x = m - 2.4 * (s1 + s2);
            let bad = if shape == Shape::Bell { pb.at(bad_x, bell(bad_x, m, s1 + s2)) } else { Vec2::NAN };
            let same = match shape {
                Shape::Block => "a flat block with the sum's mean and spread",
                Shape::TwoSided => "a two-sided exponential with the sum's mean and spread",
                _ => r"a bell with mean $\mu_X + \mu_Y$, spread $\sqrt{\sigma_X^2 + \sigma_Y^2}$",
            };
            let below = vec![
                Label::new(dot + Vec2::new(10.0, -6.0), Align2::LEFT_BOTTOM, format!("$X + Y$ at $s = {}$: ${}$", num(at, 2), num(here, 3)), pal::BLUE).or(dot + Vec2::new(-10.0, -6.0), Align2::RIGHT_BOTTOM),
                Label::new(fit + Vec2::new(8.0, -4.0), Align2::LEFT_BOTTOM, same, pal::WHITE.a(0.85)).or(fit + Vec2::new(8.0, 4.0), Align2::LEFT_TOP).leader(fit).key("same shape"),
                Label::new(bad + Vec2::new(-8.0, -4.0), Align2::RIGHT_BOTTOM, format!(r"spreads added, $\sigma = {}$: too wide", num(s1 + s2, 2)), ALARM).or(bad + Vec2::new(8.0, -4.0), Align2::LEFT_BOTTOM).leader(bad),
            ];
            self.labels[L_SUM_B].avoid((dot - Vec2::splat(8.0), dot + Vec2::splat(8.0)));
            self.moving |= self.labels[L_SUM_B].place(f, rect_b, s, LEADERS, below);
        }
        // the foot: play, and the sum's mean and spread
        let foot = a1.y - foot_h + 6.0;
        let r = (Vec2::new(a0.x, foot), Vec2::new(a0.x + 86.0, foot + 22.0));
        if button(f, r, self.slide.word(), s, self.slide.playing) {
            self.slide.click();
        }
        let (tm1, ts1, tm2, ts2) = (self.one.0, self.one.1, self.two.0, self.two.1);
        let plus = if tm2 < 0.0 { format!("{} - {}", num(tm1, 2), num(-tm2, 2)) } else { format!("{} + {}", num(tm1, 2), num(tm2, 2)) };
        let words = format!(
            r"$X + Y$ has mean ${plus} = {}$ and spread $\sqrt{{{}^2 + {}^2}} = {}$: the variances add.",
            num(tm1 + tm2, 2),
            num(ts1, 2),
            num(ts2, 2),
            num(ts1.hypot(ts2), 2)
        );
        wrapped_px(f, Vec2::new(a0.x + 98.0, foot), (a1.x - a0.x - 98.0).max(60.0), &words, s, pal::TEXT.a(0.9));
    }
}

// ----- only the bell -------------------------------------------------------------------------

impl Normal {
    fn draw_only(&mut self, f: &mut Frame, lay: &Layout, area: Rect) {
        let (a0, a1) = area;
        let row = even_row(3, a0.x, a1.x.min(a0.x + 3.0 * 150.0), a0.y, 22.0, 6.0);
        for (r, only) in row.iter().zip(ONLY) {
            if button(f, *r, only.tab(), lay.small, self.only == only) {
                self.show_only(only, false);
            }
        }
        let area = (Vec2::new(a0.x, a0.y + 30.0), a1);
        match self.only {
            Only::Entropy => self.draw_entropy(f, lay, area),
            Only::MeanSd => self.draw_clouds(f, lay, area),
            Only::Round => self.draw_round(f, lay, area),
        }
    }

    /// The bell against a rival with the same mean and spread, and the entropies.
    fn draw_entropy(&mut self, f: &mut Frame, lay: &Layout, area: Rect) {
        let (a0, a1) = area;
        let s = lay.small;
        let names = if lay.narrow { ["flat block", "two-sided", "two humps"] } else { ["a flat block", "two-sided exponential", "two humps"] };
        let row = even_row(3, a0.x + 46.0, a1.x.min(a0.x + 46.0 + 3.0 * 170.0), a0.y, 22.0, 6.0);
        for ((r, rival), name) in row.iter().zip(RIVALS).zip(names) {
            if button(f, *r, name, s, self.rival == rival) {
                self.rival = rival;
            }
        }
        let area = (Vec2::new(a0.x, a0.y + 30.0), a1);
        let (w, h) = (area.1.x - area.0.x, area.1.y - area.0.y);
        let wide = !lay.narrow && w > 1.2 * h.min(700.0);
        let (chart_box, bars_box) = if wide {
            let split = area.0.x + w * 0.6;
            ((area.0, Vec2::new(split - 10.0, area.1.y)), (Vec2::new(split + 10.0, area.0.y), area.1))
        } else {
            let split = area.0.y + h * 0.62;
            ((area.0, Vec2::new(area.1.x, split)), (Vec2::new(area.0.x, split + 6.0), area.1))
        };
        let rect = inside(chart_box, 46.0, 40.0, 8.0, s + 24.0);
        let top = self.look.get(TOP_E).max(0.1) as f64;
        if roomy(rect) {
            let p = Plot::new(rect, ENTROPY_X, [0.0, top]);
            self.axes[9].x(f, &p, p.x, r"$x$", s);
            self.axes[10].y(f, &p, [0.0, top], "density", s);
            p.title(f, "two shapes with mean 0 and spread 1", lay.text);
            let rival: Vec<(f64, f64)> = (0..RIVAL_POINTS).map(|i| (along(ENTROPY_X, i, RIVAL_POINTS), self.rival_curve.get(i) as f64)).collect();
            p.path_even(f, CURVES, rival.iter().copied(), 300, 2.0, OTHER);
            p.path_even(f, CURVES, (0..RIVAL_POINTS).map(|i| along(ENTROPY_X, i, RIVAL_POINTS)).map(|x| (x, bell(x, 0.0, 1.0))), 300, 2.4, TRUTH);
            // one spread either side, the same for both
            let y = 0.05 * top;
            let (l, r) = (p.at(-1.0, y), p.at(1.0, y));
            plot::line_of(f, MARKS, l, r, 1.2, pal::WHITE.a(0.7));
            for e in [l, r] {
                plot::line_of(f, MARKS, e - Vec2::new(0.0, 4.0), e + Vec2::new(0.0, 4.0), 1.2, pal::WHITE.a(0.7));
            }
            let bell_at = p.at(-1.2, bell(-1.2, 0.0, 1.0));
            let peak = rival.iter().copied().fold((0.0, 0.0), |b, q| if q.1 > b.1 { q } else { b });
            let rx = if peak.0 >= 0.0 { peak.0.max(0.4) } else { peak.0.min(-0.4) };
            let rival_at = p.at(rx, self.rival.density(rx, 0.0, 1.0, self.humps));
            let labels = vec![
                Label::new(bell_at + Vec2::new(-8.0, -4.0), Align2::RIGHT_BOTTOM, format!("the bell: entropy ${}$", num(self.entropy_of(Shape::Bell), 3)), TRUTH).or(bell_at + Vec2::new(-8.0, 4.0), Align2::RIGHT_TOP).leader(bell_at),
                Label::new(rival_at + Vec2::new(10.0, -4.0), Align2::LEFT_BOTTOM, format!("{}: ${}$", self.rival.name(), num(self.entropy_of(self.rival), 3)), OTHER).or(rival_at + Vec2::new(10.0, 4.0), Align2::LEFT_TOP).leader(rival_at).key("rival"),
                Label::new(Vec2::new(0.5 * (l.x + r.x), l.y - 6.0), Align2::CENTER_BOTTOM, "one spread either side, for both", pal::WHITE.a(0.85)),
            ];
            self.moving |= self.labels[L_ENTROPY].place(f, rect, s, LEADERS, labels);
        }
        // the entropies as bars, the bell's the longest: each with its name over it
        let bars = inside(bars_box, 8.0, 36.0, 60.0, 8.0);
        if roomy(bars) {
            let order = [Shape::Bell, Shape::TwoSided, Shape::Block, Shape::Humps];
            let most = 1.5;
            f.text_px(Vec2::new(bars.0.x, bars.0.y - 12.0), r"entropy $-\int f \ln f \, dx$, in nats", lay.text, pal::TEXT, Align2::LEFT_BOTTOM);
            let row = ((bars.1.y - bars.0.y) / 4.0).min(3.0 * s + 16.0);
            for (i, shape) in order.iter().enumerate() {
                let e = self.entropy_of(*shape);
                let y = bars.0.y + i as f32 * row;
                let color = if *shape == Shape::Bell {
                    TRUTH
                } else if *shape == self.rival {
                    OTHER
                } else {
                    pal::DIM
                };
                let name = if *shape == Shape::Humps { format!(r"two humps, at $\pm {}$", num(self.humps, 2)) } else { shape.name().to_string() };
                f.text_px(Vec2::new(bars.0.x, y), name, s, color.mix(pal::TEXT, 0.3), Align2::LEFT_TOP);
                let (x0, x1) = (bars.0.x, bars.0.x + (bars.1.x - bars.0.x) * (e.max(0.0) / most).min(1.0) as f32);
                let (y0, y1) = (y + s + 5.0, y + s + 5.0 + (row - s - 12.0).clamp(4.0, 16.0));
                plot::fill(f, (Vec2::new(x0, y0), Vec2::new(x1.max(x0 + 1.0), y1)), color.a(if *shape == Shape::Bell || *shape == self.rival { 0.8 } else { 0.35 }));
                f.text_px(Vec2::new(x1 + 6.0, 0.5 * (y0 + y1)), num(e, 3), s, pal::TEXT, Align2::LEFT_CENTER);
            }
            // what it means, where there is room
            let words = r"Entropy measures how spread out, how unpredictable, a distribution is. Each rival here commits to something more than the bell does: the two-sided exponential to a sharper peak and longer tails, the flat block to hard edges, the humps to two centres (with a dip in the middle once $a$ is above $1/\sqrt 2 = 0.71$). Move the humps together and their entropy rises to the bell's, which they become at $a = 0$.";
            let top = bars.0.y + 4.0 * row + 10.0;
            let width = bars.1.x - bars.0.x + 50.0;
            if wide && bars.1.y + 8.0 - top > wrapped_px_height(f, width, words, s) {
                wrapped_px(f, Vec2::new(bars.0.x, top), width, words, s, pal::DIM);
            }
        }
    }

    /// Clouds of samples' means and spreads, from three sources.
    fn draw_clouds(&mut self, f: &mut Frame, lay: &Layout, area: Rect) {
        let (a0, a1) = area;
        let s = lay.small;
        let (w, h) = (a1.x - a0.x, a1.y - a0.y);
        let side_by_side = w >= 3.0 * 230.0 || w > 1.6 * h;
        let shown = self.reveal.at().floor().max(0.0) as usize;
        for (i, source) in CLOUD_SOURCES.iter().enumerate() {
            let cell = if side_by_side {
                let cw = w / 3.0;
                (Vec2::new(a0.x + i as f32 * cw, a0.y), Vec2::new(a0.x + (i + 1) as f32 * cw, a1.y))
            } else {
                let ch = h / 3.0;
                (Vec2::new(a0.x, a0.y + i as f32 * ch), Vec2::new(a1.x, a0.y + (i + 1) as f32 * ch))
            };
            let rect = inside(cell, 46.0, 40.0, 12.0, 4.0 * s + 26.0);
            if !roomy(rect) {
                continue;
            }
            let p = Plot::new(rect, [-1.6, 1.6], [0.0, 3.2]);
            self.axes[11 + i].x(f, &p, p.x, "mean of the sample", s);
            self.axes[14 + i].y(f, &p, p.y, "its spread", s);
            p.title(f, &format!("from {}", source.name()), lay.text);
            // the truth: mean 0, spread 1
            p.vline(f, MARKS, 0.0, 1.0, TRUTH.a(0.5), true);
            p.hline(f, MARKS, 1.0, 1.0, TRUTH.a(0.5), true);
            let (lo, hi) = p.rect;
            let pts: Vec<(Vec2, bool)> = self.clouds[i]
                .iter()
                .enumerate()
                .map(|(j, &(m, sd))| {
                    let at = p.at(m, sd);
                    (at.max(lo).min(hi), j < shown && plot::within(at, p.rect, 0.5))
                })
                .collect();
            dots_seen(f, 1 + i as u8, &pts, 3.6, ESTIMATE.a(0.55));
            let (r, far) = cloud_r(&self.clouds[i][..shown.min(SAMPLES)]);
            let at = Vec2::new(rect.0.x - 30.0, rect.1.y + 2.0 * s + 14.0);
            f.text_px(at, format!("mean and spread: $r = {}$", num(r, 2)), s, ESTIMATE, Align2::LEFT_TOP);
            f.text_px(at + Vec2::new(0.0, s + 5.0), format!("distance from 0 and spread: $r = {}$", num(far, 2)), s, ESTIMATE, Align2::LEFT_TOP);
        }
    }

    /// Three clouds of two independent coordinates, turning, and their shadows.
    fn draw_round(&mut self, f: &mut Frame, lay: &Layout, area: Rect) {
        let (a0, a1) = area;
        let s = lay.small;
        let (w, h) = (a1.x - a0.x, a1.y - a0.y);
        let theta = self.theta();
        // the play button and the angle
        let r = (a0, a0 + Vec2::new(86.0, 22.0));
        if button(f, r, self.turn.word(), s, self.turn.playing) {
            self.turn.click();
        }
        f.text_px(Vec2::new(a0.x + 98.0, a0.y + 11.0), format!("turned by {}°", num(self.turn.at(), 0)), lay.text, pal::TEXT, Align2::LEFT_CENTER);
        let area = (Vec2::new(a0.x, a0.y + 32.0), a1);
        let h = h - 32.0;
        let columns = w >= 3.0 * 200.0 && w > 1.2 * h;
        let (c, sn) = (theta.cos(), theta.sin());
        // under the clouds, on a wide canvas, what they show
        let words = r"Turned, the bells' cloud is the same cloud, and its shadow (the horizontal coordinate after the turn, $X\cos\theta - Y\sin\theta$) is the same bell at every angle. The others' clouds have corners, and their shadows change shape as they turn: from flat to a peak for the flat blocks, from sharp to rounder for the two-sided exponentials. If two independent coordinates make a cloud that looks the same from every angle, both are bells centred on the turning point, with the same spread (or both are always 0).";
        let words_h = if columns { wrapped_px_height(f, w.min(900.0), words, s) + 12.0 } else { 0.0 };
        let mut words_at = area.1.y - words_h + 6.0;
        for (i, shape) in PAIR_SHAPES.iter().enumerate() {
            // a square cloud with its shadow under it (beside it on a narrow canvas)
            let (cloud_box, shadow_box) = if columns {
                let cw = w / 3.0;
                let x0 = area.0.x + i as f32 * cw;
                let side = (cw - 30.0).min(h - 150.0).max(40.0);
                let cb = (Vec2::new(x0 + 0.5 * (cw - side), area.0.y + 24.0), Vec2::new(x0 + 0.5 * (cw + side), area.0.y + 24.0 + side));
                let tall = (area.1.y - cb.1.y - 34.0 - s - 24.0 - words_h).clamp(30.0, 0.55 * side);
                words_at = words_at.min(cb.1.y + 34.0 + tall + s + 30.0);
                (cb, (Vec2::new(x0 + 40.0, cb.1.y + 34.0), Vec2::new(x0 + cw - 12.0, cb.1.y + 34.0 + tall)))
            } else {
                let ch = h / 3.0;
                let y0 = area.0.y + i as f32 * ch;
                let side = (ch - 34.0 - s).min(0.5 * w).max(40.0);
                let cb = (Vec2::new(area.0.x + 6.0, y0 + 22.0), Vec2::new(area.0.x + 6.0 + side, y0 + 22.0 + side));
                (cb, (Vec2::new(cb.1.x + 16.0, cb.0.y + 0.35 * side), Vec2::new(area.1.x - 6.0, cb.1.y)))
            };
            let name = match shape {
                Shape::Bell => "two bells",
                Shape::Block => "two flat blocks",
                _ => "two two-sided exponentials",
            };
            f.text_px(Vec2::new(cloud_box.0.x, cloud_box.0.y - 6.0), name, lay.text, pal::TEXT, Align2::LEFT_BOTTOM);
            if !roomy(cloud_box) {
                continue;
            }
            let p = Plot::new(cloud_box, [-4.0, 4.0], [-4.0, 4.0]);
            plot::path_of(f, AXES, &[cloud_box.0, Vec2::new(cloud_box.1.x, cloud_box.0.y), cloud_box.1, Vec2::new(cloud_box.0.x, cloud_box.1.y), cloud_box.0], 1.0, pal::DIM.a(0.35));
            let turn = |(x, y): (f64, f64)| (c * x - sn * y, sn * x + c * y);
            let (lo, hi) = p.rect;
            let pts: Vec<(Vec2, bool)> = self.pairs[i]
                .iter()
                .map(|&q| {
                    let (x, y) = turn(q);
                    let at = p.at(x, y);
                    (at.max(lo).min(hi), plot::within(at, p.rect, 0.5))
                })
                .collect();
            dots_seen(f, 1 + i as u8, &pts, 2.6, DATA.a(0.6));
            // where its density falls off: a circle, a square, a diamond
            let e = cloud_edge(*shape, 0.9);
            let edge: Vec<(f64, f64)> = match shape {
                Shape::Bell | Shape::Humps => (0..=96).map(|k| (k as f64 * std::f64::consts::TAU / 96.0).sin_cos()).map(|(y, x)| (e * x, e * y)).collect(),
                Shape::Block => [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0), (1.0, 1.0)].map(|(x, y)| (e * x, e * y)).to_vec(),
                Shape::TwoSided => [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0), (1.0, 0.0)].map(|(x, y)| (e * x, e * y)).to_vec(),
            };
            p.path_even(f, CURVES, edge.into_iter().map(turn), 160, 1.8, TRUTH);
            // the shadow on the horizontal axis
            if roomy(shadow_box) {
                let q = Plot::new(shadow_box, [-4.0, 4.0], [0.0, 0.65]);
                self.axes[17 + i].x(f, &q, q.x, "", s);
                dashed_curve(f, &q, DASHED, 200, 1.2, pal::WHITE.a(0.6), |x| bell(x, 0.0, 1.0));
                q.path_even(f, CURVES, (0..241).map(|k| along([-4.0, 4.0], k, 241)).map(|x| (x, shadow_density(*shape, theta, x))), 240, 2.0, TRUTH);
                if columns {
                    f.text_px(q.at(4.0, 0.6), "dashed: a bell", s, pal::WHITE.a(0.6), Align2::RIGHT_TOP);
                }
                let words = format!("its shadow: kurtosis ${}$", num(shadow_kurtosis(*shape, theta), 2));
                f.text_px(Vec2::new(q.rect.0.x, q.rect.0.y - 4.0), words, s, pal::TEXT.a(0.85), Align2::LEFT_BOTTOM);
            }
        }
        if columns {
            wrapped_px(f, Vec2::new(area.0.x, words_at), w.min(900.0), words, s, pal::DIM);
        }
    }
}

// ----- relatives, quantile plots, five sigma -------------------------------------------------

/// `k` cells of a grid filling `area`, `columns` across, `gap` apart.
fn grid(area: Rect, k: usize, columns: usize, gap: f32) -> Vec<Rect> {
    let columns = columns.max(1);
    let rows = k.div_ceil(columns).max(1);
    let (w, h) = ((area.1.x - area.0.x - gap * (columns - 1) as f32) / columns as f32, (area.1.y - area.0.y - gap * (rows - 1) as f32) / rows as f32);
    (0..k)
        .map(|i| {
            let (c, r) = ((i % columns) as f32, (i / columns) as f32);
            let min = area.0 + Vec2::new(c * (w + gap), r * (h + gap));
            (min, min + Vec2::new(w.max(1.0), h.max(1.0)))
        })
        .collect()
}

impl Normal {
    /// The four relatives: simulated draws under the curves they should follow.
    fn draw_relatives(&mut self, f: &mut Frame, lay: &Layout, area: Rect) {
        let s = lay.small;
        let columns = if lay.narrow { 1 } else { 2 };
        let cells = grid(area, 4, columns, 10.0);
        let titles = [
            if self.squares == 1 { r"$Z^2$: chi-square, 1 degree of freedom".to_string() } else { format!(r"$Z_1^2 + \dots + Z_{{{0}}}^2$: chi-square, {0} degrees of freedom", self.squares) },
            r"$Z_1 / Z_2$: the Cauchy distribution".to_string(),
            r"$e^Z$: the log-normal distribution".to_string(),
            format!(r"$\bar Z / (S/\sqrt{{n}})$, $n = {}$: Student's $t$, {} degrees of freedom", self.t_size, self.t_size - 1),
        ];
        for (i, cell) in cells.iter().enumerate() {
            let rect = inside(*cell, 44.0, 40.0, 40.0, 2.0 * s + 14.0);
            if !roomy(rect) {
                continue;
            }
            let kin = &self.kin[i];
            let Some(law) = kin.law else { continue };
            let curve_top = (0..80).map(|j| law.pdf(kin.lo + (kin.hi - kin.lo) * (j as f64 + 0.5) / 80.0)).filter(|v| v.is_finite()).fold(0.0, f64::max);
            let top = 1.15 * kin.heights.iter().copied().fold(curve_top, f64::max).max(0.05);
            let p = Plot::new(rect, [kin.lo, kin.hi], [0.0, top]);
            self.axes[20].x(f, &p, p.x, "", s);
            p.title(f, &titles[i], lay.text);
            let per = 1.0 / (KIN_DRAWS as f64 * kin.width);
            if !p.histogram(f, kin.lo, kin.width, &kin.heights, &kin.counts, DATA.a(0.45), s) {
                p.count_scale(f, AXES, per, s);
            }
            if i == 3 {
                dashed_curve(f, &p, DASHED, 200, 1.2, pal::WHITE.a(0.6), |x| bell(x, 0.0, 1.0));
            }
            p.density(f, CURVES, |x| law.pdf(x), None, 2.0, TRUTH, TRUTH);
            let words = match (lay.narrow, kin.outside > 0.0) {
                (false, true) => format!("beyond the chart: {} % of the draws; largest gap between the cumulative shares: {}", num(100.0 * kin.outside, 1), num(kin.gap, 3)),
                (false, false) => format!("largest gap between the cumulative shares: {}", num(kin.gap, 3)),
                (true, true) => format!("beyond the chart: {} %; largest gap: {}", num(100.0 * kin.outside, 1), num(kin.gap, 3)),
                (true, false) => format!("largest gap: {}", num(kin.gap, 3)),
            };
            f.text_px(Vec2::new(rect.0.x - 30.0, rect.1.y + s + 8.0), words, s, pal::DIM, Align2::LEFT_TOP);
        }
    }

    /// Quantile plots of samples from the five sources.
    fn draw_check(&mut self, f: &mut Frame, lay: &Layout, area: Rect) {
        let s = lay.small;
        let columns = if lay.narrow { 2 } else { 3 };
        let cells = grid(area, 6, columns, 8.0);
        for (i, source) in SOURCES.iter().enumerate() {
            let Some(cell) = cells.get(i) else { continue };
            let rect = inside(*cell, 40.0, 40.0, 8.0, 2.0 * s + 18.0);
            if !roomy(rect) {
                continue;
            }
            let (lo, hi) = (self.ranges.get(2 * i) as f64, self.ranges.get(2 * i + 1) as f64);
            let reach = st::normal_quantile(1.0 - 0.5 / self.qq_n.max(2) as f64) + 0.3;
            let p = Plot::new(rect, [-reach, reach], [lo, hi]);
            self.axes[21].x(f, &p, p.x, "", s);
            self.axes[22].y(f, &p, [lo, hi], "", s);
            p.title(f, &format!("from {}", source.name()), lay.text);
            let line = p.qq(f, 4, CURVES, &self.qq[i], st::normal_quantile, if self.qq_n > 300 { 2.6 } else { 4.0 }, DATA.a(0.85), ASSUMED);
            let words = format!("{}; $r = {}$", source.look(), num(self.qq_r[i], 3));
            wrapped_px(f, Vec2::new(rect.0.x - 30.0, rect.1.y + s + 8.0), rect.1.x - rect.0.x + 30.0, &words, s, pal::TEXT.a(0.85));
            let _ = line;
        }
        // the last cell: how to read them
        if let Some(cell) = cells.get(5) {
            let words = r"How to read them: each dot is one value of the sample, sorted, placed across at the value a bell would have at the same rank. A bell's sample lies along a straight line (purple, through its quartiles), whatever its $\mu$ and $\sigma$. $r$ is how straight: the correlation of the dots.";
            let width = cell.1.x - cell.0.x - 16.0;
            if width > 80.0 {
                wrapped_px(f, cell.0 + Vec2::new(8.0, 30.0), width, words, s, pal::DIM);
            }
        }
    }

    /// The race beyond kσ: the heavy-tailed source and the bell, by formula and counted.
    fn draw_five(&mut self, f: &mut Frame, lay: &Layout, area: Rect) {
        let (a0, a1) = area;
        let s = lay.small;
        let (w, h) = (a1.x - a0.x, a1.y - a0.y);
        let foot_h = 3.0 * (s + 6.0) + 8.0;
        let usable = (a0, Vec2::new(a1.x, a1.y - foot_h));
        let wide = !lay.narrow && w > 1.25 * (h - foot_h);
        let (tails_box, dens_box) = if wide {
            let split = a0.x + w * 0.6;
            ((usable.0, Vec2::new(split - 10.0, usable.1.y)), (Vec2::new(split + 10.0, usable.0.y), usable.1))
        } else {
            let split = a0.y + (h - foot_h) * 0.62;
            ((usable.0, Vec2::new(a1.x, split)), (Vec2::new(a0.x, split + 6.0), usable.1))
        };
        let rect = inside(tails_box, 46.0, 40.0, 10.0, s + 24.0);
        if roomy(rect) {
            let p = Plot::new(rect, FIVE_K, FIVE_LOG);
            self.axes[3].x(f, &p, p.x, r"$k$", s);
            self.axes[4].log_y(f, &p, p.y, "", s);
            p.title(f, r"the chance of landing more than $k\sigma$ from the centre", lay.text);
            p.vline(f, MARKS, 5.0, 1.0, ALARM.a(0.7), true);
            p.path_even(f, CURVES, self.fixed.five_bell.iter().copied(), 320, 2.0, ASSUMED);
            p.path_even(f, CURVES, self.fixed.five_heavy.iter().copied(), 320, 2.4, TRUTH);
            // what the draws so far say
            let dots: Vec<(Vec2, bool)> = (0..16)
                .map(|j| {
                    let (k, y) = ((j % 8 + 1) as f64, self.shares.get(j) as f64);
                    let at = p.at(k, y);
                    (at.max(rect.0).min(rect.1), y > NONE_YET + 0.5 && plot::within(at, rect, 0.5))
                })
                .collect();
            dots_seen(f, 5, &dots, 7.0, DATA);
            let (b5, h5) = (p.at(5.0, beyond(5.0).log10()), p.at(5.0, heavy_beyond(5.0).log10()));
            let (bx, hx) = (p.at(2.2, beyond(2.2).log10()), p.at(6.8, heavy_beyond(6.8).log10()));
            let labels = vec![
                Label::new(h5 + Vec2::new(10.0, -6.0), Align2::LEFT_BOTTOM, format!("${}$", num_sig(heavy_beyond(5.0), 2)), TRUTH).or(h5 + Vec2::new(-10.0, -6.0), Align2::RIGHT_BOTTOM).key(("at five", 1u32)),
                Label::new(b5 + Vec2::new(10.0, 0.0), Align2::LEFT_CENTER, format!("${}$", num_sig(beyond(5.0), 2)), ASSUMED.mix(pal::TEXT, 0.3)).or(b5 + Vec2::new(-10.0, 0.0), Align2::RIGHT_CENTER).key(("at five", 0u32)),
                Label::new(bx + Vec2::new(-8.0, 2.0), Align2::RIGHT_TOP, "the bell", ASSUMED.mix(pal::TEXT, 0.3)).or(bx + Vec2::new(8.0, -2.0), Align2::LEFT_BOTTOM),
                Label::new(hx + Vec2::new(0.0, -8.0), Align2::CENTER_BOTTOM, "the heavy-tailed source", TRUTH),
                Label::new(p.at(5.0, FIVE_LOG[1]) + Vec2::new(4.0, 4.0), Align2::LEFT_TOP, r"$5\sigma$", ALARM),
            ];
            self.moving |= self.labels[L_FIVE].place(f, rect, s, LEADERS, labels);
        }
        let dens = inside(dens_box, 46.0, 40.0, 10.0, s + 24.0);
        if roomy(dens) {
            let p = Plot::new(dens, [-6.0, 6.0], [0.0, 0.7]);
            self.axes[5].x(f, &p, p.x, "", s);
            self.axes[6].y(f, &p, p.y, "density", s);
            p.title(f, "the same spread: narrower in the middle, wider far out", lay.text);
            p.path_even(f, CURVES, self.fixed.dens_bell.iter().copied(), 300, 2.0, ASSUMED);
            p.path_even(f, CURVES, self.fixed.dens_heavy.iter().copied(), 300, 2.2, TRUTH);
        }
        // the counts so far, and the buttons
        let foot = a1.y - foot_h + 6.0;
        let r = (Vec2::new(a0.x, foot), Vec2::new(a0.x + 86.0, foot + 22.0));
        let word = if self.running {
            "❚❚ pause"
        } else if self.tally[0].drawn >= FIVE_DRAWS {
            "▶ again"
        } else {
            "▶ run"
        };
        if button(f, r, word, s, self.running) {
            if self.running {
                self.running = false;
            } else if self.tally[0].drawn >= FIVE_DRAWS {
                self.restart_race(self.five_seed.wrapping_add(2));
            } else {
                self.running = true;
                self.pace.reset();
            }
        }
        let [bell_t, heavy_t] = self.tally;
        let x = a0.x + 98.0;
        f.text_px(Vec2::new(x, foot), format!("{} draws from each source so far", num_count(heavy_t.drawn)), s, pal::TEXT.a(0.9), Align2::LEFT_TOP);
        let lines = [
            (heavy_t, heavy_beyond(5.0), "heavy-tailed", TRUTH),
            (bell_t, beyond(5.0), "bell", ASSUMED.mix(pal::TEXT, 0.3)),
        ];
        for (k, (t, p, name, color)) in lines.into_iter().enumerate() {
            let words = format!(r"{name}: {} beyond $5\sigma$; its law says ${}$", num_count(t.over[5]), num_sig(p * t.drawn as f64, 2));
            f.text_px(Vec2::new(x, foot + (k + 1) as f32 * (s + 6.0)), words, s, color, Align2::LEFT_TOP);
        }
    }
}

/// How straight a quantile plot is: the correlation of its points.
fn qq_r(values: &[f64]) -> f64 {
    let pts = plot::qq_points(values, st::normal_quantile);
    let (x, y): (Vec<f64>, Vec<f64>) = pts.into_iter().unzip();
    st::correlation(&x, &y)
}

// ----- the panel ---------------------------------------------------------------------------

impl Normal {
    fn panel(&mut self, ui: &mut egui::Ui) {
        ui::note(ui, r"The normal distribution, the bell curve, has two numbers: $\mu$, where it is centred, and $\sigma$, how wide it is. Its density is");
        ui::equation(ui, r"f(x) = \frac{1}{\sigma\sqrt{2\pi}}\, e^{-(x-\mu)^2/(2\sigma^2)}");
        ui::note(ui, r"Every bell is the standard one ($\mu = 0$, $\sigma = 1$) moved and stretched: $z = (x - \mu)/\sigma$ has the standard bell. It is a common model for a quantity made of many small independent pieces of finite variance added up, since such sums come close to it. The tabs over the picture show it from six sides; every sample in them is simulated.");

        ui::section(ui, "Things to try");
        for (k, trial) in TRIALS.iter().enumerate() {
            if ui::experiment(ui, trial.button, trial.caption) {
                self.set_up(k);
            }
        }

        ui::section(ui, "The picture");
        let mut which = PICTURES.iter().position(|p| *p == self.picture).unwrap_or(0);
        let tabs: Vec<&str> = PICTURES.iter().map(|p| p.tab()).collect();
        if ui::choice(ui, &tabs, &mut which) {
            self.show(PICTURES[which.min(PICTURES.len() - 1)]);
        }
        match self.picture {
            Picture::Bell => {
                let (mut mu, mut sigma) = (self.mu as f32, self.sigma as f32);
                if ui::slider(ui, r"mean $\mu$", &mut mu, MU_RANGE[0] as f32..=MU_RANGE[1] as f32) {
                    self.mu = mu as f64;
                }
                if ui::slider(ui, r"spread $\sigma$", &mut sigma, SIGMA_RANGE[0] as f32..=SIGMA_RANGE[1] as f32) {
                    self.sigma = sigma as f64;
                }
                ui::checkbox(ui, &mut self.log, "the density on a logarithmic axis");
                ui::checkbox(ui, &mut self.compare, "a two-sided exponential to compare");
                ui::note(ui, r"The two-sided exponential (the Laplace distribution) with the same $\mu$ and $\sigma$: density $e^{-\sqrt{2}|x - \mu|/\sigma} / (\sqrt{2}\,\sigma)$.");
            }
            Picture::Sum => {
                let mut k = ADDABLE.iter().position(|s| *s == self.shape).unwrap_or(0);
                if ui::choice(ui, &["bells", "flat blocks", "two-sided exponentials"], &mut k) {
                    self.shape = ADDABLE[k.min(2)];
                    if self.slide.ended() {
                        self.slide.restart();
                    }
                }
                let mut v = [self.one.0 as f32, self.one.1 as f32, self.two.0 as f32, self.two.1 as f32];
                let mut changed = ui::slider(ui, r"mean of $X$, $\mu_X$", &mut v[0], SUM_MEAN[0] as f32..=SUM_MEAN[1] as f32);
                changed |= ui::slider(ui, r"spread of $X$, $\sigma_X$", &mut v[1], SUM_SPREAD[0] as f32..=SUM_SPREAD[1] as f32);
                changed |= ui::slider(ui, r"mean of $Y$, $\mu_Y$", &mut v[2], SUM_MEAN[0] as f32..=SUM_MEAN[1] as f32);
                changed |= ui::slider(ui, r"spread of $Y$, $\sigma_Y$", &mut v[3], SUM_SPREAD[0] as f32..=SUM_SPREAD[1] as f32);
                if changed {
                    self.one = (v[0] as f64, v[1] as f64);
                    self.two = (v[2] as f64, v[3] as f64);
                }
                ui::note(ui, r"For independent $X$ and $Y$ of any shape with finite variances the means add and the variances add, so an average of $n$ independent copies has spread $\sigma/\sqrt{n}$. Among distributions of finite, non-zero variance only the bell comes back as itself when independent copies are added (moved and rescaled): that is why sums of many small independent pieces of finite variance come close to it.");
            }
            Picture::Only => {
                let mut k = ONLY.iter().position(|o| *o == self.only).unwrap_or(0);
                if ui::choice(ui, &["most entropy", "mean and spread", "round"], &mut k) {
                    self.show_only(ONLY[k.min(2)], false);
                }
                match self.only {
                    Only::Entropy => {
                        let mut r = RIVALS.iter().position(|s| *s == self.rival).unwrap_or(0);
                        if ui::choice(ui, &["a flat block", "a two-sided exponential", "two humps"], &mut r) {
                            self.rival = RIVALS[r.min(2)];
                        }
                        let mut a = self.humps as f32;
                        if ui::slider(ui, "how far apart the humps are", &mut a, 0.0..=HUMPS_MOST as f32) {
                            self.humps = a as f64;
                            self.rival = Shape::Humps;
                        }
                        ui::note(ui, r"Each hump is a bell at $\pm a$, of spread $\sqrt{1 - a^2}$, so that the whole has spread 1. At $a = 0$ the two are the bell itself.");
                    }
                    Only::MeanSd => {
                        let mut n = self.sample_n;
                        if ui::slider_int(ui, r"values in a sample, $n$", &mut n, SAMPLE_N[0]..=SAMPLE_N[1]) {
                            self.new_clouds(n, self.sample_seed);
                        }
                        if ui::buttons(ui, &["new samples"]).is_some() {
                            self.new_clouds(self.sample_n, self.sample_seed.wrapping_add(1));
                        }
                        ui::note(ui, r"Each source has mean 0 and spread 1: the skewed one is an exponential less its mean, the heavy-tailed one Student's $t$ with 3 degrees of freedom, divided by $\sqrt{3}$. A sample's standard deviation divides by $n - 1$.");
                    }
                    Only::Round => {
                        let mut a = self.turn.at() as f32;
                        if ui::slider(ui, "turned by (degrees)", &mut a, 0.0..=90.0) {
                            self.turn.seek(a as f64);
                            self.turn.pause();
                        }
                        ui::note(ui, "Each coordinate has mean 0 and spread 1, drawn independently. The green outline holds 90 % of the probability (the flat blocks' square holds all of it).");
                    }
                }
            }
            Picture::Relatives => {
                let mut k = self.squares;
                if ui::slider_int(ui, r"squares added, $k$", &mut k, 1..=10) {
                    self.squares = k;
                    self.make_kin();
                }
                let mut n = self.t_size;
                if ui::slider_int(ui, r"values for $t$, $n$", &mut n, 2..=30) {
                    self.t_size = n;
                    self.make_kin();
                }
                if ui::buttons(ui, &["new draws"]).is_some() {
                    self.kin_seed = self.kin_seed.wrapping_add(1);
                    self.make_kin();
                }
                ui::note(ui, r"$S$ is the sample's standard deviation: the mean of $n$ standard normal numbers, divided by its estimated standard error $S/\sqrt{n}$, follows Student's $t$ with $n - 1$ degrees of freedom; divided by the true one, $1/\sqrt{n}$, it would follow the bell (dashed).");
            }
            Picture::Check => {
                let mut n = self.qq_n;
                if ui::slider_int_log(ui, r"values in each sample, $n$", &mut n, 20..=1000) {
                    self.qq_n = n;
                    self.make_qq();
                }
                if ui::buttons(ui, &["new samples"]).is_some() {
                    self.qq_seed = self.qq_seed.wrapping_add(1);
                    self.make_qq();
                }
            }
            Picture::Five => {
                if let Some(k) = ui::buttons(ui, &[if self.running { "pause" } else { "run" }, "start again"]) {
                    if k == 1 {
                        self.restart_race(self.five_seed.wrapping_add(2));
                    } else if self.running {
                        self.running = false;
                    } else if self.tally[0].drawn < FIVE_DRAWS {
                        self.running = true;
                        self.pace.reset();
                    }
                }
                ui::note(ui, r"The heavy-tailed source is Student's $t$ with 3 degrees of freedom divided by $\sqrt{3}$: mean 0 and spread 1, like the standard bell.");
            }
        }

        ui::section(ui, "Reading the picture");
        match self.picture {
            Picture::Bell => ui::key(
                ui,
                &[
                    (TRUTH, r"green: the bell's density, shaded within $1\sigma$, $2\sigma$ and $3\sigma$; on the right the chance of landing beyond $k\sigma$"),
                    (pal::WHITE, r"white: the peak at $\mu$ and the points $\mu \pm \sigma$ where the curve bends (drag them)"),
                    (OTHER, "orange: the two-sided exponential, a tail that falls only exponentially"),
                ],
            ),
            Picture::Sum => ui::key(
                ui,
                &[
                    (TRUTH, r"green: the density of $X$"),
                    (OTHER, r"orange: the density of $Y$, placed so that $x + y = s$ (drag it)"),
                    (pal::BLUE, r"blue: their product, whose area is the density of $X + Y$ at $s$, drawn below"),
                    (pal::WHITE, "white, dashed: the same shape with the sum's mean and spread"),
                    (ALARM, "pink, dashed: what adding the spreads would give, which is wrong"),
                ],
            ),
            Picture::Only => ui::key(
                ui,
                &[
                    (TRUTH, "green: the bell; the true mean and spread; the outline where a cloud's density falls off, and its shadow's density"),
                    (OTHER, "orange: a rival with the same mean and spread"),
                    (ESTIMATE, "yellow: one simulated sample's mean and spread"),
                    (DATA, "cyan: simulated points of two independent coordinates"),
                ],
            ),
            Picture::Relatives => ui::key(
                ui,
                &[(DATA, "cyan: a histogram of 4 000 simulated draws"), (TRUTH, "green: the density of the distribution they should follow"), (pal::WHITE, "white, dashed: the standard bell")],
            ),
            Picture::Check => ui::key(ui, &[(DATA, "cyan: the sample's values, sorted, against a bell's at the same ranks"), (ASSUMED, "purple: where a bell's sample would lie, the line through the quartiles")]),
            Picture::Five => ui::key(
                ui,
                &[
                    (TRUTH, "green: the heavy-tailed source the draws come from"),
                    (ASSUMED, "purple: the bell with the same mean and spread, assumed"),
                    (DATA, "cyan: the shares of the simulated draws beyond each $k$"),
                    (ALARM, r"pink: five standard deviations, $5\sigma$"),
                ],
            ),
        }

        ui::section(ui, "Words");
        ui::term(ui, "Density:", "probability per unit of $x$: the area under it between two values is the chance of landing between them.");
        ui::term(ui, r"Spread $\sigma$:", "the standard deviation, the square root of the variance (the mean squared distance from the mean).");
        ui::term(ui, "Independent:", "knowing one tells nothing about the other: their joint chances are the products of their own.");
        ui::term(ui, "Entropy:", r"$-\int f \ln f\,dx$: how spread out and unpredictable a distribution is, in nats.");
        ui::term(ui, r"Correlation $r$:", "from −1 to 1, how nearly two quantities lie along a rising or a falling line; 0 says there is no such line, not that they are independent.");
        ui::term(ui, "Kurtosis:", "here the excess kurtosis: the mean fourth power of the distance from the mean over the squared variance, less 3. It is 0 for a bell, above 0 for heavier tails, below 0 for lighter ones.");
        ui::term(ui, "Quantile plot:", "a sample's sorted values against a distribution's quantiles at the same ranks; a straight line if the sample has that distribution's shape.");
        ui::term(ui, "Largest gap:", r"between a sample and a law: the greatest difference, over every $x$, between the share of the sample at or below $x$ and the law's probability of $x$ or less (Kolmogorov's distance).");
        ui::term(ui, "Heavy tails:", r"far values much more likely than a bell's. For the heavy-tailed source here the chance beyond $k\sigma$ falls like $k^{-3}$, a power of $k$; a bell's falls faster than any power of $k$.");
        ui::term(ui, "Its relatives:", "the square of a standard normal $Z$ is chi-square, and so is a sum of independent squares; the ratio of two independent standard normals is Cauchy; $e^Z$ is log-normal; for independent values from one bell, a sample's mean less the true mean, over its estimated standard error, is Student's $t$.");
        ui::term(ui, "Its generating function:", r"$E[e^{tX}] = e^{\mu t + \sigma^2 t^2/2}$, the exponential of a quadratic, so every cumulant after the second (the skewness, the kurtosis, ...) is 0.");
        ui::term(ui, "Its work:", "with errors that are independent bells of one spread, least squares is maximum likelihood; and a bell prior for the mean of bell-shaped data of known spread gives a bell posterior.");

        ui::section(ui, "Numbers");
        match self.picture {
            Picture::Bell => {
                ui::readout(ui, r"$\mu$, $\sigma$", format!("{}, {}", num(self.mu, 2), num(self.sigma, 2)));
                ui::readout(ui, "peak height", num(bell(self.mu, self.mu, self.sigma), 3));
                ui::readout(ui, "bends at", format!("{} and {}", num(self.mu - self.sigma, 2), num(self.mu + self.sigma, 2)));
                for k in 1..=3 {
                    ui::readout(ui, &format!(r"within ${k}\sigma$"), format!("{} %", num(100.0 * within(k as f64), 2)));
                }
                ui::readout(ui, r"beyond $5\sigma$", format!("${}$", num_sig(beyond(5.0), 2)));
            }
            Picture::Sum => {
                let at = SUM_X[0] + self.slide.at();
                ui::readout(ui, r"$s$", num(at, 2));
                ui::readout(ui, r"density of $X + Y$ at $s$", num(sum_density(self.shape, self.one, self.two, at), 4));
                ui::readout(ui, r"mean of $X + Y$", num(self.one.0 + self.two.0, 2));
                ui::readout(ui, r"spread of $X + Y$", num(self.one.1.hypot(self.two.1), 3));
                ui::readout(ui, r"$\sigma_X + \sigma_Y$, for comparison", num(self.one.1 + self.two.1, 3));
            }
            Picture::Only => match self.only {
                Only::Entropy => {
                    for shape in [Shape::Bell, Shape::TwoSided, Shape::Block, Shape::Humps] {
                        ui::readout(ui, &format!("entropy, {}", shape.name()), num(self.entropy_of(shape), 4));
                    }
                }
                Only::MeanSd => {
                    let shown = self.reveal.at().floor().max(0.0) as usize;
                    ui::readout(ui, "samples shown", num_count(shown.min(SAMPLES)));
                    for (i, source) in CLOUD_SOURCES.iter().enumerate() {
                        let (r, far) = cloud_r(&self.clouds[i][..shown.min(SAMPLES)]);
                        ui::readout(ui, &format!("{}: $r$", source.name()), format!("{}; {}", num(r, 3), num(far, 3)));
                    }
                }
                Only::Round => {
                    let theta = self.theta();
                    ui::readout(ui, "turned by", format!("{}°", num(self.turn.at(), 1)));
                    for shape in PAIR_SHAPES {
                        ui::readout(ui, &format!("shadow's kurtosis, {}", shape.name()), num(shadow_kurtosis(shape, theta), 3));
                    }
                }
            },
            Picture::Relatives => {
                let names = ["sum of squares", "ratio", "exponential", r"$t$"];
                for (k, name) in self.kin.iter().zip(names) {
                    ui::readout(ui, &format!("{name}: largest gap"), num(k.gap, 4));
                }
            }
            Picture::Check => {
                for (i, source) in SOURCES.iter().enumerate() {
                    ui::readout(ui, &format!("$r$, {}", source.name()), num(self.qq_r[i], 4));
                }
            }
            Picture::Five => {
                let [b, hv] = self.tally;
                ui::readout(ui, "draws from each", num_count(hv.drawn));
                ui::readout(ui, r"heavy-tailed beyond $5\sigma$", num_count(hv.over[5]));
                ui::readout(ui, r"bell beyond $5\sigma$", num_count(b.over[5]));
                ui::readout(ui, r"the bell says, beyond $5\sigma$", format!("${}$", num_sig(beyond(5.0), 3)));
                ui::readout(ui, r"the heavy-tailed source, beyond $5\sigma$", format!("${}$", num_sig(heavy_beyond(5.0), 3)));
            }
        }
        ui::see_also(
            ui,
            &[
                ("clt", "why sums land on the bell"),
                ("gauss2", "two normal variables at once"),
                ("maxent", "maximum entropy"),
                ("chisqf", "sums of squares: chi-square"),
                ("studentt", r"Student's $t$"),
                ("heavytails", "heavy tails: Cauchy and Pareto"),
                ("lognormal", "the log-normal"),
                ("mgf", "generating functions"),
                ("conjugate", "conjugate priors"),
                ("regress", "least squares"),
            ],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol * (1.0 + b.abs())
    }

    /// An experiment as its button sets it up (with its films and its race run to their ends).
    fn run(k: usize) -> Normal {
        let mut s = Normal::create();
        s.set_up(k);
        s.finish_race();
        s.snap();
        s
    }

    /// ∫ g over the whole line, split at `breaks` (where g has kinks or jumps).
    fn over_line(g: impl Fn(f64) -> f64, breaks: &[f64]) -> f64 {
        let mut pts = vec![f64::NEG_INFINITY];
        let mut inner: Vec<f64> = breaks.iter().copied().filter(|b| b.is_finite()).collect();
        inner.sort_by(f64::total_cmp);
        inner.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
        if inner.is_empty() {
            inner.push(0.0);
        }
        pts.extend(inner);
        pts.push(f64::INFINITY);
        laws::integrate_pieces(g, &pts)
    }

    /// The places a shape's density with this mean and spread has a kink or a jump.
    fn kinks(shape: Shape, m: f64, s: f64) -> Vec<f64> {
        match shape {
            Shape::Block => vec![m - SQRT3 * s, m + SQRT3 * s],
            Shape::TwoSided => vec![m],
            _ => vec![m],
        }
    }

    /// The bell: its shares, where it bends, its logarithm, its tails (the first two
    /// captions, the brackets, the tail chart's numbers).
    #[test]
    fn the_bell_has_the_shares_and_bends_its_captions_say() {
        let s = run(0);
        assert!(s.picture == Picture::Bell && s.mu == 0.0 && s.sigma == 1.0 && !s.log && !s.compare);
        let shares: Vec<String> = (1..=3).map(|k| num(100.0 * within(k as f64), 2)).collect();
        assert_eq!(shares, ["68.27", "95.45", "99.73"]);
        for (mu, sd) in [(0.0, 1.0), (-2.3, 0.6), (1.7, 2.5)] {
            // the shares are areas under the curve, the same for every bell
            for k in 1..=3 {
                let k = k as f64;
                let area = laws::integrate(|x| bell(x, mu, sd), mu - k * sd, mu + k * sd);
                assert!(close(area, within(k), 1e-10), "{mu} {sd} {k}: {area}");
            }
            // every bell is the standard one moved and stretched
            for x in [-3.0, -0.2, 0.9, 4.0] {
                assert!(close(bell(x, mu, sd), st::normal_pdf((x - mu) / sd) / sd, 1e-14));
                assert!(close(Law::cdf(&Dist::Normal { mean: mu, sd }, x), st::normal_cdf((x - mu) / sd), 1e-13));
            }
            // it bends at μ ± σ: the second derivative changes sign there, and only there
            let f2 = |x: f64| {
                let h = 1e-3 * sd;
                (bell(x + h, mu, sd) - 2.0 * bell(x, mu, sd) + bell(x - h, mu, sd)) / (h * h)
            };
            for side in [-1.0, 1.0] {
                let x = mu + side * sd;
                assert!(f2(x - 0.02 * sd) * f2(x + 0.02 * sd) < 0.0, "{mu} {sd}");
            }
            assert!(f2(mu) < 0.0 && f2(mu + 0.5 * sd) < 0.0 && f2(mu + 1.5 * sd) > 0.0 && f2(mu - 3.0 * sd) > 0.0);
            // its logarithm is a parabola: second differences all −h²/σ²
            let h = 0.37;
            for x in [-4.0, -1.0, 0.5, 3.0] {
                let d2 = bell(x + h, mu, sd).ln() - 2.0 * bell(x, mu, sd).ln() + bell(x - h, mu, sd).ln();
                assert!(close(d2, -h * h / (sd * sd), 1e-9), "{x}: {d2}");
            }
        }
        // the two-sided exponential's logarithm is not: straight on each side, with a corner
        let tent = |x: f64| Shape::TwoSided.density(x, 0.0, 1.0, 0.0).ln();
        assert!(close(tent(2.0) - 2.0 * tent(1.5) + tent(1.0), 0.0, 1e-12) && tent(0.5) - 2.0 * tent(0.0) + tent(-0.5) < -0.5);
        // the tails, k = 1 to 6: the caption's numbers, as areas
        let tails: Vec<String> = (1..=6).map(|k| num_sig(beyond(k as f64), 2)).collect();
        assert_eq!(tails, ["0.32", "0.046", "0.0027", r"6.3 \times 10^{-5}", r"5.7 \times 10^{-7}", r"2.0 \times 10^{-9}"]);
        for k in 1..=6 {
            let area = 2.0 * laws::integrate(|x| bell(x, 0.0, 1.0), k as f64, f64::INFINITY);
            assert!(close(area, beyond(k as f64), 1e-8), "{k}: {area}");
        }
        // the two-sided exponential's falls by the same factor at each step, e^{−√2} = 0.24
        let laplace = laws::Laplace { location: 0.0, scale: 1.0 / SQRT2 };
        assert!(close(Law::variance(&laplace).unwrap_or(0.0), 1.0, 1e-12));
        for k in 0..6 {
            let k = k as f64;
            assert!(close(two_sided_beyond(k), 2.0 * Law::survival(&laplace, k).min(0.5), 1e-12));
            assert!(close(two_sided_beyond(k + 1.0) / two_sided_beyond(k), two_sided_beyond(1.0), 1e-12));
        }
        assert_eq!(num_sig(two_sided_beyond(1.0), 2), "0.24");
        assert_eq!(num_sig(two_sided_beyond(6.0), 2), r"2.1 \times 10^{-4}");
        let ratio = two_sided_beyond(6.0) / beyond(6.0);
        assert!((95_000.0..115_000.0).contains(&ratio), "{ratio}");
        // the second experiment: the same bell, on a logarithmic axis, with the tent
        let s = run(1);
        assert!(s.picture == Picture::Bell && s.mu == 0.0 && s.sigma == 1.0 && s.log && s.compare);
    }

    /// Adding two: the slide's area is the density of the sum; the means and the
    /// variances add; the bell stays a bell and the flat blocks do not.
    #[test]
    fn a_sum_is_what_the_slide_draws() {
        for shape in ADDABLE {
            for (one, two) in [((0.0, 1.0), (0.0, 1.0)), ((-1.2, 0.7), (0.5, 1.6)), ((0.3, 1.0), (0.3, 1.0 + 1e-7)), ((0.0, 0.4), (1.0, 2.0))] {
                for s in [-3.0, -0.4, 0.0, 1.1, 2.9] {
                    let mut breaks = kinks(shape, one.0, one.1);
                    breaks.extend(kinks(shape, s - two.0, two.1));
                    let area = over_line(|x| shape.density(x, one.0, one.1, HUMPS) * shape.density(s - x, two.0, two.1, HUMPS), &breaks);
                    let h = sum_density(shape, one, two, s);
                    assert!((h - area).abs() < 1e-8 * (1.0 + area), "{shape:?} {one:?} {two:?} at {s}: {h} against {area}");
                }
                // the means add and the variances add, for every shape
                let m = one.0 + two.0;
                let mut breaks = kinks(shape, m, 1.0);
                if shape == Shape::Block {
                    let (a1, a2) = (SQRT3 * one.1, SQRT3 * two.1);
                    breaks = vec![m - a1 - a2, m - (a1 - a2).abs(), m + (a1 - a2).abs(), m + a1 + a2];
                }
                let h = |x: f64| sum_density(shape, one, two, x);
                let total = over_line(h, &breaks);
                let mean = over_line(|x| x * h(x), &breaks);
                let var = over_line(|x| (x - m) * (x - m) * h(x), &breaks);
                assert!(close(total, 1.0, 1e-9) && (mean - m).abs() < 1e-8 && close(var, one.1 * one.1 + two.1 * two.1, 1e-8), "{shape:?} {one:?} {two:?}: {total} {mean} {var}");
            }
        }
        // bells: the sum is the bell of spread √(σ₁² + σ₂²); two of spread 1 make 1.41, not 2
        for x in [-2.0, 0.3, 1.7] {
            assert!(close(sum_density(Shape::Bell, (0.0, 1.0), (0.0, 1.0), x), bell(x, 0.0, SQRT2), 1e-14));
        }
        assert_eq!(num(1f64.hypot(1.0), 2), "1.41");
        // flat blocks: a triangle, its peak 1/(2√3) at 0 and straight sides down to ±2√3;
        // a flat block with the same mean and spread stands far from it
        let tri = |x: f64| sum_density(Shape::Block, (0.0, 1.0), (0.0, 1.0), x);
        assert!(close(tri(0.0), 1.0 / (2.0 * SQRT3), 1e-12) && tri(2.0 * SQRT3 + 1e-9) == 0.0);
        assert!(close(tri(1.0) - tri(0.5), tri(2.0) - tri(1.5), 1e-12) && tri(0.5) < tri(0.0));
        let gap = (0..=400).map(|i| along([-4.0, 4.0], i, 401)).map(|x| (tri(x) - Shape::Block.density(x, 0.0, SQRT2, HUMPS)).abs()).fold(0.0, f64::max);
        assert!(gap > 0.08, "{gap}");
        // and the bell does come back: the sum and the bell of its spread are one curve
        let back = (0..=400).map(|i| along([-6.0, 6.0], i, 401)).map(|x| (sum_density(Shape::Bell, (0.3, 0.8), (-1.0, 1.3), x) - bell(x, -0.7, 0.8f64.hypot(1.3))).abs()).fold(0.0, f64::max);
        assert!(back < 1e-14, "{back}");
        // an average of n = 4 flat blocks of spread 1 has spread 1/√4 = 1/2: the sum of four, on a grid
        let (dx, len) = (0.001, 16_000);
        let block: Vec<f64> = (0..len).map(|i| Shape::Block.density(-8.0 + i as f64 * dx, 0.0, 1.0, HUMPS)).collect();
        let mut sum = block.clone();
        for _ in 0..3 {
            let mut next = vec![0.0; len];
            // (each density on the grid from −8: the sum of two lands on the grid from −16, kept from −8)
            for (i, n) in next.iter_mut().enumerate() {
                let mut acc = 0.0;
                for (j, b) in block.iter().enumerate().filter(|(_, b)| **b > 0.0) {
                    let k = i as i64 + 8000 - j as i64;
                    if k >= 0 && (k as usize) < len {
                        acc += b * sum[k as usize];
                    }
                }
                *n = acc * dx;
            }
            sum = next;
        }
        let x = |i: usize| -8.0 + i as f64 * dx;
        let mass: f64 = sum.iter().sum::<f64>() * dx;
        let var4: f64 = sum.iter().enumerate().map(|(i, v)| x(i) * x(i) * v).sum::<f64>() * dx / mass;
        assert!(close(mass, 1.0, 1e-3) && close(var4.sqrt() / 4.0, 0.5, 2e-3), "{mass} {var4}");
        // the experiment: bells of spread 1, the slide playing
        let mut s = Normal::create();
        s.set_up(2);
        assert!(s.picture == Picture::Sum && s.shape == Shape::Bell && s.one == (0.0, 1.0) && s.two == (0.0, 1.0) && s.slide.playing);
        // the slide takes its seconds by the scene's time, then rests
        for _ in 0..60 * 8 {
            s.advance(1.0 / 60.0, 1.0 / 60.0);
        }
        assert!(!s.slide.playing && s.slide.at() == SUM_X[1] - SUM_X[0]);
    }

    /// The bell has the most entropy of the shapes with its mean and spread.
    #[test]
    fn the_bell_has_the_most_entropy() {
        for shape in [Shape::Bell, Shape::Block, Shape::TwoSided, Shape::Humps] {
            let breaks = match shape {
                Shape::Block => vec![-SQRT3, SQRT3],
                Shape::Humps => vec![-HUMPS, 0.0, HUMPS],
                _ => vec![0.0],
            };
            let d = |x: f64| shape.density(x, 0.0, 1.0, HUMPS);
            let (mass, mean, var) = (over_line(d, &breaks), over_line(|x| x * d(x), &breaks), over_line(|x| x * x * d(x), &breaks));
            assert!(close(mass, 1.0, 1e-10) && mean.abs() < 1e-10 && close(var, 1.0, 1e-10), "{shape:?}");
            let h = over_line(|x| if d(x) > 0.0 { -d(x) * d(x).ln() } else { 0.0 }, &breaks);
            assert!(close(h, shape.entropy(HUMPS), 1e-9), "{shape:?}: {h}");
            let k = over_line(|x| x.powi(4) * d(x), &breaks) - 3.0;
            assert!(close(k, shape.kurtosis(HUMPS), 1e-9), "{shape:?}: {k}");
        }
        // as the library has them
        assert!(close(Shape::Bell.entropy(0.0), Law::entropy(&Dist::STANDARD_NORMAL).unwrap_or(0.0), 1e-14));
        assert!(close(Shape::TwoSided.entropy(0.0), Law::entropy(&laws::Laplace { location: 0.0, scale: 1.0 / SQRT2 }).unwrap_or(0.0), 1e-14));
        assert!(close(Shape::Block.entropy(0.0), Law::entropy(&Dist::Uniform { lo: -SQRT3, hi: SQRT3 }).unwrap_or(0.0), 1e-14));
        let s = Normal::create();
        let shown: Vec<String> = [Shape::Bell, Shape::TwoSided, Shape::Block, Shape::Humps].iter().map(|sh| num(s.entropy_of(*sh), 3)).collect();
        assert_eq!(shown, ["1.419", "1.347", "1.242", "1.230"]);
        // the humps never beat the bell, and at a = 0 they are the bell
        for i in 0..=49 {
            let a = HUMPS_MOST * i as f64 / 49.0;
            assert!(Shape::Humps.entropy(a) <= Shape::Bell.entropy(0.0) + 1e-10, "{a}");
        }
        assert!(close(Shape::Humps.entropy(0.0), Shape::Bell.entropy(0.0), 1e-10));
        for x in [-2.0, 0.0, 1.3] {
            assert!(close(Shape::Humps.density(x, 0.0, 1.0, 0.0), bell(x, 0.0, 1.0), 1e-14));
        }
    }

    /// Two independent coordinates: a round cloud for bells, and only for bells.
    #[test]
    fn only_a_bell_cloud_looks_the_same_from_every_angle() {
        for shape in PAIR_SHAPES {
            for deg in [0.0, 17.0, 30.0, 45.0, 72.0, 90.0] {
                let th = f64::to_radians(deg);
                let d = |x: f64| shadow_density(shape, th, x);
                let breaks: Vec<f64> = match shape {
                    Shape::Block => {
                        let (a, b) = (SQRT3 * th.cos().abs(), SQRT3 * th.sin().abs());
                        vec![-a - b, -(a - b).abs(), (a - b).abs(), a + b]
                    }
                    _ => vec![0.0],
                };
                let (mass, var) = (over_line(d, &breaks), over_line(|x| x * x * d(x), &breaks));
                assert!(close(mass, 1.0, 1e-8) && close(var, 1.0, 1e-8), "{shape:?} {deg}: {mass} {var}");
                let k = over_line(|x| x.powi(4) * d(x), &breaks) - 3.0;
                assert!((k - shadow_kurtosis(shape, th)).abs() < 1e-7, "{shape:?} {deg}: {k}");
                if shape == Shape::Bell {
                    for x in [-2.5, 0.0, 0.7, 3.1] {
                        assert!(close(d(x), bell(x, 0.0, 1.0), 1e-12));
                    }
                }
            }
        }
        // the shadows of the others change with the angle: −1.2 to −0.6, 3 to 1.5
        assert_eq!([0.0, 45.0].map(|d| num(shadow_kurtosis(Shape::Block, f64::to_radians(d)), 2)), ["−1.20", "−0.60"]);
        assert_eq!([0.0, 45.0].map(|d| num(shadow_kurtosis(Shape::TwoSided, f64::to_radians(d)), 2)), ["3.00", "1.50"]);
        // the outlines: 90 % of the probability inside the circle and the diamond, all inside the square
        assert!(close(1.0 - (-0.5 * cloud_edge(Shape::Bell, 0.9).powi(2)).exp(), 0.9, 1e-12));
        let u = SQRT2 * cloud_edge(Shape::TwoSided, 0.9);
        assert!(close(1.0 - (-u).exp() * (1.0 + u), 0.9, 1e-10));
        // and so of the simulated points, near enough
        let s = Normal::create();
        for (i, shape) in PAIR_SHAPES.iter().enumerate() {
            let e = cloud_edge(*shape, 0.9);
            let inside = s.pairs[i]
                .iter()
                .filter(|(x, y)| match shape {
                    Shape::Bell => x.hypot(*y) <= e,
                    Shape::Block => x.abs() <= e && y.abs() <= e,
                    _ => x.abs() + y.abs() <= e,
                })
                .count() as f64
                / PAIRS as f64;
            let want = if *shape == Shape::Block { 1.0 } else { 0.9 };
            assert!((inside - want).abs() < 0.02, "{shape:?}: {inside}");
        }
    }

    /// The relatives: each histogram of simulated draws is close to the law it should
    /// follow (Kolmogorov's distance under its 95 % point for 4 000 draws, 0.0215), for
    /// the settings shown and others; and the bell's generating function is the
    /// exponential of a quadratic.
    #[test]
    fn the_relatives_follow_their_laws() {
        for (k, n, seed) in [(1, 5, SEED), (3, 2, 11), (10, 30, 12)] {
            let kin = kin(k, n, seed);
            for (i, h) in kin.iter().enumerate() {
                assert!(h.gap < 0.0215, "{k} {n} {seed}, chart {i}: {}", h.gap);
                assert!(h.heights.iter().all(|v| v.is_finite()) && h.outside >= 0.0 && h.outside < 0.15);
            }
        }
        let normal = Dist::Normal { mean: 0.7, sd: 1.3 };
        for t in [-1.5, -0.2, 0.4, 2.0] {
            assert!(close(Law::cgf(&normal, t).unwrap_or(f64::NAN), 0.7 * t + 0.5 * 1.69 * t * t, 1e-12));
        }
        assert_eq!((Law::cumulant(&normal, 3), Law::cumulant(&normal, 4)), (Some(0.0), Some(0.0)));
    }

    /// "Mean and spread of a sample": the correlations the caption gives, for its seed.
    #[test]
    fn the_mean_and_the_spread_go_together_except_for_the_bell() {
        let s = run(3);
        assert!(s.picture == Picture::Only && s.only == Only::MeanSd && s.sample_n == 10 && s.reveal.playing);
        assert!(s.clouds.iter().all(|c| c.len() == SAMPLES));
        let r: Vec<(String, String)> = s.clouds.iter().map(|c| cloud_r(c)).map(|(a, b)| (num(a, 2), num(b, 2))).collect();
        assert_eq!(r[0], ("0.02".to_string(), "0.00".to_string()));
        assert_eq!(r[1].0, "0.79");
        assert_eq!(r[2], ("−0.06".to_string(), "0.50".to_string()));
        // the bell's stay near 0 for other samples; the heavy-tailed one's first r swings
        // widely, its second stays high; the skewed one's first stays high
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for seed in 1..=12 {
            let c = clouds(10, seed);
            let (b, bf) = cloud_r(&c[0]);
            let (sk, _) = cloud_r(&c[1]);
            let (h, hf) = cloud_r(&c[2]);
            assert!(b.abs() < 0.07 && bf.abs() < 0.08 && sk > 0.7 && hf > 0.4, "{seed}: {b} {bf} {sk} {hf}");
            (lo, hi) = (lo.min(h), hi.max(h));
        }
        assert!(hi - lo > 0.3, "{lo} {hi}");
        // the spread's own spread does not change with the mean, for the bell: the samples
        // with means far from 0 have spreads like the rest
        let c = &s.clouds[0];
        let (far, near): (Vec<_>, Vec<_>) = c.iter().copied().partition(|(m, _)| m.abs() > 0.4);
        let avg = |v: &[(f64, f64)]| v.iter().map(|q| q.1).sum::<f64>() / v.len().max(1) as f64;
        assert!(far.len() > 100 && (avg(&far) - avg(&near)).abs() < 0.04, "{} {}", avg(&far), avg(&near));
    }

    /// "Is it a bell?": the straightness and the shapes the caption gives, for its seed.
    #[test]
    fn the_quantile_plots_have_the_shapes_their_caption_gives() {
        let s = run(4);
        assert!(s.picture == Picture::Check && s.qq_n == 100 && s.qq.iter().all(|v| v.len() == 100));
        let r: Vec<String> = s.qq.iter().map(|v| num(qq_r(v), 3)).collect();
        assert_eq!(r, ["0.995", "0.913", "0.959", "0.967", "0.973"]);
        // how far each end lies above (+) or below (−) the line through the quartiles
        let ends = |v: &[f64]| {
            let pts = plot::qq_points(v, st::normal_quantile);
            let (a, b) = plot::qq_line(&pts).unwrap_or((0.0, 1.0));
            let off = |p: (f64, f64)| p.1 - (a + b * p.0);
            let n = pts.len();
            let low = (0..5).map(|i| off(pts[i])).sum::<f64>() / 5.0;
            let high = (n - 5..n).map(|i| off(pts[i])).sum::<f64>() / 5.0;
            let middle = (pts[n / 2 + 5].1 - pts[n / 2 - 5].1) / (pts[n / 2 + 5].0 - pts[n / 2 - 5].0) / b;
            (low, high, middle)
        };
        let [bell, skewed, heavy, bounded, two] = [0, 1, 2, 3, 4].map(|i| ends(&s.qq[i]));
        assert!(bell.0.abs() < 0.25 && bell.1.abs() < 0.25, "{bell:?}");
        assert!(skewed.0 > 0.3 && skewed.1 > 0.5, "{skewed:?}");
        assert!(heavy.0 < -0.3 && heavy.1 > 0.3, "{heavy:?}");
        assert!(bounded.0 > 0.2 && bounded.1 < -0.2, "{bounded:?}");
        assert!(two.2 > 1.5 && two.0 > 0.1 && two.1 < -0.1, "{two:?}");
    }

    /// "Five sigma": the shares beyond 5σ, and the counts in the caption's million draws.
    #[test]
    fn five_sigma_is_routine_for_a_heavy_tail() {
        // the shares, against scipy's (stats.norm.sf, stats.t(3).sf)
        assert!(close(beyond(5.0), 5.733_031_437_583_866e-7, 1e-9) && close(heavy_beyond(5.0), 0.003_239_037_076_544_418_5, 1e-9));
        assert!(close(heavy_beyond(2.0), 0.040_519_326_353_834, 1e-9));
        assert_eq!((num_sig(beyond(5.0), 2), num_sig(heavy_beyond(5.0), 2)), (r"5.7 \times 10^{-7}".to_string(), "0.0032".to_string()));
        assert_eq!(num_sig(1.0 / beyond(5.0) / 1e6, 2), "1.7");
        assert_eq!((heavy_beyond(5.0) / beyond(5.0) / 10.0).round() as u64 * 10, 5650);
        assert_eq!((num_sig(heavy_beyond(2.0), 2), num_sig(beyond(2.0), 2)), ("0.041".to_string(), "0.046".to_string()));
        // its tail falls like k⁻³ (the word for heavy tails), the bell's faster than any power
        let power = |k: f64| heavy_beyond(k) * k.powi(3);
        assert!(close(power(40.0), power(80.0), 0.01) && close(power(80.0), power(160.0), 0.003), "{} {} {}", power(40.0), power(80.0), power(160.0));
        assert!(beyond(8.0) * 8f64.powi(10) < beyond(4.0) * 4f64.powi(10));
        // the source has mean 0 and spread 1, and is narrower than the bell in the middle
        let h = heavy();
        assert!(Law::mean(&h) == Some(0.0) && close(Law::variance(&h).unwrap_or(0.0), 1.0, 1e-12));
        assert!(Law::density(&h, 0.0) > 1.5 * bell(0.0, 0.0, 1.0));
        // the million draws
        let s = run(5);
        assert!(s.picture == Picture::Five && !s.running);
        let [b, hv] = s.tally;
        assert_eq!((b.drawn, hv.drawn), (FIVE_DRAWS, FIVE_DRAWS));
        assert_eq!((hv.over[5], b.over[5]), (3224, 0));
        // and what the draws say agrees with the laws, k = 1 to 4 (within four standard errors)
        for (t, law) in [(b, beyond as fn(f64) -> f64), (hv, heavy_beyond as fn(f64) -> f64)] {
            for k in 1..=4 {
                let p = law(k as f64);
                let se = (p * (1.0 - p) / FIVE_DRAWS as f64).sqrt();
                assert!((t.share(k) - p).abs() < 4.0 * se, "{k}: {} {p}", t.share(k));
            }
        }
    }

    /// What a slider at its end, a spread of 0 or a sample of two does: finite numbers
    /// or an honest NaN, never a panic.
    #[test]
    fn the_ends_of_the_ranges_are_fine() {
        // a spread of 0 is a value that is always the same: the sum is the other, moved
        for shape in ADDABLE {
            assert!(close(sum_density(shape, (1.0, 0.0), (0.5, 1.0), 1.2), shape.density(1.2, 1.5, 1.0, HUMPS), 1e-14));
            assert!(sum_density(shape, (0.0, 0.0), (0.0, 0.0), 0.0).is_nan());
            assert!(sum_density(shape, (0.0, -1.0), (0.0, 1.0), 0.0).is_nan());
            assert!(shape.density(0.0, 0.0, 0.0, HUMPS).is_nan() && shape.density(f64::NAN, 0.0, 1.0, HUMPS).is_nan());
            for th in [0.0, std::f64::consts::FRAC_PI_2, 1e-12] {
                assert!(shadow_density(shape, th, 0.3).is_finite() && shadow_kurtosis(shape, th).is_finite(), "{shape:?} {th}");
            }
        }
        // two humps as far apart as they may go: finite, and the bell still ahead
        assert!(Shape::Humps.entropy(HUMPS_MOST).is_finite() && Shape::Humps.entropy(HUMPS_MOST) < Shape::Bell.entropy(0.0));
        assert!(Shape::Humps.entropy(5.0).is_finite());
        // the smallest samples and the largest settings
        for (k, n) in [(1, 2), (10, 30)] {
            for h in kin(k, n, 3) {
                assert!(h.heights.iter().all(|v| v.is_finite()) && h.gap.is_finite() && h.outside.is_finite());
            }
        }
        for n in [SAMPLE_N[0], SAMPLE_N[1]] {
            for c in clouds(n, 5) {
                assert!(c.len() == SAMPLES && c.iter().all(|(m, s)| m.is_finite() && s.is_finite() && *s >= 0.0));
            }
        }
        assert_eq!(cloud_r(&[]), (0.0, 0.0));
        let mut s = Normal::create();
        s.qq_n = 20;
        s.make_qq();
        assert!(s.qq.iter().all(|v| v.len() == 20) && s.ranges_goal().iter().all(|v| v.is_finite()));
        // the handles' ranges
        s.mu = MU_RANGE[1];
        s.sigma = SIGMA_RANGE[0];
        assert!(bell(s.mu, s.mu, s.sigma) < BELL_TOP);
        assert!(s.look_goal().iter().all(|v| v.is_finite()));
        for one in [(SUM_MEAN[0], SUM_SPREAD[0]), (SUM_MEAN[1], SUM_SPREAD[1])] {
            for shape in ADDABLE {
                s.shape = shape;
                (s.one, s.two) = (one, (SUM_MEAN[1], SUM_SPREAD[0]));
                assert!(s.look_goal().iter().all(|v| v.is_finite() && *v >= 0.0 || v.is_finite()));
            }
        }
    }

    /// The layout of every window: finite, the tabs inside the canvas, and room.
    #[test]
    fn the_layout_fits_every_window() {
        for (w, h, inset) in [(1075.0, 1000.0, 0.0), (1400.0, 760.0, 0.0), (390.0, 756.0, 44.0), (578.0, 700.0, 0.0), (700.0, 500.0, 0.0), (3000.0, 2000.0, 0.0)] {
            let lay = Layout::of(Vec2::new(w, h), inset);
            assert!(!lay.tiny, "{w}x{h}");
            for (a, b) in lay.tabs {
                assert!(a.x >= 0.0 && a.y >= inset && b.x <= w + 0.5 && b.y < lay.below_tabs && b.x > a.x + 40.0, "{w}x{h}");
            }
            assert!(lay.view.y - lay.below_tabs > 300.0);
        }
        for (w, h) in [(240.0, 180.0), (1.0, 1.0), (0.0, 0.0)] {
            let lay = Layout::of(Vec2::new(w, h), 44.0);
            assert!(lay.tiny && lay.tabs.iter().all(|(a, b)| a.is_finite() && b.is_finite()));
        }
        for (k, columns) in [(4, 1), (4, 2), (6, 2), (6, 3)] {
            let cells = grid((Vec2::new(10.0, 20.0), Vec2::new(400.0, 700.0)), k, columns, 8.0);
            assert!(cells.len() == k && cells.iter().all(|(a, b)| a.x >= 10.0 && b.x <= 400.5 && b.y <= 700.5 && b.x > a.x && b.y > a.y));
        }
    }

    /// After a change the picture glides to the new one and comes to rest exactly there,
    /// at any frame rate; and the films and the race go by the scene's time.
    #[test]
    fn glides_arrive_and_the_race_keeps_its_rate() {
        for hz in [30.0f32, 60.0, 144.0] {
            let mut s = Normal::create();
            s.set_up(0);
            s.snap();
            s.set_up(1);
            let mut frames = 0;
            loop {
                s.advance(1.0 / hz, 1.0 / hz);
                frames += 1;
                if !s.moving {
                    assert_eq!(s.look.shown, s.look_goal());
                    break;
                }
                assert!((frames as f32) < 2.0 * hz, "still gliding after two seconds at {hz} Hz");
            }
            assert!(frames as f32 > 0.15 * hz, "arrived in {frames} frames at {hz} Hz: no glide");
        }
        // the race: FIVE_RATE steps a second of the scene's time, none while it stands still
        let mut s = Normal::create();
        s.set_up(5);
        for _ in 0..60 {
            s.race(1.0 / 60.0, 1.0 / 60.0);
        }
        let steps = s.tally[0].drawn / FIVE_BATCH;
        // (fewer only if the machine is so loaded that a step outlasts the frame's allowance)
        assert!((90..=102).contains(&steps), "{steps}");
        s.race(0.0, 1.0 / 60.0);
        assert_eq!(s.tally[0].drawn / FIVE_BATCH, steps);
        // and it stops at its end
        s.finish_race();
        assert!(!s.running && s.tally[0].drawn == FIVE_DRAWS && s.tally[1].drawn == FIVE_DRAWS);
    }

    /// Print the numbers behind the captions (run with --ignored --nocapture).
    #[test]
    #[ignore]
    fn explore() {
        for seed in 1..40u64 {
            let c = clouds(10, seed);
            let r: Vec<(f64, f64)> = c.iter().map(|c| cloud_r(c)).collect();
            println!("clouds seed {seed}: {:?}", r.iter().map(|(a, b)| format!("{a:.3} {b:.3}")).collect::<Vec<_>>());
        }
        for seed in 1..30u64 {
            let mut s = Normal::create();
            s.qq_seed = seed;
            s.make_qq();
            println!("qq seed {seed}: {:?}", s.qq.iter().map(|v| format!("{:.4}", qq_r(v))).collect::<Vec<_>>());
        }
        for seed in 1..12u64 {
            let mut s = Normal::create();
            s.restart_race(seed);
            s.finish_race();
            println!("race seed {seed}: bell {:?} heavy {:?}", s.tally[0].over, s.tally[1].over);
        }
        println!("heavy beyond 5 {} bell {} ratio {}", heavy_beyond(5.0), beyond(5.0), heavy_beyond(5.0) / beyond(5.0));
        for k in 0..=8 {
            println!("k {k}: bell {:.4e} heavy {:.4e} two-sided {:.4e}", beyond(k as f64), heavy_beyond(k as f64), two_sided_beyond(k as f64));
        }
        for shape in [Shape::Bell, Shape::Block, Shape::TwoSided, Shape::Humps] {
            println!("{:?}: entropy {:.5}", shape, shape.entropy(HUMPS));
        }
        let s = Normal::create();
        for k in &s.kin {
            println!("kin outside {:.4} gap {:.4}", k.outside, k.gap);
        }
    }
}
