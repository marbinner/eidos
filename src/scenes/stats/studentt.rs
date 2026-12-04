//! Student's t: a bell with an unsure spread.
//!
//! Samples of n values from a source (a bell; or, to see what goes wrong, something
//! else); for each, the distance of its mean x̄ from the true mean μ in standard errors,
//! once with the true spread σ (z) and once with the sample's own spread s (t), piled
//! up side by side as the samples come. Beside the piles, one of five lenses on the
//! t distribution: its tails against the bell's (on linear or logarithmic axes), with
//! the largest gap between the two cumulative curves for ν from 1 to 100; t against s
//! for every sample drawn; the t as the average of bells whose widths are drawn at
//! random; how often a "95 %" interval covers μ, for n from 2 to 30, four sources and
//! two recipes; and a t fitted to data with one wild value, against a bell.
//!
//! Conventions: ν = n − 1 degrees of freedom for one sample's mean; s divides by
//! n − 1; the precision λ = 1/σ² is drawn from the gamma of shape ν/2 and RATE ν/2
//! (mean 1); the Pareto is the library's, P(X > x) = (x_m/x)^α for x ≥ x_m.

use super::plot::{self, Glide, Label, Labels, Plot, Rain, Rect, AXES, CURVES, MARKS, OWN};
use super::*;
use crate::math::laws::{AnyLaw, Law, Pareto};
use crate::math::stats::{self as st, Dist};

pub const DEF: SceneDef = SceneDef {
    id: "studentt",
    title: "Student's $t$: a bell with an unsure spread",
    group: EACH,
    blurb: "Divide by an estimated spread instead of the true one and the bell grows heavy tails: where the $t$ comes from, how heavy its tails are, and what using the bell in its place costs.",
    make: |_| Box::new(StudentScene::create()),
};

// ----- the sizes of things -----------------------------------------------------------------

/// Samples in a run of the story.
const MOST: usize = 4000;
/// The least and greatest number of values in a sample.
const LEAST_N: usize = 2;
const MOST_N: usize = 101;
/// How long a statistic takes to fall into its pile (seconds).
const FLIGHT: f64 = 0.6;
/// How many rows of samples the strip shows a second, at most: at a higher rate of
/// samples it shows one in so many.
const ROWS_PER_SECOND: f64 = 2.5;
/// The piles' bins: `BINS_EACH` on each side of 0, each an eighth of the bell's 95 %
/// critical value wide, so that ±1.96 falls on the edge of a bin.
const BINS_EACH: usize = 25;
const BINS: usize = 2 * BINS_EACH;
/// Samples of the coverage count, for every n from 2 to `COVER_MOST_N` at once.
const COVER_REPS: usize = 10_000;
const COVER_MOST_N: usize = 30;
const COVER_NS: usize = COVER_MOST_N - 1;
/// The coverage count's dots are shown from so many samples on (before, a share moves
/// by whole tenths from one sample to the next).
const COVER_SHOWN: usize = 100;
/// Replicates of the coverage count a second of the scene's time.
const COVER_RATE: f32 = 2500.0;
/// The bells of the mixture, and how many come a second.
const MIX_BELLS: usize = 12;
const MIX_RATE: f64 = 3.0;
/// The data of the wild value: so many values in all (one of them the wild one), the
/// t fitted to them, and the range the wild one may be dragged over.
const WILD_N: usize = 12;
const WILD_DF: f64 = 4.0;
const WILD_RANGE: [f64; 2] = [-5.0, 15.0];
/// The seed of the other values: eleven whose mean, and the t's centre, are near 0.
const WILD_SEED: u64 = 341;
/// Points along the curve of fitted centres against where the wild value is.
const INFLUENCE_N: usize = 201;
/// The degrees of freedom the largest gap is measured for, from 1.
const GAP_MOST_DF: usize = 100;
/// A screen point the motion of whatever is drawn there cannot be followed through: off
/// the picture. A row of the strip that is not shown is drawn here, so that the batch
/// keeps its count and its places.
const AWAY: Vec2 = Vec2::new(-4000.0, -4000.0);

// ----- the mathematics -----------------------------------------------------------------------

/// The bell's two-sided 95 % critical value, 1.96.
fn z_crit() -> f64 {
    st::normal_quantile(0.975)
}

/// Student's t's two-sided 95 % critical value for `df` degrees of freedom: 95 % of the
/// t lies within ± this.
fn t_crit(df: f64) -> f64 {
    Law::upper_quantile(&Dist::StudentT { df }, 0.025)
}

/// P(|T| > x) for T Student's t with `df` degrees of freedom.
fn t_beyond(df: f64, x: f64) -> f64 {
    2.0 * Law::survival(&Dist::StudentT { df }, x.abs())
}

/// The density of Student's t.
fn t_density(df: f64, x: f64) -> f64 {
    Law::density(&Dist::StudentT { df }, x)
}

/// ln of C in the t's far tail, f(t) ≈ C |t|^{−(ν+1)}: C = Γ((ν+1)/2) ν^{(ν+1)/2} / (Γ(ν/2) √(νπ)).
fn ln_tail_constant(df: f64) -> f64 {
    st::ln_gamma(0.5 * (df + 1.0)) - st::ln_gamma(0.5 * df) - 0.5 * (df * std::f64::consts::PI).ln() + 0.5 * (df + 1.0) * df.ln()
}

/// The coverage of x̄ ± 1.96 s/√n for n values from a bell: P(|T| ≤ 1.96), ν = n − 1.
fn coverage_196(n: usize) -> f64 {
    1.0 - t_beyond(n as f64 - 1.0, z_crit())
}

/// Where a function of one peak on (a, b) is highest, and its value there (golden-
/// section search, to the last digits).
fn peak(g: impl Fn(f64) -> f64, a: f64, b: f64) -> (f64, f64) {
    let r = 0.5 * (5f64.sqrt() - 1.0);
    let (mut a, mut b) = (a, b);
    let (mut c, mut d) = (b - r * (b - a), a + r * (b - a));
    let (mut gc, mut gd) = (g(c), g(d));
    for _ in 0..90 {
        if gc > gd {
            b = d;
            (d, gd) = (c, gc);
            c = b - r * (b - a);
            gc = g(c);
        } else {
            a = c;
            (c, gc) = (d, gd);
            d = a + r * (b - a);
            gd = g(d);
        }
    }
    let x = 0.5 * (a + b);
    (x, g(x))
}

/// The largest gap between the cumulative curves of Student's t with `df` degrees of
/// freedom and the standard bell, and where it is (at ±x: both are symmetric). Φ(x) − F(x)
/// is 0 at 0, rises while the bell's density is the higher and falls back once the t's
/// is (they cross once on each side), so it has one peak on (0, ∞): golden-section search.
/// About 90 evaluations of the t's cumulative curve.
fn cdf_gap(df: f64) -> (f64, f64) {
    let (x, g) = peak(|x| st::normal_cdf(x) - Law::cdf(&Dist::StudentT { df }, x), 0.0, 8.0);
    (g, x)
}

/// The constant c of the gap for many degrees of freedom, gap ≈ c/ν: the largest of
/// φ(x)(x³ + x)/4, the first term of F(x) − Φ(x) in 1/ν.
fn gap_constant() -> f64 {
    peak(|x| st::normal_pdf(x) * (x * x * x + x) / 4.0, 0.0, 5.0).1
}

/// The t with `df` degrees of freedom fitted to `values` by maximum likelihood, location
/// and scale together: (location, scale). By the EM steps, from the median and the
/// median distance from it: each value weighed by (ν + 1)/(ν + r²), r its distance from
/// the location in scales (so a value far out counts for little), the location the
/// weighted mean and the squared scale the weighted mean square. Each step raises the
/// likelihood; it stops when the location and scale stop moving (at most 5000 steps).
fn fit_t(values: &[f64], df: f64) -> (f64, f64) {
    let n = values.len();
    if n == 0 {
        return (f64::NAN, f64::NAN);
    }
    let mut sorted: Vec<f64> = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mut mu = st::quantile_sorted(&sorted, 0.5);
    let mut dev: Vec<f64> = values.iter().map(|x| (x - mu).abs()).collect();
    dev.sort_by(f64::total_cmp);
    let mut scale = (st::quantile_sorted(&dev, 0.5) * 1.4826).max(1e-9);
    for _ in 0..5000 {
        let (mut sw, mut swx) = (0.0, 0.0);
        let weights: Vec<f64> = values
            .iter()
            .map(|x| {
                let r = (x - mu) / scale;
                (df + 1.0) / (df + r * r)
            })
            .collect();
        for (w, x) in weights.iter().zip(values) {
            sw += w;
            swx += w * x;
        }
        let next_mu = swx / sw;
        let ss: f64 = weights.iter().zip(values).map(|(w, x)| w * (x - next_mu) * (x - next_mu)).sum();
        let next_scale = (ss / n as f64).sqrt().max(1e-12);
        let still = (next_mu - mu).abs() <= 1e-13 * scale && (next_scale - scale).abs() <= 1e-13 * scale;
        (mu, scale) = (next_mu, next_scale);
        if still {
            break;
        }
    }
    (mu, scale)
}

/// The bell fitted to `values` by maximum likelihood: their mean, and the root of their
/// mean squared distance from it.
fn fit_bell(values: &[f64]) -> (f64, f64) {
    let n = values.len().max(1) as f64;
    let mean = values.iter().sum::<f64>() / n;
    let ms = values.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n;
    (mean, ms.sqrt())
}

// ----- the sources -----------------------------------------------------------------------

/// What the values are drawn from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
    /// The standard bell: μ = 0, σ = 1.
    Bell,
    /// The exponential of rate 1: μ = 1, σ = 1, a long right tail.
    Exponential,
    /// Student's t with 3 degrees of freedom: μ = 0, σ = √3, heavy tails on both sides.
    Symmetric,
    /// The Pareto of α = 3 from x_m = 1: μ = 1.5, σ = √3/2, a heavy right tail.
    Skewed,
}

impl Source {
    const ALL: [Source; 4] = [Source::Bell, Source::Exponential, Source::Symmetric, Source::Skewed];

    fn law(self) -> AnyLaw {
        match self {
            Source::Bell => Dist::STANDARD_NORMAL.into(),
            Source::Exponential => Dist::Exponential { rate: 1.0 }.into(),
            Source::Symmetric => Dist::StudentT { df: 3.0 }.into(),
            Source::Skewed => Pareto { scale: 1.0, shape: 3.0 }.into(),
        }
    }

    fn index(self) -> usize {
        Source::ALL.iter().position(|s| *s == self).unwrap_or(0)
    }

    fn mean(self) -> f64 {
        self.law().mean().unwrap_or(0.0)
    }

    fn sd(self) -> f64 {
        self.law().sd().unwrap_or(1.0)
    }

    /// Its name on a button.
    fn button(self) -> &'static str {
        match self {
            Source::Bell => "a bell",
            Source::Exponential => "exponential",
            Source::Symmetric => "heavy tails",
            Source::Skewed => "skewed, heavy",
        }
    }

    /// The range the strip of values shows.
    fn range(self) -> [f64; 2] {
        match self {
            Source::Bell => [-3.5, 3.5],
            Source::Exponential => [0.0, 5.0],
            Source::Symmetric => [-6.0, 6.0],
            Source::Skewed => [1.0, 4.5],
        }
    }
}

/// The generator of sample `i` of a run: each sample has its own, so that any of them can
/// be made again (a row of the strip) and a run is the same however its frames fall.
fn sample_rng(seed: u64, i: usize) -> Rng {
    Rng::new(seed.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

/// One sample summed up: its mean and spread, and its distance from μ in standard
/// errors with the true σ (z) and with its own s (t).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Stat {
    mean: f64,
    s: f64,
    z: f64,
    t: f64,
}

/// The values of sample `i` of a run.
fn sample_values(source: Source, n: usize, seed: u64, i: usize) -> Vec<f64> {
    let law = source.law();
    let mut rng = sample_rng(seed, i);
    (0..n).map(|_| law.sample(&mut rng)).collect()
}

/// A sample's mean, spread (dividing by n − 1) and the two statistics, for a source of
/// mean `mu` and spread `sigma`. (A sample of one value, or of values all alike, has no
/// spread: its t is infinite, or 0 where the mean is exactly μ.)
fn summarise(values: &[f64], mu: f64, sigma: f64) -> Stat {
    let n = values.len().max(1) as f64;
    let mean = values.iter().sum::<f64>() / n;
    let ss: f64 = values.iter().map(|x| (x - mean) * (x - mean)).sum();
    let s = if n > 1.0 { (ss / (n - 1.0)).sqrt() } else { 0.0 };
    let root = n.sqrt();
    let z = (mean - mu) / (sigma / root);
    let t = if s > 0.0 {
        (mean - mu) / (s / root)
    } else if mean == mu {
        0.0
    } else {
        f64::INFINITY.copysign(mean - mu)
    };
    Stat { mean, s, z, t }
}

// ----- the story: samples, and their statistics piling up ----------------------------------

/// The bin of the piles a statistic falls in (None beyond them).
fn bin_of(v: f64) -> Option<usize> {
    let w = bin_width();
    let k = ((v + BINS_EACH as f64 * w) / w).floor();
    (k >= 0.0 && k < BINS as f64).then_some(k as usize)
}

fn bin_width() -> f64 {
    z_crit() / 8.0
}

/// How far the piles reach either side of 0.
fn reach() -> f64 {
    BINS_EACH as f64 * bin_width()
}

/// A run of samples: made at `rate` a second of the scene's time, each falling into the
/// piles of z and t as it lands.
#[derive(Clone, Debug)]
struct Story {
    source: Source,
    n: usize,
    seed: u64,
    rate: f64,
    running: bool,
    /// The samples made so far, and their statistics apart (what the rain draws).
    stats: Vec<Stat>,
    zs: Vec<f64>,
    ts: Vec<f64>,
    rain: Rain,
    /// The scene's time since the run started (what the rain's clock is).
    clock: f64,
    /// The landed samples counted into the piles: their bins, those beyond the piles
    /// (z below, z above, t below, t above), and those beyond ±1.96 (z, t).
    counted: usize,
    counts: [Vec<u64>; 2],
    beyond: [u64; 4],
    tails: [u64; 2],
    /// The tops of the piles' charts for this run (see `pile_tops`).
    tops: [f64; 2],
}

/// How tall the piles' charts are for a run, chosen as it starts so that they stay still
/// while it fills them: for a bell, z is a bell and t a t, both no taller than 0.4; for
/// another source, a third more than the tallest bar (bins twice as wide) of the run's
/// first 400 samples, made for the purpose.
fn pile_tops(source: Source, n: usize, seed: u64) -> [f64; 2] {
    if source == Source::Bell {
        return [0.45, 0.45];
    }
    let (mu, sigma) = (source.mean(), source.sd());
    let w = 2.0 * bin_width();
    let mut counts = [vec![0u32; BINS / 2], vec![0u32; BINS / 2]];
    let first = 400;
    for i in 0..first {
        let s = summarise(&sample_values(source, n, seed, i), mu, sigma);
        for (k, v) in [s.z, s.t].into_iter().enumerate() {
            if let Some(b) = bin_of(v) {
                counts[k][b / 2] += 1;
            }
        }
    }
    counts.map(|c| (1.3 * c.iter().copied().max().unwrap_or(0) as f64 / (first as f64 * w)).max(0.45))
}

impl Story {
    fn new(source: Source, n: usize, seed: u64, rate: f64) -> Story {
        let mut s = Story {
            source,
            n: n.clamp(LEAST_N, MOST_N),
            seed,
            rate,
            running: true,
            stats: Vec::new(),
            zs: Vec::new(),
            ts: Vec::new(),
            rain: Rain::new(rate, FLIGHT, MOST),
            clock: 0.0,
            counted: 0,
            counts: [vec![0; BINS], vec![0; BINS]],
            beyond: [0; 4],
            tails: [0; 2],
            tops: [0.45; 2],
        };
        s.restart();
        s
    }

    /// From the first sample again (after a change of source, n or seed).
    fn restart(&mut self) {
        self.n = self.n.clamp(LEAST_N, MOST_N);
        self.stats.clear();
        self.zs.clear();
        self.ts.clear();
        self.rain = Rain::new(self.rate, FLIGHT, MOST);
        self.clock = 0.0;
        self.counted = 0;
        self.counts = [vec![0; BINS], vec![0; BINS]];
        self.beyond = [0; 4];
        self.tails = [0; 2];
        self.tops = pile_tops(self.source, self.n, self.seed);
        self.running = true;
        self.make_up_to(1);
    }

    /// A new rate of samples, keeping those made.
    fn set_rate(&mut self, rate: f64) {
        if rate.is_finite() && rate > 0.0 && rate != self.rate {
            self.clock *= self.rate / rate;
            self.rate = rate;
            self.rain.set_rate(rate);
        }
    }

    fn make_up_to(&mut self, count: usize) {
        let (mu, sigma) = (self.source.mean(), self.source.sd());
        while self.stats.len() < count.min(MOST) {
            let values = sample_values(self.source, self.n, self.seed, self.stats.len());
            let s = summarise(&values, mu, sigma);
            self.stats.push(s);
            self.zs.push(s.z);
            self.ts.push(s.t);
        }
    }

    /// Count samples into the piles up to `count`.
    fn count_up_to(&mut self, count: usize) {
        let z = z_crit();
        while self.counted < count.min(self.stats.len()) {
            let s = self.stats[self.counted];
            for (k, v) in [s.z, s.t].into_iter().enumerate() {
                match bin_of(v) {
                    Some(b) => self.counts[k][b] += 1,
                    None => self.beyond[2 * k + (v > 0.0) as usize] += 1,
                }
                if v.abs() > z {
                    self.tails[k] += 1;
                }
            }
            self.counted += 1;
        }
    }

    /// The run `dt` seconds of the scene's time on.
    fn advance(&mut self, dt: f32) {
        if !self.running || dt.is_nan() || dt <= 0.0 {
            return;
        }
        if self.rain.busy() {
            self.clock += dt as f64;
        }
        self.rain.advance(dt);
        self.make_up_to(self.rain.made());
        self.count_up_to(self.rain.landed());
    }

    /// Still making or landing samples.
    fn busy(&self) -> bool {
        self.running && self.rain.busy()
    }

    /// The whole run at once (the tests).
    #[cfg(test)]
    fn finish(&mut self) {
        self.make_up_to(MOST);
        self.count_up_to(MOST);
    }

    /// The share of the counted samples with |z| (k = 0) or |t| (k = 1) beyond ±1.96.
    fn tail_share(&self, k: usize) -> Option<f64> {
        (self.counted > 0).then(|| self.tails[k] as f64 / self.counted as f64)
    }

    /// The strip shows one sample in every so many.
    fn stride(&self) -> usize {
        ((self.rate / ROWS_PER_SECOND).round() as usize).max(1)
    }

    /// The rows the strip shows: (sample, place), the place 0 as a row comes in at the
    /// top, `rows` as it reaches the bottom, and on to `rows + 0.5` as it fades out.
    fn rows(&self, rows: usize) -> Vec<(usize, f64)> {
        let k = self.stride();
        let made = self.stats.len();
        let c = self.clock * self.rate / k as f64;
        let newest = c.floor().max(0.0) as usize;
        let mut out = Vec::new();
        for back in 0..=rows + 1 {
            let Some(m) = newest.checked_sub(back) else { break };
            let i = m * k;
            let place = c - m as f64;
            if i < made && place >= 0.0 && place < rows as f64 + 0.5 {
                out.push((i, place));
            }
        }
        out
    }
}

// ----- the coverage of "95 %" intervals ------------------------------------------------

/// How a "95 %" interval for the mean is made from a sample: x̄ ± c s/√n with the bell's
/// c = 1.96, or Student's t's for n − 1 degrees of freedom.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Recipe {
    Bell,
    Student,
}

impl Recipe {
    fn index(self) -> usize {
        match self {
            Recipe::Bell => 0,
            Recipe::Student => 1,
        }
    }
}

/// Samples from each source, each made into intervals by both recipes for every n from 2
/// to 30 (a sample of 30 values, of which the first n make the interval for n), and
/// whether each covered the source's mean.
#[derive(Clone, Debug)]
struct Coverage {
    seed: u64,
    reps: usize,
    /// Hits: [source][recipe][n − 2].
    hits: Vec<[[u32; COVER_NS]; 2]>,
    /// t's critical values for n − 1 = 1 … 29.
    crit: [f64; COVER_NS],
}

impl Coverage {
    fn new(seed: u64) -> Coverage {
        let mut crit = [0.0; COVER_NS];
        for (j, c) in crit.iter_mut().enumerate() {
            *c = t_crit(j as f64 + 1.0);
        }
        Coverage { seed, reps: 0, hits: vec![[[0; COVER_NS]; 2]; Source::ALL.len()], crit }
    }

    fn done(&self) -> bool {
        self.reps >= COVER_REPS
    }

    /// One more sample from each source.
    fn add(&mut self) {
        let z = z_crit();
        for source in Source::ALL {
            let law = source.law();
            let mu = source.mean();
            let mut rng = sample_rng(self.seed ^ (0x51 + source.index() as u64), self.reps);
            let (mut mean, mut m2) = (0.0, 0.0);
            for k in 1..=COVER_MOST_N {
                // (Welford's running mean and sum of squares)
                let x = law.sample(&mut rng);
                let d = x - mean;
                mean += d / k as f64;
                m2 += d * (x - mean);
                if k >= 2 {
                    let s = (m2 / (k as f64 - 1.0)).sqrt();
                    let t = ((mean - mu) / (s / (k as f64).sqrt())).abs();
                    let hits = &mut self.hits[source.index()];
                    hits[0][k - 2] += (t <= z) as u32;
                    hits[1][k - 2] += (t <= self.crit[k - 2]) as u32;
                }
            }
        }
        self.reps += 1;
    }

    /// The share that covered, and its standard error, for a source, recipe and n.
    fn share(&self, source: Source, recipe: Recipe, n: usize) -> Option<(f64, f64)> {
        if self.reps == 0 || !(2..=COVER_MOST_N).contains(&n) {
            return None;
        }
        let p = self.hits[source.index()][recipe.index()][n - 2] as f64 / self.reps as f64;
        Some((p, (p * (1.0 - p) / self.reps as f64).sqrt()))
    }

    #[cfg(test)]
    fn finish(&mut self) {
        while !self.done() {
            self.add();
        }
    }
}

// ----- a bell of unsure width ----------------------------------------------------------------

/// The bells of the mixture: precisions λ = 1/σ² spread evenly through the gamma of shape
/// ν/2 and rate ν/2 (at its quantiles (k + 1/2)/K), in a shuffled order, for `df`.
fn mixture_precisions(df: f64) -> Vec<f64> {
    let g = Dist::Gamma { shape: 0.5 * df, rate: 0.5 * df };
    let mut lambdas: Vec<f64> = (0..MIX_BELLS).map(|k| Law::quantile(&g, (k as f64 + 0.5) / MIX_BELLS as f64)).collect();
    let mut rng = Rng::new(17);
    rng.shuffle(&mut lambdas);
    lambdas
}

/// The average of the first `shown` bells (the last of them counted in part), at x.
fn mixture_average(lambdas: &[f64], shown: f64, x: f64) -> f64 {
    let whole = (shown.floor() as usize).min(lambdas.len());
    let part = if whole < lambdas.len() { shown - whole as f64 } else { 0.0 };
    let bell = |l: f64| l.sqrt() * st::normal_pdf(x * l.sqrt());
    let sum: f64 = lambdas[..whole].iter().map(|&l| bell(l)).sum::<f64>() + lambdas.get(whole).map_or(0.0, |&l| part * bell(l));
    let weight = whole as f64 + part;
    if weight > 0.0 {
        sum / weight
    } else {
        f64::NAN
    }
}

// ----- the wild value ------------------------------------------------------------------------

/// Data with one value that can be dragged far out, and the fits of a bell and of a t.
#[derive(Clone, Debug)]
struct Wild {
    /// The other values, from the standard bell.
    base: Vec<f64>,
    /// Where the wild one is.
    x: f64,
    /// The fitted centres, (bell, t), against where the wild one is, across `WILD_RANGE`.
    influence: Vec<(f64, f64, f64)>,
}

impl Wild {
    fn new() -> Wild {
        let mut rng = Rng::new(WILD_SEED);
        let base: Vec<f64> = (0..WILD_N - 1).map(|_| st::normal(&mut rng)).collect();
        let mut w = Wild { base, x: 0.5, influence: Vec::new() };
        w.influence = (0..INFLUENCE_N)
            .map(|i| {
                let x = WILD_RANGE[0] + (WILD_RANGE[1] - WILD_RANGE[0]) * i as f64 / (INFLUENCE_N - 1) as f64;
                let (b, t) = w.fits_at(x);
                (x, b.0, t.0)
            })
            .collect();
        w
    }

    fn values_at(&self, x: f64) -> Vec<f64> {
        let mut v = self.base.clone();
        v.push(x);
        v
    }

    /// The bell's and the t's (location, scale) with the wild value at x.
    fn fits_at(&self, x: f64) -> ((f64, f64), (f64, f64)) {
        let v = self.values_at(x);
        (fit_bell(&v), fit_t(&v, WILD_DF))
    }

    /// The same with the wild value where it is: the bell's and the t's.
    fn fits(&self) -> ((f64, f64), (f64, f64)) {
        self.fits_at(self.x)
    }
}

// ----- the experiments -----------------------------------------------------------------------

/// What the picture's right-hand side shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lens {
    Tails,
    Spread,
    Mixture,
    Coverage,
    Wild,
}

impl Lens {
    const ALL: [Lens; 5] = [Lens::Tails, Lens::Spread, Lens::Mixture, Lens::Coverage, Lens::Wild];

    fn index(self) -> usize {
        Lens::ALL.iter().position(|l| *l == self).unwrap_or(0)
    }

    fn word(self, narrow: bool) -> &'static str {
        match (self, narrow) {
            (Lens::Tails, false) => "the tails",
            (Lens::Tails, true) => "tails",
            (Lens::Spread, false) => r"$t$ against $s$",
            (Lens::Spread, true) => r"$t$, $s$",
            (Lens::Mixture, false) => "a mixture",
            (Lens::Mixture, true) => "mixture",
            (Lens::Coverage, false) => "coverage",
            (Lens::Coverage, true) => "cover",
            (Lens::Wild, false) => "a wild value",
            (Lens::Wild, true) => "wild",
        }
    }
}

struct Trial {
    button: &'static str,
    caption: &'static str,
    source: Source,
    n: usize,
    lens: Lens,
    /// The tails on logarithmic axes.
    log: bool,
    recipe: Recipe,
    /// Where the wild value is put.
    wild: f64,
}

const TRIALS: [Trial; 7] = [
    Trial {
        button: "three values per sample",
        caption: r"Three values a sample, from a bell. In the two piles: with the true $\sigma$, $z$ lands beyond $\pm 1.96$ in 5.4 % of these 4 000 samples (5 % in the long run); with the sample's own $s$, $t$ does so in 18.7 % (18.9 % by Student's $t$ with 2 degrees of freedom). In the chart of each sample's $t$ against its $s$: of those thrown beyond $\pm 1.96$, 97 % had an $s$ below $\sigma$, and with three values that is common (61 % of these samples; 63 % in the long run).",
        source: Source::Bell,
        n: 3,
        lens: Lens::Spread,
        log: false,
        recipe: Recipe::Bell,
        wild: 0.5,
    },
    Trial {
        button: "one degree of freedom",
        caption: r"Two values a sample: $\nu = 1$, and the $t$ is the Cauchy. With both axes logarithmic its density far out is a straight line of slope $-2$: it falls like $1/t^2$, where the bell's plunges. So it has no mean (the area under $|t|$ times the density never ends) and no variance. 95 % of it lies within $\pm 12.7$, against the bell's $\pm 1.96$; 30 % lies beyond $\pm 1.96$ (29.9 % of these 4 000 samples), and $P(|t| > 10) = 0.063$, against $1.5 \times 10^{-23}$ for the bell.",
        source: Source::Bell,
        n: 2,
        lens: Lens::Tails,
        log: true,
        recipe: Recipe::Bell,
        wild: 0.5,
    },
    Trial {
        button: "thirty",
        caption: r"Thirty-one values a sample, $\nu = 30$: in the middle the $t$ and the bell can hardly be told apart. The largest gap between their cumulative curves is 0.0052 (at $|t| = 1.57$); as $\nu$ grows it shrinks, from 0.13 at $\nu = 1$, ever closer to $0.158/\nu$. The 95 % point is 2.04, not 1.96, and far out they still differ: beyond $\pm 4$ lies 0.00038 of the $t$ and 0.000063 of the bell, six times less (click “log–log”).",
        source: Source::Bell,
        n: 31,
        lens: Lens::Tails,
        log: false,
        recipe: Recipe::Bell,
        wild: 0.5,
    },
    Trial {
        button: "a bell of unsure width",
        caption: r"Draw a precision $\lambda = 1/\sigma^2$ from a gamma (shape 2, rate 2: mean 1), then a value from the bell of that width. Twelve bells come in one by one, their precisions spread evenly through the gamma (purple, top). Narrow bells are tall and wide ones low; their average (yellow) comes close to Student's $t$ with 4 degrees of freedom: with all twelve in, within 0.0016 of it across the chart (the $t$'s peak is 0.375). Averaged over every width the gamma gives, it is the $t$ exactly. A $t$ is a bell whose width is itself unsure; that is also why a bell model with an unknown variance and the usual conjugate prior predicts a $t$ for the next value.",
        source: Source::Bell,
        n: 5,
        lens: Lens::Mixture,
        log: false,
        recipe: Recipe::Bell,
        wild: 0.5,
    },
    Trial {
        button: "1.96 with five values",
        caption: r"Five values a sample, $s$ in place of $\sigma$, and the bell's 1.96 all the same. The “95 %” interval covers $\mu$ in only 87.8 % of samples: exactly, from Student's $t$ with 4 degrees of freedom, and measured here in 87.8 % of 10 000 (standard error 0.3 %). The yellow dots follow the green curve: 70 % at $n = 2$, still only 94 % at $n = 30$. With $t_{0.975}$ in place of 1.96 (the other button; 2.78 for five values) it is exactly 95 % at every $n$.",
        source: Source::Bell,
        n: 5,
        lens: Lens::Coverage,
        log: false,
        recipe: Recipe::Bell,
        wild: 0.5,
    },
    Trial {
        button: "data that are not normal",
        caption: r"Values from an exponential, and Student's $t$, which assumes a bell. Measured over 10 000 samples, the interval covers $\mu$ in 88.4 % at $n = 5$, 90.1 % at 10, 92.8 % at 30 (standard errors 0.3 %): short of 95, and closing slowly. The misses are nearly all on one side: in the pile of $t$, 11.4 % of these 4 000 samples fall below $-2.78$ and 0.4 % above 2.78. A long right tail ties $s$ to $\bar x$ (a sample short of large values has both too small), so they are not independent. Heavy tails on both sides (grey, “heavy tails”) cover a little more than 95 % (96.3 % at $n = 5$); a heavy right tail (“skewed, heavy”) far less: 80.2 %.",
        source: Source::Exponential,
        n: 5,
        lens: Lens::Coverage,
        log: false,
        recipe: Recipe::Student,
        wild: 0.5,
    },
    Trial {
        button: "one wild value",
        caption: r"Twelve values from a bell, one dragged out to 9. The bell fitted to them (orange) is centred on their mean, 0.75: the wild value pulls it a twelfth of its own distance, and without end as it is dragged further. The $t$ fitted to them (yellow, $\nu = 4$) is centred at 0.08: its heavy tails let a far value be a rare draw, and it is weighed the less the further out it lies. Below: as the value moves out, the $t$'s centre rises to 0.15 (at 2.4), then comes back towards 0, where the other eleven put it.",
        source: Source::Bell,
        n: 5,
        lens: Lens::Wild,
        log: false,
        recipe: Recipe::Student,
        wild: 9.0,
    },
];

/// The scene opens as the first experiment sets it up.
const OPENING: usize = 0;
/// The seed of the samples of the story, and of the coverage count.
const SEED: u64 = 1;
/// Samples a second, as the scene opens.
const RATE: f32 = 200.0;

// ----- the scene ---------------------------------------------------------------------------

pub struct StudentScene {
    story: Story,
    lens: Lens,
    log: bool,
    recipe: Recipe,
    coverage: Coverage,
    pace: crate::clock::Pace,
    /// The mixture's precisions (for the degrees of freedom they were made for) and how
    /// many of its bells are shown (the last in part).
    mix: (f64, Vec<f64>),
    mix_shown: f64,
    wild: Wild,
    /// The largest gap between the cumulative curves, and where, for ν = 1 … 100; and
    /// the constant c of gap ≈ c/ν.
    gaps: Vec<(f64, f64)>,
    gap_c: f64,
    rate: f32,
    look: Look,
    canvas: Option<Vec2>,
    dragging: bool,
}

/// What is drawn, gliding to what it shows.
#[derive(Clone, Debug, Default)]
struct Look {
    /// 1/ν of the curves (0 is the bell).
    inv_df: Glide,
    /// The tops of the piles' y axes, and of the chart of t against s.
    tops: Glide,
    /// The strip's range.
    strip: Glide,
    /// The coverage count's shares as drawn: [source][n − 2], for the recipe shown.
    cover: Glide,
    labels: [Labels; 9],
    /// The logarithmic axes of the tails (across, up) and of the gaps (across, up).
    axes: [plot::Axis; 4],
    moving: bool,
}

// (which chart each `Labels` is for)
const L_PILE: usize = 0;
const L_TAILS: usize = 2;
const L_SPREAD: usize = 3;
const L_MIX: usize = 4;
const L_COVER: usize = 5;
const L_WILD: usize = 6;
const L_INFLUENCE: usize = 7;
const L_GAP: usize = 8;

impl StudentScene {
    /// (Nothing here needs the graphics device, so the tests can make one too.)
    fn create() -> StudentScene {
        let gaps: Vec<(f64, f64)> = (1..=GAP_MOST_DF).map(|df| cdf_gap(df as f64)).collect();
        let mut s = StudentScene {
            story: Story::new(Source::Bell, 3, SEED, RATE as f64),
            lens: Lens::Spread,
            log: false,
            recipe: Recipe::Bell,
            coverage: Coverage::new(SEED),
            pace: crate::clock::Pace::default(),
            mix: (0.0, Vec::new()),
            mix_shown: 0.0,
            wild: Wild::new(),
            gaps,
            gap_c: gap_constant(),
            rate: RATE,
            look: Look::default(),
            canvas: None,
            dragging: false,
        };
        s.set_up(OPENING);
        s
    }

    /// Set up one of the experiments in `TRIALS`.
    fn set_up(&mut self, k: usize) {
        let Some(t) = TRIALS.get(k) else { return };
        self.rate = RATE;
        self.story = Story::new(t.source, t.n, SEED, RATE as f64);
        self.lens = t.lens;
        self.log = t.log;
        self.recipe = t.recipe;
        self.wild.x = t.wild;
        if t.lens == Lens::Mixture {
            self.mix_shown = 0.0;
        }
        self.refresh();
    }

    /// The degrees of freedom of the story's t.
    fn df(&self) -> f64 {
        self.story.n as f64 - 1.0
    }

    /// Bring what depends on the settings up to date with them.
    fn refresh(&mut self) {
        let df = self.df();
        if self.mix.0 != df || self.mix.1.len() != MIX_BELLS {
            self.mix = (df, mixture_precisions(df));
        }
    }

    /// A new setting of the story: start its run again.
    fn restart_story(&mut self, source: Source, n: usize) {
        if source != self.story.source || n != self.story.n {
            self.story.source = source;
            self.story.n = n;
            self.story.restart();
        }
        self.refresh();
    }

    /// The work of this frame: the story's samples, the coverage count (while it is
    /// shown), and the mixture's bells coming in.
    fn advance(&mut self, dt: f32, real_dt: f32) {
        self.story.set_rate(self.rate as f64);
        self.story.advance(dt);
        if self.lens == Lens::Coverage && !self.coverage.done() && dt > 0.0 {
            let mut turn = scene_turn(&mut self.pace, COVER_RATE, dt, real_dt);
            while !self.coverage.done() && turn.next() {
                self.coverage.add();
            }
            self.pace.end(turn);
        }
        if self.lens == Lens::Mixture && dt > 0.0 {
            self.mix_shown = (self.mix_shown + MIX_RATE * dt as f64).min(MIX_BELLS as f64);
        }
    }

    /// Is anything being worked out or coming in?
    fn working(&self) -> bool {
        self.story.busy()
            || (self.lens == Lens::Coverage && !self.coverage.done())
            || (self.lens == Lens::Mixture && self.mix_shown < MIX_BELLS as f64)
    }
}

// ----- the layout ----------------------------------------------------------------------------

/// Where everything goes in a window.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Layout {
    view: Vec2,
    narrow: bool,
    /// Only the lens: the window is too small for the rest.
    compact: bool,
    /// Text sizes: headings, words, small print.
    big: f32,
    text: f32,
    small: f32,
    /// Rows of samples the strip shows.
    rows: usize,
    /// The story's heading (its top-left corner) and how wide it may be.
    head: Vec2,
    head_width: f32,
    /// The story's buttons: pause or go on; new samples.
    run: [Rect; 2],
    /// The strip of samples (its plot's rectangle: each row's t is written to its right).
    strip: Rect,
    /// The piles of z and t (their plots' rectangles).
    piles: [Rect; 2],
    /// The lens's buttons, and the room it is drawn in.
    tabs: [Rect; 5],
    lens: Rect,
}

impl Layout {
    fn of(view: Vec2, inset: f32) -> Layout {
        let view = view.max(Vec2::splat(1.0));
        // two columns (the story beside the lens) from 700 pixels across; below 1000, in
        // the smaller sizes and shorter words of a phone
        let two = view.x >= 700.0;
        let narrow = view.x < 1000.0;
        let (big, text, small) = if narrow { (13.0, 11.5, 10.5) } else { (15.0, 12.5, 11.5) };
        let side = if narrow { 10.0 } else { 22.0 };
        let top = inset.max(0.0) + if narrow { 8.0 } else { 14.0 };
        let compact = view.y - top < if two { 440.0 } else { 500.0 } || view.x < 300.0;
        let r = |x0: f32, y0: f32, x1: f32, y1: f32| (Vec2::new(x0, y0), Vec2::new(x1.max(x0 + 1.0), y1.max(y0 + 1.0)));
        let none = r(0.0, 0.0, 0.0, 0.0);
        let mut lay = Layout {
            view,
            narrow,
            compact,
            big,
            text,
            small,
            rows: 4,
            head: Vec2::new(side, top),
            head_width: 0.0,
            run: [none; 2],
            strip: none,
            piles: [none; 2],
            tabs: [none; 5],
            lens: none,
        };
        if compact {
            lay.narrow = true;
            (lay.big, lay.text, lay.small) = (13.0, 11.5, 10.5);
            lay.lens = r(side, top, view.x - side, view.y - 6.0);
            return lay;
        }
        let tab_row = |x0: f32, x1: f32, y: f32, h: f32, gap: f32| -> [Rect; 5] {
            let row = plot::even_row(5, x0, x1, y, h, gap);
            std::array::from_fn(|i| row.get(i).copied().unwrap_or(none))
        };
        let pair = |row: Vec<Rect>| [row.first().copied().unwrap_or(none), row.get(1).copied().unwrap_or(none)];
        let button_h = if narrow { 22.0 } else { 26.0 };
        // the heading, and the run's buttons beside it where there is room (else under it)
        let heading = |lay: &mut Layout, x1: f32| -> f32 {
            let buttons_w = if narrow { 140.0 } else { 196.0 };
            if x1 - side >= 270.0 + buttons_w {
                lay.run = pair(plot::even_row(2, x1 - buttons_w, x1, top, button_h, 6.0));
                lay.head_width = (x1 - buttons_w - 12.0 - side).max(60.0);
                top + if narrow { 44.0 } else { 58.0 }
            } else {
                lay.head_width = (x1 - side).max(60.0);
                let y = top + if narrow { 44.0 } else { 58.0 };
                lay.run = pair(plot::even_row(2, side, side + buttons_w, y, button_h, 6.0));
                y + button_h + 8.0
            }
        };
        if !two {
            let x1 = view.x - side;
            lay.rows = 3;
            let row_h = 15.0;
            let strip_top = heading(&mut lay, x1) + 8.0;
            lay.strip = r(side + 6.0, strip_top, x1 - 62.0, strip_top + (lay.rows as f32 + 0.8) * row_h);
            // the piles side by side: their headings, the charts, their axes
            let y0 = lay.strip.1.y + 24.0 + 34.0;
            let y1 = y0 + (view.y * 0.17).clamp(80.0, 150.0);
            let mid = 0.5 * (side + x1);
            lay.piles = [r(side + 28.0, y0, mid - 30.0, y1), r(mid + 30.0, y0, x1 - 28.0, y1)];
            let tabs_y = y1 + 44.0;
            lay.tabs = tab_row(side, x1, tabs_y, 26.0, 4.0);
            lay.lens = r(side, tabs_y + 34.0, x1, view.y - 6.0);
        } else {
            let split = side + (view.x - 2.0 * side) * 0.47;
            let (lx1, rx0, rx1) = (split - 16.0, split + 24.0, view.x - side);
            lay.rows = 4;
            let row_h = if narrow { 17.0 } else { 20.0 };
            let strip_top = heading(&mut lay, lx1) + 8.0;
            lay.strip = r(side + 8.0, strip_top, lx1 - 74.0, strip_top + (lay.rows as f32 + 0.8) * row_h);
            // the two piles one over the other, on the same axis: each a heading, the
            // chart, its axis
            let start = lay.strip.1.y + 30.0;
            let block = ((view.y - 10.0 - start) * 0.5).max(60.0);
            lay.piles = [r(side + 34.0, start + 44.0, lx1 - 36.0, start + block - 34.0), r(side + 34.0, start + block + 44.0, lx1 - 36.0, start + 2.0 * block - 34.0)];
            lay.tabs = tab_row(rx0, rx1, top, if narrow { 26.0 } else { 28.0 }, if narrow { 4.0 } else { 6.0 });
            lay.lens = r(rx0, top + 28.0 + 12.0, rx1, view.y - 10.0);
        }
        lay
    }
}

// ----- colours and kinds of line ---------------------------------------------------------------

/// The bell, wherever it is drawn: the standard normal, and the fit of a bell.
const BELL: Color = OTHER;
/// The lines whose number changes, each kind on its own: the strip's rows, guides that
/// cross a chart's edge, the labels' leaders, the piles' count scales, the coverage
/// count's error bars, the mixture's bells, the wild value's marks and its curves.
const ROWS: u8 = OWN;
const GUIDES: u8 = OWN + 1;
const LEADERS: u8 = OWN + 2;
const SCALE: u8 = OWN + 3;
const ERRORS: u8 = OWN + 5;
const BELLS: u8 = OWN + 6;
const WILD_MARKS: u8 = OWN + 7;
const INFLUENCE: u8 = OWN + 8;
/// The kinds of dot: the strip's values, the samples of t against s (inside ±1.96 and
/// beyond), the coverage count's shares (the source shown, the others), the wild data,
/// the mixture's precisions, the gaps, and single marks.
const D_STRIP: u8 = 0;
const D_IN: u8 = 1;
const D_OUT: u8 = 2;
const D_COVER: u8 = 3;
const D_OTHERS: u8 = 4;
const D_WILD: u8 = 5;
const D_MIX: u8 = 6;
const D_GAPS: u8 = 7;
const D_MARK: u8 = 8;

fn hold_batches(f: &mut Frame) {
    plot::hold(
        f,
        &[AXES, CURVES, MARKS, plot::BUTTONS, ROWS, GUIDES, LEADERS, SCALE, SCALE + 1, ERRORS, BELLS, WILD_MARKS, INFLUENCE],
        &[MARKS, GUIDES],
        &[D_STRIP, D_IN, D_OUT, D_COVER, D_OTHERS, D_WILD, D_MIX, D_GAPS, D_MARK],
    );
}

/// A share as a percentage to `decimals` places, for a sentence: "18.9 %".
fn pct(share: f64, decimals: usize) -> String {
    format!("{} %", num(100.0 * share, decimals))
}

impl Scene for StudentScene {
    fn view(&self) -> View {
        View::Flat { center: Vec2::ZERO, half_height: 1.0 }
    }

    fn settings(&self, s: &mut ViewSettings) {
        s.grid = false;
        s.bloom = s.bloom.min(0.2);
    }

    fn animated(&self) -> bool {
        self.look.moving || self.working() || self.dragging
    }

    fn pointer_hint(&self) -> Option<&'static str> {
        Some("buttons over the picture: click    a wild value: drag its dot along the axis")
    }

    fn ui(&mut self, ui: &mut egui::Ui, _: &Gfx) {
        ui::note(
            ui,
            r"Take $n$ values from a bell with mean $\mu$ and spread $\sigma$. Their mean $\bar x$ is typically about $\sigma/\sqrt n$ from $\mu$, and $z = (\bar x - \mu)/(\sigma/\sqrt n)$ is a standard bell number. In practice $\sigma$ is unknown, and the sample's own spread $s$ stands in for it. The ratio is then no longer a bell number: now and then $s$ comes out far too small, and the ratio is thrown far out. It follows Student's $t$ with $\nu = n - 1$ degrees of freedom, a bell with heavier tails:",
        );
        ui::equation(ui, r"t = \frac{\bar x - \mu}{s/\sqrt n} = \frac{Z}{\sqrt{V/\nu}}");
        ui::note(
            ui,
            r"with $Z$ a standard bell number and $V = (n - 1)s^2/\sigma^2$ a chi-square number with $\nu$ degrees of freedom, independent of $Z$. They are independent because for samples from a bell, and only for them, the mean and the spread are.",
        );

        ui::section(ui, "Things to try");
        for (k, trial) in TRIALS.iter().enumerate() {
            if ui::experiment(ui, trial.button, trial.caption) {
                self.set_up(k);
            }
        }

        ui::section(ui, "The samples");
        let mut source = self.story.source.index();
        let names: Vec<&str> = Source::ALL.iter().map(|s| s.button()).collect();
        if ui::choice(ui, &names, &mut source) {
            self.restart_story(Source::ALL[source], self.story.n);
        }
        ui::note(
            ui,
            r"What the values come from: the standard bell; an exponential (mean 1, a long right tail); Student's $t$ with 3 degrees of freedom (heavy tails on both sides, spread $\sqrt 3$); a Pareto with $\alpha = 3$ from $x_m = 1$, $P(X > x) = x^{-3}$ (mean 1.5, a heavy right tail). The statistics use each one's true mean and spread.",
        );
        let mut n = self.story.n;
        if ui::slider_int_log(ui, "values in a sample $n$", &mut n, LEAST_N..=MOST_N) {
            self.restart_story(self.story.source, n);
        }
        ui::slider_log(ui, "samples a second", &mut self.rate, 1.0..=1000.0);
        ui.horizontal(|ui| {
            let word = if self.story.busy() { "pause" } else if self.story.rain.busy() { "go on" } else { "again" };
            if ui.button(word).clicked() {
                self.toggle_run();
            }
            if ui.button("new samples").clicked() {
                self.story.seed = self.story.seed.wrapping_add(1);
                self.story.restart();
            }
        });

        ui::section(ui, "The lens");
        let mut lens = self.lens.index();
        let names: Vec<&str> = Lens::ALL.iter().map(|l| l.word(false)).collect();
        if ui::choice(ui, &names, &mut lens) {
            self.lens = Lens::ALL[lens];
        }
        match self.lens {
            Lens::Tails => {
                let mut log = self.log as usize;
                if ui::choice(ui, &["linear axes", "both axes logarithmic"], &mut log) {
                    self.log = log == 1;
                }
                ui::note(ui, r"On logarithmic axes a power $|t|^{-k}$ is a straight line of slope $-k$.");
            }
            Lens::Coverage => {
                let mut recipe = self.recipe.index();
                if ui::choice(ui, &[r"$\bar x \pm 1.96\, s/\sqrt n$", r"$\bar x \pm t_{0.975}\, s/\sqrt n$"], &mut recipe) {
                    self.recipe = if recipe == 0 { Recipe::Bell } else { Recipe::Student };
                }
                ui::note(ui, "How the interval is made: with the bell's critical value, or with the one Student's $t$ gives for $n - 1$ degrees of freedom.");
            }
            Lens::Spread => ui::note(ui, r"One dot for each sample landed: its spread $s$ across, its $t$ up."),
            Lens::Mixture => ui::note(ui, r"Twelve bells whose precisions are spread evenly through the gamma, for the $\nu$ of the samples: change $n$ to change it."),
            Lens::Wild => {
                ui::note(ui, r"Twelve values, eleven from the standard bell and one to drag (on the picture, or here). Both fits are by maximum likelihood, the $t$'s with $\nu = 4$ and its centre and scale found together.");
                let mut x = self.wild.x as f32;
                if ui::slider(ui, "the wild value", &mut x, WILD_RANGE[0] as f32..=WILD_RANGE[1] as f32) {
                    self.wild.x = x as f64;
                }
            }
        }
        self.refresh();

        ui::section(ui, "Reading the picture");
        ui::key(
            ui,
            &[
                (DATA, r"cyan: values, and the statistics $z$ and $t$ of many samples, piled up"),
                (ESTIMATE, r"yellow: what is worked out from samples: a mean $\bar x$ and $\bar x \pm s$, a $z$ and a $t$ on their way to the piles; a measured coverage; the bells' average; a fitted $t$"),
                (TRUTH, r"green: the truth: $\mu$, $\mu \pm \sigma$; Student's $t$, the distribution $t$ has for samples from a bell; an exact coverage"),
                (BELL, "orange: the bell, the distribution $z$ has; the mixture's bells; a fitted bell"),
                (ALARM, r"pink: beyond $\pm 1.96$, where the bell puts 5 %"),
                (pal::PURPLE, r"purple: the gamma the precisions $1/\sigma^2$ of the mixture's bells are drawn from"),
                (pal::DIM, "grey: in the coverage chart, the sources not chosen"),
            ],
        );
        ui::section(ui, "Words");
        ui::term(ui, "Standard error:", r"how far a sample's mean typically lies from $\mu$: $\sigma/\sqrt n$, estimated by $s/\sqrt n$.");
        ui::term(
            ui,
            r"Degrees of freedom $\nu$:",
            r"$n - 1$ here. The $n$ deviations $x_i - \bar x$ add up to 0, so only $n - 1$ of them are free, and, for samples from a bell, $(n - 1)s^2/\sigma^2$ is a chi-square number with $n - 1$ degrees of freedom.",
        );
        ui::term(ui, "Student's $t$:", r"the distribution of $Z/\sqrt{V/\nu}$; with $\nu = 1$ it is the Cauchy, and as $\nu$ grows it tends to the bell.");
        ui::term(ui, "Critical value:", r"$t_{0.975}$: 95 % of the $t$ lies between $-t_{0.975}$ and $t_{0.975}$ (for the bell, 1.96).");
        ui::term(ui, "Heavy tail:", r"one that falls like a power of $|t|$, not like the bell's $e^{-t^2/2}$: far values are rare, but not that rare.");
        ui::term(ui, "Chi-square:", r"the distribution of the sum of $\nu$ independent standard bell numbers, each squared.");
        ui::term(ui, "Cauchy:", r"Student's $t$ with $\nu = 1$: tails so heavy that it has no mean.");
        ui::term(ui, "Precision:", r"$\lambda = 1/\sigma^2$, one over a bell's variance.");
        ui::term(ui, "Mixture:", "a draw made in two steps: first which distribution to draw from (here, a bell's width), then a value from it. Its density is the average of theirs.");
        ui::term(ui, "Coverage:", r"the share of samples whose interval contains $\mu$.");

        ui::section(ui, "Numbers");
        let df = self.df();
        ui::readout(ui, r"degrees of freedom $\nu = n - 1$", num_count(self.story.n - 1));
        ui::readout(ui, r"$t_{0.975}$ (the bell's: 1.96)", num(t_crit(df), 3));
        ui::readout(ui, r"$P(|t| > 1.96)$ (the bell's: 0.05)", num(t_beyond(df, z_crit()), 4));
        ui::readout(ui, "mean of the $t$", if df > 1.0 { "0".to_string() } else { r"none ($\nu \le 1$)".to_string() });
        ui::readout(ui, r"variance $\nu/(\nu - 2)$", if df > 2.0 {
                num(df / (df - 2.0), 3)
            } else if df > 1.0 {
                r"infinite ($1 < \nu \le 2$)".to_string()
            } else {
                // (with no mean there is no variance to be infinite)
                r"none ($\nu \le 1$)".to_string()
            });
        if let Some(&(gap, _)) = self.gaps.get(self.story.n.saturating_sub(2)) {
            ui::readout(ui, "largest gap of the cumulative curves", num(gap, 4));
        }
        ui::readout(ui, "samples so far", num_count(self.story.counted));
        for (k, name) in [r"share with $|z| > 1.96$", r"share with $|t| > 1.96$"].into_iter().enumerate() {
            if let Some(share) = self.story.tail_share(k) {
                ui::readout(ui, name, pct(share, 1));
            }
        }
        ui::see_also(
            ui,
            &[
                ("normal", "the bell itself, and why its mean and spread are independent"),
                ("chisqf", "the chi-square under the root, and why $n - 1$"),
                ("heavytails", r"the Cauchy, $\nu = 1$: no mean at all"),
                ("intervals", "intervals sample after sample"),
                ("twogroups", "the $t$ test for two groups"),
            ],
        );
    }

    fn frame(&mut self, f: &mut Frame) {
        hold_batches(f);
        let lay = Layout::of(f.view_size(), f.top_inset);
        // (a canvas squeezed to a sliver is one the controls have opened over, on a phone)
        let tiny = lay.view.x < 160.0 || lay.view.y < 140.0;
        self.dragging = false;
        if !tiny && !lay.compact {
            self.buttons(f, &lay);
        }
        self.refresh();
        self.advance(f.dt, f.real_dt);
        let snap = self.canvas != Some(lay.view);
        if snap && !tiny {
            self.canvas = Some(lay.view);
        }
        self.follow(f.real_dt, snap);
        if tiny {
            return;
        }
        if !lay.compact {
            self.draw_story(f, &lay);
        }
        match self.lens {
            Lens::Tails => self.draw_tails(f, &lay),
            Lens::Spread => self.draw_spread(f, &lay),
            Lens::Mixture => self.draw_mixture(f, &lay),
            Lens::Coverage => self.draw_coverage(f, &lay),
            Lens::Wild => self.draw_wild(f, &lay),
        }
    }
}

impl StudentScene {
    /// Pause the run, go on with it, or (once it has ended) start it again.
    fn toggle_run(&mut self) {
        if self.story.busy() {
            self.story.running = false;
        } else if self.story.rain.busy() {
            self.story.running = true;
        } else {
            self.story.restart();
        }
    }

    /// The buttons over the picture: the run's, and the lenses'.
    fn buttons(&mut self, f: &mut Frame, lay: &Layout) {
        let size = lay.small;
        let word = if self.story.busy() {
            "❚❚ pause"
        } else if self.story.rain.busy() {
            "▶ go on"
        } else {
            "▶ again"
        };
        if plot::button(f, lay.run[0], word, size, false) {
            self.toggle_run();
        }
        if plot::button(f, lay.run[1], "new samples", size, false) {
            self.story.seed = self.story.seed.wrapping_add(1);
            self.story.restart();
        }
        for (k, lens) in Lens::ALL.into_iter().enumerate() {
            if plot::button(f, lay.tabs[k], lens.word(lay.narrow), size, self.lens == lens) {
                self.lens = lens;
            }
        }
    }

    /// How tall the piles' charts are, how far the chart of t against s reaches, and
    /// where the coverage chart starts (a round number under the least share counted).
    fn tops_goal(&self) -> [f32; 4] {
        let pile = |k: usize| self.story.tops[k] as f32;
        let reach = (1.35 * t_crit(self.df())).clamp(5.0, 16.0) as f32;
        let least = if self.coverage.reps >= 500 {
            Source::ALL.iter().flat_map(|&s| (2..=COVER_MOST_N).filter_map(move |n| self.coverage.share(s, self.recipe, n))).map(|(p, _)| p).fold(1.0, f64::min)
        } else if self.recipe == Recipe::Bell {
            0.55
        } else {
            0.8
        };
        let floor = (((least - 0.03) / 0.05).floor() * 0.05).clamp(0.0, 0.9) as f32;
        [pile(0), pile(1), reach, floor]
    }

    /// The coverage count's shares, for the recipe shown: [source][n − 2].
    fn cover_goal(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(Source::ALL.len() * COVER_NS);
        for source in Source::ALL {
            for n in 2..=COVER_MOST_N {
                let counted = self.coverage.share(source, self.recipe, n).filter(|_| self.coverage.reps >= COVER_SHOWN);
                out.push(counted.map_or(0.95, |(p, _)| p) as f32);
            }
        }
        out
    }

    /// Bring what is drawn towards what it shows (at once in a new window).
    fn follow(&mut self, dt: f32, snap: bool) {
        let inv = [(1.0 / self.df()) as f32];
        let tops = self.tops_goal();
        let range = self.story.source.range().map(|v| v as f32);
        let cover = self.cover_goal();
        let look = &mut self.look;
        if snap {
            look.inv_df.snap(&inv);
            look.tops.snap(&tops);
            look.strip.snap(&range);
            look.cover.snap(&cover);
            look.moving = false;
            return;
        }
        let mut moving = look.inv_df.follow(&inv, dt, false);
        moving |= look.tops.follow(&tops, dt, false);
        moving |= look.strip.follow(&range, dt, false);
        moving |= look.cover.follow(&cover, dt, false);
        look.moving = moving;
    }

    /// The degrees of freedom of the curves as drawn (gliding with 1/ν).
    fn df_shown(&self) -> f64 {
        let inv = self.look.inv_df.get(0) as f64;
        if inv > 1e-6 {
            1.0 / inv
        } else {
            1e7
        }
    }

    /// Labels placed in a chart, keeping clear of each other; true while one glides.
    fn place(&mut self, f: &mut Frame, which: usize, within: Rect, size: f32, labels: Vec<Label>) {
        let moving = self.look.labels[which].place(f, within, size, LEADERS, labels);
        self.look.moving |= moving;
    }
}

// ----- the story: the strip of samples and the two piles ------------------------------------

impl StudentScene {
    fn draw_story(&mut self, f: &mut Frame, lay: &Layout) {
        let st = &self.story;
        let source = st.source;
        let (mu, sigma) = (source.mean(), source.sd());
        // the heading
        let head = format!(r"Samples of $n = {}$ from {}", st.n, source.button());
        f.text_px(lay.head, head, lay.big, pal::TEXT, Align2::LEFT_TOP);
        let stride = st.stride();
        let mut sub = if lay.narrow {
            String::from(r"each row a sample: its values, $\bar x$ and $\bar x \pm s$; newest at the top")
        } else {
            format!(r"$\mu = {}$, $\sigma = {}$. A row is a sample: its values, $\bar x$ and $\bar x \pm s$; newest on top", num_short(mu, 3), num_short(sigma, 3))
        };
        if stride > 1 {
            sub.push_str(&format!(", one in {} shown", num_count(stride)));
        }
        let sub_y = lay.head.y + lay.big + 8.0;
        wrapped_px(f, Vec2::new(lay.head.x, sub_y), lay.head_width, &sub, lay.small, pal::DIM);

        // the strip
        let range = [self.look.strip.get(0) as f64, self.look.strip.get(1) as f64];
        let rows = lay.rows;
        let p = Plot::new(lay.strip, range, [-0.3, rows as f64 + 0.5]);
        if p.tiny() {
            return;
        }
        let (min, max) = p.rect;
        p.backing(f, 8.0, 26.0, 6.0, 74.0);
        // μ through every row, μ ± σ along the bottom
        p.vline(f, MARKS, mu, 1.4, TRUTH.a(0.8), false);
        let (a, b) = (p.px_x(mu - sigma).max(min.x), p.px_x(mu + sigma).min(max.x));
        let y = max.y - 2.0;
        plot::line_of(f, MARKS, Vec2::new(a, y), Vec2::new(b, y), 2.0, TRUTH.a(0.7));
        f.text_px(Vec2::new(p.px_x(mu), min.y - 2.0), r"$\mu$", lay.small, TRUTH, Align2::CENTER_BOTTOM);
        f.text_px(Vec2::new(b + 4.0, y - 1.0), r"$\mu \pm \sigma$", lay.small, TRUTH.a(0.9), Align2::LEFT_CENTER);
        // the rows, each in its place in the batches (by the sample's number), drawn
        // off the picture while it is not shown
        let slots = rows + 2;
        let shown = st.rows(rows);
        let n = st.n;
        let z = z_crit();
        let row_h = p.height() / (rows as f32 + 0.8);
        let dot = if n > 40 { 3.5 } else if n > 12 { 4.5 } else { 6.0 };
        for slot in 0..slots {
            let row = shown.iter().find(|(i, _)| (i / stride) % slots == slot).copied();
            let Some((i, place)) = row else {
                let away = f.hud(AWAY);
                let batch = plot::dot_batch(f, D_STRIP);
                for _ in 0..n {
                    batch.push(away, 1.0, Color::CLEAR);
                }
                for _ in 0..4 {
                    plot::line_of(f, ROWS, AWAY, AWAY + Vec2::X, 1.0, Color::CLEAR);
                }
                continue;
            };
            let s = st.stats[i];
            let alpha = ((place / 0.4).min((rows as f64 + 0.5 - place) / 0.6)).clamp(0.0, 1.0) as f32;
            let y = p.px_y(rows as f64 + 0.25 - place);
            let at_x = |v: f64| p.px_x(v).max(min.x).min(max.x);
            let values = sample_values(source, n, st.seed, i);
            let placed: Vec<(Vec3, Color)> = values
                .iter()
                .map(|&v| {
                    let inside = v >= range[0] && v <= range[1];
                    (f.hud(Vec2::new(at_x(v), y)), DATA.a(alpha * if inside { 0.9 } else { 0.3 }))
                })
                .collect();
            let batch = plot::dot_batch(f, D_STRIP);
            for (at, c) in placed {
                batch.push(at, dot, c);
            }
            let tick = 0.36 * row_h;
            let (m, lo, hi) = (at_x(s.mean), at_x(s.mean - s.s), at_x(s.mean + s.s));
            let mark = ESTIMATE.a(alpha);
            plot::line_of(f, ROWS, Vec2::new(m, y - tick), Vec2::new(m, y + tick), 2.0, mark);
            let under = y + 0.3 * row_h;
            plot::line_of(f, ROWS, Vec2::new(lo, under), Vec2::new(hi, under), 1.4, mark.a(alpha * 0.8));
            plot::line_of(f, ROWS, Vec2::new(lo, under - 3.0), Vec2::new(lo, under + 1.0), 1.4, mark.a(alpha * 0.8));
            plot::line_of(f, ROWS, Vec2::new(hi, under - 3.0), Vec2::new(hi, under + 1.0), 1.4, mark.a(alpha * 0.8));
            let far = s.t.abs() > z;
            let text = if s.t.is_finite() { format!("$t = {}$", num(s.t, 2)) } else { r"$t = \pm\infty$".to_string() };
            f.text_px(Vec2::new(max.x + 8.0, y), text, lay.small, (if far { ALARM } else { pal::DIM }).a(alpha), Align2::LEFT_CENTER);
        }
        self.strip_axis(f, &p, lay);

        // the piles
        for k in 0..2 {
            self.draw_pile(f, lay, k);
        }
    }

    /// The strip's axis: round values along the bottom.
    fn strip_axis(&self, f: &mut Frame, p: &Plot, lay: &Layout) {
        let goal = self.story.source.range();
        let (min, max) = p.rect;
        plot::line_of(f, AXES, Vec2::new(min.x, max.y), max, 1.0, pal::DIM.a(0.8));
        let ticks = plot::Ticks::of(goal[0], goal[1], p.width());
        for v in ticks.values() {
            let x = p.px_x(v);
            let seen = if x >= min.x - 0.5 && x <= max.x + 0.5 { 1.0 } else { 0.0 };
            let x = x.max(min.x).min(max.x);
            plot::line_of(f, AXES, Vec2::new(x, max.y), Vec2::new(x, max.y + 4.0), 1.0, pal::DIM.a(0.8 * seen));
            f.text_px(Vec2::new(x, max.y + 6.0), ticks.label(v), lay.small, pal::DIM.a(seen), Align2::CENTER_TOP);
        }
    }

    /// Pile k: the statistics z (0) or t (1) of the samples landed so far, over the
    /// curve each should follow.
    fn draw_pile(&mut self, f: &mut Frame, lay: &Layout, k: usize) {
        let r = reach();
        let top = self.look.tops.get(k).max(0.1) as f64;
        let p = Plot::new(lay.piles[k], [-r, r], [0.0, top]);
        if p.tiny() {
            return;
        }
        let (min, max) = p.rect;
        let st = &self.story;
        let z = z_crit();
        let df = self.df_shown();
        p.backing(f, 34.0, if lay.narrow { 30.0 } else { 26.0 }, 40.0, 32.0);
        let title = match (k, lay.narrow) {
            (0, false) => r"with the true $\sigma$: $z = (\bar x - \mu)/(\sigma/\sqrt n)$",
            (_, false) => r"with the sample's own $s$: $t = (\bar x - \mu)/(s/\sqrt n)$",
            (0, true) => r"$z$, with the true $\sigma$",
            _ => r"$t$, with the sample's $s$",
        };
        f.text_px(Vec2::new(min.x - 30.0, min.y - 24.0), title, lay.text, pal::TEXT, Align2::LEFT_CENTER);
        // the bars: what has landed, the one landing now counted in part
        let w = bin_width();
        let landing = st.rain.landing();
        let frac = (landing - st.counted as f64).clamp(0.0, 1.0);
        let next = st.stats.get(st.counted).map(|s| if k == 0 { s.z } else { s.t });
        let next_bin = if frac > 0.0 { next.and_then(bin_of) } else { None };
        let total = st.counted as f64 + if next.is_some() { frac } else { 0.0 };
        let per = if total > 0.0 { 1.0 / (total * w) } else { 0.0 };
        let heights: Vec<f64> = (0..BINS).map(|b| (st.counts[k][b] as f64 + if next_bin == Some(b) { frac } else { 0.0 }) * per).collect();
        for (b, &h) in heights.iter().enumerate() {
            let x0 = -r + b as f64 * w;
            let far = (x0 + 0.5 * w).abs() > z;
            p.bar(f, x0, x0 + w, 0.0, h, if p.width() / BINS as f32 >= 5.0 { 0.5 } else { 0.0 }, if far { ALARM.a(0.55) } else { DATA.a(0.42) });
        }
        // the curves: the bell, and on the right the t
        p.density(f, CURVES, st::normal_pdf, None, if k == 0 { 2.2 } else { 1.4 }, BELL.a(if k == 0 { 1.0 } else { 0.7 }), BELL);
        if k == 1 {
            p.density(f, CURVES, |x| t_density(df, x), None, 2.2, TRUTH, TRUTH);
        }
        for c in [-z, z] {
            p.vline(f, MARKS, c, 1.2, ALARM.a(0.8), true);
        }
        // the falling statistics
        let values = if k == 0 { &st.zs } else { &st.ts };
        let land = |x: f64| bin_of(x).and_then(|b| heights.get(b).copied()).unwrap_or(0.0);
        st.rain.draw(f, &p, values, land, 5.0, ESTIMATE);
        // a scale of counts beside it, while the run stands still (as it fills, the scale
        // slides down under bars that keep their heights, and its ticks come and go)
        if st.counted >= 30 && !st.busy() {
            p.count_scale(f, SCALE + k as u8, per, lay.small);
        } else {
            plot::line_of(f, SCALE + k as u8, AWAY, AWAY + Vec2::X, 1.0, Color::CLEAR);
        }
        // the axes
        p.x_axis(f, "", lay.small);
        p.y_axis(f, "", lay.small);
        // what share is beyond ±1.96, in these samples and by the curve
        let mut lines: Vec<(String, Color)> = Vec::new();
        match st.tail_share(k) {
            Some(share) => lines.push((format!(r"beyond $\pm 1.96$: {} of {}", pct(share, 1), num_count(st.counted)), ALARM)),
            None => lines.push((r"beyond $\pm 1.96$: none yet".to_string(), ALARM)),
        }
        let curve = if k == 0 { 0.05 } else { t_beyond(self.df(), z) };
        let whose = if k == 0 { "the bell" } else { "the $t$ curve" };
        lines.push((format!("{whose}: {}", pct(curve, 1)), pal::DIM));
        let out = if k == 0 { st.beyond[0] + st.beyond[1] } else { st.beyond[2] + st.beyond[3] };
        if out > 0 && st.counted > 0 {
            lines.push((format!(r"off the chart: {}", pct(out as f64 / st.counted as f64, 1)), pal::DIM));
        }
        let small = p.width() < 300.0;
        if small {
            // (no room in a phone's piles: the first line, under the axis)
            f.text_px(Vec2::new(min.x - 28.0, max.y + 18.0), &lines[0].0, lay.small, lines[0].1, Align2::LEFT_TOP);
        } else {
            let mut y = min.y + 4.0;
            for (text, color) in lines {
                f.text_px(Vec2::new(min.x + 8.0, y), text, lay.small, color, Align2::LEFT_TOP);
                y += lay.small + 4.0;
            }
        }
        // the curves' names
        if !small {
            let peak = p.at(0.0, st::normal_pdf(0.0));
            let mut labels = vec![Label::new(peak + Vec2::new(10.0, -2.0), Align2::LEFT_BOTTOM, "the bell", BELL).or(peak + Vec2::new(-10.0, -2.0), Align2::RIGHT_BOTTOM)];
            if k == 1 {
                let x = 2.6;
                let at = p.at(x, t_density(df, x));
                labels.push(Label::new(at + Vec2::new(6.0, -6.0), Align2::LEFT_BOTTOM, format!(r"Student's $t$, $\nu = {}$", self.story.n - 1), TRUTH).leader(at));
            }
            self.place(f, L_PILE + k, p.rect, lay.small, labels);
        }
    }
}

// ----- the lenses ------------------------------------------------------------------------------

/// Dots at (x, y) in a chart's units, each seen as much as its third number says (0 to
/// 1), in dot batch `k`: one for each point in every frame, so that the batch keeps its
/// count while dots fade in and out (`Plot::dots` gives all the same colour).
fn faded_dots(f: &mut Frame, p: &Plot, k: u8, pts: &[(f64, f64, f32)], size: f32, color: Color) {
    let (lo, hi) = p.rect;
    let placed: Vec<(Vec3, Color)> = pts
        .iter()
        .map(|&(x, y, seen)| {
            let at = p.at(x, y);
            let inside = at.is_finite() && plot::within(at, p.rect, 0.5);
            let at = if at.is_finite() { at.max(lo).min(hi) } else { lo };
            (f.hud(at), color.a(color.0[3] as f32 / 255.0 * if inside { seen.clamp(0.0, 1.0) } else { 0.0 }))
        })
        .collect();
    let batch = plot::dot_batch(f, k);
    for (at, c) in placed {
        batch.push(at, size, c);
    }
}

/// Buttons side by side, ending at `right`, from the top of `y`; true for the one clicked.
fn toggles(f: &mut Frame, words: &[&str], right: f32, y: f32, size: f32, on: usize) -> Option<usize> {
    let widths: Vec<f32> = words.iter().map(|w| f.text_size(w, size).x + 18.0).collect();
    let mut x = right - widths.iter().sum::<f32>() - 6.0 * (words.len().saturating_sub(1)) as f32;
    let mut hit = None;
    for (k, (w, word)) in widths.iter().zip(words).enumerate() {
        if plot::button(f, (Vec2::new(x, y), Vec2::new(x + w, y + size + 12.0)), word, size, k == on) {
            hit = Some(k);
        }
        x += w + 6.0;
    }
    hit
}

impl StudentScene {
    /// The tails: the t's density over the bell's, on linear or logarithmic axes, and
    /// (where there is room) the largest gap between their cumulative curves against ν.
    fn draw_tails(&mut self, f: &mut Frame, lay: &Layout) {
        let (min, max) = lay.lens;
        let size = lay.small;
        if let Some(k) = toggles(f, &["linear", "log–log"], max.x, min.y, size, self.log as usize) {
            self.log = k == 1;
        }
        let df = self.df_shown();
        let nu = self.story.n - 1;
        let title = if lay.narrow { format!(r"$t$, $\nu = {nu}$, and the bell") } else { format!(r"Student's $t$ with $\nu = {nu}$ against the bell") };
        f.text_px(Vec2::new(min.x, min.y + 4.0), title, lay.big, pal::TEXT, Align2::LEFT_TOP);
        let height = max.y - min.y;
        let gap_room = height > 470.0;
        let z = z_crit();
        let t_star = t_crit(self.df());
        // what the tails hold, the moments, and (with no room for its chart) the gap
        let d = self.df();
        let mut lines = vec![
            (format!(r"beyond $\pm 1.96$: the $t$ {}, the bell 5 %", pct(t_beyond(d, z), 1)), ALARM),
            (format!(r"95 % of the $t$ lies within $\pm {}$", num(t_star, 2)), TRUTH),
            (
                if d <= 1.0 {
                    r"no mean, no variance: $\nu \le 1$".to_string()
                } else if d <= 2.0 {
                    r"mean 0, no variance: $\nu \le 2$".to_string()
                } else {
                    format!(r"mean 0, variance $\nu/(\nu - 2) = {}$", num_sig(d / (d - 2.0), 3))
                },
                pal::TEXT,
            ),
        ];
        if let (false, Some(&(gap, _))) = (gap_room, self.gaps.get(nu.max(1) - 1)) {
            lines.push((format!("largest gap of the cumulative curves: {}", num_sig(gap, 2)), pal::DIM));
        }
        let below = min.y + 4.0 + lay.big + 6.0;
        let mut y = below;
        for (text, color) in &lines {
            f.text_px(Vec2::new(min.x, y), text, size, *color, Align2::LEFT_TOP);
            y += size + 4.0;
        }
        let split = if gap_room { min.y + 0.6 * height } else { max.y - 34.0 };
        let rect = (Vec2::new(min.x + 40.0, y + 24.0), Vec2::new(max.x - 12.0, split));
        if self.log {
            self.draw_log_tails(f, lay, rect, df, nu);
        } else {
            let r = 6.0;
            let p = Plot::new(rect, [-r, r], [0.0, 0.45]);
            if p.tiny() {
                return;
            }
            p.backing(f, 40.0, 34.0, 10.0, 12.0);
            let t = |x: f64| t_density(df, x);
            p.area(f, -r, -z, 0.0, 80, ALARM.a(0.4), t);
            p.area(f, z, r, 0.0, 80, ALARM.a(0.4), t);
            p.density(f, CURVES, st::normal_pdf, None, 2.0, BELL, BELL);
            p.density(f, CURVES, t, None, 2.4, TRUTH, TRUTH);
            for c in [-z, z] {
                p.vline(f, MARKS, c, 1.2, ALARM.a(0.8), true);
            }
            for c in [-t_star, t_star] {
                p.vline(f, GUIDES, c.max(-r - 1.0).min(r + 1.0), 1.4, TRUTH.a(if c.abs() <= r { 0.9 } else { 0.0 }), true);
            }
            p.x_axis(f, "$t$", size);
            p.y_axis(f, "density", size);
            let peak = p.at(0.0, st::normal_pdf(0.0));
            let at = p.at(2.4, t(2.4));
            let labels = vec![
                Label::new(peak + Vec2::new(10.0, -2.0), Align2::LEFT_BOTTOM, "the bell", BELL).or(peak + Vec2::new(-10.0, -2.0), Align2::RIGHT_BOTTOM),
                Label::new(at + Vec2::new(8.0, -8.0), Align2::LEFT_BOTTOM, format!(r"Student's $t$, $\nu = {nu}$"), TRUTH).leader(at),
            ];
            self.place(f, L_TAILS, p.rect, size, labels);
        }
        if gap_room {
            let gap_rect = (Vec2::new(min.x + 40.0, split + 84.0), Vec2::new(max.x - 12.0, max.y - 36.0));
            self.draw_gaps(f, lay, gap_rect);
        }
    }

    /// The tails on logarithmic axes: the density against |t|, where a power is a
    /// straight line.
    fn draw_log_tails(&mut self, f: &mut Frame, lay: &Layout, rect: Rect, df: f64, nu: usize) {
        let size = lay.small;
        let xr = [0.5f64.log10(), 3.0];
        let yr = [-14.0, 0.0];
        let p = Plot::new(rect, xr, yr);
        if p.tiny() {
            return;
        }
        p.backing(f, 40.0, 34.0, 10.0, 12.0);
        let n = 360;
        let xs = |i: usize| xr[0] + (xr[1] - xr[0]) * i as f64 / (n - 1) as f64;
        let curve = |g: &dyn Fn(f64) -> f64| -> Vec<(f64, f64)> {
            (0..n)
                .map(|i| {
                    let lx = xs(i);
                    (lx, g(10f64.powf(lx)).log10().max(-400.0))
                })
                .collect()
        };
        p.path_even(f, CURVES, curve(&st::normal_pdf), 300, 2.0, BELL);
        p.path_even(f, CURVES, curve(&|x| t_density(df, x)), 300, 2.4, TRUTH);
        // the straight line the t's tail tends to: C |t|^{−(ν+1)}
        let c = ln_tail_constant(df) / std::f64::consts::LN_10;
        let line = [(xr[0], c - (df + 1.0) * xr[0]), (xr[1], c - (df + 1.0) * xr[1])];
        p.path_even(f, GUIDES, line, 120, 1.2, TRUTH.a(0.6));
        let z = z_crit();
        p.vline(f, MARKS, z.log10(), 1.2, ALARM.a(0.8), true);
        let axes = &mut self.look.axes;
        axes[0].log_x(f, &p, xr, "$|t|$", size);
        axes[1].log_y(f, &p, yr, "density", size);
        // the line's slope, where it is in the chart
        let mut labels = Vec::new();
        let lx = 2.0f64.min(xr[1] - 0.4);
        let ly = c - (df + 1.0) * lx;
        if ly > yr[0] + 1.0 && ly < yr[1] - 0.5 {
            let at = p.at(lx, ly);
            labels.push(Label::new(at + Vec2::new(8.0, 4.0), Align2::LEFT_TOP, format!(r"slope $-(\nu + 1) = -{}$", nu + 1), TRUTH).leader(at));
        }
        let at = p.at(z.log10(), yr[0] + 1.0);
        labels.push(Label::new(at + Vec2::new(5.0, 0.0), Align2::LEFT_CENTER, r"$|t| = 1.96$", ALARM));
        let bx = 0.75;
        let at = p.at(bx, st::normal_pdf(10f64.powf(bx)).log10());
        labels.push(Label::new(at + Vec2::new(8.0, 0.0), Align2::LEFT_CENTER, "the bell", BELL).leader(at));
        let tx = 0.2;
        let at = p.at(tx, t_density(df, 10f64.powf(tx)).log10());
        labels.push(Label::new(at + Vec2::new(8.0, -6.0), Align2::LEFT_BOTTOM, format!(r"Student's $t$, $\nu = {nu}$"), TRUTH).leader(at));
        self.place(f, L_TAILS, p.rect, size, labels);
        let beyond = |x: f64| format!(r"$P(|t| > {}) = {}$ against the bell's ${}$", num_count(x as i64), num_sig(t_beyond(self.df(), x), 2), num_sig(2.0 * Law::survival(&Dist::STANDARD_NORMAL, x), 2));
        f.text_px(Vec2::new(p.rect.1.x, p.rect.0.y + 4.0), beyond(10.0), size, pal::DIM, Align2::RIGHT_TOP);
    }

    /// The largest gap between the cumulative curves of the t and the bell, for ν from 1
    /// to 100, on logarithmic axes; the line c/ν it tends to; the ν shown.
    fn draw_gaps(&mut self, f: &mut Frame, lay: &Layout, rect: Rect) {
        let size = lay.small;
        let xr = [-0.08, 2.08];
        let yr = [-3.3, -0.6];
        let p = Plot::new(rect, xr, yr);
        if p.tiny() {
            return;
        }
        p.backing(f, 40.0, 34.0, 44.0, 12.0);
        let title = if lay.narrow { "largest gap of the cumulative curves" } else { r"the largest gap between the cumulative curves of the $t$ and the bell" };
        f.text_px(Vec2::new(p.rect.0.x - 36.0, p.rect.0.y - 26.0), title, lay.text, pal::TEXT, Align2::LEFT_BOTTOM);
        let c = self.gap_c;
        let line = [(xr[0], (c / 10f64.powf(xr[0])).log10()), (xr[1], (c / 10f64.powf(xr[1])).log10())];
        p.path_even(f, GUIDES, line, 80, 1.2, pal::DIM.a(0.7));
        let pts: Vec<(f64, f64)> = self.gaps.iter().enumerate().map(|(i, &(g, _))| (((i + 1) as f64).log10(), g.log10())).collect();
        p.dots(f, D_GAPS, &pts, 4.0, TRUTH.a(0.75));
        let nu = self.story.n - 1;
        let here = pts.get(nu - 1).copied();
        let mark: Vec<(f64, f64)> = here.into_iter().collect();
        p.dots(f, D_MARK, &mark, 9.0, ESTIMATE);
        let axes = &mut self.look.axes;
        axes[2].log_x(f, &p, xr, r"$\nu$", size);
        axes[3].log_y(f, &p, yr, "gap", size);
        let mut labels = Vec::new();
        if let (Some((x, y)), Some(&(g, at))) = (here, self.gaps.get(nu - 1)) {
            let pt = p.at(x, y);
            labels.push(Label::new(pt + Vec2::new(8.0, -6.0), Align2::LEFT_BOTTOM, format!(r"$\nu = {nu}$: {} at $|t| = {}$", num_sig(g, 2), num(at, 2)), ESTIMATE).or(pt + Vec2::new(-8.0, 6.0), Align2::RIGHT_TOP).leader(pt));
        }
        let lx = 1.55;
        let at = p.at(lx, (c / 10f64.powf(lx)).log10());
        labels.push(Label::new(at + Vec2::new(-6.0, 6.0), Align2::RIGHT_TOP, format!(r"${}/\nu$", num(c, 3)), pal::DIM).leader(at));
        self.place(f, L_GAP, p.rect, size, labels);
    }

    /// Every sample's t against its s: those thrown far out had a small s.
    fn draw_spread(&mut self, f: &mut Frame, lay: &Layout) {
        let (min, max) = lay.lens;
        let size = lay.small;
        let st = &self.story;
        let sigma = st.source.sd();
        let title = if lay.narrow { r"each sample's $t$ against its $s$" } else { r"each sample's $t$ against its spread $s$: a small $s$ throws $t$ far out" };
        f.text_px(Vec2::new(min.x, min.y + 4.0), title, lay.big, pal::TEXT, Align2::LEFT_TOP);
        let reach = self.look.tops.get(2).max(1.0) as f64;
        let below = min.y + 4.0 + lay.big + 6.0;
        let rect = (Vec2::new(min.x + 40.0, below + 2.0 * (size + 4.0) + 24.0), Vec2::new(max.x - 12.0, max.y - 34.0));
        let p = Plot::new(rect, [0.0, 3.0 * sigma], [-reach, reach]);
        if p.tiny() {
            return;
        }
        p.backing(f, 40.0, 36.0, 10.0, 12.0);
        let z = z_crit();
        let t_star = t_crit(self.df());
        // the samples
        let landed = st.counted.min(st.stats.len());
        let mut inside: Vec<(f64, f64)> = Vec::new();
        let mut out: Vec<(f64, f64)> = Vec::new();
        for s in &st.stats[..landed] {
            let t = if s.t.is_finite() { s.t } else { s.t.signum() * 1e6 };
            if s.t.abs() > z {
                out.push((s.s, t));
            } else {
                inside.push((s.s, t));
            }
        }
        let dot = if landed > 1500 { 3.0 } else { 4.0 };
        p.dots(f, D_IN, &inside, dot, DATA.a(0.55));
        p.dots(f, D_OUT, &out, dot, ALARM.a(0.8));
        // the guides: ±1.96 and ±t*, s = σ, and where |z| = 1.96 (t = ±1.96 σ/s)
        for c in [-z, z] {
            p.hline(f, MARKS, c, 1.2, ALARM.a(0.8), true);
        }
        for c in [-t_star, t_star] {
            p.hline(f, MARKS, c.max(-reach).min(reach), 1.2, TRUTH.a(if c.abs() < reach { 0.8 } else { 0.0 }), true);
        }
        p.vline(f, MARKS, sigma, 1.4, TRUTH.a(0.8), false);
        for sign in [-1.0, 1.0] {
            let pts = (1..=200).map(|i| {
                let s = 3.0 * sigma * i as f64 / 200.0;
                (s, sign * z * sigma / s)
            });
            p.path_even(f, GUIDES, pts, 200, 1.3, BELL.a(0.85));
        }
        p.x_axis(f, "$s$", size);
        p.y_axis(f, "$t$", size);
        // the counts
        let mut lines: Vec<(String, Color)> = Vec::new();
        if landed > 0 {
            let small = st.stats[..landed].iter().filter(|s| s.s < sigma).count();
            lines.push((format!(r"$s < \sigma$ in {} of {} samples", pct(small as f64 / landed as f64, 0), num_count(landed)), TRUTH));
            if !out.is_empty() {
                let small_out = st.stats[..landed].iter().filter(|s| s.t.abs() > z && s.s < sigma).count();
                lines.push((format!(r"beyond $\pm 1.96$: {}; of those, {} had $s < \sigma$", pct(out.len() as f64 / landed as f64, 1), pct(small_out as f64 / out.len() as f64, 0)), ALARM));
            }
        }
        let mut y = below;
        for (text, color) in lines {
            f.text_px(Vec2::new(min.x, y), text, size, color, Align2::LEFT_TOP);
            y += size + 4.0;
        }
        // names
        let curve_at = p.at(0.55 * sigma, z / 0.55);
        let labels = vec![
            Label::new(p.at(3.0 * sigma, z) + Vec2::new(-4.0, -4.0), Align2::RIGHT_BOTTOM, r"$t = \pm 1.96$", ALARM),
            Label::new(p.at(3.0 * sigma, t_star.min(reach)) + Vec2::new(-4.0, -4.0), Align2::RIGHT_BOTTOM, format!(r"$t = \pm {}$, 95 % of the $t$", num(t_star, 2)), TRUTH).key("t*"),
            Label::new(p.at(sigma, reach) + Vec2::new(6.0, 4.0), Align2::LEFT_TOP, r"$s = \sigma$", TRUTH),
            Label::new(curve_at + Vec2::new(8.0, 0.0), Align2::LEFT_CENTER, r"$|z| = 1.96$: $t = 1.96\,\sigma/s$", BELL).leader(curve_at),
        ];
        self.place(f, L_SPREAD, p.rect, size, labels);
    }
}

impl StudentScene {
    /// A bell whose width is drawn at random: the precisions, the bells, their average
    /// and the t.
    fn draw_mixture(&mut self, f: &mut Frame, lay: &Layout) {
        let (min, max) = lay.lens;
        let size = lay.small;
        let df = self.df();
        let nu = self.story.n - 1;
        let title = if lay.narrow { "bells of random widths, averaged" } else { "a bell whose width is drawn at random, then a value from it" };
        f.text_px(Vec2::new(min.x, min.y + 4.0), title, lay.big, pal::TEXT, Align2::LEFT_TOP);
        let height = max.y - min.y;
        let top_h = (0.2 * height).clamp(50.0, 140.0);
        let gamma = Dist::Gamma { shape: 0.5 * df, rate: 0.5 * df };
        let lambdas = self.mix.1.clone();
        let shown = self.mix_shown;
        let whole = shown.floor() as usize;
        let seen = |k: usize| if k < whole { 1.0 } else if k == whole { (shown - whole as f64) as f32 } else { 0.0 };
        let r = 6.0;
        // how close the average is
        let count = (shown.ceil() as usize).min(MIX_BELLS);
        let gap = (0..=240).map(|i| -r + 2.0 * r * i as f64 / 240.0).map(|x| (mixture_average(&lambdas, shown, x) - t_density(df, x)).abs()).fold(0.0, f64::max);
        let words = if count == 0 {
            "the bells come one by one".to_string()
        } else {
            format!("the average of {} bells: at most {} from the $t$ (whose peak is {})", count, num_sig(gap, 2), num_sig(t_density(df, 0.0), 3))
        };
        let below = min.y + 4.0 + lay.big + 6.0;
        let used = wrapped_px(f, Vec2::new(min.x, below), max.x - min.x, &words, size, ESTIMATE);
        // the precisions
        let hi = Law::quantile(&gamma, 0.995).max(1e-6);
        let peak = (0..=200).map(|i| Law::density(&gamma, Law::quantile(&gamma, 0.05) + (hi - Law::quantile(&gamma, 0.05)) * i as f64 / 200.0)).fold(0.0, f64::max);
        let top = below + used + 12.0;
        let rect = (Vec2::new(min.x + 40.0, top), Vec2::new(max.x - 12.0, top + top_h));
        let p = Plot::new(rect, [0.0, hi], [0.0, 1.3 * peak.max(1e-6)]);
        if !p.tiny() {
            p.backing(f, 40.0, 34.0, 10.0, 12.0);
            p.density(f, CURVES, |x| Law::density(&gamma, x), None, 2.0, pal::PURPLE, pal::PURPLE);
            // (each in its place from the start, unseen until its bell comes)
            let pts: Vec<(f64, f64, f32)> = lambdas.iter().enumerate().map(|(k, &l)| (l, 0.0, seen(k))).collect();
            faded_dots(f, &p, D_MIX, &pts, 7.0, BELL);
            p.x_axis(f, r"precision $\lambda = 1/\sigma^2$", size);
            p.y_axis(f, "", size);
            let name = format!(r"$\lambda$ from the gamma with shape $\nu/2 = {}$, rate $\nu/2$ (mean 1)", num_short(0.5 * df, 3));
            f.text_px(Vec2::new(p.rect.1.x, p.rect.0.y + 2.0), name, size, pal::PURPLE, Align2::RIGHT_TOP);
        }
        // the bells, their average, and the t
        let rect = (Vec2::new(min.x + 40.0, rect.1.y + 64.0), Vec2::new(max.x - 12.0, max.y - 34.0));
        let tallest = lambdas.iter().fold(0.0f64, |m, &l| m.max(l.sqrt() * st::normal_pdf(0.0)));
        let p = Plot::new(rect, [-r, r], [0.0, (1.05 * tallest).max(0.45)]);
        if p.tiny() {
            return;
        }
        p.backing(f, 40.0, 34.0, 10.0, 12.0);
        for (k, &l) in lambdas.iter().enumerate() {
            let a = seen(k);
            let pts = (0..=160).map(|i| {
                let x = -r + 2.0 * r * i as f64 / 160.0;
                (x, l.sqrt() * st::normal_pdf(x * l.sqrt()))
            });
            p.path_even(f, BELLS, pts, 160, 1.1, BELL.a(0.3 * a));
        }
        p.density(f, CURVES, |x| t_density(df, x), None, 5.0, TRUTH.a(0.7), TRUTH);
        p.density(f, CURVES, |x| mixture_average(&lambdas, shown, x), None, 1.8, ESTIMATE, ESTIMATE);
        p.x_axis(f, "$x$", size);
        p.y_axis(f, "density", size);
        let mut labels = Vec::new();
        let at = p.at(2.2, t_density(df, 2.2));
        labels.push(Label::new(at + Vec2::new(10.0, -8.0), Align2::LEFT_BOTTOM, format!(r"Student's $t$, $\nu = {nu}$"), TRUTH).leader(at));
        if count > 0 {
            let at = p.at(-1.4, mixture_average(&lambdas, shown, -1.4));
            labels.push(Label::new(at + Vec2::new(-10.0, -8.0), Align2::RIGHT_BOTTOM, "their average", ESTIMATE).leader(at));
        }
        if let Some(&l) = lambdas.first().filter(|_| count > 0) {
            let x = 0.8 / l.sqrt();
            let at = p.at(x, l.sqrt() * st::normal_pdf(x * l.sqrt()));
            labels.push(Label::new(at + Vec2::new(8.0, 0.0), Align2::LEFT_CENTER, r"a bell, $\sigma = 1/\sqrt\lambda$", BELL).leader(at));
        }
        self.place(f, L_MIX, p.rect, size, labels);
    }

    /// How often the intervals cover μ, against n, for each source.
    fn draw_coverage(&mut self, f: &mut Frame, lay: &Layout) {
        let (min, max) = lay.lens;
        let size = lay.small;
        if let Some(k) = toggles(f, &[r"$\pm 1.96$", r"$\pm t_{0.975}$"], max.x, min.y, size, self.recipe.index()) {
            self.recipe = if k == 0 { Recipe::Bell } else { Recipe::Student };
        }
        let title = match (self.recipe, lay.narrow) {
            (Recipe::Bell, false) => r"how often $\bar x \pm 1.96\, s/\sqrt n$ covers $\mu$",
            (Recipe::Student, false) => r"how often $\bar x \pm t_{0.975}\, s/\sqrt n$ covers $\mu$",
            (Recipe::Bell, true) => r"$\bar x \pm 1.96\, s/\sqrt n$ covers $\mu$",
            (Recipe::Student, true) => r"$\bar x \pm t_{0.975}\, s/\sqrt n$ covers $\mu$",
        };
        f.text_px(Vec2::new(min.x, min.y + 4.0), title, lay.big, pal::TEXT, Align2::LEFT_TOP);
        // the count, and the n chosen
        let chosen = self.story.source;
        let n_now = self.story.n;
        let mut lines: Vec<(String, Color)> = vec![(
            format!("{} samples from each source; bars: 2 standard errors either side", num_count(self.coverage.reps)),
            pal::DIM,
        )];
        if let Some((share, se)) = self.coverage.share(chosen, self.recipe, n_now) {
            let exact = if chosen == Source::Bell { format!(" (exactly {} for a bell)", pct(if self.recipe == Recipe::Bell { coverage_196(n_now) } else { 0.95 }, 1)) } else { String::new() };
            lines.push((format!(r"{}, $n = {}$: {} covered (standard error {}){}", chosen.button(), n_now, pct(share, 1), pct(se, 1), exact), ESTIMATE));
        }
        let mut y = min.y + 4.0 + lay.big + 6.0;
        for (text, color) in lines {
            y += wrapped_px(f, Vec2::new(min.x, y), max.x - min.x, &text, size, color) + 2.0;
        }
        let rect = (Vec2::new(min.x + 40.0, y + 24.0), Vec2::new(max.x - if lay.narrow { 12.0 } else { 96.0 }, max.y - 34.0));
        let floor = self.look.tops.get(3).clamp(0.0, 0.9) as f64;
        let p = Plot::new(rect, [1.0, COVER_MOST_N as f64 + 1.0], [floor, 1.0]);
        if p.tiny() {
            return;
        }
        p.backing(f, 40.0, 36.0, 10.0, if lay.narrow { 12.0 } else { 96.0 });
        let ns = 2..=COVER_MOST_N;
        // what is promised, and what a bell gives exactly
        p.hline(f, MARKS, 0.95, 1.2, pal::WHITE.a(0.6), true);
        let exact: Vec<(f64, f64)> = ns.clone().map(|n| (n as f64, if self.recipe == Recipe::Bell { coverage_196(n) } else { 0.95 })).collect();
        p.path_even(f, CURVES, exact.clone(), 200, 2.0, TRUTH.a(0.85));
        // the counts: the source chosen bright, with its error bars; the others faint
        let shown = |s: Source, n: usize| self.look.cover.get(s.index() * COVER_NS + n - 2) as f64;
        let mut others: Vec<(f64, f64)> = Vec::new();
        for s in Source::ALL.into_iter().filter(|s| *s != chosen) {
            others.extend(ns.clone().map(|n| (n as f64, shown(s, n))));
        }
        let mine: Vec<(f64, f64)> = ns.clone().map(|n| (n as f64, shown(chosen, n))).collect();
        let seen = (self.coverage.reps as f32 / COVER_SHOWN as f32 - 1.0).clamp(0.0, 1.0);
        p.dots(f, D_OTHERS, &others, 4.0, pal::DIM.a(0.6 * seen));
        for n in ns.clone() {
            let se = self.coverage.share(chosen, self.recipe, n).map_or(0.0, |(_, se)| se);
            let (x, y) = (n as f64, shown(chosen, n));
            let (a, b) = (p.at(x, (y - 2.0 * se).max(p.y[0])), p.at(x, (y + 2.0 * se).min(p.y[1])));
            plot::line_of(f, ERRORS, a, b, 1.4, ESTIMATE.a(0.7 * seen));
        }
        p.dots(f, D_COVER, &mine, 6.5, ESTIMATE.a(seen));
        if n_now <= COVER_MOST_N {
            p.vline(f, MARKS, n_now as f64, 1.0, pal::DIM.a(0.6), false);
        }
        p.x_axis(f, "$n$", size);
        p.y_axis(f, "covered", size);
        // the names of the series, at their right-hand ends
        let mut labels = Vec::new();
        if !lay.narrow {
            for s in Source::ALL {
                let at = p.at(COVER_MOST_N as f64, shown(s, COVER_MOST_N));
                let color = if s == chosen { ESTIMATE } else { pal::DIM };
                labels.push(Label::new(at + Vec2::new(10.0, 0.0), Align2::LEFT_CENTER, s.button(), color).key(s.button()).leader(at));
            }
        }
        let promised = p.at(1.4, 0.95);
        labels.push(Label::new(promised + Vec2::new(0.0, -3.0), Align2::LEFT_BOTTOM, "promised: 95 %", pal::WHITE.a(0.8)).key("promised"));
        let curve = exact.get(10).copied().unwrap_or((12.0, 0.95));
        let at = p.at(curve.0, curve.1);
        let name = if self.recipe == Recipe::Bell { "exact, for a bell" } else { "exactly 95 % for a bell" };
        labels.push(Label::new(at + Vec2::new(0.0, if self.recipe == Recipe::Bell { 10.0 } else { -10.0 }), if self.recipe == Recipe::Bell { Align2::LEFT_TOP } else { Align2::LEFT_BOTTOM }, name, TRUTH).key("exact"));
        let within = (p.rect.0, p.rect.1 + Vec2::new(if lay.narrow { 0.0 } else { 94.0 }, 0.0));
        self.place(f, L_COVER, within, size, labels);
    }

    /// One wild value: a bell and a t fitted to the data, and where each one's centre
    /// goes as the value is dragged.
    fn draw_wild(&mut self, f: &mut Frame, lay: &Layout) {
        let (min, max) = lay.lens;
        let size = lay.small;
        let title = if lay.narrow { r"a bell and a $t$ fitted" } else { r"a bell and a $t$ ($\nu = 4$) fitted to 12 values, one of them wild" };
        f.text_px(Vec2::new(min.x, min.y + 4.0), title, lay.big, pal::TEXT, Align2::LEFT_TOP);
        let top = min.y + 4.0 + lay.big + 6.0 + 22.0;
        let bottom = max.y - 34.0;
        let h = ((bottom - top - 70.0) * 0.5).max(10.0);
        let rect = (Vec2::new(min.x + 40.0, top), Vec2::new(max.x - 12.0, top + h));
        let p = Plot::new(rect, WILD_RANGE, [0.0, 0.62]);
        if p.tiny() {
            return;
        }
        // the handle first: the fits follow it in this frame
        let base_y = 0.03;
        if let Some((x, _)) = p.handle(f, 1, self.wild.x, base_y, ESTIMATE) {
            self.wild.x = x.max(WILD_RANGE[0]).min(WILD_RANGE[1]);
            self.dragging = true;
        }
        let ((bm, bs), (tm, ts)) = self.wild.fits();
        p.backing(f, 40.0, 34.0, 10.0, 12.0);
        p.vline(f, MARKS, 0.0, 1.4, TRUTH.a(0.8), false);
        let bell = |x: f64| st::normal_pdf((x - bm) / bs) / bs;
        let t = |x: f64| t_density(WILD_DF, (x - tm) / ts) / ts;
        p.density(f, CURVES, bell, None, 2.0, BELL, BELL);
        p.density(f, CURVES, t, None, 2.4, ESTIMATE, ESTIMATE);
        p.vline(f, WILD_MARKS, bm, 1.6, BELL, false);
        p.vline(f, WILD_MARKS, tm, 1.6, ESTIMATE, false);
        let pts: Vec<(f64, f64)> = self.wild.base.iter().map(|&x| (x, base_y)).collect();
        p.dots(f, D_WILD, &pts, 6.0, DATA);
        p.x_axis(f, "value", size);
        p.y_axis(f, "density", size);
        let wild_at = p.at(self.wild.x, base_y);
        let labels = vec![
            Label::new(p.at(bm, 0.58) + Vec2::new(6.0, 0.0), Align2::LEFT_TOP, format!("the bell's centre, {}", num(bm, 2)), BELL).or(p.at(bm, 0.58) + Vec2::new(-6.0, 0.0), Align2::RIGHT_TOP),
            Label::new(p.at(tm, 0.5) + Vec2::new(6.0, 0.0), Align2::LEFT_TOP, format!("the $t$'s centre, {}", num(tm, 2)), ESTIMATE).or(p.at(tm, 0.5) + Vec2::new(-6.0, 0.0), Align2::RIGHT_TOP),
            Label::new(p.at(0.0, 0.62) + Vec2::new(-6.0, 2.0), Align2::RIGHT_TOP, r"$\mu = 0$", TRUTH),
            Label::new(wild_at + Vec2::new(0.0, -12.0), Align2::CENTER_BOTTOM, "drag me", ESTIMATE).key("wild").leader(wild_at),
        ];
        self.place(f, L_WILD, p.rect, size, labels);

        // where each centre goes as the value moves
        let rect = (Vec2::new(min.x + 40.0, top + h + 70.0), Vec2::new(max.x - 12.0, bottom));
        let q = Plot::new(rect, WILD_RANGE, [-0.5, 1.4]);
        if q.tiny() {
            return;
        }
        q.backing(f, 40.0, 34.0, 44.0, 12.0);
        let heading = if lay.narrow { "the centres, as the wild value moves" } else { "where each fitted centre goes, as the wild value moves" };
        f.text_px(Vec2::new(q.rect.0.x - 36.0, q.rect.0.y - 26.0), heading, lay.text, pal::TEXT, Align2::LEFT_BOTTOM);
        q.hline(f, MARKS, 0.0, 1.2, TRUTH.a(0.6), true);
        let bells: Vec<(f64, f64)> = self.wild.influence.iter().map(|&(x, b, _)| (x, b)).collect();
        let ts_: Vec<(f64, f64)> = self.wild.influence.iter().map(|&(x, _, t)| (x, t)).collect();
        q.path_even(f, INFLUENCE, bells, 240, 2.0, BELL);
        q.path_even(f, INFLUENCE, ts_, 240, 2.4, ESTIMATE);
        q.vline(f, WILD_MARKS, self.wild.x, 1.0, pal::DIM.a(0.7), false);
        q.dots(f, D_MARK, &[(self.wild.x, bm), (self.wild.x, tm)], 8.0, pal::WHITE);
        q.x_axis(f, "the wild value", size);
        q.y_axis(f, "centre", size);
        let lx = 12.0;
        let (_, (t12, _)) = self.wild.fits_at(lx);
        let b_at = q.at(lx, (self.wild.base.iter().sum::<f64>() + lx) / WILD_N as f64);
        let t_at = q.at(lx, t12);
        let labels = vec![
            Label::new(b_at + Vec2::new(-8.0, -6.0), Align2::RIGHT_BOTTOM, "the bell's: the mean of the twelve", BELL).leader(b_at),
            Label::new(t_at + Vec2::new(-8.0, -8.0), Align2::RIGHT_BOTTOM, "the $t$'s: back towards the rest", ESTIMATE).leader(t_at),
        ];
        self.place(f, L_INFLUENCE, q.rect, size, labels);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::laws;

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    /// The scene as an experiment sets it up, its run of samples finished.
    fn run(k: usize) -> StudentScene {
        let mut s = StudentScene::create();
        s.set_up(k);
        s.story.finish();
        s
    }

    /// The share of a run's samples with a property.
    fn share(s: &StudentScene, keep: impl Fn(&Stat) -> bool) -> f64 {
        s.story.stats.iter().filter(|x| keep(x)).count() as f64 / s.story.stats.len() as f64
    }

    #[test]
    fn critical_values_and_tails_are_scipys() {
        // scipy.stats: t.ppf(0.975, ν), norm.ppf(0.975), 2 t.sf(x, ν), 2 norm.sf(x)
        assert!(close(z_crit(), 1.959963984540054, 1e-12));
        for (df, q) in [(1.0, 12.706204736432095), (2.0, 4.302652729911275), (4.0, 2.7764451051977987), (9.0, 2.2621571627409915), (30.0, 2.0422724563012373)] {
            assert!(close(t_crit(df), q, 1e-9 * q), "{df}: {}", t_crit(df));
        }
        for (df, p) in [(1.0, 0.3003476275014562), (2.0, 0.18906241146846145), (4.0, 0.12155965978719838), (30.0, 0.059346715557619306)] {
            assert!(close(t_beyond(df, z_crit()), p, 1e-10), "{df}");
        }
        for (df, p10, p4) in [(1.0, 0.06345103486110712, 0.15595826075473865), (2.0, 0.009852457023325692, 0.05719095841793663), (30.0, 4.5752514082296097e-11, 0.0003818456360837564)] {
            assert!(close(t_beyond(df, 10.0), p10, 1e-9 * p10) && close(t_beyond(df, 4.0), p4, 1e-9 * p4), "{df}");
        }
        let bell = |x: f64| 2.0 * Law::survival(&Dist::STANDARD_NORMAL, x);
        assert!(close(bell(10.0), 1.523970604832094e-23, 1e-30) && close(bell(4.0), 6.334248366623973e-05, 1e-15));
        // (the caption's "six times less" beyond ±4 at ν = 30)
        assert!(close(t_beyond(30.0, 4.0) / bell(4.0), 6.0, 0.1));
        // the coverage of x̄ ± 1.96 s/√n for a bell: 2 F(1.96) − 1, ν = n − 1
        for (n, c) in [(2, 0.6996523724985437), (3, 0.8109375885315384), (5, 0.8784403402128016), (10, 0.9183508682693182), (30, 0.940327795834567)] {
            assert!(close(coverage_196(n), c, 1e-10), "{n}");
        }
        // the moments the panel and the tails' chart state, against the library's
        for df in [1.0, 2.0, 3.0, 4.0, 30.0] {
            let t = Dist::StudentT { df };
            assert_eq!(Law::mean(&t).is_some(), df > 1.0);
            assert_eq!(Law::variance(&t).is_some(), df > 2.0);
            if let Some(v) = Law::variance(&t) {
                assert!(close(v, df / (df - 2.0), 1e-12));
            }
        }
    }

    #[test]
    fn the_largest_gap_is_the_librarys_and_shrinks_as_one_over_nu() {
        let s = StudentScene::create();
        assert_eq!(s.gaps.len(), GAP_MOST_DF);
        for df in [1usize, 2, 5, 30, 100] {
            let (lib, _) = laws::largest_cdf_gap(&Dist::StudentT { df: df as f64 }, &Dist::STANDARD_NORMAL);
            let (gap, at) = s.gaps[df - 1];
            assert!(close(gap, lib, 1e-9), "{df}: {gap} against {lib}");
            assert!(at > 1.5 && at < 1.9, "{df}: at {at}");
        }
        // what the third experiment's caption and the chart say
        assert!(close(s.gaps[0].0, 0.1256, 5e-5) && close(s.gaps[29].0, 0.005244, 5e-7) && close(s.gaps[29].1, 1.567, 1e-3));
        // the first term in 1/ν: max φ(x)(x³ + x)/4 = 0.1582, and ν × gap rises to it
        assert!(close(s.gap_c, 0.15823, 1e-5));
        let scaled: Vec<f64> = s.gaps.iter().enumerate().map(|(i, g)| g.0 * (i + 1) as f64).collect();
        assert!(scaled.windows(2).all(|w| w[1] > w[0]), "ν × gap should rise");
        assert!(close(scaled[99], s.gap_c, 0.001), "{}", scaled[99]);
        // and each gap is a peak: the gap a little either side is smaller
        for df in [1.0, 4.0, 50.0] {
            let (g, at) = cdf_gap(df);
            let gap = |x: f64| st::normal_cdf(x) - Law::cdf(&Dist::StudentT { df }, x);
            assert!(gap(at - 0.05) < g && gap(at + 0.05) < g);
        }
    }

    #[test]
    fn a_t_is_a_mixture_of_bells_and_a_bell_models_prediction() {
        // ∫ gamma(λ; ν/2, rate ν/2) × the bell of variance 1/λ at x dλ = the t's density
        for df in [1.0, 2.5, 4.0, 30.0] {
            let g = Dist::Gamma { shape: 0.5 * df, rate: 0.5 * df };
            for x in [0.0, 0.7, 2.0, 5.0, 20.0] {
                let mix = laws::expect(&g, |l| l.sqrt() * st::normal_pdf(x * l.sqrt()));
                assert!(close(mix, t_density(df, x), 1e-9 * t_density(df, x)), "{df}, {x}: {mix}");
            }
        }
        // the mixture lens's twelve bells at the gamma's quantiles: their average is
        // within 0.0016 of the t at ν = 4 (as the fourth experiment says)
        let s = run(3);
        assert_eq!(s.df(), 4.0);
        let gap = (0..=240).map(|i| -6.0 + 12.0 * i as f64 / 240.0).map(|x| (mixture_average(&s.mix.1, MIX_BELLS as f64, x) - t_density(4.0, x)).abs()).fold(0.0, f64::max);
        assert!(gap > 0.0015 && gap < 0.00165, "{gap}");
        assert_eq!(num_sig(gap, 2), "0.0016");
        assert!(close(t_density(4.0, 0.0), 0.375, 1e-12));
        // a bell with an unknown variance: its prediction of the next value, the bell
        // averaged over the inverse gamma of the variance, is the library's t
        let nig = laws::NormalInverseGamma { mean: 1.0, kappa: 3.0, shape: 2.5, scale: 4.0 };
        let pred = nig.predictive();
        let ig = nig.variance_marginal();
        for x in [-3.0, 1.0, 2.5, 9.0] {
            // given σ², the next value is a bell about m of variance σ²(1 + 1/κ)
            let v = |s2: f64| s2 * (1.0 + 1.0 / nig.kappa);
            let by_parts = laws::expect(&ig, |s2| st::normal_pdf((x - nig.mean) / v(s2).sqrt()) / v(s2).sqrt());
            assert!(close(by_parts, pred.density(x), 1e-9 * pred.density(x)), "{x}");
        }
        assert_eq!(pred.df, 2.0 * nig.shape);
    }

    #[test]
    fn the_tails_fall_like_a_power() {
        // far out the density is C |t|^{−(ν+1)}, the line drawn on the log–log axes
        for df in [1.0, 2.0, 4.0] {
            let c = ln_tail_constant(df).exp();
            for x in [1e3, 1e4] {
                let ratio = t_density(df, x) / (c * x.powf(-(df + 1.0)));
                assert!(close(ratio, 1.0, 1e-4 * (1.0 + df)), "{df}, {x}: {ratio}");
            }
            // and on the axes as drawn (|t| to 1000), the slope between 100 and 1000
            let slope = (t_density(df, 1000.0).log10() - t_density(df, 100.0).log10()) / 1.0;
            assert!(close(slope, -(df + 1.0), 0.01), "{df}: {slope}");
        }
    }

    #[test]
    fn the_statistic_with_s_follows_students_t_and_with_sigma_the_bell() {
        // the 4 000 samples of a run, against the curves drawn over their piles: the
        // largest gap between the cumulative curves within what chance gives (the
        // Kolmogorov bound at 1 %: 1.63/√4000)
        for (n, seed) in [(2, 1), (3, 1), (5, 2), (31, 3)] {
            let mut st = Story::new(Source::Bell, n, seed, 100.0);
            st.finish();
            let df = n as f64 - 1.0;
            let ks = |values: &mut Vec<f64>, cdf: &dyn Fn(f64) -> f64| {
                values.sort_by(f64::total_cmp);
                let m = values.len() as f64;
                values.iter().enumerate().map(|(i, &v)| (cdf(v) - i as f64 / m).abs().max((cdf(v) - (i + 1) as f64 / m).abs())).fold(0.0, f64::max)
            };
            let bound = 1.63 / (MOST as f64).sqrt();
            let mut ts = st.ts.clone();
            let mut zs = st.zs.clone();
            assert!(ks(&mut ts, &|x| Law::cdf(&Dist::StudentT { df }, x)) < bound, "{n}: t");
            assert!(ks(&mut zs, &st::normal_cdf) < bound, "{n}: z");
            // and the t is not the bell where they differ (n small)
            if n <= 5 {
                let mut ts = st.ts.clone();
                assert!(ks(&mut ts, &st::normal_cdf) > bound, "{n}: t against the bell");
            }
        }
    }

    #[test]
    fn three_values_per_sample() {
        let s = run(0);
        let st = &s.story;
        assert_eq!((st.n, st.source, s.lens), (3, Source::Bell, Lens::Spread));
        assert_eq!(st.counted, MOST);
        let (z, t) = (st.tail_share(0).unwrap(), st.tail_share(1).unwrap());
        assert_eq!((pct(z, 1), pct(t, 1)), ("5.4 %".to_string(), "18.7 %".to_string()));
        assert_eq!(pct(t_beyond(2.0, z_crit()), 1), "18.9 %");
        let far = |x: &Stat| x.t.abs() > z_crit();
        let far_small = share(&s, |x| far(x) && x.s < 1.0) / share(&s, far);
        assert_eq!(pct(far_small, 0), "97 %");
        assert_eq!(pct(share(&s, |x| x.s < 1.0), 0), "61 %");
        // in the long run: P(s < σ) = P(χ²₂ < 2) = 1 − 1/e
        assert!(close(Law::cdf(&Dist::ChiSquare { df: 2.0 }, 2.0), 1.0 - (-1.0f64).exp(), 1e-12));
        assert_eq!(pct(1.0 - (-1.0f64).exp(), 0), "63 %");
    }

    #[test]
    fn one_degree_of_freedom() {
        let s = run(1);
        assert_eq!((s.story.n, s.lens, s.log), (2, Lens::Tails, true));
        assert_eq!(num(t_crit(1.0), 1), "12.7");
        assert_eq!(pct(t_beyond(1.0, z_crit()), 0), "30 %");
        assert_eq!(pct(s.story.tail_share(1).unwrap(), 1), "29.9 %");
        assert_eq!(num_sig(t_beyond(1.0, 10.0), 2), "0.063");
        // the Cauchy: P(|t| > x) = 1 − (2/π) atan x
        assert!(close(t_beyond(1.0, 10.0), 1.0 - 2.0 / std::f64::consts::PI * 10f64.atan(), 1e-12));
        // the slope on the log–log axes is −(ν + 1) = −2
        let slope = (t_density(1.0, 1000.0).log10() - t_density(1.0, 100.0).log10()) / 1.0;
        assert!(close(slope, -2.0, 1e-3));
    }

    #[test]
    fn thirty() {
        let s = run(2);
        assert_eq!((s.story.n, s.lens, s.log), (31, Lens::Tails, false));
        assert_eq!(num_sig(s.gaps[29].0, 2), "0.0052");
        assert_eq!(num(s.gaps[29].1, 2), "1.57");
        assert_eq!(num_sig(s.gaps[0].0, 2), "0.13");
        assert_eq!(num(s.gap_c, 3), "0.158");
        assert_eq!(num(t_crit(30.0), 2), "2.04");
        assert_eq!(num(t_beyond(30.0, 4.0), 5), "0.00038");
        assert_eq!(num(2.0 * Law::survival(&Dist::STANDARD_NORMAL, 4.0), 6), "0.000063");
    }

    #[test]
    fn a_bell_of_unsure_width() {
        let mut s = run(3);
        assert_eq!((s.story.n, s.lens), (5, Lens::Mixture));
        // the bells come in at MIX_RATE a second, and stop at twelve
        assert_eq!(s.mix_shown, 0.0);
        for _ in 0..600 {
            s.advance(1.0 / 60.0, 1.0 / 60.0);
        }
        assert_eq!(s.mix_shown, MIX_BELLS as f64);
        // the precisions are the gamma's (shape 2, rate 2) at its twelve quantiles
        let mut l = s.mix.1.clone();
        l.sort_by(f64::total_cmp);
        let g = Dist::Gamma { shape: 2.0, rate: 2.0 };
        for (k, lam) in l.iter().enumerate() {
            assert!(close(Law::cdf(&g, *lam), (k as f64 + 0.5) / 12.0, 1e-9));
        }
        assert_eq!(Law::mean(&g), Some(1.0));
    }

    #[test]
    fn one_point_nine_six_with_five_values() {
        let mut s = run(4);
        assert_eq!((s.story.n, s.lens, s.recipe, s.story.source), (5, Lens::Coverage, Recipe::Bell, Source::Bell));
        s.coverage.finish();
        assert_eq!(s.coverage.reps, 10_000);
        assert_eq!(pct(coverage_196(5), 1), "87.8 %");
        let (p, se) = s.coverage.share(Source::Bell, Recipe::Bell, 5).unwrap();
        assert_eq!((pct(p, 1), pct(se, 1)), ("87.8 %".to_string(), "0.3 %".to_string()));
        assert_eq!((pct(coverage_196(2), 0), pct(coverage_196(30), 0)), ("70 %".to_string(), "94 %".to_string()));
        assert_eq!(num(t_crit(4.0), 2), "2.78");
        // the measured dots follow the exact curve, and t's critical value gives 95 %:
        // within what chance gives, 3.5 standard errors (29 values of n, one sample of
        // 30 for all of them)
        for n in 2..=COVER_MOST_N {
            let (p, se) = s.coverage.share(Source::Bell, Recipe::Bell, n).unwrap();
            assert!((p - coverage_196(n)).abs() < 3.5 * se, "{n}: {p}");
            let (p, se) = s.coverage.share(Source::Bell, Recipe::Student, n).unwrap();
            assert!((p - 0.95).abs() < 3.5 * se, "{n}: {p}");
        }
    }

    #[test]
    fn data_that_are_not_normal() {
        let mut s = run(5);
        assert_eq!((s.story.n, s.lens, s.recipe, s.story.source), (5, Lens::Coverage, Recipe::Student, Source::Exponential));
        s.coverage.finish();
        let at = |src: Source, n: usize| s.coverage.share(src, Recipe::Student, n).unwrap();
        let said: Vec<String> = [5, 10, 30].iter().map(|&n| pct(at(Source::Exponential, n).0, 1)).collect();
        assert_eq!(said, ["88.4 %", "90.1 %", "92.8 %"]);
        assert!([5, 10, 30].iter().all(|&n| pct(at(Source::Exponential, n).1, 1) == "0.3 %"));
        // short of 95 at every n, and closing: more covered at 30 than at 5, by far
        assert!((2..=30).all(|n| at(Source::Exponential, n).0 + 3.0 * at(Source::Exponential, n).1 < 0.95));
        assert!(at(Source::Exponential, 30).0 - at(Source::Exponential, 5).0 > 0.03);
        assert_eq!(pct(at(Source::Symmetric, 5).0, 1), "96.3 %");
        assert_eq!(pct(at(Source::Skewed, 5).0, 1), "80.2 %");
        // the pile of t: nearly all the misses on the left
        let ts = t_crit(4.0);
        assert_eq!(pct(share(&s, |x| x.t < -ts), 1), "11.4 %");
        assert_eq!(pct(share(&s, |x| x.t > ts), 1), "0.4 %");
        // s goes with x̄ here (and not for a bell: there they are independent)
        let corr = |s: &StudentScene| {
            let (m, v): (Vec<f64>, Vec<f64>) = s.story.stats.iter().map(|x| (x.mean, x.s)).unzip();
            st::correlation(&m, &v)
        };
        assert!(corr(&s) > 0.6, "{}", corr(&s));
        assert!(corr(&run(4)).abs() < 0.05, "{}", corr(&run(4)));
    }

    #[test]
    fn one_wild_value() {
        let s = run(6);
        assert_eq!((s.lens, s.wild.x), (Lens::Wild, 9.0));
        let ((bm, _), (tm, _)) = s.wild.fits();
        assert_eq!((num(bm, 2), num(tm, 2)), ("0.75".to_string(), "0.08".to_string()));
        // the bell's centre is the mean: it moves a twelfth of the value's own move
        let ((b0, _), _) = s.wild.fits_at(0.0);
        assert!(close(bm - b0, 9.0 / 12.0, 1e-12));
        // the t's centre rises to 0.15 at 2.4, then falls back towards the others'
        let top = s.wild.influence.iter().fold((0.0, f64::NEG_INFINITY), |m, &(x, _, t)| if t > m.1 { (x, t) } else { m });
        assert_eq!((num(top.0, 1), num(top.1, 2)), ("2.4".to_string(), "0.15".to_string()));
        let (_, (t_far, _)) = s.wild.fits_at(15.0);
        let (eleven, _) = fit_t(&s.wild.base, WILD_DF);
        assert!(t_far < 0.06 && eleven.abs() < 0.01 && fit_bell(&s.wild.base).0.abs() < 0.01, "{t_far} {eleven}");
        // the fit is the maximum of the likelihood: no centre on a fine grid does better
        // (each with its own best scale)
        let v = s.wild.values_at(9.0);
        let (mu, scale) = fit_t(&v, WILD_DF);
        let law = |m: f64, sc: f64| laws::StudentT { df: WILD_DF, location: m, scale: sc };
        let ll = |m: f64, sc: f64| v.iter().map(|x| law(m, sc).ln_density(*x)).sum::<f64>();
        let best = ll(mu, scale);
        for i in 0..=400 {
            let m = -2.0 + 12.0 * i as f64 / 400.0;
            for j in 0..=60 {
                let sc = 0.3 * 1.05f64.powi(j);
                assert!(ll(m, sc) <= best + 1e-9, "({m}, {sc}) beats ({mu}, {scale})");
            }
        }
    }

    #[test]
    fn the_scene_opens_on_the_first_experiment() {
        let s = StudentScene::create();
        assert_eq!((s.story.n, s.lens, s.story.source), (TRIALS[OPENING].n, TRIALS[OPENING].lens, TRIALS[OPENING].source));
    }

    #[test]
    fn degenerate_settings_are_finite() {
        // the ends of every slider and every source: numbers that are drawn stay finite
        for source in Source::ALL {
            for n in [LEAST_N, 3, MOST_N] {
                let mut s = StudentScene::create();
                s.restart_story(source, n);
                for _ in 0..30 {
                    s.advance(0.1, 0.1);
                }
                s.follow(0.1, false);
                assert!(s.story.stats.iter().all(|x| x.mean.is_finite() && x.s.is_finite() && x.z.is_finite() && !x.t.is_nan()));
                assert!(s.look.tops.shown.iter().all(|v| v.is_finite()) && s.look.inv_df.get(0).is_finite());
                assert!(t_crit(s.df()).is_finite() && t_beyond(s.df(), z_crit()).is_finite());
            }
        }
        // a sample with no spread: t is infinite (or 0 at μ exactly), never not a number
        assert_eq!(summarise(&[1.0, 1.0], 0.0, 1.0).t, f64::INFINITY);
        assert_eq!(summarise(&[0.0, 0.0], 0.0, 1.0).t, 0.0);
        assert_eq!(summarise(&[2.0], 0.0, 1.0).s, 0.0);
        // a wild value on top of the others, or all values alike, and the ends of its range
        let w = Wild::new();
        for x in [WILD_RANGE[0], w.base[0], WILD_RANGE[1]] {
            let ((bm, bs), (tm, ts)) = w.fits_at(x);
            assert!(bm.is_finite() && bs > 0.0 && tm.is_finite() && ts > 0.0);
        }
        let (m, sc) = fit_t(&[2.0; 5], WILD_DF);
        assert!(close(m, 2.0, 1e-12) && sc.is_finite());
        // the gamma of the mixture at ν = 1 and 100
        for df in [1.0, 100.0] {
            let l = mixture_precisions(df);
            assert!(l.iter().all(|x| x.is_finite() && *x > 0.0));
            assert!(mixture_average(&l, 0.5, 0.3).is_finite() && mixture_average(&l, 0.0, 0.3).is_nan());
        }
    }

    #[test]
    fn a_run_is_the_same_however_its_frames_fall() {
        let mut a = Story::new(Source::Exponential, 4, 9, 200.0);
        let mut b = a.clone();
        for _ in 0..600 {
            a.advance(1.0 / 60.0);
        }
        for _ in 0..1200 {
            b.advance(1.0 / 120.0);
        }
        assert_eq!(a.stats.len(), b.stats.len());
        assert_eq!(&a.stats[..], &b.stats[..]);
        assert_eq!(a.counts, b.counts);
        // and the strip's rows are whole samples, made again exactly
        let i = a.rows(4)[0].0;
        let v = sample_values(a.source, a.n, a.seed, i);
        assert_eq!(summarise(&v, 1.0, 1.0), a.stats[i]);
    }
}
