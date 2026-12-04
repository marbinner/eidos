//! Heavy tails: the Cauchy and the Pareto, distributions whose rare large values decide
//! the mean, the variance and what a sum looks like.
//!
//! Three charts. (a) The Cauchy by its story: a needle on a pivot at distance 1 from a
//! wall, spun to a random angle θ (every angle alike); the line along it meets the wall
//! at tan θ, a Cauchy number. The hits fall into a histogram under the density
//! 1/(π(1 + x²)) and under a bell with the same quartiles. (b) The chance of exceeding x
//! on logarithmic axes: the Pareto's straight line x^(−α), and an exponential's and a
//! bell's curves diving away. (c) One of six views, chosen by the buttons over it:
//! running means and medians; the running means of three Pareto tails; the share of a
//! sum its largest value holds, and the distribution of such sums; the share of the
//! total the largest values hold; the expected excess over a level already passed; and
//! two ways of estimating α from a sample.
//!
//! Conventions (the library's, `math::laws`): the Pareto has P(X > x) = (x_m/x)^α for
//! x ≥ x_m, with x_m = 1 throughout; the exponential is the one of mean 1; "the size of
//! a bell number" is |Z| for a standard normal Z, so that all three of chart (b) are
//! positive and of size about 1; and "the bell with the same quartiles" in (a) and in
//! the running means is the normal with mean 0 and standard deviation 1/z₀.₇₅ = 1.4826,
//! whose quartiles are the Cauchy's, ±1.

use super::plot::{self, Axis, Film, Glide, Label, Labels, Plot, Rect, AXES, CURVES, MARKS, OWN};
use super::*;
use crate::clock;
use crate::math::laws::{Law, Pareto};
use crate::math::stats::{self as st, normal_quantile, Dist};
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

pub const DEF: SceneDef = SceneDef {
    id: "heavytails",
    title: "Heavy tails: Cauchy and Pareto",
    group: EACH,
    blurb: "Distributions whose rare large values decide everything: a mean that averaging does not settle, one draw that can outweigh the rest together, and the straight line on logarithmic axes.",
    make: |_| Box::new(HeavyTails::create()),
};

const PI64: f64 = std::f64::consts::PI;

// ----- the laws ------------------------------------------------------------------------

/// The standard deviation of the bell whose quartiles are the Cauchy's, ±1: one over the
/// standard normal's upper quartile (held by a test).
const BELL_SD: f64 = 1.482_602_218_505_602;

/// The log-normal the estimates of α are also tried on: ln X normal with mean `LN_MU` and
/// spread `LN_SIGMA`, its values above 1 kept (where a Pareto from x_m = 1 starts).
const LN_MU: f64 = -2.0;
const LN_SIGMA: f64 = 2.0;

/// The library's Pareto from x_m = 1.
fn pareto(alpha: f64) -> Pareto {
    Pareto { scale: 1.0, shape: alpha }
}

fn cauchy() -> Dist {
    Dist::Cauchy { centre: 0.0, scale: 1.0 }
}

fn bell() -> Dist {
    Dist::Normal { mean: 0.0, sd: BELL_SD }
}

fn lognormal() -> Dist {
    Dist::LogNormal { mu: LN_MU, sigma: LN_SIGMA }
}

/// What a run of draws is made from.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Src {
    /// The standard Cauchy: tan θ for θ even on (−π/2, π/2), as the library draws it.
    Cauchy,
    /// The bell with the Cauchy's quartiles.
    Bell,
    /// The size of a standard bell number, |Z|.
    BellSize,
    /// The exponential of mean 1.
    Exponential,
    /// The Pareto from x_m = 1 with this α.
    Pareto(f64),
    /// The log-normal, its values above 1.
    LogNormalAbove,
}

impl Src {
    fn draw(self, rng: &mut Rng) -> f64 {
        match self {
            Src::Cauchy => Law::sample(&cauchy(), rng),
            Src::Bell => Law::sample(&bell(), rng),
            Src::BellSize => Law::sample(&Dist::STANDARD_NORMAL, rng).abs(),
            Src::Exponential => Law::sample(&Dist::Exponential { rate: 1.0 }, rng),
            Src::Pareto(a) => Law::sample(&pareto(a), rng),
            Src::LogNormalAbove => {
                // (one draw in six is above 1: a thousand misses in a row has a chance of 10⁻⁷⁵)
                for _ in 0..1000 {
                    let x = Law::sample(&lognormal(), rng);
                    if x >= 1.0 {
                        return x;
                    }
                }
                1.0
            }
        }
    }
}

/// The three laws chart (b) compares, all positive and of size about 1: the Pareto from
/// x_m = 1, the exponential of mean 1, and the size of a bell number |Z|.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Tail {
    Pareto(f64),
    Exponential,
    BellSize,
}

impl Tail {
    /// P(X > x).
    fn survival(self, x: f64) -> f64 {
        match self {
            Tail::Pareto(a) => Law::survival(&pareto(a), x),
            Tail::Exponential => Law::survival(&Dist::Exponential { rate: 1.0 }, x),
            Tail::BellSize => {
                if x <= 0.0 {
                    1.0
                } else {
                    2.0 * Law::survival(&Dist::STANDARD_NORMAL, x)
                }
            }
        }
    }

    /// log₁₀ P(X > x), finite however far out (where the chance itself underflows, from
    /// its leading term: φ(x)/x for the bell's).
    fn log_survival(self, x: f64) -> f64 {
        let s = self.survival(x);
        if s > 1e-300 {
            return s.log10();
        }
        match self {
            Tail::Pareto(a) => -a * x.log10(),
            Tail::Exponential => -x * std::f64::consts::LOG10_E,
            Tail::BellSize => (std::f64::consts::LN_2 - 0.5 * x * x - (x * (2.0 * PI64).sqrt()).ln()) / std::f64::consts::LN_10,
        }
    }

    /// The share of the total held by the largest share `p` of the values, for a law with
    /// a mean (`None` for a Pareto with α ≤ 1, whose largest values hold everything).
    fn top_share(self, p: f64) -> Option<f64> {
        let p = if p.is_nan() { 0.0 } else { p.clamp(0.0, 1.0) };
        match self {
            // (the top share p holds ∫ above the (1 − p) quantile of x f(x), over the mean)
            Tail::Pareto(a) => (a > 1.0).then(|| p.powf(1.0 - 1.0 / a)),
            Tail::Exponential => Some(if p <= 0.0 { 0.0 } else { p * (1.0 - p.ln()) }),
            Tail::BellSize => Some(if p <= 0.0 {
                0.0
            } else if p >= 1.0 {
                1.0
            } else {
                // above q = z_{1 − p/2}: E[|Z|; |Z| > q] = 2φ(q), over E|Z| = 2φ(0)
                let q = normal_quantile(1.0 - 0.5 * p);
                (-0.5 * q * q).exp()
            }),
        }
    }

    /// E[X − c | X > c] for c ≥ 0: how much further, on average, a value goes that has
    /// passed c (`None` for a Pareto with α ≤ 1, which has no mean).
    fn excess(self, c: f64) -> Option<f64> {
        let c = c.max(0.0);
        match self {
            Tail::Pareto(a) => (a > 1.0).then(|| if c < 1.0 { a / (a - 1.0) - c } else { c / (a - 1.0) }),
            Tail::Exponential => Some(1.0),
            // φ(c)/P(Z > c) − c: the bell's hazard less c; far out, where both underflow,
            // its expansion 1/c − 2/c³ + 10/c⁵ (off by under 10⁻⁸ of it from 25 on)
            Tail::BellSize => Some(if c < 25.0 {
                Law::hazard(&Dist::STANDARD_NORMAL, c) - c
            } else {
                1.0 / c - 2.0 / c.powi(3) + 10.0 / c.powi(5)
            }),
        }
    }
}

// ----- running numbers -----------------------------------------------------------------

/// An f64 ordered by `total_cmp`, for the heaps of a running median.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Key(f64);

impl Eq for Key {}

impl PartialOrd for Key {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

impl Ord for Key {
    fn cmp(&self, o: &Self) -> Ordering {
        self.0.total_cmp(&o.0)
    }
}

/// The median of numbers given one at a time: the lower half in a heap with its largest
/// on top, the upper half in one with its smallest on top, kept the same size or the
/// lower one larger by one. The median of an even count is the mean of the middle two,
/// as `stats::median` has it.
#[derive(Clone, Debug, Default)]
struct RunningMedian {
    lower: BinaryHeap<Key>,
    upper: BinaryHeap<Reverse<Key>>,
}

impl RunningMedian {
    fn push(&mut self, x: f64) {
        if self.lower.peek().is_none_or(|top| x <= top.0) {
            self.lower.push(Key(x));
        } else {
            self.upper.push(Reverse(Key(x)));
        }
        if self.lower.len() > self.upper.len() + 1 {
            if let Some(k) = self.lower.pop() {
                self.upper.push(Reverse(k));
            }
        } else if self.upper.len() > self.lower.len() {
            if let Some(Reverse(k)) = self.upper.pop() {
                self.lower.push(k);
            }
        }
    }

    fn median(&self) -> f64 {
        match (self.lower.peek(), self.upper.peek()) {
            (Some(a), Some(Reverse(b))) if self.lower.len() == self.upper.len() => 0.5 * (a.0 + b.0),
            (Some(a), _) => a.0,
            _ => f64::NAN,
        }
    }
}

/// How many draws a run goes to.
const N_RUN: usize = 10_000;
/// The counts of draws at which a run is recorded: every one up to 30, then evenly on
/// a logarithmic scale (361 places from 10⁰ to 10⁴, those that round to the same count
/// once): 10, 100 and 1 000 among them.
fn checkpoints() -> Vec<usize> {
    let mut v: Vec<usize> = (0..361).map(|k| 10f64.powf(4.0 * k as f64 / 360.0).round() as usize).collect();
    v.dedup();
    v
}

/// The place of a count of draws among the checkpoints, between two where it falls
/// between them (what `Plot::reveal` takes).
fn place_of(marks: &[usize], n: f64) -> f64 {
    let Some(&last) = marks.last() else { return 0.0 };
    if n.is_nan() || n < marks[0] as f64 {
        return if n.is_nan() { -1.0 } else { (n - marks[0] as f64).max(-1.0) };
    }
    if n >= last as f64 {
        return (marks.len() - 1) as f64;
    }
    let i = marks.partition_point(|&m| (m as f64) <= n).max(1) - 1;
    let (a, b) = (marks[i] as f64, marks[(i + 1).min(marks.len() - 1)] as f64);
    i as f64 + if b > a { (n - a) / (b - a) } else { 0.0 }
}

/// What a run follows besides its mean.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Track {
    Median,
    Spread,
}

/// One run of draws from a law, recorded at the checkpoints: its running mean, and its
/// running median or its running spread (the standard deviation of the draws so far).
#[derive(Clone, Debug)]
struct Run {
    src: Src,
    rng: Rng,
    n: usize,
    sum: f64,
    /// Welford's running mean and sum of squared deviations, for the spread.
    mean: f64,
    m2: f64,
    median: RunningMedian,
    track: Track,
    means: Vec<f64>,
    others: Vec<f64>,
}

impl Run {
    fn new(src: Src, seed: u64, track: Track) -> Run {
        Run { src, rng: Rng::new(seed), n: 0, sum: 0.0, mean: 0.0, m2: 0.0, median: RunningMedian::default(), track, means: Vec::new(), others: Vec::new() }
    }

    fn done(&self, marks: &[usize]) -> bool {
        self.means.len() >= marks.len()
    }

    /// Up to `most` more draws.
    fn advance(&mut self, marks: &[usize], most: usize) {
        for _ in 0..most {
            let Some(&next) = marks.get(self.means.len()) else { return };
            let x = self.src.draw(&mut self.rng);
            self.n += 1;
            self.sum += x;
            match self.track {
                Track::Median => self.median.push(x),
                Track::Spread => {
                    let d = x - self.mean;
                    self.mean += d / self.n as f64;
                    self.m2 += d * (x - self.mean);
                }
            }
            if self.n == next {
                self.means.push(self.sum / self.n as f64);
                self.others.push(match self.track {
                    Track::Median => self.median.median(),
                    Track::Spread => {
                        if self.n > 1 {
                            (self.m2 / (self.n - 1) as f64).max(0.0).sqrt()
                        } else {
                            0.0
                        }
                    }
                });
            }
        }
    }
}

/// A seed for run `run` of group `group` of a simulation, from the scene's seed.
fn seed_of(seed: u64, group: u64, run: u64) -> u64 {
    seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (group << 40) ^ run
}

/// Groups of runs, each group from one law.
#[derive(Clone, Debug)]
struct Runs {
    groups: Vec<Vec<Run>>,
    /// For each group, the middle half of its runs' means and of their medians (or
    /// spreads) at each checkpoint all its runs have reached: the quartiles across the
    /// runs.
    bands: Vec<[Vec<(f64, f64)>; 2]>,
}

impl Runs {
    fn new(seed: u64, first_group: u64, srcs: &[Src], runs: usize, track: Track) -> Runs {
        let groups = srcs.iter().enumerate().map(|(g, &src)| (0..runs).map(|r| Run::new(src, seed_of(seed, first_group + g as u64, r as u64), track)).collect()).collect();
        Runs { groups, bands: vec![[Vec::new(), Vec::new()]; srcs.len()] }
    }

    /// The bands as far as every run of each group has come.
    fn follow_bands(&mut self) {
        for g in 0..self.groups.len() {
            loop {
                let k = self.bands[g][0].len();
                match (self.middle(g, k, false), self.middle(g, k, true)) {
                    (Some(a), Some(b)) => {
                        self.bands[g][0].push(a);
                        self.bands[g][1].push(b);
                    }
                    _ => break,
                }
            }
        }
    }

    /// A few hundred draws more for the first run not yet done, among the first `runs`
    /// of each group (run 0 of every group first, then run 1, ...: a run's line is drawn
    /// once it is done, so that it never changes after); false when those are done.
    fn step(&mut self, marks: &[usize], runs: usize) -> bool {
        let groups = self.groups.len();
        for r in 0..runs {
            for g in 0..groups {
                if let Some(run) = self.groups[g].get_mut(r).filter(|run| !run.done(marks)) {
                    run.advance(marks, 400);
                    return true;
                }
            }
        }
        false
    }

    /// Whether the first `runs` of each group are done.
    fn done(&self, marks: &[usize], runs: usize) -> bool {
        self.groups.iter().all(|g| g.iter().take(runs).all(|r| r.done(marks)))
    }

    /// The middle half of group `g`'s runs at checkpoint `k`, of their means (`others`
    /// false) or of their medians or spreads: the quartiles across the runs.
    fn middle(&self, g: usize, k: usize, others: bool) -> Option<(f64, f64)> {
        let values: Vec<f64> = self.groups.get(g)?.iter().filter_map(|r| if others { r.others.get(k) } else { r.means.get(k) }.copied()).collect();
        if values.len() < self.groups[g].len() || values.len() < 4 {
            return None;
        }
        let s = st::sorted(&values);
        Some((st::quantile_sorted(&s, 0.25), st::quantile_sorted(&s, 0.75)))
    }
}

// ----- the spinner ---------------------------------------------------------------------

/// The spinner's chart: x from −8 to 8, in bins half a unit wide.
const A_RANGE: f64 = 8.0;
const A_BIN: f64 = 0.5;
const A_BINS: usize = 32;
/// The spinner makes `N_RUN` hits over this many seconds, on a logarithmic clock: the
/// first come about a second apart, each spun to its stop, the last thousands a second.
const SPIN_SECONDS: f64 = 20.0;
/// How long a hit takes to fall from the wall into its bar.
const FLIGHT: f64 = 0.5;
/// The spinner's film: its hits, and the last one's fall.
const SPIN_FILM: f64 = SPIN_SECONDS + FLIGHT;

/// The spinner's hits: the draws of the first Cauchy run, and where they land.
#[derive(Clone, Debug)]
struct Hits {
    x: Vec<f64>,
    /// Counts in the bins of the hits landed so far, and of those beyond either end.
    bins: Vec<u64>,
    beyond: [u64; 2],
    counted: usize,
}

impl Hits {
    fn new(seed: u64) -> Hits {
        // (the same seed and law as the first Cauchy run: the same draws)
        let mut rng = Rng::new(seed_of(seed, AVERAGES_GROUP, 0));
        let x = (0..N_RUN).map(|_| Src::Cauchy.draw(&mut rng)).collect();
        Hits { x, bins: vec![0; A_BINS], beyond: [0, 0], counted: 0 }
    }

    /// The angle of hit k's needle from the perpendicular to the wall.
    fn angle(&self, k: usize) -> f64 {
        self.x.get(k).map_or(0.0, |x| x.atan())
    }

    fn bin(x: f64) -> Option<usize> {
        (-A_RANGE..A_RANGE).contains(&x).then(|| (((x + A_RANGE) / A_BIN) as usize).min(A_BINS - 1))
    }

    /// Count the hits up to `landed` (all of them, again from none if fewer are landed
    /// than were counted: the film went back to its start).
    fn count_to(&mut self, landed: usize) {
        let landed = landed.min(self.x.len());
        if landed < self.counted {
            self.bins.iter_mut().for_each(|b| *b = 0);
            self.beyond = [0, 0];
            self.counted = 0;
        }
        while self.counted < landed {
            let x = self.x[self.counted];
            match Hits::bin(x) {
                Some(i) => self.bins[i] += 1,
                None => self.beyond[if x < 0.0 { 0 } else { 1 }] += 1,
            }
            self.counted += 1;
        }
    }

    /// The bars' heights as a density, with the hit now landing counted in part
    /// (`landing` from `counted` to `counted + 1`).
    fn heights(&self, landing: f64) -> Vec<f64> {
        let total = landing.max(self.counted as f64);
        if total <= 1e-9 {
            return vec![0.0; A_BINS];
        }
        let mut h: Vec<f64> = self.bins.iter().map(|&c| c as f64).collect();
        let part = (landing - self.counted as f64).clamp(0.0, 1.0);
        if part > 0.0 {
            if let Some(i) = self.x.get(self.counted).and_then(|&x| Hits::bin(x)) {
                h[i] += part;
            }
        }
        h.iter().map(|c| c / (total * A_BIN)).collect()
    }
}

/// The spinner's clock: the place `Film::log` shows after `t` seconds of its
/// `SPIN_SECONDS` (from 0 to `N_RUN`). Hit k is made when the place reaches k + 1.
fn spin_place(t: f64) -> f64 {
    let s = (t / SPIN_SECONDS).clamp(0.0, 1.0);
    ((N_RUN as f64 + 1.0).powf(s) - 1.0).max(0.0)
}

/// How many hits the spinner has made `t` seconds into its film, and how many have
/// landed: hit k lands when its flight ends, `FLIGHT` after it was made, counted in part
/// over the last 0.35 seconds of its fall (or less, if the one before came later), so
/// that the bars grow smoothly.
fn spinner_at(t: f64) -> (usize, f64) {
    let made = (spin_place(t).floor().max(0.0) as usize).min(N_RUN);
    let landed = (spin_place(t - FLIGHT).floor().max(0.0) as usize).min(made);
    if landed >= N_RUN {
        return (made, N_RUN as f64);
    }
    let lands = spin_time(landed as f64) + FLIGHT;
    let span = 0.35f64.min(spin_time(landed as f64) - spin_time(landed as f64 - 1.0)).max(1e-6);
    let u = ((t - (lands - span)) / span).clamp(0.0, 1.0);
    // (easing in and out: early on one hit is a bar's whole height)
    (made, landed as f64 + u * u * (3.0 - 2.0 * u))
}

/// The time at which hit k is made (0 for "before the first").
fn spin_time(k: f64) -> f64 {
    if k < 0.0 {
        return 0.0;
    }
    SPIN_SECONDS * (k + 2.0).ln() / (N_RUN as f64 + 1.0).ln()
}

// ----- the largest of a sum ------------------------------------------------------------

/// How many values a sum has, how many sums are measured for each law, and the laws.
const SUM_N: usize = 1000;
const SUMS: usize = 1000;
const LARGEST_SRCS: [Src; 5] = [Src::BellSize, Src::Exponential, Src::Pareto(3.0), Src::Pareto(1.5), Src::Pareto(0.8)];
/// Which of them gives the sums whose distribution is shown (α = 1.5), and that α.
const SUM_SRC: usize = 3;
const SUM_ALPHA: f64 = 1.5;
/// How many of each shown sum's largest values are drawn as bars of their own.
const TOP: usize = 10;

/// One sum of `SUM_N` values: its largest values (largest first) and its total.
#[derive(Clone, Debug, Default)]
struct Sum {
    top: Vec<f64>,
    total: f64,
}

#[derive(Clone, Debug)]
struct Largest {
    shown: Vec<Sum>,
    /// For each law, the share of each measured sum its largest value is.
    shares: Vec<Vec<f64>>,
    /// The α = 1.5 sums less their mean n α/(α − 1), over n^(1/α).
    scaled: Vec<f64>,
    rngs: Vec<Rng>,
}

impl Largest {
    fn new(seed: u64) -> Largest {
        let shown = LARGEST_SRCS
            .iter()
            .enumerate()
            .map(|(i, &src)| {
                let mut rng = Rng::new(seed_of(seed, LARGEST_GROUP + i as u64, 0));
                let mut v: Vec<f64> = (0..SUM_N).map(|_| src.draw(&mut rng)).collect();
                let total = v.iter().sum();
                v.sort_by(|a, b| b.total_cmp(a));
                v.truncate(TOP);
                Sum { top: v, total }
            })
            .collect();
        let rngs = (0..LARGEST_SRCS.len()).map(|i| Rng::new(seed_of(seed, LARGEST_GROUP + i as u64, 1))).collect();
        Largest { shown, shares: vec![Vec::new(); LARGEST_SRCS.len()], scaled: Vec::new(), rngs }
    }

    /// One more sum, for the law with the fewest; false when all are measured.
    fn step(&mut self) -> bool {
        let Some(i) = (0..LARGEST_SRCS.len()).filter(|&i| self.shares[i].len() < SUMS).min_by_key(|&i| self.shares[i].len()) else {
            return false;
        };
        let src = LARGEST_SRCS[i];
        let (mut total, mut most) = (0.0f64, 0.0f64);
        for _ in 0..SUM_N {
            let x = src.draw(&mut self.rngs[i]);
            total += x;
            most = most.max(x);
        }
        self.shares[i].push(if total > 0.0 { most / total } else { 0.0 });
        if i == SUM_SRC {
            let n = SUM_N as f64;
            self.scaled.push((total - n * SUM_ALPHA / (SUM_ALPHA - 1.0)) / n.powf(1.0 / SUM_ALPHA));
        }
        true
    }

    fn done(&self) -> bool {
        self.shares.iter().all(|s| s.len() >= SUMS)
    }

    /// The median share of law i's sums measured so far.
    fn typical(&self, i: usize) -> Option<f64> {
        let s = self.shares.get(i)?;
        (!s.is_empty()).then(|| st::median(s))
    }

    /// The share of law i's sums whose largest value is more than half of it.
    fn most_of(&self, i: usize) -> Option<f64> {
        let s = self.shares.get(i)?;
        (!s.is_empty()).then(|| s.iter().filter(|&&v| v > 0.5).count() as f64 / s.len() as f64)
    }
}

/// The sums' chart: from −8 to 16 in bins half a unit wide.
const SUM_RANGE: [f64; 2] = [-8.0, 16.0];
const SUM_BIN: f64 = 0.5;

/// The bell with the same median and quartiles as a sample: its mean and standard
/// deviation.
fn bell_like(values: &[f64]) -> Option<(f64, f64)> {
    if values.len() < 8 {
        return None;
    }
    let s = st::sorted(values);
    let (q1, m, q3) = (st::quantile_sorted(&s, 0.25), st::quantile_sorted(&s, 0.5), st::quantile_sorted(&s, 0.75));
    let sd = (q3 - q1) / (2.0 * normal_quantile(0.75));
    (sd > 0.0 && sd.is_finite()).then_some((m, sd))
}

/// The share of `values` more than `k` of the bell's standard deviations above and
/// below the middle of the bell with their quartiles.
fn beyond_bell(values: &[f64], k: f64) -> Option<(f64, f64)> {
    let (m, sd) = bell_like(values)?;
    let n = values.len() as f64;
    let above = values.iter().filter(|&&v| v > m + k * sd).count() as f64 / n;
    let below = values.iter().filter(|&&v| v < m - k * sd).count() as f64 / n;
    Some((above, below))
}

// ----- the shares the largest values hold ------------------------------------------------

const LORENZ_N: usize = 1000;
const LORENZ_SAMPLES: usize = 1000;
/// The share of the values the scene asks about: the largest fifth.
const FIFTH: f64 = 0.2;

/// The share of the total the largest `FIFTH` of a sample holds.
fn top_fifth(values: &mut [f64]) -> f64 {
    let n = values.len();
    let k = ((n as f64 * FIFTH).round() as usize).min(n);
    if n == 0 || k == 0 {
        return 0.0;
    }
    let total: f64 = values.iter().sum();
    if k < n {
        values.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
    }
    let top: f64 = values[..k].iter().sum();
    if total > 0.0 {
        top / total
    } else {
        0.0
    }
}

#[derive(Clone, Debug)]
struct Lorenz {
    key: (u64, f64),
    /// A sample of `LORENZ_N` from the Pareto, kept as the uniform numbers it is made
    /// of (x = u^(−1/α)), sorted from the smallest, which is the largest x whatever α:
    /// so that the sample can be drawn for α as it glides, the same numbers moving.
    units: Vec<f64>,
    /// The top fifth's share in each measured sample.
    tops: Vec<f64>,
    rng: Rng,
}

impl Lorenz {
    fn new(seed: u64, alpha: f64) -> Lorenz {
        // (as the library draws a Pareto: one uniform number each)
        let mut rng = Rng::new(seed_of(seed, LORENZ_GROUP, 0));
        let units = st::sorted(&(0..LORENZ_N).map(|_| st::unit(&mut rng)).collect::<Vec<_>>());
        Lorenz { key: (seed, alpha), units, tops: Vec::new(), rng: Rng::new(seed_of(seed, LORENZ_GROUP, 1)) }
    }

    /// The sample for this α, largest first: the share of its total its largest k
    /// values hold, k = 0 to n.
    fn cum(&self, alpha: f64) -> Vec<f64> {
        let x: Vec<f64> = self.units.iter().map(|u| (-u.ln() / alpha).exp()).collect();
        let total: f64 = x.iter().sum();
        let mut cum = Vec::with_capacity(x.len() + 1);
        cum.push(0.0);
        let mut run = 0.0;
        for v in &x {
            run += v;
            cum.push(if total > 0.0 && total.is_finite() { run / total } else { f64::NAN });
        }
        cum
    }

    fn step(&mut self) -> bool {
        if self.tops.len() >= LORENZ_SAMPLES {
            return false;
        }
        let mut v: Vec<f64> = (0..LORENZ_N).map(|_| Src::Pareto(self.key.1).draw(&mut self.rng)).collect();
        self.tops.push(top_fifth(&mut v));
        true
    }

    /// The share the largest fifth of the sample holds, for the true α.
    fn sample_top(&self) -> f64 {
        self.cum(self.key.1).get((LORENZ_N as f64 * FIFTH).round() as usize).copied().unwrap_or(f64::NAN)
    }
}

// ----- estimating α ----------------------------------------------------------------------

const FIT_N: usize = 100;
const FIT_SAMPLES: usize = 2000;

/// What the estimates are tried on.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Fitted {
    Pareto,
    LogNormal,
}

/// The two estimates of α from a sample above x_m = 1: the most likely α, n / Σ ln xᵢ;
/// and the line fitted by least squares through the sample's survival on logarithmic
/// axes, the points (ln x₍ᵢ₎, ln((n − i + ½)/n)) for the values sorted, i = 1 to n, as
/// (minus its slope, its intercept, the square of the points' correlation R²).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Estimates {
    mle: f64,
    line: f64,
    intercept: f64,
    r2: f64,
}

/// The survival at the i-th smallest of n values (from 0): (n − i − ½)/n.
fn plotting(i: usize, n: usize) -> f64 {
    (n as f64 - i as f64 - 0.5) / n as f64
}

fn estimate(sorted: &[f64]) -> Estimates {
    let n = sorted.len();
    if n < 2 {
        return Estimates { mle: f64::NAN, line: f64::NAN, intercept: f64::NAN, r2: f64::NAN };
    }
    let logs: f64 = sorted.iter().map(|x| x.max(1.0).ln()).sum();
    let mle = if logs > 0.0 { n as f64 / logs } else { f64::NAN };
    let xs: Vec<f64> = sorted.iter().map(|x| x.max(1.0).ln()).collect();
    let ys: Vec<f64> = (0..n).map(|i| plotting(i, n).ln()).collect();
    let (mx, my) = (st::mean(&xs), st::mean(&ys));
    let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
    for (x, y) in xs.iter().zip(&ys) {
        sxy += (x - mx) * (y - my);
        sxx += (x - mx) * (x - mx);
        syy += (y - my) * (y - my);
    }
    let slope = sxy / sxx;
    let r2 = sxy * sxy / (sxx * syy);
    Estimates { mle, line: -slope, intercept: my - slope * mx, r2 }
}

#[derive(Clone, Debug)]
struct Fit {
    key: (u64, f64, Fitted),
    /// The sample shown, sorted from the smallest, and its estimates; for the Pareto
    /// also the uniform numbers it is made of (x = u^(−1/α)), from the largest, so that
    /// it can be drawn for α as it glides.
    sample: Vec<f64>,
    units: Vec<f64>,
    est: Estimates,
    /// The estimates of each measured sample.
    many: Vec<Estimates>,
    rng: Rng,
}

impl Fit {
    fn new(seed: u64, alpha: f64, fitted: Fitted) -> Fit {
        let mut rng = Rng::new(seed_of(seed, FIT_GROUP, 0));
        let (sample, units) = match fitted {
            Fitted::Pareto => {
                // (as the library draws a Pareto: one uniform number each)
                let mut units = st::sorted(&(0..FIT_N).map(|_| st::unit(&mut rng)).collect::<Vec<_>>());
                units.reverse();
                (Fit::pareto_sample(&units, alpha), units)
            }
            Fitted::LogNormal => (st::sorted(&(0..FIT_N).map(|_| Src::LogNormalAbove.draw(&mut rng)).collect::<Vec<_>>()), Vec::new()),
        };
        let est = estimate(&sample);
        Fit { key: (seed, alpha, fitted), sample, units, est, many: Vec::new(), rng: Rng::new(seed_of(seed, FIT_GROUP, 1)) }
    }

    fn pareto_sample(units: &[f64], alpha: f64) -> Vec<f64> {
        units.iter().map(|u| (-u.ln() / alpha).exp()).collect()
    }

    /// The sample shown, for α as drawn (the Pareto's moves with it).
    fn sample_for(&self, alpha: f64) -> Vec<f64> {
        if self.units.is_empty() {
            self.sample.clone()
        } else {
            Fit::pareto_sample(&self.units, alpha)
        }
    }

    fn src(alpha: f64, fitted: Fitted) -> Src {
        match fitted {
            Fitted::Pareto => Src::Pareto(alpha),
            Fitted::LogNormal => Src::LogNormalAbove,
        }
    }

    fn step(&mut self) -> bool {
        if self.many.len() >= FIT_SAMPLES {
            return false;
        }
        let src = Fit::src(self.key.1, self.key.2);
        let sample = st::sorted(&(0..FIT_N).map(|_| src.draw(&mut self.rng)).collect::<Vec<_>>());
        self.many.push(estimate(&sample));
        true
    }

    /// The root mean square of the estimates' errors from α (each method's).
    fn errors(&self) -> Option<(f64, f64)> {
        if self.many.is_empty() || self.key.2 != Fitted::Pareto {
            return None;
        }
        let a = self.key.1;
        let n = self.many.len() as f64;
        let rms = |g: &dyn Fn(&Estimates) -> f64| (self.many.iter().map(|e| (g(e) - a).powi(2)).sum::<f64>() / n).sqrt();
        Some((rms(&|e| e.mle), rms(&|e| e.line)))
    }

    /// The median R² of the measured samples.
    fn typical_r2(&self) -> Option<f64> {
        (!self.many.is_empty()).then(|| st::median(&self.many.iter().map(|e| e.r2).collect::<Vec<_>>()))
    }
}

// ----- the simulations together --------------------------------------------------------

/// The groups of seeds each simulation draws from.
const AVERAGES_GROUP: u64 = 0;
const TAILS_GROUP: u64 = 4;
const LARGEST_GROUP: u64 = 8;
const LORENZ_GROUP: u64 = 16;
const FIT_GROUP: u64 = 20;

/// The runs of the averages: so many of the Cauchy and of the bell with its quartiles,
/// and how many of them are drawn as thin lines.
const RUNS: usize = 40;
const THIN_RUNS: usize = 8;
/// The runs of the three tails: so many for each α, and the αs.
const TAIL_RUNS: usize = 8;
const TAIL_ALPHAS: [f64; 3] = [3.0, 1.5, 0.8];
const TAILS_SECONDS: f64 = 12.0;

#[derive(Clone, Debug)]
struct Sim {
    seed: u64,
    marks: Vec<usize>,
    hits: Hits,
    averages: Runs,
    tails: Runs,
    largest: Largest,
    lorenz: Lorenz,
    fit: Fit,
}

impl Sim {
    fn new(seed: u64, alpha: f64, fitted: Fitted) -> Sim {
        Sim {
            seed,
            marks: checkpoints(),
            hits: Hits::new(seed),
            averages: Runs::new(seed, AVERAGES_GROUP, &[Src::Cauchy, Src::Bell], RUNS, Track::Median),
            tails: Runs::new(seed, TAILS_GROUP, &TAIL_ALPHAS.map(Src::Pareto), TAIL_RUNS, Track::Spread),
            largest: Largest::new(seed),
            lorenz: Lorenz::new(seed, alpha),
            fit: Fit::new(seed, alpha, fitted),
        }
    }

    /// Bring what depends on α and on what is fitted up to date (the rest depends only on
    /// the seed).
    fn follow(&mut self, alpha: f64, fitted: Fitted) {
        if self.lorenz.key != (self.seed, alpha) {
            self.lorenz = Lorenz::new(self.seed, alpha);
        }
        if self.fit.key != (self.seed, alpha, fitted) {
            self.fit = Fit::new(self.seed, alpha, fitted);
        }
    }

    /// One piece of the work a view needs (`runs` runs of each group for the runs'
    /// views); false when it has none left.
    fn step(&mut self, lens: Lens, runs: usize) -> bool {
        match lens {
            Lens::Averages => {
                let more = self.averages.step(&self.marks, runs);
                self.averages.follow_bands();
                more
            }
            Lens::Tails => self.tails.step(&self.marks, runs),
            Lens::Largest => self.largest.step(),
            Lens::Shares => self.lorenz.step(),
            Lens::Excess => false,
            Lens::Fit => self.fit.step(),
        }
    }

    /// Whether the view shown has work left to do.
    fn busy(&self, lens: Lens, runs: usize) -> bool {
        match lens {
            Lens::Averages => !self.averages.done(&self.marks, runs),
            Lens::Tails => !self.tails.done(&self.marks, runs),
            Lens::Largest => !self.largest.done(),
            Lens::Shares => self.lorenz.tops.len() < LORENZ_SAMPLES,
            Lens::Excess => false,
            Lens::Fit => self.fit.many.len() < FIT_SAMPLES,
        }
    }

    /// The work of this frame for the view shown, within its allowance. (The other
    /// views' work waits until they are chosen: a visitor who never opens one costs
    /// nothing.)
    fn work(&mut self, lens: Lens, runs: usize, budget: &clock::Budget) {
        while !budget.spent() {
            if !self.step(lens, runs) {
                break;
            }
        }
    }

    /// All of it at once (the tests of this file).
    #[cfg(test)]
    fn finish(&mut self) {
        for l in Lens::ALL {
            while self.step(l, RUNS) {}
        }
    }
}

// ----- the views -------------------------------------------------------------------------

/// What chart (c) shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lens {
    /// Running means and medians, the Cauchy's beside the bell's.
    Averages,
    /// Running means and spreads for three Pareto tails.
    Tails,
    /// The share of a sum its largest value holds; the distribution of sums.
    Largest,
    /// The share of the total the largest values hold.
    Shares,
    /// The expected excess over a level already passed.
    Excess,
    /// Two estimates of α.
    Fit,
}

impl Lens {
    const ALL: [Lens; 6] = [Lens::Averages, Lens::Tails, Lens::Largest, Lens::Shares, Lens::Excess, Lens::Fit];

    fn word(self) -> &'static str {
        match self {
            Lens::Averages => "averages",
            Lens::Tails => "three tails",
            Lens::Largest => "the largest",
            Lens::Shares => "a few hold most",
            Lens::Excess => "already past $c$",
            Lens::Fit => r"estimating $\alpha$",
        }
    }
}

// ----- the experiments -----------------------------------------------------------------

struct Trial {
    button: &'static str,
    caption: &'static str,
    lens: Lens,
    alpha: f64,
    c: f64,
    fitted: Fitted,
    many: bool,
    /// The seed of the draws shown: one whose sample is a typical one (see
    /// `tests::explore_seeds`).
    seed: u64,
}

const TRIALS: [Trial; 7] = [
    Trial {
        button: "the spinner",
        caption: r"A needle on a pivot, at distance 1 from a wall, is spun and stops at a random angle $\theta$, every angle from $-90^\circ$ to $90^\circ$ equally likely. Its line meets the wall at $x = \tan\theta$: a Cauchy number. The hits pile up under the green curve, which looks like a bell; the purple bell has the same quartiles, $\pm 1$. But an angle near $\pm 90^\circ$ throws a hit far out (the fourth lands at $-24$): of the 10 000 hits, 7.8 % land beyond $\pm 8$ (for the Cauchy, 7.9 %; for that bell, less than one in ten million), the farthest at 1 621. Below, the running mean jumps at each far hit: it ends at $-0.33$, the median at 0.012.",
        lens: Lens::Averages,
        alpha: 1.5,
        c: 4.0,
        fitted: Fitted::Pareto,
        many: false,
        seed: 1,
    },
    Trial {
        button: "averaging does not help",
        caption: r"Forty runs of 10 000 draws, the spinner's in bold. The mean of $n$ independent Cauchy numbers is again a Cauchy number, as spread out as one: at every $n$, a run's mean lies between $-1$ and 1 with chance one half (a middle half 2 wide). In these 40 runs it is 2.1 wide at $n = 100$ and 1.6 at 10 000 (the yellow band). The medians' middle half (orange) is 0.18 wide at 100 and 0.020 at 10 000: it narrows like $1/\sqrt n$, about $2.1/\sqrt n$, as the bell's mean does ($2/\sqrt n$; on the right, 0.18 and 0.018).",
        lens: Lens::Averages,
        alpha: 1.5,
        c: 4.0,
        fitted: Fitted::Pareto,
        many: true,
        seed: 1,
    },
    Trial {
        button: r"three tails: $\alpha = 3$, 1.5, 0.8",
        caption: r"Paretos from 1 with $\alpha = 3$, 1.5 and 0.8: on logarithmic axes (above), lines of slope $-3$, $-1.5$ and $-0.8$. With $\alpha = 3$ there is a mean, 1.5, and a variance; with 1.5 a mean, 3, and no variance; with 0.8 neither. Below, eight runs of each. For $\alpha = 3$ the running mean settles; for 1.5 it nears 3 slowly, by jumps (the runs are between 2.80 and 3.35 after 10 000 draws); for 0.8 it climbs without end (the runs' median is 13 after 100 draws, 33 after 1 000, 48 after 10 000). The spread heads for its true value, 0.87, only for $\alpha = 3$, and slowly; for the others it keeps growing.",
        lens: Lens::Tails,
        alpha: 1.5,
        c: 4.0,
        fitted: Fitted::Pareto,
        many: true,
        seed: 1,
    },
    Trial {
        button: "one value outweighs the rest",
        caption: r"Each bar is one sum of 1 000 values split into its values, the largest (pink) first. In sums of 1 000 the largest value is typically 0.43 % of the sum for $|Z|$, 0.73 % for an exponential, 0.76 % for $\alpha = 3$, 4.4 % for $\alpha = 1.5$ and 30 % for $\alpha = 0.8$ (the medians over 1 000 sums of each); with 0.8 it is more than half the sum in 26 % of sums. Right: sums for $\alpha = 1.5$ do not pile into a bell. Of these 1 000, 5.7 % lie more than three standard deviations above the middle of the bell with their quartiles (for a bell, 0.13 %), and none that far below.",
        lens: Lens::Largest,
        alpha: 1.5,
        c: 4.0,
        fitted: Fitted::Pareto,
        many: true,
        seed: 15,
    },
    Trial {
        button: "a fifth holds four fifths",
        caption: r"With $\alpha = 1.16$ the largest fifth of the values holds 80 % of the total: it holds $0.2^{1 - 1/\alpha}$. With $\alpha = 1.5$ it holds 58 %; for an exponential, 52 %; for $|Z|$, 44 %; if all were alike, 20 %. In these 1 000 draws it holds 71 %, and samples of 1 000 typically show 72 %, not 80 %: part of the 80 % is owed to values so large that 1 000 draws seldom contain one.",
        lens: Lens::Shares,
        alpha: 1.16,
        c: 4.0,
        fitted: Fitted::Pareto,
        many: true,
        seed: 10,
    },
    Trial {
        button: "the longer it has lasted",
        caption: r"Given that a Pareto value has passed $c$, it is a Pareto again, from $c$, with the same $\alpha$: on logarithmic axes (above), the same line moved to start at $c$. So its expected size is $c\,\alpha/(\alpha - 1)$, here 8 for $c = 4$ and $\alpha = 2$: the further it has gone, the further it is expected to go, $c/(\alpha - 1)$ more. An exponential is expected to go 1 further whatever $c$: no memory. The size of a bell number goes less and less further: 0.23 past 4. Drag $c$.",
        lens: Lens::Excess,
        alpha: 2.0,
        c: 4.0,
        fitted: Fitted::Pareto,
        many: true,
        seed: 1,
    },
    Trial {
        button: r"estimating $\alpha$, and a look-alike",
        caption: r"100 values from a Pareto with $\alpha = 1.5$, as dots of their chance of being exceeded. The most likely $\alpha$ is 1 over the mean of $\ln x$: here 1.50. A line fitted through the dots (orange) says 1.44. Over 2 000 such samples (below) the first is off by 0.15 (root mean square), the line by 0.20: a third more. Now choose log-normal draws, whose tail is not a power at all: their dots lie nearly as straight (a quarter of the Pareto samples lie less straight than a typical log-normal one), and both methods return an $\alpha$ all the same (0.89 and 0.96 for the first).",
        lens: Lens::Fit,
        alpha: 1.5,
        c: 4.0,
        fitted: Fitted::Pareto,
        many: true,
        seed: 58,
    },
];

/// The scene opens as the first experiment sets it up.
const OPENING: usize = 0;

/// The range of α the controls allow, and of the level c.
const ALPHA_RANGE: [f64; 2] = [0.3, 4.0];
/// The excess chart's range up (log₁₀).
const EXCESS_Y: [f64; 2] = [-2.2, 2.6];
const C_RANGE: [f64; 2] = [1.0, 100.0];

// ----- the scene -------------------------------------------------------------------------

/// On a phone, the one of charts (a) and (b) shown above the views.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Above {
    /// The one the view goes with: the spinner with the averages, the tails otherwise.
    Auto,
    Spinner,
    Tails,
}

pub struct HeavyTails {
    alpha: f64,
    lens: Lens,
    c: f64,
    fitted: Fitted,
    /// Forty runs of the averages at once, or the spinner's alone.
    many: bool,
    seed: u64,
    above: Above,
    spin: Film,
    tails_film: Film,
    sim: Sim,
    look: Look,
    /// The window last drawn in (a new one is drawn at once, without gliding).
    canvas: Option<Vec2>,
    dragging: bool,
}

impl HeavyTails {
    fn create() -> HeavyTails {
        let t = &TRIALS[OPENING];
        let mut s = HeavyTails {
            alpha: t.alpha,
            lens: t.lens,
            c: t.c,
            fitted: t.fitted,
            many: t.many,
            seed: t.seed,
            above: Above::Auto,
            // (its place is the spinner's clock's, `spin_place`, not the film's own)
            spin: Film::new(1.0, SPIN_FILM),
            tails_film: Film::log(N_RUN as f64, TAILS_SECONDS),
            sim: Sim::new(t.seed, t.alpha, t.fitted),
            look: Look::default(),
            canvas: None,
            dragging: false,
        };
        s.set_up(OPENING);
        s
    }

    /// Set up one of the experiments in `TRIALS`.
    fn set_up(&mut self, k: usize) {
        let t = &TRIALS[k];
        self.alpha = t.alpha;
        self.lens = t.lens;
        self.c = t.c;
        self.fitted = t.fitted;
        self.many = t.many;
        self.above = Above::Auto;
        self.seed = t.seed;
        match t.lens {
            Lens::Averages => self.spin.restart(),
            Lens::Tails => self.tails_film.restart(),
            _ => {}
        }
        self.refresh();
    }

    /// Bring what depends on the settings up to date with them.
    fn refresh(&mut self) {
        self.alpha = clean(self.alpha, ALPHA_RANGE, 1.5);
        self.c = clean(self.c, C_RANGE, 4.0);
        if self.sim.seed != self.seed {
            self.sim = Sim::new(self.seed, self.alpha, self.fitted);
        }
        self.sim.follow(self.alpha, self.fitted);
    }

    /// New draws for everything.
    fn redraw(&mut self) {
        self.seed = self.seed.wrapping_add(1);
        self.refresh();
        self.spin.restart();
        self.tails_film.restart();
    }

    /// The film of the view shown, if it has one.
    fn film(&mut self) -> Option<&mut Film> {
        match self.lens {
            Lens::Averages => Some(&mut self.spin),
            Lens::Tails => Some(&mut self.tails_film),
            _ => None,
        }
    }

    /// How many hits the spinner has made, and how many have landed (the one landing now
    /// counted in part).
    fn spinner(&self) -> (usize, f64) {
        spinner_at(self.spin_t())
    }

    /// How many runs of each group the view shown needs: the spinner's alone, or forty;
    /// the three tails' eight.
    fn runs(&self) -> usize {
        match self.lens {
            Lens::Averages if !self.many => 1,
            Lens::Averages => RUNS,
            _ => TAIL_RUNS,
        }
    }

    /// Seconds of the spinner's film played.
    fn spin_t(&self) -> f64 {
        self.spin.share() * SPIN_FILM
    }

    /// The pieces of the work at once, to the end (the tests of this file).
    #[cfg(test)]
    fn finish(&mut self) {
        self.refresh();
        self.sim.finish();
    }
}

/// A setting kept in its range (a number that is not one goes back to `or`).
fn clean(v: f64, [lo, hi]: [f64; 2], or: f64) -> f64 {
    if v.is_finite() {
        v.max(lo).min(hi)
    } else {
        or
    }
}

// ----- what is drawn, gliding ------------------------------------------------------------

// The picture's numbers, in the order the glide keeps them.
/// The top of the spinner's chart, which comes down as the hits fill it.
const G_A_TOP: usize = 0;
/// Chart (b)'s ranges (log₁₀): x from `G_B_X0` to `G_B_X1`, y from `G_B_Y0` to `G_B_Y1`.
const G_B_X0: usize = 1;
const G_B_X1: usize = 2;
const G_B_Y0: usize = 3;
const G_B_Y1: usize = 4;
/// The top of the sums' chart and of the estimates' chart.
const G_SUM_TOP: usize = 5;
const G_FIT_TOP: usize = 6;
/// The estimates' chart's range.
const G_FIT_X0: usize = 7;
const G_FIT_X1: usize = 8;
const G_LEN: usize = 9;
/// The hand's numbers: α and c.
const H_ALPHA: usize = 0;
const H_C: usize = 1;

#[derive(Clone, Debug, Default)]
struct Look {
    glide: Glide,
    /// α and c as drawn: they follow the hand at once while it drags them.
    hand: Glide,
    moving: bool,
    labels: [Labels; 4],
    axes: [Axis; 8],
    /// Where the glide's numbers are going, as last worked out (for the axes' ticks).
    goal: Vec<f32>,
    /// The tips of the runs' lines as their labels follow them (a run's mean can leap
    /// at one far draw: the line fades in there, and its label glides), by slot, and
    /// the view they belong to.
    tips: Vec<Option<Glide>>,
    tips_of: Option<Lens>,
}

impl Look {
    fn get(&self, i: usize) -> f64 {
        self.glide.get(i) as f64
    }

    /// Where number i is going.
    fn goal(&self, i: usize) -> f64 {
        self.goal.get(i).copied().unwrap_or(f32::NAN) as f64
    }

    /// Where the label of run tip `slot` of view `lens` goes this frame: following `to`
    /// (the chart's units) through two short eases, at once the first time.
    fn tip(&mut self, lens: Lens, slot: usize, to: Option<(f64, f64)>, dt: f32) -> Option<(f64, f64)> {
        if self.tips_of != Some(lens) {
            self.tips.clear();
            self.tips_of = Some(lens);
        }
        if self.tips.len() <= slot {
            self.tips.resize(slot + 1, None);
        }
        let Some((x, y)) = to.filter(|(x, y)| x.is_finite() && y.is_finite()) else {
            self.tips[slot] = None;
            return None;
        };
        let goal = [x as f32, y as f32];
        let glide = self.tips[slot].get_or_insert_with(|| {
            let mut g = Glide::default();
            g.snap(&goal);
            g
        });
        self.moving |= glide.follow(&goal, dt, false);
        Some((glide.get(0) as f64, glide.get(1) as f64))
    }
}

/// The labels' places: chart (a), chart (b), and the views' first and second charts.
const L_A: usize = 0;
const L_B: usize = 1;
const L_C: usize = 2;
const L_D: usize = 3;

/// The axes kept: (a)'s y; (b)'s x and y; the views' first chart's x and y, and second's.
const AX_A_Y: usize = 0;
const AX_B_X: usize = 1;
const AX_B_Y: usize = 2;
const AX_C_X: usize = 3;
const AX_C_Y: usize = 4;
const AX_D_X: usize = 5;
const AX_D_Y: usize = 6;
const AX_A_X: usize = 7;

// ----- colours and kinds of line -----------------------------------------------------------

/// The exponential, beside the Pareto (the truth's green) and the bell (purple).
const EXPO: Color = pal::BLUE;
const BELLC: Color = ASSUMED;
/// The three tails' colours: α = 3, 1.5, 0.8.
const TAIL_COLORS: [Color; 3] = [pal::BLUE, TRUTH, OTHER];

/// Kinds of line whose number of points changes, or that must keep a count of their own.
const LEAD_A: u8 = OWN;
const LEAD_B: u8 = OWN + 1;
const LEAD_C: u8 = OWN + 2;
const LEAD_D: u8 = OWN + 3;
const BOLD: u8 = OWN + 4;
const THIN: u8 = OWN + 5;
const FITS: u8 = OWN + 6;
const BRACKETS: u8 = OWN + 7;
const SCALE: u8 = OWN + 8;
const B_CURVES: u8 = OWN + 9;
const C_CURVES: u8 = OWN + 10;
const D_CURVES: u8 = OWN + 11;
const STEPS: u8 = OWN + 12;

/// Every kind of line and dot drawn, each asked for in every frame (see `plot::hold`).
fn hold_batches(f: &mut Frame) {
    plot::hold(
        f,
        &[AXES, CURVES, MARKS, plot::BUTTONS, LEAD_A, LEAD_B, LEAD_C, LEAD_D, BOLD, THIN, FITS, BRACKETS, SCALE, B_CURVES, C_CURVES, D_CURVES, STEPS],
        &[CURVES, MARKS, FITS, C_CURVES],
        &[0, 1, 2],
    );
}

// ----- the layout ----------------------------------------------------------------------

/// Where everything goes in a window.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Layout {
    view: Vec2,
    narrow: bool,
    /// Only the views: the window is too small for the rest.
    compact: bool,
    /// Text sizes: titles, words, small print.
    big: f32,
    text: f32,
    small: f32,
    /// Chart (a)'s plot (the spinner's pivot stands one unit of x above its top edge,
    /// the wall) and chart (b)'s, when shown.
    a: Option<Rect>,
    b: Option<Rect>,
    /// Where the views are drawn: each lays its charts out inside it (`view_plots`).
    c: Rect,
    tabs: [Rect; 6],
    play: Rect,
    again: Rect,
    /// On a phone: the spinner or the tails above the views.
    swap: [Rect; 2],
}

impl Layout {
    fn of(view: Vec2, inset: f32, spinner_above: bool) -> Layout {
        let view = view.max(Vec2::splat(1.0));
        let narrow = view.x < 700.0;
        let (big, text, small) = if narrow { (13.0, 11.5, 10.5) } else { (15.0, 12.5, 11.0) };
        let side = if narrow { 10.0 } else { 20.0 };
        let top = inset.max(0.0) + if narrow { 8.0 } else { 12.0 };
        let compact = view.x < 300.0 || view.y - top < if narrow { 560.0 } else { 470.0 };
        let r = |x0: f32, y0: f32, x1: f32, y1: f32| (Vec2::new(x0, y0), Vec2::new(x1.max(x0 + 1.0), y1.max(y0 + 1.0)));
        let none = r(0.0, 0.0, 0.0, 0.0);
        let mut lay = Layout { view, narrow, compact, big, text, small, a: None, b: None, c: none, tabs: [none; 6], play: none, again: none, swap: [none; 2] };
        if compact {
            lay.c = r(side, top, view.x - side, view.y - 6.0);
            return lay;
        }
        let bh = if narrow { 24.0 } else { 26.0 };
        // chart (a): its plot from x0 to x1, the pivot a unit of x above it and the title above that
        let spinner = |x0: f32, x1: f32, y0: f32, y1: f32| {
            let unit = (x1 - x0) / (2.0 * A_RANGE) as f32;
            r(x0, y0 + 24.0 + 2.0 * unit, x1, y1)
        };
        if narrow {
            let h_top = ((view.y - top) * 0.36).clamp(180.0, 330.0);
            if spinner_above {
                lay.a = Some(spinner(side + 36.0, view.x - side - 36.0, top, top + h_top - 34.0));
            } else {
                lay.b = Some(r(side + 42.0, top + 44.0, view.x - side - 10.0, top + h_top - 34.0));
            }
            let row = top + h_top;
            let one = plot::even_row(3, side, view.x - side, row, bh, 5.0);
            let two = plot::even_row(3, side, view.x - side, row + bh + 4.0, bh, 5.0);
            let three = plot::even_row(4, side, view.x - side, row + 2.0 * (bh + 4.0), bh, 5.0);
            for (k, t) in one.iter().chain(two.iter()).enumerate().take(6) {
                lay.tabs[k] = *t;
            }
            if let [s0, s1, play, again] = three[..] {
                lay.swap = [s0, s1];
                lay.play = play;
                lay.again = again;
            }
            lay.c = r(side, row + 3.0 * (bh + 4.0) + 6.0, view.x - side, view.y - 6.0);
        } else {
            let h_top = ((view.y - top) * 0.45).clamp(260.0, 470.0);
            let mid = view.x * 0.5;
            lay.a = Some(spinner(side + 40.0, mid - 50.0, top, top + h_top - 36.0));
            lay.b = Some(r(mid + 52.0, top + 44.0, view.x - side - 12.0, top + h_top - 36.0));
            let row = top + h_top;
            let buttons = 210.0f32.min(view.x * 0.25);
            let tabs = plot::even_row(6, side, view.x - side - buttons - 14.0, row, bh, 6.0);
            for (k, t) in tabs.iter().enumerate().take(6) {
                lay.tabs[k] = *t;
            }
            let pair = plot::even_row(2, view.x - side - buttons, view.x - side, row, bh, 6.0);
            if let [play, again] = pair[..] {
                lay.play = play;
                lay.again = again;
            }
            lay.c = r(side, row + bh + 10.0, view.x - side, view.y - 10.0);
        }
        lay
    }
}

/// The plots of a view inside the views' region: one, or two side by side (one above
/// the other where the region is narrow), each with room round it for its title, axes
/// and names. `right` is the room one needs at its right (a scale of counts).
fn view_plots(lens: Lens, (min, max): Rect, narrow: bool) -> (Rect, Option<Rect>) {
    let two = matches!(lens, Lens::Averages | Lens::Tails | Lens::Largest);
    // (a phone's pair of charts has no names over their y axes: only a title)
    let (left, below, above) = (if narrow { 40.0 } else { 46.0 }, 36.0, if narrow && two { 30.0 } else { 46.0 });
    let r = |x0: f32, y0: f32, x1: f32, y1: f32| (Vec2::new(x0, y0), Vec2::new(x1.max(x0 + 1.0), y1.max(y0 + 1.0)));
    let one = |x0: f32, x1: f32, y0: f32, y1: f32, right: f32| r(x0 + left, y0 + above, x1 - right, y1 - below);
    if !two {
        let right = if narrow { 10.0 } else { 16.0 };
        return (one(min.x, max.x, min.y, max.y, right), None);
    }
    // the bars of the largest values need room for their names at the left
    let first_left = if lens == Lens::Largest { if narrow { 56.0 } else { 76.0 } } else { 0.0 };
    if max.x - min.x >= 560.0 {
        let mid = 0.5 * (min.x + max.x);
        let a = one(min.x + first_left, mid - 14.0, min.y, max.y, 10.0);
        let b = one(mid + 14.0, max.x, min.y, max.y, 12.0);
        (a, Some(b))
    } else {
        let mid = 0.5 * (min.y + max.y);
        let a = one(min.x + first_left, max.x, min.y, mid, 8.0);
        let b = one(min.x, max.x, mid, max.y, 8.0);
        (a, Some(b))
    }
}

// ----- the scene -------------------------------------------------------------------------

impl Scene for HeavyTails {
    fn view(&self) -> View {
        View::Flat { center: Vec2::ZERO, half_height: 1.0 }
    }

    fn settings(&self, s: &mut ViewSettings) {
        s.grid = false;
        s.bloom = s.bloom.min(0.2);
    }

    fn animated(&self) -> bool {
        self.look.moving || self.spin.playing || self.tails_film.playing || self.sim.busy(self.lens, self.runs()) || self.dragging
    }

    /// A link may name one of the things to try: `try=3` opens the fourth as its button
    /// sets it up (and `fit=log-normal` tries the estimates on the log-normal).
    fn open_link(&mut self, state: &str) {
        let k = state.split('&').find_map(|part| part.strip_prefix("try=")).and_then(|k| k.parse::<usize>().ok());
        if let Some(k) = k.filter(|&k| k < TRIALS.len()) {
            self.set_up(k);
        }
        if state.split('&').any(|part| part == "fit=log-normal") {
            self.fitted = Fitted::LogNormal;
            self.refresh();
        }
    }

    fn pointer_hint(&self) -> Option<&'static str> {
        Some(r"green dot on the tails chart: drag to change $\alpha$    white dot (already past $c$): drag $c$    buttons over the picture: click")
    }

    fn ui(&mut self, ui: &mut egui::Ui, _: &Gfx) {
        ui::note(
            ui,
            r"For a bell, a value ten standard deviations from the middle has a chance of about $1.5 \times 10^{-23}$: in practice, never. For the distributions here the far values are rare, but not rare enough to be ignored: they decide the mean, the variance, and what a sum looks like. Two of them: the Cauchy, made by a spinner; and the Pareto, whose chance of exceeding $x$ falls as a power of $x$, a straight line on logarithmic axes, where an exponential's and a bell's curves dive away. Below, one of six views, chosen by the buttons over it. Every sample on the screen is simulated.",
        );

        ui::section(ui, "Things to try");
        for (k, trial) in TRIALS.iter().enumerate() {
            if ui::experiment(ui, trial.button, trial.caption) {
                self.set_up(k);
            }
        }

        ui::section(ui, "The Pareto's tail");
        let mut alpha = self.alpha as f32;
        if ui::slider(ui, r"tail index $\alpha$", &mut alpha, ALPHA_RANGE[0] as f32..=ALPHA_RANGE[1] as f32) {
            self.alpha = alpha as f64;
        }
        ui::note(
            ui,
            r"The library's convention: $P(X > x) = (x_m/x)^\alpha$ for $x \ge x_m$, here with the least value $x_m = 1$ (SciPy's pareto with $b = \alpha$). Some books write it for $X - x_m$ instead, from 0 (the Lomax). Or drag the green dot on the tails chart.",
        );

        ui::section(ui, "The view below");
        let mut k = Lens::ALL.iter().position(|&l| l == self.lens).unwrap_or(0);
        let words = Lens::ALL.map(Lens::word);
        if ui::choice(ui, &words, &mut k) {
            self.lens = Lens::ALL[k];
        }
        match self.lens {
            Lens::Averages => {
                ui::checkbox(ui, &mut self.many, "forty runs at once");
                ui::note(ui, "Without it, only the spinner's own hits: their running mean and median as they come.");
            }
            Lens::Excess => {
                let mut c = self.c as f32;
                if ui::slider(ui, "the level $c$ already passed", &mut c, C_RANGE[0] as f32..=C_RANGE[1] as f32) {
                    self.c = c as f64;
                }
            }
            Lens::Fit => {
                let mut k = (self.fitted == Fitted::LogNormal) as usize;
                if ui::choice(ui, &["Pareto draws", "log-normal draws"], &mut k) {
                    self.fitted = if k == 1 { Fitted::LogNormal } else { Fitted::Pareto };
                }
                ui::note(ui, r"The log-normal: $\ln X$ normal with mean $-2$ and spread 2, only its values above 1 kept.");
            }
            _ => {}
        }
        ui.horizontal(|ui| {
            let word = self.film().map(|film| film.word());
            if let Some(word) = word {
                if ui.button(word).clicked() {
                    if let Some(film) = self.film() {
                        film.click();
                    }
                }
            }
            if ui.button("new draws").clicked() {
                self.redraw();
            }
        });
        self.refresh();

        ui::section(ui, "Reading the picture");
        ui::key(
            ui,
            &[
                (TRUTH, r"green: the distributions themselves: the Cauchy's density; the Pareto's chance of exceeding $x$; curves worked out exactly"),
                (BELLC, r"purple: a bell. With the Cauchy's quartiles at the top left and in the averages; elsewhere the size $|Z|$ of a standard bell number"),
                (EXPO, "blue: the exponential of mean 1 (in the three tails, $\\alpha = 3$)"),
                (DATA, "cyan: draws: the spinner's hits, a sample's values"),
                (ESTIMATE, r"yellow: running means; the most likely $\alpha$"),
                (OTHER, r"orange: running medians; the line fitted through a sample's dots (in the three tails, $\alpha = 0.8$)"),
                (ALARM, "pink: the largest value of a sum"),
            ],
        );

        ui::section(ui, "Words");
        ui::term(ui, "Cauchy distribution:", r"density $1/(\pi(1 + x^2))$ on the whole line. Symmetric about 0, quartiles $\pm 1$, and no mean.");
        ui::term(ui, "Pareto distribution:", r"$P(X > x) = (x_m/x)^\alpha$ for $x \ge x_m$. It has a mean only if $\alpha > 1$, a variance only if $\alpha > 2$.");
        ui::term(ui, r"Tail index $\alpha$:", r"how fast the chance of exceeding $x$ falls: like $x^{-\alpha}$. The smaller, the heavier the tail.");
        ui::term(ui, "Heavy tail:", "a chance of exceeding $x$ that falls more slowly than any exponential: far values rare, but not negligibly so.");
        ui::term(ui, "Logarithmic axes:", r"equal steps for each factor of ten. A power $x^{-\alpha}$ is then a straight line of slope $-\alpha$.");
        ui::term(ui, "Quartiles:", "the values a quarter and three quarters of the way up: the middle half lies between them.");
        ui::term(ui, "Running mean, median:", "the mean or median of the first $n$ draws, as $n$ grows.");
        ui::term(ui, "Scale-free:", r"the same at every scale: given that a Pareto value exceeds $c$, it is a Pareto again from $c$, with the same $\alpha$.");
        ui::term(ui, "Most likely value (maximum likelihood):", "the value of a parameter under which the sample drawn was most probable.");
        ui::term(ui, "$R^2$:", "how close dots lie to the straight line fitted through them: 1 when they lie on it.");

        ui::section(ui, "Numbers");
        self.readouts(ui);
        ui::see_also(
            ui,
            &[
                ("moments", "the balance point a Cauchy does not have"),
                ("lln", "averages that settle, and one that does not"),
                ("clt", "sums that become a bell, when the spread is finite"),
                ("studentt", "Student's $t$, whose one degree of freedom is the Cauchy"),
                ("lognormal", "a tail that can pass for a power"),
            ],
        );
    }

    fn frame(&mut self, f: &mut Frame) {
        hold_batches(f);
        let spinner_above = match self.above {
            Above::Auto => self.lens == Lens::Averages,
            Above::Spinner => true,
            Above::Tails => false,
        };
        let lay = Layout::of(f.view_size(), f.top_inset, spinner_above);
        // (a canvas squeezed to a sliver is one the controls have opened over, on a phone)
        let tiny = lay.view.x < 160.0 || lay.view.y < 160.0;
        let held = self.dragging;
        self.dragging = false;
        if !tiny {
            if !lay.compact {
                self.buttons(f, &lay);
            }
            self.handles(f, &lay);
        }
        self.refresh();
        self.spin.advance(f.dt);
        self.tails_film.advance(f.dt);
        if f.dt > 0.0 {
            let budget = clock::frame_budget(f.real_dt, 0.002);
            self.sim.work(self.lens, self.runs(), &budget);
        }
        let (_, landing) = self.spinner();
        self.sim.hits.count_to(landing.floor() as usize);
        let snap = self.canvas != Some(lay.view);
        if snap && !tiny {
            self.canvas = Some(lay.view);
        }
        self.follow(f.real_dt, snap, held || self.dragging);
        if tiny {
            return;
        }
        if let Some(a) = lay.a {
            self.draw_spinner(f, &lay, a);
        }
        if let Some(b) = lay.b {
            self.draw_tails(f, &lay, b);
        }
        self.draw_view(f, &lay);
    }
}

/// Chart (b)'s ranges by view (log₁₀ of x and of the chance): down to 10⁻⁸ for the tails,
/// closer in for a sample of a hundred.
fn b_goal(lens: Lens) -> ([f64; 2], [f64; 2]) {
    match lens {
        Lens::Fit => ([-0.15, 3.3], [-2.6, 0.15]),
        _ => ([-1.0, 4.0], [-8.0, 0.3]),
    }
}

/// The estimates' chart's range of α.
fn fit_range(alpha: f64, fitted: Fitted) -> [f64; 2] {
    match fitted {
        Fitted::Pareto => [0.45 * alpha, 1.65 * alpha],
        Fitted::LogNormal => [0.3, 1.5],
    }
}

/// How many bins the estimates' chart has across its range.
const FIT_BINS: usize = 40;

/// A histogram of `values` in `bins` bins from `lo` to `hi`, as a density (counts over
/// the number of values and the bin's width), with the counts, and how many fell beyond
/// either end.
fn binned(values: &[f64], lo: f64, hi: f64, bins: usize) -> (Vec<f64>, Vec<u64>, [u64; 2]) {
    let h = st::Histogram::of(values, lo, hi, bins);
    let w = h.width();
    let n = values.len().max(1) as f64;
    let heights = h.counts.iter().map(|&c| c as f64 / (n * w)).collect();
    let counts = h.counts.iter().map(|&c| c as u64).collect();
    let below = values.iter().filter(|&&v| v < lo).count() as u64;
    let above = values.iter().filter(|&&v| v > hi).count() as u64;
    (heights, counts, [below, above])
}

/// y = g(x) across a chart as a dashed line of `n` points, pressed inside it (for a curve
/// that stays inside: a bell under its chart's top).
fn dashed_curve(f: &mut Frame, p: &Plot, kind: u8, n: usize, width: f32, color: Color, g: impl Fn(f64) -> f64) {
    let (lo, hi) = p.rect;
    let n = n.max(2);
    let [a, b] = p.x;
    let pts: Vec<Vec3> = (0..n)
        .map(|i| {
            let x = a + (b - a) * i as f64 / (n - 1) as f64;
            let at = p.at(x, g(x));
            f.hud(if at.is_finite() { at.max(lo).min(hi) } else { Vec2::new(lo.x, hi.y) })
        })
        .collect();
    plot::apart(f, kind, true).polyline(pts, width, color);
}

/// A line between two points of the screen as a thin filled shape (which `eidos motion`
/// does not follow: for what comes and goes many at a time, or jumps by its nature).
fn streak(f: &mut Frame, a: Vec2, b: Vec2, width: f32, color: Color) {
    if !(a.is_finite() && b.is_finite()) || (b - a).length() < 1e-3 {
        return;
    }
    let d = (b - a).normalize_or_zero();
    let n = Vec2::new(-d.y, d.x) * (0.5 * width);
    let c = [a + n, b + n, b - n, a - n].map(|p| f.hud_at(2, p));
    f.dl.tris_alpha.quad(c[0], c[1], c[2], c[3], color);
}

/// A small filled disc on the screen (triangles, as `streak`).
fn blob(f: &mut Frame, at: Vec2, radius: f32, color: Color) {
    if !(at.is_finite() && radius > 0.0) {
        return;
    }
    let c = f.hud_at(2, at);
    let rim: Vec<Vec3> = (0..12).map(|k| f.hud_at(2, at + Vec2::from_angle(k as f32 * TAU / 12.0) * radius)).collect();
    for k in 0..12 {
        f.dl.tris_alpha.tri(c, rim[k], rim[(k + 1) % 12], color);
    }
}

/// A share as a percentage, to `figures` significant figures (markup for a formula).
fn percent(share: f64, figures: usize) -> String {
    format!(r"{}\,\%", num_sig(100.0 * share, figures))
}

/// The needle's angle from the perpendicular to the wall at `t` seconds of the spinner's
/// film, given the angles of the hits: spinning, slowing, onto each next hit's angle
/// while the hits are a quarter of a second or more apart (with half turns more the
/// longer the wait), and on the newest hit's angle when they come faster. Also how much
/// it is to be seen: fading out as the hits come faster than five a second.
fn needle(t: f64, angle: impl Fn(usize) -> f64) -> (f64, f32) {
    let made = spin_place(t).floor().max(0.0) as usize;
    if made >= N_RUN {
        return (angle(N_RUN - 1), 1.0);
    }
    // spinning from the last hit's angle (or from straight at the wall) to the next's
    let from = if made == 0 { 0.0 } else { angle(made - 1) };
    let to = angle(made);
    let (t0, t1) = (spin_time(made as f64 - 1.0), spin_time(made as f64));
    let gap = t1 - t0;
    let seen = ((gap - 0.12) / 0.15).clamp(0.0, 1.0) as f32;
    if gap < 0.25 {
        return (from, seen);
    }
    let u = ((t - t0) / gap).clamp(0.0, 1.0);
    let turns = (gap / 0.4).round().clamp(1.0, 4.0);
    let ease = 1.0 - (1.0 - u).powi(3);
    (from + (to - from + turns * PI64) * ease, seen)
}

impl HeavyTails {
    /// The buttons over the picture.
    fn buttons(&mut self, f: &mut Frame, lay: &Layout) {
        let size = lay.small;
        for (k, lens) in Lens::ALL.into_iter().enumerate() {
            if plot::button(f, lay.tabs[k], lens.word(), size, self.lens == lens) {
                self.lens = lens;
            }
        }
        if let Some(word) = self.film().map(|film| film.word()) {
            if plot::button(f, lay.play, word, size, false) {
                if let Some(film) = self.film() {
                    film.click();
                }
            }
        }
        if plot::button(f, lay.again, "new draws", size, false) {
            self.redraw();
        }
        if lay.narrow {
            let spinner = lay.a.is_some();
            if plot::button(f, lay.swap[0], "spinner", size, spinner) {
                self.above = Above::Spinner;
            }
            if plot::button(f, lay.swap[1], "tails", size, !spinner) {
                self.above = Above::Tails;
            }
        }
    }

    /// Chart (b) as it is drawn now.
    fn b_plot(&self, rect: Rect) -> Plot {
        let g = |i| self.look.get(i);
        Plot::new(rect, [g(G_B_X0), g(G_B_X1)], [g(G_B_Y0), g(G_B_Y1)])
    }

    /// The excess chart: log₁₀ of c from 1 to 100 across, of the expected excess from
    /// 0.005 to 1 000 up.
    fn excess_plot(rect: Rect) -> Plot {
        Plot::new(rect, [0.0, C_RANGE[1].log10()], EXCESS_Y)
    }

    /// The handles: α on the Pareto's line in chart (b), and c (the level already passed)
    /// in chart (b) and on the excess chart.
    fn handles(&mut self, f: &mut Frame, lay: &Layout) {
        let (alpha, c) = (self.look.hand.get(H_ALPHA) as f64, self.look.hand.get(H_C) as f64);
        if let Some(rect) = lay.b {
            let p = self.b_plot(rect);
            // (no α to set for the three tails, nor for the log-normal's draws)
            if self.lens != Lens::Tails && !(self.lens == Lens::Fit && self.fitted == Fitted::LogNormal) {
                if let Some((_, y)) = p.handle(f, 1, 1.0, -alpha, TRUTH) {
                    self.alpha = clean(-y, ALPHA_RANGE, self.alpha);
                    self.dragging = true;
                }
            }
            if self.lens == Lens::Excess {
                if let Some((x, _)) = p.handle(f, 2, c.log10(), 0.0, pal::WHITE) {
                    self.c = clean(10f64.powf(x), C_RANGE, self.c);
                    self.dragging = true;
                }
            }
        }
        if self.lens == Lens::Excess {
            let p = HeavyTails::excess_plot(view_plots(self.lens, lay.c, lay.narrow).0);
            if let Some((x, _)) = p.handle(f, 3, c.log10(), p.y[0], pal::WHITE) {
                self.c = clean(10f64.powf(x), C_RANGE, self.c);
                self.dragging = true;
            }
        }
    }

    /// Where the picture's numbers are going.
    fn goals(&self) -> Vec<f32> {
        let mut g = vec![0.0f32; G_LEN];
        let (_, landing) = self.spinner();
        let most = self.sim.hits.heights(landing).into_iter().fold(0.0, f64::max);
        g[G_A_TOP] = (1.12 * most).clamp(0.36, 2.4) as f32;
        let ([x0, x1], [y0, y1]) = b_goal(self.lens);
        (g[G_B_X0], g[G_B_X1], g[G_B_Y0], g[G_B_Y1]) = (x0 as f32, x1 as f32, y0 as f32, y1 as f32);
        let (sums, _, _) = binned(&self.sim.largest.scaled, SUM_RANGE[0], SUM_RANGE[1], ((SUM_RANGE[1] - SUM_RANGE[0]) / SUM_BIN) as usize);
        g[G_SUM_TOP] = (1.15 * sums.iter().copied().fold(0.0, f64::max)).max(0.06) as f32;
        let [lo, hi] = fit_range(self.alpha, self.fitted);
        let fit = &self.sim.fit;
        let tall = [fit.many.iter().map(|e| e.mle).collect::<Vec<_>>(), fit.many.iter().map(|e| e.line).collect::<Vec<_>>()]
            .iter()
            .map(|v| binned(v, lo, hi, FIT_BINS).0.into_iter().fold(0.0, f64::max))
            .fold(0.0, f64::max);
        g[G_FIT_TOP] = (1.15 * tall).max(0.5 / (hi - lo)) as f32;
        (g[G_FIT_X0], g[G_FIT_X1]) = (lo as f32, hi as f32);
        g
    }

    /// The picture's numbers `dt` seconds nearer to where they are going (at once in a
    /// new window, and α and c at once while the hand drags them).
    fn follow(&mut self, dt: f32, snap: bool, held: bool) {
        let goal = self.goals();
        self.look.goal = goal.clone();
        let hand = [self.alpha as f32, self.c as f32];
        let mut moving = false;
        if snap || self.look.glide.shown.len() != goal.len() {
            self.look.glide.snap(&goal);
        } else {
            moving |= self.look.glide.follow(&goal, dt, false);
        }
        if snap || held || self.look.hand.shown.len() != hand.len() {
            self.look.hand.snap(&hand);
        } else {
            moving |= self.look.hand.follow(&hand, dt, false);
        }
        self.look.moving = moving || self.look.labels.iter().any(|l| l.gliding());
    }

    /// The numbers in the panel.
    fn readouts(&self, ui: &mut egui::Ui) {
        let a = self.alpha;
        let law = pareto(a);
        let dollars = |s: String| format!("${s}$");
        ui::readout(ui, r"tail index $\alpha$", dollars(num_short(a, 3)));
        ui::readout(ui, "the Pareto's mean", Law::mean(&law).map_or(r"none: $\alpha \le 1$".to_string(), |m| dollars(num_sig(m, 3))));
        ui::readout(
            ui,
            "its variance",
            Law::variance(&law).map_or(if a > 1.0 { r"infinite: $\alpha \le 2$" } else { "none" }.to_string(), |v| dollars(num_sig(v, 3))),
        );
        ui::readout(ui, "its median", dollars(num_sig(Law::median(&law), 3)));
        ui::readout(ui, "chance of exceeding 100", dollars(num_sig(Law::survival(&law, 100.0), 3)));
        ui::readout(ui, "the largest fifth holds", Tail::Pareto(a).top_share(FIFTH).map_or("no share: no mean".to_string(), |s| dollars(percent(s, 3))));
        let sim = &self.sim;
        match self.lens {
            Lens::Averages => {
                let (made, _) = self.spinner();
                ui::readout(ui, "the spinner's hits", num_count(made));
                let landed = sim.hits.counted.max(1) as f64;
                let out = sim.hits.beyond[0] + sim.hits.beyond[1];
                ui::readout(ui, r"of those landed, beyond $\pm 8$", dollars(format!("{} ({})", num_count(out), percent(out as f64 / landed, 2))));
            }
            Lens::Largest => {
                for (i, src) in LARGEST_SRCS.iter().enumerate() {
                    if let Some(s) = sim.largest.typical(i) {
                        ui::readout(ui, &format!("largest's share, typically: {}", src_name(*src)), dollars(percent(s, 2)));
                    }
                }
                if let Some(most) = sim.largest.most_of(LARGEST_SRCS.len() - 1) {
                    ui::readout(ui, r"$\alpha = 0.8$: sums the largest is most of", dollars(percent(most, 2)));
                }
                if let Some((above, below)) = beyond_bell(&sim.largest.scaled, 3.0) {
                    ui::readout(ui, "sums 3 standard deviations above the bell's middle", dollars(percent(above, 2)));
                    ui::readout(ui, "... and below it", dollars(percent(below, 2)));
                }
                ui::readout(ui, "sums measured", num_count(sim.largest.shares.iter().map(Vec::len).sum::<usize>()));
            }
            Lens::Shares => {
                ui::readout(ui, "in these 1 000 draws the largest fifth holds", dollars(percent(sim.lorenz.sample_top(), 3)));
                if !sim.lorenz.tops.is_empty() {
                    ui::readout(ui, "typically, in samples of 1 000", dollars(percent(st::median(&sim.lorenz.tops), 3)));
                }
            }
            Lens::Excess => {
                let c = self.c;
                ui::readout(ui, "the level $c$", dollars(num_sig(c, 3)));
                let show = |v: Option<f64>| v.map_or("infinite".to_string(), |v| dollars(num_sig(v, 3)));
                ui::readout(ui, r"Pareto: $E[X \mid X > c]$", show(Tail::Pareto(a).excess(c).map(|e| e + c)));
                ui::readout(ui, r"Pareto: $E[X - c \mid X > c]$", show(Tail::Pareto(a).excess(c)));
                ui::readout(ui, r"exponential: $E[X - c \mid X > c]$", show(Tail::Exponential.excess(c)));
                ui::readout(ui, r"$|Z|$: $E[X - c \mid X > c]$", show(Tail::BellSize.excess(c)));
            }
            Lens::Fit => {
                let e = sim.fit.est;
                ui::readout(ui, r"most likely $\alpha$", dollars(num_sig(e.mle, 3)));
                ui::readout(ui, r"$\alpha$ from the line", dollars(num_sig(e.line, 3)));
                ui::readout(ui, "$R^2$ of the line", dollars(num_sig(e.r2, 3)));
                if let Some((m, l)) = sim.fit.errors() {
                    ui::readout(ui, "typical error: most likely", dollars(num_sig(m, 2)));
                    ui::readout(ui, "typical error: the line", dollars(num_sig(l, 2)));
                }
                if let Some(r2) = sim.fit.typical_r2() {
                    ui::readout(ui, "typical $R^2$", dollars(num_sig(r2, 3)));
                }
                ui::readout(ui, "samples measured", num_count(sim.fit.many.len()));
            }
            Lens::Tails => {
                let k = sim.marks.len() - 1;
                for (g, &a) in TAIL_ALPHAS.iter().enumerate() {
                    if let Some(m) = sim.tails.groups[g][0].means.get(k) {
                        ui::readout(ui, &format!(r"$\alpha = {}$: mean of 10 000 draws", num_short(a, 2)), dollars(num_sig(*m, 3)));
                    }
                }
            }
        }
    }
}

/// A law's name as a label gives it.
fn src_name(src: Src) -> String {
    match src {
        Src::Cauchy => "Cauchy".into(),
        Src::Bell => "bell".into(),
        Src::BellSize => "$|Z|$".into(),
        Src::Exponential => "exponential".into(),
        Src::Pareto(a) => format!(r"$\alpha = {}$", num_short(a, 2)),
        Src::LogNormalAbove => "log-normal".into(),
    }
}

// ----- drawing ---------------------------------------------------------------------------

impl HeavyTails {
    /// Chart (a): the spinner, its hits falling into the histogram, the Cauchy's density
    /// and the bell with its quartiles.
    fn draw_spinner(&mut self, f: &mut Frame, lay: &Layout, rect: Rect) {
        let top = self.look.get(G_A_TOP);
        let p = Plot::new(rect, [-A_RANGE, A_RANGE], [0.0, top]);
        if p.tiny() {
            return;
        }
        let (size, small) = (lay.text, lay.small);
        let unit = p.width() / (2.0 * A_RANGE) as f32;
        let wall = rect.0.y;
        let pivot = Vec2::new(p.px_x(0.0), wall - unit);
        p.backing(f, 40.0, 38.0, 2.0 * unit + 26.0, 40.0);
        let t = self.spin_t();
        let (made, landing) = self.spinner();
        let hits = &self.sim.hits;
        // the bars, and a scale of counts once there are some tens
        let heights = hits.heights(landing);
        let fits = p.histogram(f, -A_RANGE, A_BIN, &heights, &hits.bins, DATA.a(0.42), small);
        if !fits && landing >= 30.0 {
            p.count_scale(f, SCALE, 1.0 / (landing * A_BIN), small);
        }
        // the curves
        p.density(f, CURVES, |x| Law::density(&cauchy(), x), None, 2.2, TRUTH, Color::CLEAR);
        dashed_curve(f, &p, CURVES, 160, 1.6, BELLC, |x| Law::density(&bell(), x));
        // the wall, the perpendicular from the pivot to it, its length
        plot::line_of(f, AXES, Vec2::new(rect.0.x, wall), Vec2::new(rect.1.x, wall), 2.0, pal::DIM.mix(pal::TEXT, 0.3));
        f.text_px(Vec2::new(rect.0.x + 2.0, wall - 3.0), "the wall", small, pal::DIM, Align2::LEFT_BOTTOM);
        plot::dashed_of(f, MARKS, pivot, Vec2::new(pivot.x, wall), 1.0, pal::DIM.a(0.8));
        f.text_px(Vec2::new(pivot.x - 4.0, wall - 0.5 * unit), "1", small, pal::DIM, Align2::RIGHT_CENTER);
        // the needle, spinning to each hit's angle, and the angle from the perpendicular
        let (phi, seen) = needle(t, |k| hits.angle(k));
        let dir = |a: f64| Vec2::new(a.sin() as f32, a.cos() as f32);
        let reach = 0.85 * unit;
        if seen > 0.0 {
            streak(f, pivot - dir(phi) * reach, pivot + dir(phi) * reach, 3.0, pal::WHITE.a(0.9 * seen));
            let psi = phi - PI64 * (phi / PI64).round();
            let r = 0.45 * unit;
            for i in 0..12 {
                let (a, b) = (psi * i as f64 / 12.0, psi * (i + 1) as f64 / 12.0);
                streak(f, pivot + dir(a) * r, pivot + dir(b) * r, 1.2, pal::YELLOW.a(0.7 * seen));
            }
        }
        blob(f, pivot, 3.5, pal::WHITE);
        // the newest hits' lines to the wall, fading
        let mut k = made;
        let mut shown = 0;
        while k > 0 && shown < 40 {
            k -= 1;
            let age = t - spin_time(k as f64);
            // (a hit that came alone, after a spin, keeps its line longer)
            let alone = spin_time(k as f64) - spin_time(k as f64 - 1.0) > 0.25;
            let span = if alone { 0.7 } else { 0.3 };
            if age > 0.7 {
                break;
            }
            if age > span {
                continue;
            }
            let x = hits.x[k];
            let mut end = Vec2::new(p.px_x(x), wall);
            if x.is_nan() || x.abs() > A_RANGE {
                // (out through the chart's side)
                let edge = if x < 0.0 { rect.0.x } else { rect.1.x };
                let s = ((edge - pivot.x) / (end.x - pivot.x)).clamp(0.0, 1.0);
                end = pivot + (end - pivot) * s;
            }
            let fade = (1.0 - age / span).clamp(0.0, 1.0) as f32;
            streak(f, pivot, end, 1.3, DATA.a(fade * if alone { 0.9 } else { 0.35 }));
            shown += 1;
        }
        // the hits falling from the wall into their bars
        let mut k = made;
        let mut shown = 0;
        while k > 0 && shown < 60 {
            k -= 1;
            let fall = (t - spin_time(k as f64)) / FLIGHT;
            if fall >= 1.0 {
                break;
            }
            let x = hits.x[k];
            if let Some(i) = Hits::bin(x) {
                let ground = p.px_y(heights[i].min(top));
                let y = wall + (ground - wall) * (fall * fall).clamp(0.0, 1.0) as f32;
                blob(f, Vec2::new(p.px_x(x), y), 3.0, DATA);
                shown += 1;
            }
        }
        // those that missed the chart, counted at its ends
        for (side, n) in hits.beyond.iter().enumerate() {
            if *n > 0 {
                let (at, align, text) = if side == 0 {
                    (Vec2::new(rect.0.x + 4.0, wall + 4.0), Align2::LEFT_TOP, format!("$\\leftarrow$ {} beyond", num_count(*n)))
                } else {
                    (Vec2::new(rect.1.x - 4.0, wall + 4.0), Align2::RIGHT_TOP, format!("{} beyond $\\to$", num_count(*n)))
                };
                f.text_px(at, text, small, pal::TEXT.a(0.8), align);
            }
        }
        // the title, axes and names
        f.text_px(Vec2::new(rect.0.x - 30.0, pivot.y - unit - 4.0), "A needle spun at distance 1 from a wall", size, pal::TEXT, Align2::LEFT_BOTTOM);
        let goal_top = self.look.goal(G_A_TOP);
        self.look.axes[AX_A_X].x(f, &p, p.x, r"where the needle's line meets the wall: $x = \tan\theta$", small);
        self.look.axes[AX_A_Y].y(f, &p, [0.0, goal_top], "", small);
        let cauchy_at = p.at(1.5, Law::density(&cauchy(), 1.5));
        let bell_at = p.at(-2.6, Law::density(&bell(), -2.6));
        let newest = made.checked_sub(1).filter(|_| seen > 0.5).map(|k| {
            let x = hits.x[k];
            let deg = hits.angle(k).to_degrees();
            (Vec2::new(pivot.x, wall), format!(r"newest: $\theta = {}^\circ$, $x = \tan\theta = {}$", num(deg, 0), num_sig(x, 3)))
        });
        let (hit_at, hit_text) = newest.unwrap_or((Vec2::NAN, String::new()));
        let labels = vec![
            Label::new(hit_at + Vec2::new(0.0, 16.0), Align2::CENTER_TOP, hit_text, DATA.mix(pal::WHITE, 0.3)).key("hit"),
            Label::new(cauchy_at + Vec2::new(6.0, -4.0), Align2::LEFT_BOTTOM, r"Cauchy: $1/(\pi(1 + x^2))$", TRUTH).or(cauchy_at + Vec2::new(6.0, 4.0), Align2::LEFT_TOP).leader(cauchy_at),
            Label::new(bell_at + Vec2::new(-6.0, -4.0), Align2::RIGHT_BOTTOM, r"bell, same quartiles $\pm 1$", BELLC).or(bell_at + Vec2::new(-6.0, 4.0), Align2::RIGHT_TOP).leader(bell_at),
        ];
        self.look.labels[L_A].place(f, p.rect, small, LEAD_A, labels);
    }

    /// Chart (b): the chance of exceeding x on logarithmic axes.
    fn draw_tails(&mut self, f: &mut Frame, lay: &Layout, rect: Rect) {
        let p = self.b_plot(rect);
        if p.tiny() {
            return;
        }
        let (size, small) = (lay.text, lay.small);
        p.backing(f, 46.0, 38.0, 46.0, 12.0);
        p.title(f, r"The chance of exceeding $x$, on logarithmic axes", size);
        let ([gx0, gx1], [gy0, gy1]) = b_goal(self.lens);
        self.look.axes[AX_B_X].log_x(f, &p, [gx0, gx1], "$x$", small);
        self.look.axes[AX_B_Y].log_y(f, &p, [gy0, gy1], r"$P(X > x)$", small);
        let alpha = self.look.hand.get(H_ALPHA) as f64;
        let c = self.look.hand.get(H_C) as f64;
        let [x0, x1] = p.x;
        let along = move |g: &dyn Fn(f64) -> f64| -> Vec<(f64, f64)> {
            (0..=400)
                .map(|i| {
                    let lx = x0 + (x1 - x0) * i as f64 / 400.0;
                    (lx, g(10f64.powf(lx)))
                })
                .collect()
        };
        // a point on a curve (log₁₀ of x and of the chance) for a label to name
        let on = |lx: f64, ly: f64| p.at(lx, ly);
        let mut labels: Vec<Label> = Vec::new();
        match self.lens {
            Lens::Tails => {
                let words = [r"$\alpha = 3$: a mean and a variance", r"$\alpha = 1.5$: a mean, no variance", r"$\alpha = 0.8$: neither"];
                for (g, &a) in TAIL_ALPHAS.iter().enumerate() {
                    p.path_even(f, B_CURVES, along(&|x| Tail::Pareto(a).log_survival(x)), 240, 2.2, TAIL_COLORS[g]);
                    let lx = [1.9, 2.6, 2.9][g];
                    let at = on(lx, -a * lx);
                    labels.push(Label::new(at + Vec2::new(6.0, -4.0), Align2::LEFT_BOTTOM, words[g], TAIL_COLORS[g]).or(at + Vec2::new(-6.0, 4.0), Align2::RIGHT_TOP).leader(at));
                }
            }
            _ => {
                // (faint behind what given X > c does to them; away while a sample is fitted)
                let faint = match self.lens {
                    Lens::Excess => 0.3,
                    Lens::Fit => 0.0,
                    _ => 1.0,
                };
                p.path_even(f, B_CURVES, along(&|x| Tail::BellSize.log_survival(x)), 240, 1.8, BELLC.a(faint));
                p.path_even(f, B_CURVES, along(&|x| Tail::Exponential.log_survival(x)), 240, 1.8, EXPO.a(faint));
                p.path_even(f, B_CURVES, along(&|x| Tail::Pareto(alpha).log_survival(x)), 240, 2.6, TRUTH.a(faint));
                if faint == 1.0 {
                    // (on the line where it is inside the chart, whatever α)
                    let lx = (2.2f64).min(x1 - 0.8).min((-p.y[0] - 0.8) / alpha.max(0.1));
                    let at = on(lx, -alpha * lx);
                    labels.push(
                        Label::new(at + Vec2::new(6.0, -4.0), Align2::LEFT_BOTTOM, format!(r"Pareto: $x^{{-\alpha}}$, $\alpha = {}$", num_short(alpha, 3)), TRUTH)
                            .key("pareto")
                            .or(at + Vec2::new(-6.0, 4.0), Align2::RIGHT_TOP)
                            .leader(at),
                    );
                    // (each named where it passes one in a thousand)
                    let ex = 1000f64.ln();
                    let at = on(ex.log10(), -3.0);
                    labels.push(Label::new(at + Vec2::new(8.0, 0.0), Align2::LEFT_CENTER, r"exponential: $e^{-x}$", EXPO).or(at + Vec2::new(-8.0, 0.0), Align2::RIGHT_CENTER).leader(at));
                    let bx = normal_quantile(1.0 - 0.0005);
                    let at = on(bx.log10(), -3.0);
                    labels.push(Label::new(at + Vec2::new(-8.0, 0.0), Align2::RIGHT_CENTER, r"bell: $P(|Z| > x)$", BELLC).or(at + Vec2::new(8.0, 0.0), Align2::LEFT_CENTER).leader(at));
                }
            }
        }
        match self.lens {
            Lens::Excess => {
                // given X > c: each law's chance of exceeding x, from 1 at c
                let lc = c.log10();
                let from = |g: &dyn Fn(f64) -> f64| along(&|x: f64| if x <= c { 0.0 } else { g(x) });
                p.path_even(f, C_CURVES, from(&|x| Tail::BellSize.log_survival(x) - Tail::BellSize.log_survival(c)), 240, 2.0, BELLC);
                p.path_even(f, C_CURVES, from(&|x| -(x - c) * std::f64::consts::LOG10_E), 240, 2.0, EXPO);
                p.path_even(f, C_CURVES, from(&|x| -alpha * (x / c).log10()), 240, 2.6, TRUTH);
                let lx = (lc + 1.2).min(x1 - 0.3);
                let at = on(lx, -alpha * (lx - lc));
                labels.push(
                    Label::new(at + Vec2::new(6.0, -4.0), Align2::LEFT_BOTTOM, r"given $X > c$: the same line, from $c$", TRUTH)
                        .key("given")
                        .or(at + Vec2::new(-6.0, 4.0), Align2::RIGHT_TOP)
                        .leader(at),
                );
                let at = on(lc, 0.0);
                labels.push(Label::new(at + Vec2::new(8.0, 6.0), Align2::LEFT_TOP, format!("$c = {}$", num_short(c, 3)), pal::WHITE).key("c").leader(at));
            }
            Lens::Fit => {
                let fit = &self.sim.fit;
                let sample = fit.sample_for(alpha);
                let n = sample.len();
                let dots: Vec<(f64, f64)> = sample.iter().enumerate().map(|(i, x)| (x.log10(), plotting(i, n).log10())).collect();
                if self.fitted == Fitted::LogNormal {
                    let ln = lognormal();
                    let s1 = Law::survival(&ln, 1.0);
                    p.path_even(f, C_CURVES, along(&|x: f64| if x <= 1.0 { 0.0 } else { (Law::survival(&ln, x) / s1).log10() }), 240, 1.4, TRUTH.a(0.8));
                    let lx = 1.6f64.min(x1 - 0.3);
                    let ly = (Law::survival(&ln, 10f64.powf(lx)) / s1).log10();
                    let at = on(lx, ly);
                    labels.push(Label::new(at + Vec2::new(-6.0, 4.0), Align2::RIGHT_TOP, "the log-normal's own curve: it bends", TRUTH).key("truth").or(at + Vec2::new(6.0, -4.0), Align2::LEFT_BOTTOM).leader(at));
                } else {
                    p.path_even(f, C_CURVES, along(&|x| Tail::Pareto(alpha).log_survival(x)), 240, 1.4, TRUTH.a(0.8));
                    // (on the line where it is inside the chart, whatever α)
                    let lx = 1.1f64.min(x1 - 0.3).min((-p.y[0] - 0.4) / alpha.max(0.1));
                    let at = on(lx, -alpha * lx);
                    labels.push(
                        Label::new(at + Vec2::new(6.0, -4.0), Align2::LEFT_BOTTOM, format!(r"the truth: $\alpha = {}$", num_short(alpha, 3)), TRUTH)
                            .key("truth")
                            .or(at + Vec2::new(-6.0, 4.0), Align2::RIGHT_TOP)
                            .leader(at),
                    );
                }
                p.dots(f, 0, &dots, 5.0, DATA);
                // the two fitted lines, from x = 1 to where they leave the chart
                let e = estimate(&sample);
                let mle = |lx: f64| -e.mle * lx;
                let line = |lx: f64| e.intercept / std::f64::consts::LN_10 - e.line * lx;
                for (k, g) in [(0, &mle as &dyn Fn(f64) -> f64), (1, &line)] {
                    let ends = plot::clip(&[p.at(0.0, g(0.0)), p.at(x1, g(x1))], p.rect);
                    let (a, b, seen) = match ends[..] {
                        [a, b] if a.is_finite() && b.is_finite() => (a, b, 1.0),
                        _ => (p.rect.0, p.rect.0, 0.0),
                    };
                    if k == 0 {
                        plot::line_of(f, FITS, a, b, 2.0, ESTIMATE.a(seen));
                    } else {
                        plot::dashed_of(f, FITS, a, b, 2.0, OTHER.a(seen));
                    }
                }
                let at = on(0.9, mle(0.9));
                labels.push(
                    Label::new(at + Vec2::new(-6.0, 4.0), Align2::RIGHT_TOP, format!(r"most likely: $\hat\alpha = {}$", num_sig(e.mle, 3)), ESTIMATE)
                        .key("mle")
                        .or(at + Vec2::new(6.0, -4.0), Align2::LEFT_BOTTOM)
                        .leader(at),
                );
                let at = on(0.35, line(0.35));
                labels.push(
                    Label::new(at + Vec2::new(6.0, -4.0), Align2::LEFT_BOTTOM, format!(r"line through the dots: ${}$", num_sig(e.line, 3)), OTHER)
                        .key("line")
                        .or(at + Vec2::new(-6.0, 4.0), Align2::RIGHT_TOP)
                        .leader(at),
                );
            }
            _ => {}
        }
        self.look.labels[L_B].place(f, p.rect, small, LEAD_B, labels);
    }

    /// Chart (c): the view chosen.
    fn draw_view(&mut self, f: &mut Frame, lay: &Layout) {
        let (first, second) = view_plots(self.lens, lay.c, lay.narrow);
        match (self.lens, second) {
            (Lens::Averages, Some(second)) => self.draw_averages(f, lay, first, second),
            (Lens::Tails, Some(second)) => self.draw_tail_runs(f, lay, first, second),
            (Lens::Largest, Some(second)) => self.draw_largest(f, lay, first, second),
            (Lens::Shares, _) => self.draw_shares(f, lay, first),
            (Lens::Excess, _) => self.draw_excess(f, lay, first),
            (Lens::Fit, _) => self.draw_fit(f, lay, first),
            _ => {}
        }
    }
}

/// A run's track as points for a chart on a logarithmic axis of draws: (log₁₀ n, value)
/// at every checkpoint, those not yet reached not a number (so that the list keeps its
/// length), and `log` for a logarithmic axis of values too.
fn track(marks: &[usize], values: &[f64], log: bool) -> Vec<(f64, f64)> {
    marks
        .iter()
        .enumerate()
        .map(|(k, &n)| {
            let v = values.get(k).copied().unwrap_or(f64::NAN);
            let v = if log { if v > 0.0 { v.log10() } else { f64::NAN } } else { v };
            ((n as f64).log10(), v)
        })
        .collect()
}

/// log₁₀ of the count of draws at a fractional place among the checkpoints.
fn log_at(marks: &[usize], place: f64) -> f64 {
    if marks.is_empty() || place.is_nan() || place < 0.0 {
        return 0.0;
    }
    let i = (place.floor() as usize).min(marks.len() - 1);
    let j = (i + 1).min(marks.len() - 1);
    let (a, b) = ((marks[i] as f64).log10(), (marks[j] as f64).log10());
    a + (b - a) * (place - i as f64).clamp(0.0, 1.0)
}

/// A track's value at a fractional place among its points.
fn track_at(points: &[(f64, f64)], at: f64) -> Option<(f64, f64)> {
    if points.is_empty() || at.is_nan() || at < 0.0 {
        return None;
    }
    let i = (at.floor() as usize).min(points.len() - 1);
    let j = (i + 1).min(points.len() - 1);
    let t = at - i as f64;
    let (a, b) = (points[i], points[j]);
    let v = (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t);
    (v.0.is_finite() && v.1.is_finite()).then_some(v)
}

impl HeavyTails {
    /// The averages: for the Cauchy and for the bell with its quartiles, the running mean
    /// and median of the spinner's run (bold); with the forty runs, the middle half of
    /// their means and of their medians as bands, and a few of their means.
    fn draw_averages(&mut self, f: &mut Frame, lay: &Layout, first: Rect, second: Rect) {
        let (size, small) = (lay.text, lay.small);
        let marks = &self.sim.marks;
        let reached = spin_place(self.spin_t());
        let film = place_of(marks, reached);
        let markers = [marks.iter().position(|&m| m == 100), Some(marks.len() - 1)];
        for (side, rect) in [(0usize, first), (1, second)] {
            let p = Plot::new(rect, [0.0, 4.0], [-4.0, 4.0]);
            if p.tiny() {
                continue;
            }
            p.backing(f, 46.0, 38.0, 46.0, 12.0);
            p.title(f, if side == 0 { "Cauchy: running mean and median" } else { "Bell with the same quartiles" }, size);
            let (ax, ay) = if side == 0 { (AX_C_X, AX_C_Y) } else { (AX_D_X, AX_D_Y) };
            self.look.axes[ax].log_x(f, &p, [0.0, 4.0], "draws $n$", small);
            self.look.axes[ay].y(f, &p, [-4.0, 4.0], "", small);
            p.hline(f, MARKS, 0.0, 1.0, TRUTH.a(0.7), true);
            let runs = &self.sim.averages;
            let group = &runs.groups[side];
            let mut widths: Vec<Label> = Vec::new();
            if self.many {
                // the middle half of the forty, as far as the film has come and all are known
                let known = runs.bands[side][0].len() as f64 - 1.0;
                let to = if known >= 0.0 { log_at(marks, film.min(known)) } else { 0.0 };
                for (o, color) in [(0usize, ESTIMATE.a(0.18)), (1, OTHER.a(0.3))] {
                    let band = &runs.bands[side][o];
                    let at = |lx: f64, upper: bool| {
                        let k = place_of(marks, 10f64.powf(lx));
                        let i = (k.floor().max(0.0) as usize).min(band.len().saturating_sub(1));
                        let j = (i + 1).min(band.len().saturating_sub(1));
                        let (a, b) = (band.get(i).copied(), band.get(j).copied());
                        match (a, b) {
                            (Some(a), Some(b)) => {
                                let t = (k - i as f64).clamp(0.0, 1.0);
                                let (va, vb) = if upper { (a.1, b.1) } else { (a.0, b.0) };
                                va + (vb - va) * t
                            }
                            _ => f64::NAN,
                        }
                    };
                    p.band(f, 0.0, to, 240, color, |lx| at(lx, false), |lx| at(lx, true));
                }
                for run in group.iter().take(THIN_RUNS).skip(1).filter(|r| r.done(marks)) {
                    let upto = film.min(run.means.len() as f64 - 1.0);
                    p.reveal(f, THIN, &track(marks, &run.means, false), upto, true, 200, 1.0, ESTIMATE.a(0.4));
                }
                // the width of the middle half where the film has passed n = 100 and 10 000
                for (m, k) in markers.into_iter().enumerate() {
                    let x = k.map_or(f64::NAN, |k| (marks[k] as f64).log10());
                    for (o, color, dx) in [(0usize, ESTIMATE, -5.0f32), (1, OTHER, 5.0)] {
                        let q = k.filter(|&k| film >= k as f64).and_then(|k| runs.bands[side][o].get(k).copied());
                        let (a, b, text) = match q {
                            Some((q1, q3)) => (p.at(x, q1.clamp(-4.0, 4.0)) + Vec2::new(dx, 0.0), p.at(x, q3.clamp(-4.0, 4.0)) + Vec2::new(dx, 0.0), format!("${}$ wide", num_sig(q3 - q1, 2))),
                            None => (Vec2::NAN, Vec2::NAN, String::new()),
                        };
                        if q.is_some() {
                            plot::line_of(f, BRACKETS, a, b, 2.4, color);
                        }
                        let end = if o == 1 { b } else { a };
                        let (to, align, or) = if o == 1 { (Vec2::new(-4.0, -4.0), Align2::RIGHT_BOTTOM, Align2::LEFT_BOTTOM) } else { (Vec2::new(-4.0, 4.0), Align2::RIGHT_TOP, Align2::LEFT_TOP) };
                        widths.push(Label::new(end + to, align, text, color).key(("wide", (2 * m + o) as u32)).or(end + Vec2::new(-to.x, to.y), or).leader(end));
                    }
                }
            }
            // (a run's line is drawn once the whole run is known: it never changes after)
            let run = &group[0];
            let done = run.done(marks);
            let upto = film.min(run.means.len() as f64 - 1.0);
            let (mean, median) = (track(marks, &run.means, false), track(marks, &run.others, false));
            if done {
                p.reveal(f, BOLD, &median, upto, true, 320, 2.0, OTHER);
                p.reveal(f, BOLD, &mean, upto, true, 320, 2.2, ESTIMATE);
            }
            let tips = if done { [track_at(&mean, upto.max(0.0)), track_at(&median, upto.max(0.0))] } else { [None, None] };
            let mut labels = Vec::new();
            for (i, (name, color)) in [("mean", ESTIMATE), ("median", OTHER)].into_iter().enumerate() {
                let shown = self.look.tip(Lens::Averages, 2 * side + i, tips[i].map(|(x, y)| (x, y.clamp(-4.0, 4.0))), f.real_dt);
                let at = shown.map_or(Vec2::NAN, |(x, y)| p.at(x, y));
                let text = tips[i].map_or(name.to_string(), |(_, y)| format!("{name} ${}$", num_sig(y, 2)));
                let (up, down) = if i == 0 { (-4.0, 4.0) } else { (4.0, -4.0) };
                labels.push(
                    Label::new(at + Vec2::new(6.0, up), if i == 0 { Align2::LEFT_BOTTOM } else { Align2::LEFT_TOP }, text, color)
                        .key(name)
                        .or(at + Vec2::new(-6.0, down), if i == 0 { Align2::RIGHT_TOP } else { Align2::RIGHT_BOTTOM })
                        .leader(at),
                );
            }
            labels.extend(widths);
            let l = if side == 0 { L_C } else { L_D };
            self.look.labels[l].place(f, p.rect, small, if side == 0 { LEAD_C } else { LEAD_D }, labels);
        }
    }

    /// The three tails: the running mean and spread of runs from the Paretos with α = 3,
    /// 1.5 and 0.8, on logarithmic axes.
    fn draw_tail_runs(&mut self, f: &mut Frame, lay: &Layout, first: Rect, second: Rect) {
        let (size, small) = (lay.text, lay.small);
        let marks = &self.sim.marks;
        let film = place_of(marks, self.tails_film.at());
        let ranges = [[-0.2, 3.0], [-1.0, 5.0]];
        for (chart, rect) in [(0usize, first), (1, second)] {
            let p = Plot::new(rect, [0.0, 4.0], ranges[chart]);
            if p.tiny() {
                continue;
            }
            p.backing(f, 46.0, 38.0, 46.0, 12.0);
            p.title(f, if chart == 0 { "Running mean" } else { "Running spread (standard deviation)" }, size);
            let (ax, ay) = if chart == 0 { (AX_C_X, AX_C_Y) } else { (AX_D_X, AX_D_Y) };
            self.look.axes[ax].log_x(f, &p, [0.0, 4.0], "draws $n$", small);
            self.look.axes[ay].log_y(f, &p, ranges[chart], "", small);
            let mut labels = Vec::new();
            for (g, &a) in TAIL_ALPHAS.iter().enumerate() {
                let law = pareto(a);
                let truth = if chart == 0 { Law::mean(&law) } else { Law::sd(&law) };
                if let Some(v) = truth {
                    p.hline(f, MARKS, v.log10(), 1.2, TAIL_COLORS[g].a(0.8), true);
                } else {
                    // (an unseen mark in its place, so that the batch keeps its count)
                    plot::dashed_of(f, MARKS, p.rect.0, p.rect.0, 1.2, Color::CLEAR);
                }
                let group = &self.sim.tails.groups[g];
                let mut tip = None;
                // (a run's line is drawn once the whole run is known: it never changes after)
                for r in (0..group.len()).rev().filter(|&r| group[r].done(marks)) {
                    let run = &group[r];
                    let upto = film.min(run.means.len() as f64 - 1.0);
                    let values = if chart == 0 { &run.means } else { &run.others };
                    let pts = track(marks, values, true);
                    if r == 0 {
                        p.reveal(f, BOLD, &pts, upto, true, 320, 2.2, TAIL_COLORS[g]);
                        // (from the first point on: before it, at the first; a spread
                        // has one from the second draw)
                        let first = pts.iter().position(|p| p.1.is_finite()).unwrap_or(0) as f64;
                        tip = track_at(&pts, upto.max(first));
                    } else {
                        p.reveal(f, THIN, &pts, upto, true, 160, 1.0, TAIL_COLORS[g].a(0.3));
                    }
                }
                let shown = self.look.tip(Lens::Tails, 3 * chart + g, tip.map(|(x, y)| (x, y.clamp(p.y[0], p.y[1]))), f.real_dt);
                let at = shown.map_or(Vec2::NAN, |(x, y)| p.at(x, y));
                let what = match (chart, truth) {
                    (0, Some(v)) => format!(r"$\alpha = {}$: mean ${}$", num_short(a, 2), num_sig(v, 2)),
                    (_, Some(v)) => format!(r"$\alpha = {}$: standard deviation ${}$", num_short(a, 2), num_sig(v, 2)),
                    (0, None) => format!(r"$\alpha = {}$: no mean", num_short(a, 2)),
                    _ => format!(r"$\alpha = {}$: no variance", num_short(a, 2)),
                };
                labels.push(Label::new(at + Vec2::new(-6.0, -4.0), Align2::RIGHT_BOTTOM, what, TAIL_COLORS[g]).key(("tail", g)).or(at + Vec2::new(-6.0, 4.0), Align2::RIGHT_TOP));
            }
            let l = if chart == 0 { L_C } else { L_D };
            self.look.labels[l].place(f, p.rect, small, if chart == 0 { LEAD_C } else { LEAD_D }, labels);
        }
    }

    /// The largest value of a sum: one sum of each law split into its values, and the
    /// distribution of the sums for α = 1.5.
    fn draw_largest(&mut self, f: &mut Frame, lay: &Layout, first: Rect, second: Rect) {
        let (size, small) = (lay.text, lay.small);
        let largest = &self.sim.largest;
        let p = Plot::new(first, [0.0, 1.0], [0.0, LARGEST_SRCS.len() as f64]);
        if !p.tiny() {
            p.backing(f, if lay.narrow { 58.0 } else { 78.0 }, 38.0, 46.0, 12.0);
            p.title(f, "Sums of 1 000 values, each split into its values", size);
            self.look.axes[AX_C_X].x(f, &p, [0.0, 1.0], "share of the sum: the largest value first (pink)", small);
            let rows = LARGEST_SRCS.len();
            for (i, &src) in LARGEST_SRCS.iter().enumerate() {
                let mid = (rows - i) as f64 - 0.5;
                let (lo, hi) = (mid - 0.3, mid + 0.3);
                let sum = &largest.shown[i];
                let mut at = 0.0;
                for (j, v) in sum.top.iter().enumerate() {
                    let w = if sum.total > 0.0 { v / sum.total } else { 0.0 };
                    let color = if j == 0 {
                        ALARM
                    } else if j % 2 == 1 {
                        DATA.a(0.8)
                    } else {
                        DATA.a(0.6)
                    };
                    p.bar(f, at, at + w, lo, hi, 0.0, color);
                    at += w;
                }
                p.bar(f, at, 1.0, lo, hi, 0.0, DATA.a(0.25));
                f.text_px(Vec2::new(first.0.x - 8.0, p.px_y(mid)), src_name(src), small, pal::TEXT, Align2::RIGHT_CENTER);
                let share = sum.top.first().map_or(0.0, |v| v / sum.total.max(1e-300));
                let typical = largest.typical(i).map_or(String::new(), |s| format!(", typically ${}$", percent(s, 2)));
                f.text_px(Vec2::new(first.1.x - 4.0, p.px_y(mid)), format!("this one ${}${typical}", percent(share, 2)), small, pal::TEXT, Align2::RIGHT_CENTER);
            }
        }
        // the sums of α = 1.5
        let top = self.look.get(G_SUM_TOP);
        let q = Plot::new(second, SUM_RANGE, [0.0, top]);
        if q.tiny() {
            return;
        }
        q.backing(f, 46.0, 38.0, 46.0, 12.0);
        q.title(f, r"1 000 sums of 1 000 Paretos, $\alpha = 1.5$", size);
        self.look.axes[AX_D_X].x(f, &q, SUM_RANGE, r"the sum less its mean, over $1000^{2/3}$", small);
        self.look.axes[AX_D_Y].y(f, &q, [0.0, self.look.goal(G_SUM_TOP)], "", small);
        let bins = ((SUM_RANGE[1] - SUM_RANGE[0]) / SUM_BIN) as usize;
        let (heights, counts, out) = binned(&largest.scaled, SUM_RANGE[0], SUM_RANGE[1], bins);
        q.histogram(f, SUM_RANGE[0], SUM_BIN, &heights, &counts, DATA.a(0.45), small);
        let like = bell_like(&largest.scaled);
        let (m, sd) = like.unwrap_or((0.0, 1.0));
        let seen = if like.is_some() { 1.0 } else { 0.0 };
        dashed_curve(f, &q, CURVES, 200, 1.8, BELLC.a(seen), |x| Law::density(&Dist::Normal { mean: m, sd }, x));
        if out[1] > 0 {
            f.text_px(Vec2::new(second.1.x - 4.0, second.0.y + 4.0), format!("{} beyond $\\to$", num_count(out[1])), small, pal::TEXT.a(0.85), Align2::RIGHT_TOP);
        }
        let mut labels = Vec::new();
        if like.is_some() {
            let x = m - 1.6 * sd;
            let at = q.at(x, Law::density(&Dist::Normal { mean: m, sd }, x));
            labels.push(Label::new(at + Vec2::new(-6.0, -4.0), Align2::RIGHT_BOTTOM, "a bell with their quartiles", BELLC).or(at + Vec2::new(-6.0, 4.0), Align2::RIGHT_TOP).leader(at));
            let x = m + 2.5 * sd;
            let i = ((x - SUM_RANGE[0]) / SUM_BIN) as usize;
            let at = q.at(x, heights.get(i).copied().unwrap_or(0.0).min(q.y[1]));
            labels.push(Label::new(at + Vec2::new(8.0, -10.0), Align2::LEFT_BOTTOM, "the sums: a long right tail", DATA.mix(pal::WHITE, 0.3)).leader(at));
        }
        self.look.labels[L_D].place(f, q.rect, small, LEAD_D, labels);
    }

    /// The shares the largest values hold: exact curves, and a sample's.
    fn draw_shares(&mut self, f: &mut Frame, lay: &Layout, rect: Rect) {
        let (size, small) = (lay.text, lay.small);
        let p = Plot::new(rect, [0.0, 1.0], [0.0, 1.0]);
        if p.tiny() {
            return;
        }
        p.backing(f, 46.0, 38.0, 46.0, 12.0);
        p.title(f, "The share of the total that the largest values hold", size);
        self.look.axes[AX_C_X].x(f, &p, [0.0, 1.0], "the largest share of the values, from the largest down", small);
        self.look.axes[AX_C_Y].y(f, &p, [0.0, 1.0], "share of the total", small);
        let alpha = self.look.hand.get(H_ALPHA) as f64;
        let along = |tail: Tail| -> Vec<(f64, f64)> { (0..=300).map(|i| i as f64 / 300.0).map(|u| (u, tail.top_share(u).unwrap_or(f64::NAN))).collect() };
        dashed_curve(f, &p, C_CURVES, 2, 1.0, pal::DIM, |x| x);
        p.path_even(f, CURVES, along(Tail::BellSize), 240, 1.8, BELLC);
        p.path_even(f, CURVES, along(Tail::Exponential), 240, 1.8, EXPO);
        for a in [3.0, 1.5] {
            let seen = if (a - alpha).abs() < 0.02 { 0.0 } else { 0.45 };
            p.path_even(f, CURVES, along(Tail::Pareto(a)), 240, 1.2, TRUTH.a(seen));
        }
        let heavy = alpha > 1.0;
        p.path_even(f, CURVES, if heavy { along(Tail::Pareto(alpha)) } else { vec![(0.0, 0.0), (0.0, 0.0)] }, 240, 2.6, TRUTH.a(if heavy { 1.0 } else { 0.0 }));
        let cum = self.sim.lorenz.cum(alpha);
        let n = (cum.len().max(2) - 1) as f64;
        p.path_even(f, BOLD, cum.iter().enumerate().map(|(k, &v)| (k as f64 / n, v)), 300, 1.6, DATA);
        p.vline(f, MARKS, FIFTH, 1.0, pal::WHITE.a(0.5), true);
        // where each crosses the largest fifth
        let mut dots = Vec::new();
        let mut labels = Vec::new();
        let mut name = |share: Option<f64>, text: String, color: Color, key: &'static str, right: bool| {
            let at = share.map_or(Vec2::NAN, |s| p.at(FIFTH, s));
            dots.push((FIFTH, share.unwrap_or(f64::NAN)));
            let (a, b) = if right { (Vec2::new(8.0, 0.0), Align2::LEFT_CENTER) } else { (Vec2::new(-8.0, 0.0), Align2::RIGHT_CENTER) };
            labels.push(Label::new(at + a, b, text, color).key(key).or(at - a, if right { Align2::RIGHT_CENTER } else { Align2::LEFT_CENTER }));
        };
        let pareto_share = Tail::Pareto(alpha).top_share(FIFTH);
        let pareto_text = match pareto_share {
            Some(s) => format!(r"Pareto, $\alpha = {}$: ${}$", num_short(alpha, 3), percent(s, 2)),
            None => format!(r"Pareto, $\alpha = {}$: no mean", num_short(alpha, 3)),
        };
        name(pareto_share, pareto_text, TRUTH, "pareto", true);
        let sample_top = cum.get((LORENZ_N as f64 * FIFTH).round() as usize).copied();
        name(sample_top, format!("these 1 000 draws: ${}$", percent(sample_top.unwrap_or(f64::NAN), 2)), DATA, "sample", true);
        name(Tail::Exponential.top_share(FIFTH), format!("exponential: ${}$", percent(Tail::Exponential.top_share(FIFTH).unwrap_or(0.0), 2)), EXPO, "exponential", true);
        name(Tail::BellSize.top_share(FIFTH), format!("$|Z|$: ${}$", percent(Tail::BellSize.top_share(FIFTH).unwrap_or(0.0), 2)), BELLC, "bell", true);
        p.dots(f, 2, &dots, 6.0, pal::WHITE);
        let at = p.at(0.62, 0.62);
        labels.push(Label::new(at + Vec2::new(6.0, 4.0), Align2::LEFT_TOP, "all alike", pal::DIM).leader(at));
        for (a, u) in [(3.0, 0.42), (1.5, 0.3)] {
            // (a thin curve that is the chosen one is not drawn, nor named)
            let seen = if (a - alpha).abs() < 0.02 { 0.0 } else { 0.8 };
            let at = p.at(u, Tail::Pareto(a).top_share(u).unwrap_or(0.0));
            labels.push(Label::new(at + Vec2::new(4.0, 6.0), Align2::LEFT_TOP, format!(r"$\alpha = {}$", num_short(a, 2)), TRUTH.a(seen)).key(("thin", a as u32)));
        }
        self.look.labels[L_C].place(f, p.rect, small, LEAD_C, labels);
    }

    /// The expected excess over a level already passed, against the level, on
    /// logarithmic axes: the Pareto's a line of slope 1, the exponential's flat, the
    /// bell's falling like 1/c.
    fn draw_excess(&mut self, f: &mut Frame, lay: &Layout, rect: Rect) {
        let (size, small) = (lay.text, lay.small);
        let p = HeavyTails::excess_plot(rect);
        if p.tiny() {
            return;
        }
        p.backing(f, 46.0, 38.0, 46.0, 12.0);
        p.title(f, r"How much further a value goes once past $c$, on average", size);
        self.look.axes[AX_C_X].log_x(f, &p, p.x, "the level $c$ it has passed", small);
        self.look.axes[AX_C_Y].log_y(f, &p, EXCESS_Y, r"$E[X - c \mid X > c]$", small);
        let alpha = self.look.hand.get(H_ALPHA) as f64;
        let c = self.look.hand.get(H_C) as f64;
        let along = |tail: Tail| -> Vec<(f64, f64)> {
            (0..=300)
                .map(|i| p.x[1] * i as f64 / 300.0)
                .map(|lc| (lc, tail.excess(10f64.powf(lc)).map_or(f64::NAN, |v| if v > 0.0 { v.log10() } else { f64::NAN })))
                .collect()
        };
        p.path_even(f, CURVES, along(Tail::BellSize), 300, 2.0, BELLC);
        p.path_even(f, CURVES, along(Tail::Exponential), 300, 2.0, EXPO);
        let heavy = alpha > 1.0;
        p.path_even(f, C_CURVES, if heavy { along(Tail::Pareto(alpha)) } else { vec![(0.0, 0.0), (0.0, 0.0)] }, 300, 2.6, TRUTH.a(if heavy { 1.0 } else { 0.0 }));
        p.vline(f, MARKS, c.log10(), 1.0, pal::WHITE.a(0.6), true);
        let mut dots = Vec::new();
        let mut labels = Vec::new();
        let names = [(Tail::Pareto(alpha), TRUTH, "pareto"), (Tail::Exponential, EXPO, "exponential"), (Tail::BellSize, BELLC, "bell")];
        for (tail, color, key) in names {
            let v = tail.excess(c);
            dots.push((c.log10(), v.map_or(f64::NAN, f64::log10)));
            let text = match (tail, v) {
                (Tail::Pareto(_), Some(v)) => format!(r"Pareto, $\alpha = {}$: ${}$, growing like $c/(\alpha - 1)$", num_short(alpha, 3), num_sig(v, 3)),
                (Tail::Pareto(_), None) => format!(r"Pareto, $\alpha = {}$: no mean, and no finite excess", num_short(alpha, 3)),
                (Tail::Exponential, _) => "exponential: 1, whatever $c$".to_string(),
                _ => format!("$|Z|$: ${}$, shrinking like $1/c$", num_sig(v.unwrap_or(f64::NAN), 2)),
            };
            let at = match v {
                Some(v) => p.at(c.log10(), v.log10().min(p.y[1])),
                None => p.at(c.log10(), p.y[1] - 0.4),
            };
            labels.push(Label::new(at + Vec2::new(8.0, -4.0), Align2::LEFT_BOTTOM, text, color).key(key).or(at + Vec2::new(8.0, 4.0), Align2::LEFT_TOP).leader(at));
        }
        p.dots(f, 2, &dots, 6.0, pal::WHITE);
        self.look.labels[L_C].place(f, p.rect, small, LEAD_C, labels);
    }

    /// The estimates of α from many samples, by the two methods.
    fn draw_fit(&mut self, f: &mut Frame, lay: &Layout, rect: Rect) {
        let (size, small) = (lay.text, lay.small);
        let (lo, hi) = (self.look.get(G_FIT_X0), self.look.get(G_FIT_X1));
        let p = Plot::new(rect, [lo, hi], [0.0, self.look.get(G_FIT_TOP)]);
        if p.tiny() {
            return;
        }
        let fit = &self.sim.fit;
        p.backing(f, 46.0, 38.0, 46.0, 12.0);
        p.title(f, &format!(r"The two estimates of $\alpha$ from {} samples of 100", num_count(fit.many.len().max(1))), size);
        let [glo, ghi] = fit_range(self.alpha, self.fitted);
        self.look.axes[AX_C_X].x(f, &p, [glo, ghi], r"$\hat\alpha$", small);
        self.look.axes[AX_C_Y].y(f, &p, [0.0, self.look.goal(G_FIT_TOP)], "", small);
        let w = (hi - lo) / FIT_BINS as f64;
        let mles: Vec<f64> = fit.many.iter().map(|e| e.mle).collect();
        let lines: Vec<f64> = fit.many.iter().map(|e| e.line).collect();
        let (hl, _, _) = binned(&lines, lo, hi, FIT_BINS);
        let (hm, cm, _) = binned(&mles, lo, hi, FIT_BINS);
        p.histogram(f, lo, w, &hm, &cm, ESTIMATE.a(0.5), 0.0);
        // the line's, as an outline over them
        let mut steps = vec![(lo, 0.0)];
        for (i, h) in hl.iter().enumerate() {
            steps.extend([(lo + i as f64 * w, *h), (lo + (i + 1) as f64 * w, *h)]);
        }
        steps.push((hi, 0.0));
        p.path(f, STEPS, steps, 1.8, OTHER);
        let pareto = self.fitted == Fitted::Pareto;
        let alpha = self.look.hand.get(H_ALPHA) as f64;
        p.vline(f, MARKS, alpha, 2.0, TRUTH.a(if pareto { 1.0 } else { 0.0 }), false);
        let mut labels = Vec::new();
        let errors = fit.errors();
        let peak = |h: &[f64]| -> Vec2 {
            let (i, v) = h.iter().enumerate().fold((0, 0.0), |b, (i, &v)| if v > b.1 { (i, v) } else { b });
            // (inside the chart while its top glides up to the tallest bar)
            p.at(lo + (i as f64 + 0.5) * w, v.min(p.y[1]))
        };
        let (pm, pl) = (peak(&hm), peak(&hl));
        let (tm, tl) = match errors {
            Some((m, l)) => (format!("most likely: typically off by ${}$", num_sig(m, 2)), format!("the line: off by ${}$", num_sig(l, 2))),
            None => ("most likely".to_string(), "the line".to_string()),
        };
        labels.push(Label::new(pm + Vec2::new(6.0, -4.0), Align2::LEFT_BOTTOM, tm, ESTIMATE).key("mle").or(pm + Vec2::new(-6.0, -4.0), Align2::RIGHT_BOTTOM).leader(pm));
        labels.push(Label::new(pl + Vec2::new(-6.0, -4.0), Align2::RIGHT_BOTTOM, tl, OTHER).key("line").or(pl + Vec2::new(6.0, -4.0), Align2::LEFT_BOTTOM).leader(pl));
        let at = p.at(alpha, p.y[1] * 0.92);
        let truth = if pareto { format!(r"the true $\alpha = {}$", num_short(alpha, 3)) } else { r"no true $\alpha$: the tail is not a power".to_string() };
        let at = if pareto { at } else { p.at(lo + 0.03 * (hi - lo), p.y[1] * 0.92) };
        labels.push(Label::new(at + Vec2::new(6.0, 0.0), Align2::LEFT_CENTER, truth, TRUTH).key("truth"));
        self.look.labels[L_C].place(f, p.rect, small, LEAD_C, labels);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An experiment as its button sets it up, with its simulations run to the end and
    /// its films at their ends.
    fn run(k: usize) -> HeavyTails {
        let mut s = HeavyTails::create();
        s.set_up(k);
        s.finish();
        s
    }

    /// Each experiment's numbers, as its caption is to say them (run with --ignored
    /// --nocapture).
    #[test]
    #[ignore]
    fn explore_trials() {
        let s = run(0);
        let h = &s.sim.hits.x;
        let last = s.sim.marks.len() - 1;
        println!("0: first hits {:?}", h[..12].iter().map(|x| (x * 100.0).round() / 100.0).collect::<Vec<_>>());
        println!("   beyond 8: {} far {:.1} mean@10000 {:.3} median {:.4}", h.iter().filter(|x| x.abs() > A_RANGE).count(), h.iter().fold(0.0f64, |a, x| a.max(x.abs())), s.sim.averages.groups[0][0].means[last], s.sim.averages.groups[0][0].others[last]);
        println!("   exact beyond 8 {:.5} bell {:.3e}", 2.0 * Law::survival(&cauchy(), 8.0), 2.0 * Law::survival(&bell(), 8.0));
        let s = run(1);
        let k100 = s.sim.marks.iter().position(|&m| m == 100).unwrap();
        for side in 0..2 {
            let w = |k, o| s.sim.averages.middle(side, k, o).map(|(a, b)| b - a).unwrap();
            println!("1: side {side}: means {:.3} {:.3}  medians {:.4} {:.4}", w(k100, false), w(last, false), w(k100, true), w(last, true));
        }
        let s = run(2);
        for g in 0..3 {
            let r = &s.sim.tails.groups[g][0];
            println!("2: alpha {}: bold mean {:.3} sd {:.3}", TAIL_ALPHAS[g], r.means[last], r.others[last]);
            for &n in &[10usize, 100, 1000, 3000, 10000] {
                let k = s.sim.marks.iter().position(|&m| m == n).unwrap_or(last);
                let sds: Vec<f64> = s.sim.tails.groups[g].iter().map(|r| (r.others[k] * 100.0).round() / 100.0).collect();
                let means: Vec<f64> = s.sim.tails.groups[g].iter().map(|r| (r.means[k] * 100.0).round() / 100.0).collect();
                println!("   n {n}: means {means:?} sds {sds:?}");
            }
        }
        let s = run(3);
        for i in 0..5 {
            println!("3: {:?}: shown {:.4} typical {:.5} most-of {:.4}", LARGEST_SRCS[i], s.sim.largest.shown[i].top[0] / s.sim.largest.shown[i].total, s.sim.largest.typical(i).unwrap(), s.sim.largest.most_of(i).unwrap());
        }
        println!("3: sums beyond 3: {:?} 2: {:?}", beyond_bell(&s.sim.largest.scaled, 3.0), beyond_bell(&s.sim.largest.scaled, 2.0));
        let s = run(4);
        println!("4: sample {:.4} typical {:.4}", s.sim.lorenz.sample_top(), st::median(&s.sim.lorenz.tops));
        println!("5: bell excess at 4: {:.4}", Tail::BellSize.excess(4.0).unwrap());
        let mut s = run(6);
        println!("6: shown {:?} errors {:?} r2 {:?}", s.sim.fit.est, s.sim.fit.errors(), s.sim.fit.typical_r2());
        s.fitted = Fitted::LogNormal;
        s.finish();
        println!("6 LN: shown {:?} r2 {:?} mle median {:.3} line median {:.3}", s.sim.fit.est, s.sim.fit.typical_r2(), st::median(&s.sim.fit.many.iter().map(|e| e.mle).collect::<Vec<_>>()), st::median(&s.sim.fit.many.iter().map(|e| e.line).collect::<Vec<_>>()));
    }

    /// Seeds whose samples are typical, for each experiment (run with --ignored --nocapture).
    #[test]
    #[ignore]
    fn explore_seeds() {
        for seed in 1u64..60 {
            let l = Largest::new(seed);
            let sh: Vec<f64> = l.shown.iter().map(|s| s.top[0] / s.total).collect();
            let lz = Lorenz::new(seed, 1.16);
            let fp = Fit::new(seed, 1.5, Fitted::Pareto);
            let fl = Fit::new(seed, 1.5, Fitted::LogNormal);
            let hits = Hits::new(seed);
            let far = hits.x.iter().enumerate().fold((0, 0.0f64), |a, (i, x)| if x.abs() > a.1 { (i, x.abs()) } else { a });
            let big: Vec<usize> = hits.x.iter().enumerate().filter(|(_, x)| x.abs() > 20.0).map(|(i, _)| i).take(4).collect();
            println!(
                "{seed:2}: shares 1.5 {:.3} 0.8 {:.3} | lorenz {:.3} | fit P {:.2}/{:.2} r2 {:.3} LN {:.2}/{:.2} r2 {:.3} | far {:?} first big {:?}",
                sh[3], sh[4], lz.sample_top(), fp.est.mle, fp.est.line, fp.est.r2, fl.est.mle, fl.est.line, fl.est.r2, far, big
            );
        }
    }

    /// A number as a caption writes it, between dollars or not: thin spaces as spaces,
    /// and a true minus as the hyphen typed between dollars.
    fn plain(text: String) -> String {
        text.replace('\u{2009}', " ").replace('−', "-")
    }

    fn says(k: usize, what: &str) {
        assert!(TRIALS[k].caption.contains(what), "experiment {k} should say \"{what}\": {}", TRIALS[k].caption);
    }

    /// A share as a caption writes it: "7.8 %".
    fn pc(share: f64, figures: usize) -> String {
        format!("{} %", plain(num_sig(100.0 * share, figures)))
    }

    /// The median of a group's runs at the checkpoint of `n` draws, means or others.
    fn runs_median(runs: &Runs, marks: &[usize], g: usize, n: usize, others: bool) -> f64 {
        let k = marks.iter().position(|&m| m == n).unwrap();
        st::median(&runs.groups[g].iter().map(|r| if others { r.others[k] } else { r.means[k] }).collect::<Vec<_>>())
    }

    /// The numbers each experiment's caption says, from the scene as the button sets it up.
    #[test]
    fn the_experiments_show_what_their_captions_say() {
        // the spinner: the fourth hit far out; 7.8 % beyond ±8 (7.9 % exactly, a bell
        // with the same quartiles under 10⁻⁷); the running mean and median at the end
        let s = run(0);
        let h = &s.sim.hits.x;
        let last = s.sim.marks.len() - 1;
        assert!(s.lens == Lens::Averages && !s.many && s.spin.playing);
        assert_eq!(h[3].round(), -24.0);
        assert!(h[..3].iter().all(|x| x.abs() < 8.0), "the fourth is the first far one");
        says(0, "the fourth lands at $-24$");
        let out = h.iter().filter(|x| x.abs() > A_RANGE).count() as f64 / h.len() as f64;
        says(0, &format!("{} land beyond", pc(out, 2)));
        let exact = 2.0 * Law::survival(&cauchy(), A_RANGE);
        says(0, &format!("for the Cauchy, {}", pc(exact, 2)));
        assert!(2.0 * Law::survival(&bell(), A_RANGE) < 1e-7);
        says(0, "less than one in ten million");
        let far = h.iter().fold(0.0f64, |a, x| a.max(x.abs()));
        says(0, &format!("the farthest at {}", plain(num_count(far.round() as i64))));
        let run0 = &s.sim.averages.groups[0][0];
        says(0, &format!("it ends at ${}$, the median at {}", plain(num_sig(run0.means[last], 2)), plain(num_sig(run0.others[last], 2))));

        // averaging does not help: the middle half of 40 runs' means and medians
        let s = run(1);
        assert!(s.many && s.lens == Lens::Averages);
        let marks = &s.sim.marks;
        let k100 = marks.iter().position(|&m| m == 100).unwrap();
        let w = |side: usize, k: usize, o: bool| s.sim.averages.middle(side, k, o).map(|(a, b)| b - a).unwrap();
        says(1, &format!("it is {} wide at $n = 100$ and {} at 10 000", num_sig(w(0, k100, false), 2), num_sig(w(0, last, false), 2)));
        says(1, &format!("is {} wide at 100 and {} at 10 000", num_sig(w(0, k100, true), 2), num_sig(w(0, last, true), 2)));
        says(1, &format!("on the right, {} and {}", num_sig(w(1, k100, false), 2), num_sig(w(1, last, false), 2)));
        // (the Cauchy's means stay about 2 wide; the medians narrow a hundredfold-ish)
        assert!((1.0..3.0).contains(&w(0, last, false)) && (1.0..3.0).contains(&w(0, k100, false)));
        assert!(w(0, last, true) < 0.03 && w(0, k100, true) > 0.1);

        // three tails
        let s = run(2);
        assert_eq!(s.lens, Lens::Tails);
        let t = &s.sim.tails;
        let means = |g: usize| t.groups[g].iter().map(|r| r.means[last]).collect::<Vec<_>>();
        assert!(means(0).iter().all(|m| (m - 1.5).abs() < 0.05), "{:?}", means(0));
        let (lo, hi) = means(1).iter().fold((f64::INFINITY, 0.0f64), |(a, b), &m| (a.min(m), b.max(m)));
        says(2, &format!("between {} and {} after 10 000 draws", num_sig(lo, 3), num_sig(hi, 3)));
        let m08: Vec<String> = [100, 1000, 10_000].iter().map(|&n| num_sig(runs_median(t, marks, 2, n, false), 2)).collect();
        says(2, &format!("median is {} after 100 draws, {} after 1 000, {} after 10 000", m08[0], m08[1], m08[2]));
        says(2, &format!("its true value, {}", num_sig(Law::sd(&pareto(3.0)).unwrap(), 2)));
        assert!(t.groups[0].iter().all(|r| (0.6..1.4).contains(&r.others[last])));
        for g in [1, 2] {
            assert!(runs_median(t, marks, g, 10_000, true) > 2.0 * runs_median(t, marks, g, 100, true), "the spread of group {g} keeps growing");
        }

        // one value outweighs the rest
        let s = run(3);
        let l = &s.sim.largest;
        let typical: Vec<String> = (0..5).map(|i| pc(l.typical(i).unwrap(), 2)).collect();
        says(3, &format!("typically {} of the sum for $|Z|$, {} for an exponential, {} for $\\alpha = 3$, {} for $\\alpha = 1.5$ and {} for $\\alpha = 0.8$", typical[0], typical[1], typical[2], typical[3], typical[4]));
        says(3, &format!("half the sum in {} of sums", pc(l.most_of(4).unwrap(), 2)));
        let (above, below) = beyond_bell(&l.scaled, 3.0).unwrap();
        says(3, &format!("{} lie more than three standard deviations above", pc(above, 2)));
        says(3, &format!("for a bell, {}", pc(Law::survival(&Dist::STANDARD_NORMAL, 3.0), 2)));
        assert_eq!(below, 0.0);
        says(3, "none that far below");
        assert_eq!(l.scaled.len(), SUMS);

        // a fifth holds four fifths
        let s = run(4);
        let share = |t: Tail| pc(t.top_share(FIFTH).unwrap(), 2);
        says(4, &format!("holds {} of the total", share(Tail::Pareto(1.16))));
        assert!((Tail::Pareto(1.16).top_share(FIFTH).unwrap() - 0.8).abs() < 0.002);
        says(4, &format!("$\\alpha = 1.5$ it holds {}; for an exponential, {}; for $|Z|$, {}", share(Tail::Pareto(1.5)), share(Tail::Exponential), share(Tail::BellSize)));
        says(4, &format!("these 1 000 draws it holds {}, and samples of 1 000 typically show {}", pc(s.sim.lorenz.sample_top(), 2), pc(st::median(&s.sim.lorenz.tops), 2)));

        // the longer it has lasted
        let s = run(5);
        let (c, a) = (s.c, s.alpha);
        assert!(c == 4.0 && a == 2.0);
        says(5, &format!("here {} for $c = 4$", num_short(Tail::Pareto(a).excess(c).unwrap() + c, 3)));
        assert_eq!(Tail::Exponential.excess(c), Some(1.0));
        says(5, &format!("{} past 4", num_sig(Tail::BellSize.excess(c).unwrap(), 2)));

        // estimating α
        let mut s = run(6);
        let e = s.sim.fit.est;
        says(6, &format!("here {}. A line fitted through the dots (orange) says {}", num_sig(e.mle, 3), num_sig(e.line, 3)));
        let (m, l) = s.sim.fit.errors().unwrap();
        says(6, &format!("off by {} (root mean square), the line by {}", num_sig(m, 2), num_sig(l, 2)));
        assert!((1.25..1.45).contains(&(l / m)), "a third more: {}", l / m);
        let pareto_r2: Vec<f64> = s.sim.fit.many.iter().map(|e| e.r2).collect();
        s.fitted = Fitted::LogNormal;
        s.finish();
        let typical = s.sim.fit.typical_r2().unwrap();
        let below = pareto_r2.iter().filter(|&&r| r < typical).count() as f64 / pareto_r2.len() as f64;
        assert!((0.2..0.3).contains(&below), "a quarter: {below}");
        let e = s.sim.fit.est;
        says(6, &format!("({} and {} for the first)", num_sig(e.mle, 2), num_sig(e.line, 2)));
    }

    /// The formulas the scene draws and states, against integrals and the library.
    #[test]
    fn the_formulas_hold() {
        use crate::math::laws::{integrate, OrderStat};
        // the bell with the Cauchy's quartiles
        assert!((BELL_SD - 1.0 / normal_quantile(0.75)).abs() < 1e-12);
        assert!((Law::quantile(&bell(), 0.75) - 1.0).abs() < 1e-9 && (Law::quantile(&cauchy(), 0.75) - 1.0).abs() < 1e-12);
        // its mean of n has a middle half exactly 2/√n wide
        assert!((2.0 * normal_quantile(0.75) * BELL_SD - 2.0).abs() < 1e-12);
        // the mean of n Cauchy numbers is Cauchy: the characteristic function e^{−|t|}
        for n in [2.0, 10.0, 1000.0] {
            for t in [0.3, 1.0, 4.0] {
                let (re, im) = Law::cf(&cauchy(), t / n);
                assert!((re.powf(n) - (-t).exp()).abs() < 1e-12 && im.abs() < 1e-15);
            }
        }
        // the median of n Cauchy numbers: a middle half about 2.12/√n wide
        let law = cauchy();
        for n in [1001u32, 10_001] {
            let m = OrderStat::new(&law, n / 2 + 1, n);
            let width = Law::quantile(&m, 0.75) - Law::quantile(&m, 0.25);
            let want = normal_quantile(0.75) * PI64 / (n as f64).sqrt();
            assert!((width / want - 1.0).abs() < 0.01, "{n}: {width} against {want}");
        }
        // a bell ten standard deviations out (the opening note)
        let ten = 2.0 * Law::survival(&Dist::STANDARD_NORMAL, 10.0);
        assert!((ten - 1.5e-23).abs() < 0.05e-23, "{ten}");
        // the chance beyond ±8, and the angle of a hit
        assert!((2.0 * Law::survival(&cauchy(), 8.0) - 2.0 / PI64 * (1.0f64 / 8.0).atan()).abs() < 1e-15);
        // the shares of the total the largest values hold, against ∫ x f(x) above the quantile
        let share_by_integral = |survival: &dyn Fn(f64) -> f64, density: &dyn Fn(f64) -> f64, lo: f64, p: f64| {
            let q = crate::math::laws::find_root(|x| survival(x) - p, lo, 1e9).unwrap();
            let top = integrate(|x| x * density(x), q, f64::INFINITY);
            let all = integrate(|x| x * density(x), lo, f64::INFINITY);
            top / all
        };
        for p in [0.05, 0.2, 0.5, 0.9] {
            for a in [1.16, 1.5, 3.0] {
                let law = pareto(a);
                let want = share_by_integral(&|x| Law::survival(&law, x), &|x| Law::density(&law, x), 1.0, p);
                assert!((Tail::Pareto(a).top_share(p).unwrap() - want).abs() < 1e-7, "{a} {p}");
            }
            let e = Dist::Exponential { rate: 1.0 };
            let want = share_by_integral(&|x| Law::survival(&e, x), &|x| Law::density(&e, x), 0.0, p);
            assert!((Tail::Exponential.top_share(p).unwrap() - want).abs() < 1e-7);
            let want = share_by_integral(&|x| Tail::BellSize.survival(x), &|x| 2.0 * Law::density(&Dist::STANDARD_NORMAL, x), 0.0, p);
            assert!((Tail::BellSize.top_share(p).unwrap() - want).abs() < 1e-7);
        }
        assert!(Tail::Pareto(1.0).top_share(0.2).is_none() && Tail::Pareto(0.8).excess(3.0).is_none());
        // 80 % for the top fifth at α = 1 / (1 − ln 0.8 / ln 0.2) = 1.161
        let a = 1.0 / (1.0 - 0.8f64.ln() / 0.2f64.ln());
        assert!((a - 1.161).abs() < 5e-4 && (Tail::Pareto(a).top_share(0.2).unwrap() - 0.8).abs() < 1e-12);
        // the expected excess over c: ∫ from c of the survival, over the survival at c
        for c in [0.5f64, 1.0, 2.5, 4.0, 12.0] {
            for (tail, lo) in [(Tail::Pareto(2.0), 0.0f64), (Tail::Pareto(1.3), 0.0), (Tail::Exponential, 0.0), (Tail::BellSize, 0.0)] {
                let want = integrate_pieces_from(|x| tail.survival(x), c.max(lo), if c < 1.0 { Some(1.0) } else { None }) / tail.survival(c);
                assert!((tail.excess(c).unwrap() - want).abs() < 1e-7 * want.max(1.0), "{tail:?} at {c}: {} against {want}", tail.excess(c).unwrap());
            }
        }
        // given X > c, a Pareto is a Pareto from c with the same α
        for x in [5.0, 9.0, 40.0] {
            let law = pareto(1.7);
            assert!((Law::survival(&law, x) / Law::survival(&law, 4.0) - Law::survival(&Pareto { scale: 4.0, shape: 1.7 }, x)).abs() < 1e-14);
        }
        // the chance of exceeding x in logarithms, also where it underflows
        for x in [0.5, 3.0, 30.0, 40.0, 1e3] {
            for tail in [Tail::Pareto(1.5), Tail::Exponential, Tail::BellSize] {
                let v = tail.log_survival(x);
                assert!(v.is_finite() && v <= 0.0, "{tail:?} {x}");
                let s = tail.survival(x);
                if s > 1e-300 {
                    assert!((v - s.log10()).abs() < 1e-12);
                }
            }
        }
        // (far out the bell's leading term: within a part in a thousand at 37, where the chance is still a number)
        let s = Tail::BellSize.survival(37.0).log10();
        let lead = (std::f64::consts::LN_2 - 0.5 * 37.0 * 37.0 - (37.0 * (2.0 * PI64).sqrt()).ln()) / std::f64::consts::LN_10;
        assert!((s - lead).abs() < 1e-3, "{s} {lead}");
    }

    /// ∫ g from `a` to infinity, split at `kink` if given.
    fn integrate_pieces_from(g: impl Fn(f64) -> f64, a: f64, kink: Option<f64>) -> f64 {
        use crate::math::laws::integrate_pieces;
        match kink {
            Some(k) if k > a => integrate_pieces(g, &[a, k, f64::INFINITY]),
            _ => integrate_pieces(g, &[a, f64::INFINITY]),
        }
    }

    /// The most likely α is the likelihood's peak, and the line is least squares.
    #[test]
    fn the_estimates_are_what_they_say() {
        let fit = Fit::new(58, 1.5, Fitted::Pareto);
        let x = &fit.sample;
        let ln_lik = |a: f64| x.iter().map(|&v| Law::ln_density(&pareto(a), v)).sum::<f64>();
        let e = fit.est;
        assert!(ln_lik(e.mle) > ln_lik(e.mle * 1.001) && ln_lik(e.mle) > ln_lik(e.mle * 0.999));
        // the line: no small change of slope or intercept lowers the squares
        let n = x.len();
        let sq = |slope: f64, b: f64| (0..n).map(|i| (plotting(i, n).ln() - (b - slope * x[i].ln())).powi(2)).sum::<f64>();
        let best = sq(e.line, e.intercept);
        for (ds, db) in [(1e-3, 0.0), (-1e-3, 0.0), (0.0, 1e-3), (0.0, -1e-3)] {
            assert!(sq(e.line + ds, e.intercept + db) > best);
        }
        assert!(e.r2 > 0.9 && e.r2 <= 1.0);
        // degenerate samples give numbers that are not, never a panic
        let flat = estimate(&[1.0, 1.0, 1.0]);
        assert!(flat.mle.is_nan() || flat.mle.is_infinite() || flat.mle.is_finite());
        assert!(estimate(&[2.0]).mle.is_nan());
    }

    /// The running median is the median of the draws so far, at every checkpoint; the
    /// spinner's hits are the first Cauchy run's draws.
    #[test]
    fn runs_record_what_they_say() {
        let marks = checkpoints();
        assert_eq!(marks[0], 1);
        assert!(marks.windows(2).all(|w| w[0] < w[1]) && *marks.last().unwrap() == N_RUN);
        for n in [10, 100, 1000] {
            assert!(marks.contains(&n));
        }
        let mut run = Run::new(Src::Cauchy, seed_of(1, AVERAGES_GROUP, 0), Track::Median);
        while !run.done(&marks) {
            run.advance(&marks, 333);
        }
        let hits = Hits::new(1);
        for (k, &n) in marks.iter().enumerate().filter(|(k, _)| k % 17 == 0) {
            let seen = &hits.x[..n];
            assert_eq!(run.others[k], st::median(seen), "median at {n}");
            assert!((run.means[k] - st::mean(seen)).abs() < 1e-9 * st::mean(seen).abs().max(1.0));
        }
        let mut spread = Run::new(Src::Pareto(3.0), 7, Track::Spread);
        let mut copy = Rng::new(7);
        let values: Vec<f64> = (0..N_RUN).map(|_| Src::Pareto(3.0).draw(&mut copy)).collect();
        while !spread.done(&marks) {
            spread.advance(&marks, 1000);
        }
        let k = marks.iter().position(|&m| m == 1000).unwrap();
        assert!((spread.others[k] - st::sd(&values[..1000])).abs() < 1e-9);
        // the place of a count among the checkpoints
        assert_eq!(place_of(&marks, 10.0), marks.iter().position(|&m| m == 10).unwrap() as f64);
        assert_eq!(place_of(&marks, 1e9), (marks.len() - 1) as f64);
        assert!(place_of(&marks, f64::NAN) < 0.0 && place_of(&marks, 0.0) < 0.0);
    }

    /// The spinner's clock: hits made one by one, each landing after its flight, all of
    /// them by the end; the needle's angle a number throughout.
    #[test]
    fn the_spinner_runs_to_its_end() {
        let mut s = HeavyTails::create();
        let (mut made, mut landed) = (0, 0.0);
        let mut frames = 0;
        while s.spin.advance(1.0 / 60.0) {
            let (m, l) = s.spinner();
            assert!(m >= made && l >= landed - 1e-9 && l <= m as f64 + 1e-9);
            (made, landed) = (m, l);
            let t = s.spin_t();
            let (phi, seen) = needle(t, |k| s.sim.hits.angle(k));
            assert!(phi.is_finite() && (0.0..=1.0).contains(&seen));
            s.sim.hits.count_to(l.floor() as usize);
            frames += 1;
        }
        assert!((frames as f64 - 60.0 * SPIN_FILM).abs() < 3.0);
        let (m, l) = s.spinner();
        assert_eq!(m, N_RUN);
        s.sim.hits.count_to(l.floor() as usize);
        let counted: u64 = s.sim.hits.bins.iter().sum::<u64>() + s.sim.hits.beyond[0] + s.sim.hits.beyond[1];
        assert_eq!(counted as usize, N_RUN);
        // the first hit is a second or more in coming, and the needle spins to it
        assert!(spin_time(0.0) > 1.0);
        // the bars are a density: their area is the share inside the chart
        let area: f64 = s.sim.hits.heights(N_RUN as f64).iter().sum::<f64>() * A_BIN;
        let inside = s.sim.hits.bins.iter().sum::<u64>() as f64 / N_RUN as f64;
        assert!((area - inside).abs() < 1e-12);
        // back to the start: nothing counted
        s.spin.restart();
        s.sim.hits.count_to(0);
        assert_eq!(s.sim.hits.counted, 0);
    }

    /// The scene opens as the first experiment sets it up.
    #[test]
    fn the_scene_opens_on_the_first_experiment() {
        let opened = HeavyTails::create();
        let mut pressed = HeavyTails::create();
        pressed.set_up(3);
        pressed.set_up(OPENING);
        assert_eq!((opened.alpha, opened.lens, opened.c, opened.fitted, opened.many, opened.seed), (pressed.alpha, pressed.lens, pressed.c, pressed.fitted, pressed.many, pressed.seed));
    }

    /// Settings at their ends and beyond, and windows of every size: every number drawn
    /// a number, nothing panics.
    #[test]
    fn degenerate_settings_stay_finite() {
        let mut s = HeavyTails::create();
        for alpha in [0.3, 1.0, 2.0, 4.0, f64::NAN, -3.0, 1e9] {
            for c in [1.0, 20.0, f64::INFINITY, 0.0] {
                s.alpha = alpha;
                s.c = c;
                s.refresh();
                assert!(s.alpha >= ALPHA_RANGE[0] && s.alpha <= ALPHA_RANGE[1] && s.c >= C_RANGE[0] && s.c <= C_RANGE[1]);
                assert!(s.goals().iter().all(|g| g.is_finite()), "{alpha} {c}: {:?}", s.goals());
                for lens in Lens::ALL {
                    s.lens = lens;
                    let (a, b) = view_plots(lens, (Vec2::ZERO, Vec2::new(300.0, 200.0)), true);
                    assert!(a.0.is_finite() && a.1.is_finite() && b.is_none_or(|b| b.1.is_finite()));
                }
            }
        }
        for tail in [Tail::Pareto(0.3), Tail::Pareto(4.0), Tail::Exponential, Tail::BellSize] {
            for x in [0.0, 1.0, 1e-300, 1e300, f64::INFINITY] {
                assert!(tail.log_survival(x) <= 0.0 && !tail.log_survival(x).is_nan(), "{tail:?} {x}");
            }
            for p in [0.0, 1e-300, 0.2, 1.0, f64::NAN] {
                assert!(tail.top_share(p).is_none_or(|v| (0.0..=1.0).contains(&v)), "{tail:?} {p}");
            }
            assert!(tail.excess(1e6).is_none_or(|v| v.is_finite() && v >= 0.0), "{tail:?}");
        }
        assert!(bell_like(&[1.0; 20]).is_none() && bell_like(&[]).is_none());
        assert_eq!(top_fifth(&mut []), 0.0);
        let (h, c, out) = binned(&[f64::NAN, 1.0, 99.0], 0.0, 2.0, 4);
        assert!(h.iter().all(|v| v.is_finite()) && c.iter().sum::<u64>() == 1 && out == [0, 1]);
    }

    /// The layout keeps everything inside the window and apart, from a phone to a
    /// desktop; the spinner's pivot has room above its chart.
    #[test]
    fn the_layout_fits_every_window() {
        for (w, h) in [(1075.0, 1000.0), (1075.0, 700.0), (1600.0, 1000.0), (390.0, 800.0), (360.0, 640.0), (700.0, 500.0), (300.0, 600.0), (500.0, 400.0), (240.0, 180.0)] {
            for spinner in [true, false] {
                let lay = Layout::of(Vec2::new(w, h), 40.0, spinner);
                let inside = |(a, b): Rect| a.x >= 0.0 && a.y >= 0.0 && b.x <= w + 0.5 && b.y <= h + 0.5 && a.is_finite() && b.is_finite();
                let apart = |(a, b): Rect, (c, d): Rect| b.x <= c.x || d.x <= a.x || b.y <= c.y || d.y <= a.y;
                assert!(inside(lay.c), "{w}x{h}: {:?}", lay.c);
                if lay.compact {
                    continue;
                }
                let mut boxes: Vec<Rect> = vec![lay.c, lay.play, lay.again];
                boxes.extend(lay.tabs);
                if lay.narrow {
                    boxes.extend(lay.swap);
                }
                if let Some(a) = lay.a {
                    let unit = (a.1.x - a.0.x) / (2.0 * A_RANGE) as f32;
                    // (the title above the pivot, a unit above the chart)
                    boxes.push((Vec2::new(a.0.x, a.0.y - 2.0 * unit - 20.0), a.1));
                }
                boxes.extend(lay.b);
                for (i, a) in boxes.iter().enumerate() {
                    assert!(inside(*a), "{w}x{h}: box {i} {a:?}");
                    for b in &boxes[i + 1..] {
                        assert!(apart(*a, *b), "{w}x{h}: {a:?} and {b:?} overlap");
                    }
                }
                for lens in Lens::ALL {
                    let (a, b) = view_plots(lens, lay.c, lay.narrow);
                    for r in std::iter::once(a).chain(b) {
                        assert!(inside(r) && r.1.x - r.0.x > 120.0 && r.1.y - r.0.y > 60.0, "{w}x{h} {lens:?}: {r:?}");
                    }
                }
            }
        }
    }

    /// The picture's glides come to rest after each experiment.
    #[test]
    fn glides_arrive_and_stop() {
        let mut s = HeavyTails::create();
        s.finish();
        s.follow(0.016, true, false);
        for k in [3, 0, 6, 5, 4, 2] {
            s.set_up(k);
            s.finish();
            let mut frames = 0;
            s.follow(1.0 / 60.0, false, false);
            while s.look.moving {
                s.follow(1.0 / 60.0, false, false);
                frames += 1;
                assert!(frames < 400, "experiment {k} still moving");
            }
        }
    }

    /// The numbers behind the captions (run with --ignored --nocapture).
    #[test]
    #[ignore]
    fn explore_numbers() {
        for seed in [1u64, 2, 3] {
            let mut sim = Sim::new(seed, 1.5, Fitted::Pareto);
            sim.finish();
            let marks = &sim.marks;
            let last = marks.len() - 1;
            let k100 = marks.iter().position(|&m| m == 100).unwrap();
            let hits = &sim.hits.x;
            let out = hits.iter().filter(|x| x.abs() > A_RANGE).count();
            let far = hits.iter().fold(0.0f64, |a, x| a.max(x.abs()));
            let run0 = &sim.averages.groups[0][0];
            println!("seed {seed}: beyond 8: {out} of {}  farthest {far:.1}  run0 mean at 10000 {:.3} median {:.4}", hits.len(), run0.means[last], run0.others[last]);
            for side in 0..2 {
                let a = &sim.averages;
                let w = |k, o| a.middle(side, k, o).map(|(q1, q3)| q3 - q1).unwrap();
                println!("  side {side}: means width n=10 {:.3} n=100 {:.3} n=10000 {:.3}; medians n=100 {:.4} n=10000 {:.4}", w(marks.iter().position(|&m| m == 10).unwrap(), false), w(k100, false), w(last, false), w(k100, true), w(last, true));
            }
            for g in 0..3 {
                let r = &sim.tails.groups[g][0];
                let all: Vec<f64> = sim.tails.groups[g].iter().map(|r| r.means[last]).collect();
                println!("  alpha {}: bold mean@10000 {:.3} sd {:.3}; all means {:?}", TAIL_ALPHAS[g], r.means[last], r.others[last], all.iter().map(|v| (v * 100.0).round() / 100.0).collect::<Vec<_>>());
            }
            for i in 0..5 {
                println!("  largest {:?}: typical {:.5} most-of {:.4} shown {:.5}", LARGEST_SRCS[i], sim.largest.typical(i).unwrap(), sim.largest.most_of(i).unwrap(), sim.largest.shown[i].top[0] / sim.largest.shown[i].total);
            }
            println!("  sums: bell-like {:?} beyond 3: {:?} beyond 2: {:?} min {:.2} max {:.1}", bell_like(&sim.largest.scaled), beyond_bell(&sim.largest.scaled, 3.0), beyond_bell(&sim.largest.scaled, 2.0), sim.largest.scaled.iter().fold(f64::INFINITY, |a: f64, b| a.min(*b)), sim.largest.scaled.iter().fold(0.0f64, |a, b| a.max(*b)));
            let l = Lorenz::new(seed, 1.16);
            let mut l = l;
            while l.step() {}
            println!("  lorenz 1.16: sample {:.4} typical {:.4}", l.sample_top(), st::median(&l.tops));
            for fitted in [Fitted::Pareto, Fitted::LogNormal] {
                let mut fit = Fit::new(seed, 1.5, fitted);
                while fit.step() {}
                println!("  fit {fitted:?}: shown {:?} errors {:?} typical r2 {:?} mle median {:.3} line median {:.3}", fit.est, fit.errors(), fit.typical_r2(), st::median(&fit.many.iter().map(|e| e.mle).collect::<Vec<_>>()), st::median(&fit.many.iter().map(|e| e.line).collect::<Vec<_>>()));
                if fitted == Fitted::LogNormal {
                    let pr: Vec<f64> = {
                        let mut p = Fit::new(seed, 1.5, Fitted::Pareto);
                        while p.step() {}
                        p.many.iter().map(|e| e.r2).collect()
                    };
                    let med = fit.typical_r2().unwrap();
                    println!("    share of Pareto samples with r2 below the log-normal's median: {:.3}", pr.iter().filter(|&&r| r < med).count() as f64 / pr.len() as f64);
                }
            }
        }
    }
}
